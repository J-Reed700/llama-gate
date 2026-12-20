//! llama-gate: a KV-aware admission and fair-scheduling gateway for
//! llama.cpp servers.
//!
//! The crate wires the deterministic engine (`gate-core`) and the llama.cpp
//! adapter (`gate-llama`) into a reverse proxy:
//!
//! ```text
//!  clients ──▶ proxy (identify · measure · session) ──▶ llama-server(s)
//!                 │  ▲ grant / pause                        ▲
//!                 ▼  │                                      │ save · restore · erase
//!               runtime (one actor) ── Scheduler (pure) ── commands
//!                 ▲            │
//!                 │            └──▶ events, metrics, status, dashboard
//!         one watcher per backend
//! ```
//!
//! [`Gate`] is the whole program; `main.rs` only parses arguments, installs
//! logging, and (with `-- llama-server ...`) starts the server itself.
#![forbid(unsafe_code)]

pub mod clients;
pub mod config;
pub mod launcher;
pub mod switcher;
pub mod units;

mod control;
mod engine;
mod http;
mod listen;
mod metrics;
mod models;
mod snapshots;

use crate::clients::{Identify, Names, Rules};
use crate::config::{BackendConfig, Config, EvictionMode, SwitcherConfig};
use crate::engine::{BackendLink, Engine, Handle, Policies, ProbeRequest, Watcher, WatcherSync};
use crate::http::AppState;
use crate::models::Models;
use crate::snapshots::SnapshotStore;
use crate::switcher::{BackendSync, Switcher, SwitcherSharedState};
use gate_core::{BackendId, EvictionOrder, QueueOrder};
use gate_llama::{
    Capabilities, Dialects, Health, Measurer, MeasurerConfig, Server, Timeouts, TokenCache,
};
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tracing::{info, warn};

/// The example configuration shipped with the gate, fully commented.
pub const EXAMPLE_CONFIG: &str = include_str!("../../../examples/llama-gate.toml");

/// Serves with the configured policies until `shutdown` resolves, then
/// refuses everything still waiting and lets running requests finish for up
/// to `server.drain`.
pub async fn serve(
    config: Config,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    Gate::new(config).serve(listener, shutdown).await
}

/// The gate with its extension points. Everything not supplied comes from
/// the configuration:
///
/// ```no_run
/// # async fn example(config: gate_server::config::Config, listener: tokio::net::TcpListener) {
/// use gate_core::Fifo;
/// gate_server::Gate::new(config)
///     .queue_order(Fifo)
///     .serve(listener, std::future::pending())
///     .await
///     .unwrap();
/// # }
/// ```
pub struct Gate {
    config: Config,
    dialects: Dialects,
    policies: Policies,
    identify: Option<Arc<dyn Identify>>,
    source: Option<PathBuf>,
}

struct WatcherSpec {
    backend: BackendId,
    server: Server,
    health: watch::Sender<Health>,
    measurer: watch::Sender<Measurer>,
    store: Option<SnapshotStore>,
    probe_rx: mpsc::UnboundedReceiver<ProbeRequest>,
}

struct WiredBackends {
    links: Vec<(Arc<BackendLink>, BackendConfig, Option<SnapshotStore>)>,
    watchers: Vec<WatcherSpec>,
    probe_senders: Vec<mpsc::UnboundedSender<ProbeRequest>>,
}

impl Gate {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            dialects: Dialects::standard(),
            policies: Policies::default(),
            identify: None,
            source: None,
        }
    }

    /// The request formats to schedule (default: [`Dialects::standard`]).
    pub fn dialects(mut self, dialects: Dialects) -> Self {
        self.dialects = dialects;
        self
    }

    /// Who goes next among requests of equal priority.
    pub fn queue_order(mut self, order: impl QueueOrder + 'static) -> Self {
        self.policies.queue_order = Some(Box::new(order));
        self
    }

    /// Which idle context gives way first.
    pub fn eviction_order(mut self, order: impl EvictionOrder + 'static) -> Self {
        self.policies.eviction_order = Some(Box::new(order));
        self
    }

    /// How requests are attributed to clients and classes (and whether
    /// they may be served at all).
    pub fn identify(mut self, identify: impl Identify + 'static) -> Self {
        self.identify = Some(Arc::new(identify));
        self
    }

    /// The configuration file to reload on SIGHUP or `POST {prefix}/reload`.
    pub fn reload_from(mut self, path: impl Into<PathBuf>) -> Self {
        self.source = Some(path.into());
        self
    }

    pub async fn serve(
        self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        let Gate {
            config,
            dialects,
            policies,
            identify,
            source,
        } = self;
        config
            .validate()
            .map_err(|error| invalid_input(error.to_string()))?;
        let config = Arc::new(config);
        let models = Arc::new(Models::default());
        let wired = build_backends(&config, &models)?;
        let backends: Vec<Arc<BackendLink>> =
            wired.links.iter().map(|(link, ..)| link.clone()).collect();
        let (engine, handle) = Engine::new(config.clone(), wired.links, models.clone(), policies);
        let switcher_state = Arc::new(SwitcherSharedState::new(Some(handle.metrics.clone())));
        let backend_sync: Arc<dyn BackendSync> = Arc::new(WatcherSync::new(wired.probe_senders));
        let switcher = config
            .switcher
            .clone()
            .map(|switcher_cfg| {
                Switcher::from_config_with_runtime(
                    switcher_cfg,
                    &switcher_state,
                    Some(backend_sync.clone()),
                )
                .map(Arc::new)
            })
            .transpose()
            .map_err(|error| invalid_input(format!("switcher: {error}")))?;
        let (config_tx, config_rx) = watch::channel(config.clone());
        let engine = tokio::spawn(engine.run());
        let state = build_app_state(AppStateSpec {
            config: config.clone(),
            config_tx,
            switcher,
            switcher_state: switcher_state.clone(),
            backend_sync,
            handle: handle.clone(),
            backends,
            models,
            dialects,
            identify,
            source,
        });
        spawn_background_tasks(
            &config,
            &state,
            wired.watchers,
            &handle,
            config_rx,
            switcher_state,
        );

        let address = listener.local_addr()?;
        info!(
            listen = %address,
            backends = state.backends.len(),
            mode = ?config.server.mode,
            "llama-gate listening"
        );
        let app = http::router(state);
        run_server(listener, app, &config, handle, engine, shutdown).await
    }
}

fn invalid_input(message: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
}

fn build_backends(config: &Config, models: &Models) -> std::io::Result<WiredBackends> {
    let cache = Arc::new(TokenCache::new(
        config.admission.token_cache,
        config.admission.verify_every,
    ));
    let mut links = Vec::new();
    let mut watchers = Vec::new();
    let mut probe_senders = Vec::new();
    for (index, backend) in config.effective_backends().into_iter().enumerate() {
        let id = BackendId(index as u16);
        let mut server = Server::new(&backend.url, Timeouts::default())
            .map_err(|error| invalid_input(format!("backend {}: {error}", backend.name)))?
            .for_model(backend.router.then(|| backend.model.clone()));
        let api_key = backend
            .api_key
            .as_ref()
            .and_then(|key| key.reveal())
            .map(str::to_owned);
        if let Some(key) = &api_key {
            server = server
                .with_api_key(key)
                .map_err(|error| invalid_input(format!("backend {}: {error}", backend.name)))?;
        }
        let model = models.register(&backend.model, &backend.aliases);
        let measurer = Measurer::new(
            server.clone(),
            Capabilities::default(),
            MeasurerConfig {
                block: config.admission.prefix_block,
                media_tokens: config.admission.media_tokens,
                bytes_per_token: config.admission.bytes_per_token,
                namespace: String::new(),
            },
        )
        .with_cache(cache.clone());
        let (measurer_sender, measurer) = watch::channel(measurer);
        let (health_sender, health) = watch::channel(Health::Down);
        let link = Arc::new(BackendLink {
            id,
            name: backend.name.clone(),
            model,
            server: server.clone(),
            router_model: backend.router.then(|| backend.model.clone()),
            api_key,
            health,
            measurer,
        });
        let store = open_store(config, &backend);
        let (probe_tx, probe_rx) = mpsc::unbounded_channel();
        probe_senders.push(probe_tx);
        watchers.push(WatcherSpec {
            backend: id,
            server,
            health: health_sender,
            measurer: measurer_sender,
            store: store.clone(),
            probe_rx,
        });
        links.push((link, backend, store));
    }
    if let Some(default) = &config.server.default_model {
        models.set_default(default);
    }
    Ok(WiredBackends {
        links,
        watchers,
        probe_senders,
    })
}

struct AppStateSpec {
    config: Arc<Config>,
    config_tx: watch::Sender<Arc<Config>>,
    switcher: Option<Arc<Switcher>>,
    switcher_state: Arc<SwitcherSharedState>,
    backend_sync: Arc<dyn BackendSync>,
    handle: Handle,
    backends: Vec<Arc<BackendLink>>,
    models: Arc<Models>,
    dialects: Dialects,
    identify: Option<Arc<dyn Identify>>,
    source: Option<PathBuf>,
}

fn build_app_state(spec: AppStateSpec) -> Arc<AppState> {
    let AppStateSpec {
        config,
        config_tx,
        switcher,
        switcher_state,
        backend_sync,
        handle,
        backends,
        models,
        dialects,
        identify,
        source,
    } = spec;
    let names = Arc::new(Mutex::new(Names::default()));
    let custom_identify = identify.is_some();
    let identify: Arc<dyn Identify> = match identify {
        Some(identify) => identify,
        None => Arc::new(Rules::new(
            &config.clients,
            &config.auth,
            &config.class_names(),
            names.clone(),
        )),
    };
    Arc::new(AppState {
        live: RwLock::new(Arc::new(http::Live {
            config,
            identify,
            switcher,
        })),
        config_tx,
        switcher_state,
        backend_sync,
        handle,
        backends,
        models,
        dialects,
        names,
        custom_identify,
        tickets: AtomicU64::new(0),
        request_ids: AtomicU64::new(0),
        held: Arc::default(),
        source,
        reloading: tokio::sync::Mutex::new(()),
    })
}

fn spawn_background_tasks(
    config: &Config,
    state: &Arc<AppState>,
    watchers: Vec<WatcherSpec>,
    handle: &Handle,
    config_rx: watch::Receiver<Arc<Config>>,
    switcher_state: Arc<SwitcherSharedState>,
) {
    for spec in watchers {
        let watcher = Watcher {
            backend: spec.backend,
            server: spec.server,
            handle: handle.clone(),
            interval: config.server.health_interval.0,
            health: spec.health,
            measurer: spec.measurer,
            incremental: config.admission.incremental,
            store: spec.store,
            config: config_rx.clone(),
            switcher_state: switcher_state.clone(),
            probe_rx: spec.probe_rx,
        };
        tokio::spawn(watcher.run());
    }
    if !state.custom_identify {
        // Rule host names are re-resolved so recreated containers keep
        // their identity.
        let state = state.clone();
        tokio::spawn(async move {
            loop {
                let every = state.config().clients.resolve_interval.0;
                let identify = state.identify();
                if let Some(upkeep) = identify.refresh() {
                    upkeep.await;
                }
                tokio::time::sleep(every).await;
            }
        });
    }
    #[cfg(unix)]
    if state.source.is_some() {
        let state = state.clone();
        tokio::spawn(async move {
            let Ok(mut hangup) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
            else {
                return;
            };
            while hangup.recv().await.is_some() {
                match http::apply_reload(&state).await {
                    Ok(notes) => info!(?notes, "reloaded the configuration (SIGHUP)"),
                    Err(problem) => {
                        tracing::warn!(%problem, "the configuration was not reloaded")
                    }
                }
            }
        });
    }
}

async fn run_server(
    listener: TcpListener,
    app: axum::Router,
    config: &Config,
    handle: Handle,
    mut engine: tokio::task::JoinHandle<()>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let limits = listen::Limits {
        header_timeout: config.server.header_timeout.0,
        max_connections: config.server.max_connections,
    };
    let drain = config.server.drain.0;
    let (stopping, stopped) = tokio::sync::oneshot::channel::<()>();
    let vitals = handle.vitals.clone();
    let graceful = async move {
        shutdown.await;
        info!("shutting down: refusing queued requests and draining running ones");
        handle.vitals.drain();
        handle.shutdown().await;
        let _ = stopping.send(());
    };
    let server = listen::serve(listener, app, limits, graceful);
    // Without its engine the gate can only refuse: better to stop and be
    // restarted than to answer 503 to everything while looking up. (An
    // engine that stops because the gate is shutting down is expected.)
    let engine_lost = async move {
        let ended = (&mut engine).await;
        if vitals.draining() {
            std::future::pending::<()>().await;
        }
        ended
    };
    tokio::select! {
        result = server => result,
        () = async move {
            let _ = stopped.await;
            tokio::time::sleep(drain).await;
        } => {
            info!("drain period over; closing remaining connections");
            Ok(())
        }
        ended = engine_lost => {
            let why = match ended {
                Err(error) if error.is_panic() => "the scheduler panicked",
                _ => "the scheduler stopped",
            };
            tracing::error!("{why}; exiting so the gate can be restarted");
            Err(std::io::Error::other(why))
        }
    }
}

/// Takes ownership of a swapping backend's snapshot directory. Without one,
/// the backend discards idle contexts instead of saving them.
fn open_store(config: &Config, backend: &BackendConfig) -> Option<SnapshotStore> {
    let any_swap = config.eviction.mode == EvictionMode::Swap
        || config
            .switcher
            .as_ref()
            .is_some_and(SwitcherConfig::any_model_swaps);
    if !any_swap {
        return None;
    }
    let Some(directory) = backend.snapshots.as_deref() else {
        warn!(
            backend = backend.name,
            "eviction.mode is swap but this backend has no snapshot directory; its idle contexts will be discarded"
        );
        return None;
    };
    let opened = if config.switcher.is_some() {
        SnapshotStore::open_namespaced(directory)
    } else {
        SnapshotStore::open(directory)
    };
    match opened {
        Ok(store) => Some(store),
        Err(error) => {
            warn!(
                backend = backend.name,
                directory = %directory.display(),
                %error,
                "cannot use the snapshot directory; this backend's idle contexts will be discarded"
            );
            None
        }
    }
}
