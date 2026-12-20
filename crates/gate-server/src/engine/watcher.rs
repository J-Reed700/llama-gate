//! One watcher per backend: health, shape, and restarts, and the backend's
//! snapshot index, loaded off the engine when the model identity changes.

use super::*;
use crate::config::EvictionMode;
use crate::switcher::{BackendSync, BoxFuture, SwitcherSharedState};

/// An explicit immediate probe requested by [`crate::switcher::Switcher`]
/// after a model swap, synchronized end-to-end through `Measurer` and `Engine`.
#[derive(Debug)]
pub struct ProbeRequest {
    /// Canonical switcher model ID that was just activated, if known.
    pub active_model: Option<String>,
    /// True when an actual backend swap occurred (forces a clean `restarted`
    /// transition in `Engine`/`Scheduler` even if `/props` looks identical).
    pub force_restart: bool,
    /// Signaled once the watcher has probed the backend, updated `Measurer`,
    /// AND `Engine` has applied the resulting `Upstream::Ready`.
    pub reply: oneshot::Sender<bool>,
}

/// Coordinates explicit immediate probes across all backend watchers under the
/// switcher lock so callers only proceed once `Measurer` and `Engine` match
/// the newly loaded backend.
#[derive(Clone, Debug)]
pub struct WatcherSync {
    probes: Vec<mpsc::UnboundedSender<ProbeRequest>>,
}

impl WatcherSync {
    pub fn new(probes: Vec<mpsc::UnboundedSender<ProbeRequest>>) -> Self {
        Self { probes }
    }
}

impl BackendSync for WatcherSync {
    fn sync_after_switch<'a>(
        &'a self,
        model: &'a str,
        switched: bool,
        timeout: Duration,
    ) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let mut waiters = Vec::with_capacity(self.probes.len());
            for sender in &self.probes {
                let (tx, rx) = oneshot::channel();
                let req = ProbeRequest {
                    active_model: Some(model.to_owned()),
                    force_restart: switched,
                    reply: tx,
                };
                if sender.send(req).is_ok() {
                    waiters.push(rx);
                }
            }
            let _ = tokio::time::timeout(timeout, async {
                for rx in waiters {
                    let _ = rx.await;
                }
            })
            .await;
        })
    }
}

/// Parameters for watching one backend's health, shape, and snapshot index.
pub struct Watcher {
    pub backend: BackendId,
    pub server: Server,
    pub handle: Handle,
    pub interval: Duration,
    pub health: watch::Sender<Health>,
    pub measurer: watch::Sender<Measurer>,
    pub incremental: bool,
    pub store: Option<SnapshotStore>,
    pub config: watch::Receiver<Arc<Config>>,
    pub switcher_state: Arc<SwitcherSharedState>,
    pub probe_rx: mpsc::UnboundedReceiver<ProbeRequest>,
}

#[derive(Default)]
struct WatcherState {
    /// The model identity whose snapshot index was last loaded. Loading reads
    /// and reconciles the directory, so it happens here, off the engine.
    indexed: Option<String>,
    ready_before: bool,
    last_info: Option<ServerInfo>,
    last_active_model: Option<String>,
    last_task: Option<i64>,
    down_polls: u32,
}

impl Watcher {
    /// Watches one backend's health and shape, reporting readiness, outages,
    /// and restarts to the engine. A restart is recognized by the server's task
    /// ids going backwards or its shape changing, not by a single missed probe.
    pub async fn run(mut self) {
        let mut tracker = WatcherState::default();
        let mut pending_probe: Option<ProbeRequest> = None;

        loop {
            let mut state = self.poll_health(&mut pending_probe).await;

            if state == Health::Ready {
                match self.server.info().await {
                    Ok(info) => {
                        self.handle_ready(&mut tracker, info, &mut pending_probe)
                            .await;
                    }
                    Err(_) => state = Health::Down,
                }
            }
            if state != Health::Ready {
                tracker.down_polls = tracker.down_polls.saturating_add(1);
                if tracker.down_polls == 1 && tracker.ready_before {
                    self.handle.upstream(self.backend, Upstream::Down);
                }
                if let Some(probe) = pending_probe.take() {
                    let _ = probe.reply.send(false);
                }
            }
            self.health.send_replace(state);

            // Wait for either the periodic health interval or an immediate
            // Switcher probe trigger.
            pending_probe = tokio::select! {
                biased;
                req = self.probe_rx.recv() => req,
                () = tokio::time::sleep(self.interval) => None,
            };
        }
    }

    async fn poll_health(&self, pending_probe: &mut Option<ProbeRequest>) -> Health {
        let mut state = self.server.health().await;
        if pending_probe.is_some() && state != Health::Ready {
            // After an explicit switch, poll briskly until the newly started
            // backend reports ready or the caller's sync timeout drops `reply`.
            while state != Health::Ready {
                if pending_probe
                    .as_ref()
                    .is_some_and(|probe| probe.reply.is_closed())
                {
                    *pending_probe = None;
                    break;
                }
                self.health.send_replace(state);
                tokio::time::sleep(Duration::from_millis(50)).await;
                state = self.server.health().await;
            }
        }
        state
    }

    async fn handle_ready(
        &self,
        tracker: &mut WatcherState,
        mut info: ServerInfo,
        pending_probe: &mut Option<ProbeRequest>,
    ) {
        let force_restart = pending_probe
            .as_ref()
            .is_some_and(|probe| probe.force_restart);
        // The weights come from a second, best-effort request: a poll where it
        // failed is not a different server, ONLY when the server identity
        // (model, alias, build) is unchanged and we have not observed downtime
        // or a swap.
        if info.weights.is_none()
            && tracker.down_polls == 0
            && !force_restart
            && let Some(last) = &tracker.last_info
            && last.model == info.model
            && last.alias == info.alias
            && last.build == info.build
        {
            info.weights = last.weights.clone();
        }
        let slots = self.server.slots().await.unwrap_or_default();
        let task = slots
            .iter()
            .filter_map(|view| view.task.filter(|task| *task >= 0))
            .max();
        // Task ids only grow during a server's life, and a slot keeps its last
        // one; after a restart every slot starts over with none, even with the
        // same flags and model.
        let went_backwards =
            matches!((tracker.last_task, task), (Some(before), Some(now)) if now < before);
        let forgot = tracker.last_task.is_some() && task.is_none() && !slots.is_empty();
        let blind_restart = (slots.is_empty() && tracker.down_polls >= 2) || forgot;
        let changed = tracker.last_info.as_ref() != Some(&info);

        let live_config = self.config.borrow().clone();
        // If a periodic poll (not a Switcher-driven probe) sees the backend's
        // model change externally, reconcile the cached switcher identity so
        // requests don't stay stale.
        if pending_probe.is_none()
            && tracker.ready_before
            && changed
            && let Some(switcher_cfg) = &live_config.switcher
        {
            self.reconcile_external(switcher_cfg, &info);
        }

        let active_model = pending_probe
            .as_ref()
            .and_then(|probe| probe.active_model.clone())
            .or_else(|| self.switcher_state.active_model());
        let active_model_changed = active_model != tracker.last_active_model;

        let model_override = live_config.switcher.as_ref().and_then(|switcher| {
            switcher.resolve_for_backend(
                active_model.as_deref(),
                info.model.as_deref(),
                info.alias.as_deref(),
            )
        });
        let effective_eviction = model_override
            .and_then(|entry| entry.eviction_mode)
            .unwrap_or(live_config.eviction.mode);
        let effective_bpt = model_override
            .and_then(|entry| entry.bytes_per_token)
            .unwrap_or(live_config.admission.bytes_per_token);

        let needs_ready = !tracker.ready_before
            || changed
            || went_backwards
            || blind_restart
            || tracker.down_polls > 0
            || force_restart
            || active_model_changed
            || pending_probe.is_some();

        if needs_ready {
            let capabilities = self.server.capabilities().await;
            let boundaries = self.learn_boundaries(capabilities).await;
            let ns = namespace(&info);
            let loaded = self
                .load_snapshots(
                    &mut tracker.indexed,
                    effective_eviction,
                    &ns,
                    force_restart || changed,
                )
                .await;
            self.measurer.send_modify(|measurer| {
                measurer.set_capabilities(capabilities);
                measurer.set_namespace(ns);
                measurer.set_boundaries(boundaries);
                measurer.set_bytes_per_token(effective_bpt);
            });
            let (ack_tx, ack_rx) = if pending_probe.is_some() {
                let (tx, rx) = oneshot::channel();
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };
            self.handle.upstream(
                self.backend,
                Upstream::Ready(Box::new(Ready {
                    info: info.clone(),
                    capabilities,
                    slots,
                    restarted: force_restart
                        || (tracker.ready_before && (changed || went_backwards || blind_restart)),
                    loaded,
                    active_model: active_model.clone(),
                    ack: ack_tx,
                })),
            );
            if let Some(ack_rx) = ack_rx {
                let _ = ack_rx.await;
            }
            if let Some(probe) = pending_probe.take() {
                let _ = probe.reply.send(true);
            }
        } else {
            self.handle.upstream(self.backend, Upstream::Alive);
        }

        tracker.ready_before = true;
        tracker.last_info = Some(info);
        tracker.last_active_model = active_model;
        // A restart seen once is not seen again on the next poll.
        if task.is_some() || forgot {
            tracker.last_task = task;
        }
        tracker.down_polls = 0;
    }

    fn reconcile_external(&self, switcher_cfg: &crate::config::SwitcherConfig, info: &ServerInfo) {
        let mut reported = Vec::new();
        for raw in [info.alias.as_deref(), info.model.as_deref()]
            .into_iter()
            .flatten()
        {
            reported.push(raw.to_owned());
            reported.extend(reported_names(raw));
        }
        let live_id = info.alias.clone().or_else(|| info.model.clone());
        self.switcher_state
            .reconcile_external(switcher_cfg, &reported, live_id);
    }

    async fn learn_boundaries(&self, capabilities: Capabilities) -> Option<Arc<Boundaries>> {
        if self.incremental && capabilities.tokenize && capabilities.apply_template {
            Boundaries::learn(&self.server)
                .await
                .ok()
                .flatten()
                .map(Arc::new)
        } else {
            None
        }
    }

    async fn load_snapshots(
        &self,
        indexed: &mut Option<String>,
        effective_eviction: EvictionMode,
        ns: &str,
        reload: bool,
    ) -> Option<Loaded> {
        if effective_eviction != EvictionMode::Swap {
            *indexed = None;
            return None;
        }
        let store = self.store.as_ref()?;
        if indexed.as_deref() == Some(ns) && !reload {
            return None;
        }
        let (store, wanted) = (store.clone(), ns.to_owned());
        let loaded = tokio::task::spawn_blocking(move || store.load(&wanted))
            .await
            .ok();
        if loaded.is_some() {
            *indexed = Some(ns.to_owned());
        }
        loaded
    }
}

/// Says what loading a backend's snapshot index found and repaired.
pub(super) fn describe_loaded(backend: &str, loaded: &Loaded) {
    let removed_gib = loaded.removed_bytes as f64 / f64::from(1u32 << 30);
    match &loaded.started_over {
        None => info!(
            backend,
            snapshots = loaded.index.len(),
            dropped = loaded.dropped,
            removed = loaded.removed,
            removed_gib,
            "loaded the snapshot index"
        ),
        Some(StartOver::Missing) => info!(
            backend,
            removed = loaded.removed,
            removed_gib,
            "no snapshot index yet; starting empty"
        ),
        Some(StartOver::OtherModel(model)) => info!(
            backend,
            previous_model = model,
            removed = loaded.removed,
            removed_gib,
            "the snapshots belong to another model; removed them"
        ),
        Some(StartOver::OtherVersion(version)) => warn!(
            backend,
            version,
            removed = loaded.removed,
            removed_gib,
            "the snapshot index is from an incompatible version; starting empty"
        ),
        Some(StartOver::Corrupt) => warn!(
            backend,
            removed = loaded.removed,
            removed_gib,
            "the snapshot index was unreadable; set it aside as llama-gate-index.json.corrupt and started empty"
        ),
        Some(StartOver::Unreadable(error)) => warn!(
            backend,
            %error,
            "could not read the snapshot index; starting empty and leaving the files until it can be read"
        ),
    }
}

/// Content addresses and snapshots are scoped to what produced them: the
/// model file, the weights in it (size and shape, so a file replaced at the
/// same path starts over), and the server build (whose saved-state format
/// may change).
pub fn namespace(info: &ServerInfo) -> String {
    let mut namespace = info.model.clone().unwrap_or_else(|| "unknown-model".into());
    for part in [&info.weights, &info.build].into_iter().flatten() {
        namespace.push('|');
        namespace.push_str(part);
    }
    namespace
}

impl Handle {
    pub(super) fn upstream(&self, backend: BackendId, change: Upstream) {
        let _ = self.sender.send(Message::Upstream(backend, change));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(weights: Option<&str>, build: Option<&str>) -> ServerInfo {
        ServerInfo {
            slots: 2,
            slot_context: 4096,
            model: Some("/models/m.gguf".into()),
            alias: None,
            build: build.map(str::to_owned),
            weights: weights.map(str::to_owned),
        }
    }

    #[test]
    fn a_model_replaced_at_the_same_path_is_another_namespace() {
        let original = namespace(&info(Some("19000000000/27000000000"), Some("b1-34ef0ef")));
        assert_eq!(
            original,
            namespace(&info(Some("19000000000/27000000000"), Some("b1-34ef0ef")))
        );
        assert_ne!(
            original,
            namespace(&info(Some("19100000000/27000000000"), Some("b1-34ef0ef"))),
            "different weights at the same path"
        );
        assert_ne!(
            original,
            namespace(&info(Some("19000000000/27000000000"), Some("b2-ffffff"))),
            "another server build may save state differently"
        );
        assert_eq!(namespace(&info(None, None)), "/models/m.gguf");
    }
}
