//! On-demand model-swap coordinator.
//!
//! Coordinates model switches with an external HTTP switcher service (such as a
//! process supervisor, container controller, or multi-model launcher) using a
//! minimal, engine-agnostic two-endpoint JSON contract:
//!
//! - `GET /status` → `{"active_model": "...", "live_model_id": "..."}`
//! - `POST /switch` with `{"model": "..."}` (and optional `X-Switcher-Token`)
//!   → `{"status": "switched" | "already_active", "model": "...", "live_id": "...", "elapsed_s": 0.0}`
//!
//! Concurrent requests for an unloaded model are coalesced under a single lock,
//! already-active models return immediately with zero network overhead, and an
//! optional cooldown prevents thrashing between models.
use crate::config::{SwitcherConfig, SwitcherModel};
use crate::metrics::{Metrics, Timing, labels};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, oneshot};
use tracing::{info, warn};

/// Header carrying the optional shared secret on `POST /switch`.
pub const SWITCHER_TOKEN_HEADER: &str = "x-switcher-token";

/// Boxed future returned by [`SwitchTransport`] methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Response from `GET /status` on the external switcher service.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RemoteStatus {
    #[serde(default)]
    pub active_model: Option<String>,
    #[serde(default)]
    pub live_model_id: Option<String>,
}

/// Response from `POST /switch` on the external switcher service.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RemoteSwitch {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub live_id: Option<String>,
    #[serde(default)]
    pub elapsed_s: Option<f64>,
}

/// Decoupled transport to the external switcher service.
///
/// The default implementation is [`HttpTransport`]; tests can supply an
/// in-memory transport to exercise coalescing, cooldown, and caching directly.
pub trait SwitchTransport: Send + Sync + fmt::Debug {
    fn status(&self) -> BoxFuture<'_, Result<RemoteStatus, SwitchError>>;
    fn switch<'a>(&'a self, model: &'a str) -> BoxFuture<'a, Result<RemoteSwitch, SwitchError>>;
}

/// Synchronizes backend watchers and the scheduling engine after a model swap
/// completes so callers only proceed once `Measurer` and `Scheduler` reflect
/// the newly loaded backend shape.
pub trait BackendSync: Send + Sync + fmt::Debug {
    fn sync_after_switch<'a>(
        &'a self,
        model: &'a str,
        switched: bool,
        timeout: Duration,
    ) -> BoxFuture<'a, ()>;
}

/// HTTP implementation of [`SwitchTransport`].
pub struct HttpTransport {
    base_url: String,
    token: Option<String>,
    status_timeout: Duration,
    switch_timeout: Duration,
    client: reqwest::Client,
}

impl fmt::Debug for HttpTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpTransport")
            .field("base_url", &self.base_url)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("status_timeout", &self.status_timeout)
            .field("switch_timeout", &self.switch_timeout)
            .finish()
    }
}

impl HttpTransport {
    pub fn new(config: &SwitcherConfig) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            base_url: config.url.trim_end_matches('/').to_owned(),
            token: config.resolved_token(),
            status_timeout: config.status_timeout.0,
            switch_timeout: config.timeout.0,
            client,
        })
    }

    async fn decode_response<T: serde::de::DeserializeOwned>(
        response: Result<reqwest::Response, reqwest::Error>,
    ) -> Result<T, SwitchError> {
        let response = response.map_err(|error| SwitchError::Transport(error.to_string()))?;
        let code = response.status();
        if !code.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(SwitchError::Remote {
                status: code.as_u16(),
                message: body,
            });
        }
        response
            .json::<T>()
            .await
            .map_err(|error| SwitchError::Protocol(error.to_string()))
    }
}

impl SwitchTransport for HttpTransport {
    fn status(&self) -> BoxFuture<'_, Result<RemoteStatus, SwitchError>> {
        Box::pin(async move {
            let url = format!("{}/status", self.base_url);
            let response = self
                .client
                .get(&url)
                .timeout(self.status_timeout)
                .send()
                .await;
            Self::decode_response(response).await
        })
    }

    fn switch<'a>(&'a self, model: &'a str) -> BoxFuture<'a, Result<RemoteSwitch, SwitchError>> {
        Box::pin(async move {
            let url = format!("{}/switch", self.base_url);
            let mut request = self
                .client
                .post(&url)
                .timeout(self.switch_timeout)
                .json(&serde_json::json!({ "model": model }));
            if let Some(token) = &self.token {
                request = request.header(SWITCHER_TOKEN_HEADER, token);
            }
            Self::decode_response(request.send().await).await
        })
    }
}

/// Whether `ensure_model` performed a swap or found the model already loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchStatus {
    AlreadyActive,
    Switched,
}

/// Result of a successful [`Switcher::ensure_model`] call.
#[derive(Clone, Debug, Serialize)]
pub struct SwitchOutcome {
    pub status: SwitchStatus,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_id: Option<String>,
    pub elapsed_s: f64,
}

impl SwitchOutcome {
    pub fn switched(&self) -> bool {
        self.status == SwitchStatus::Switched
    }
}

/// Why a model switch could not be completed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwitchError {
    /// The requested model name is not in `[switcher].models`.
    UnknownModel(String),
    /// A recent switch is still within `[switcher].cooldown`.
    Cooldown {
        active: Option<String>,
        requested: String,
        remaining: Duration,
    },
    /// Active requests on the current model did not finish within `[switcher].timeout`.
    Busy {
        active: Option<String>,
        requested: String,
        in_flight: usize,
    },
    /// Network or timeout error talking to the switcher service.
    Transport(String),
    /// The switcher service returned a non-2xx HTTP status.
    Remote { status: u16, message: String },
    /// The switcher service returned an unexpected JSON payload.
    Protocol(String),
}

impl fmt::Display for SwitchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SwitchError::UnknownModel(model) => {
                write!(formatter, "unknown switchable model {model:?}")
            }
            SwitchError::Cooldown {
                active,
                requested,
                remaining,
            } => {
                let secs = remaining.as_secs_f64();
                match active {
                    Some(active) => write!(
                        formatter,
                        "model switch from {active:?} to {requested:?} is on cooldown ({secs:.1}s remaining)"
                    ),
                    None => write!(
                        formatter,
                        "model switch to {requested:?} is on cooldown ({secs:.1}s remaining)"
                    ),
                }
            }
            SwitchError::Busy {
                active,
                requested,
                in_flight,
            } => match active {
                Some(active) => write!(
                    formatter,
                    "cannot switch from {active:?} to {requested:?}: {in_flight} in-flight request(s) did not drain before timeout"
                ),
                None => write!(
                    formatter,
                    "cannot switch to {requested:?}: {in_flight} in-flight request(s) did not drain before timeout"
                ),
            },
            SwitchError::Transport(message) => {
                write!(formatter, "switcher request failed: {message}")
            }
            SwitchError::Remote { status, message } => {
                if message.trim().is_empty() {
                    write!(formatter, "switcher returned HTTP {status}")
                } else {
                    write!(formatter, "switcher returned HTTP {status}: {message}")
                }
            }
            SwitchError::Protocol(message) => {
                write!(formatter, "invalid response from switcher: {message}")
            }
        }
    }
}

impl std::error::Error for SwitchError {}

/// Snapshot of switcher state exposed on `GET /gate/status`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SwitcherStatus {
    pub active_model: Option<String>,
    pub switching_to: Option<String>,
    pub in_flight: usize,
    pub models: Vec<String>,
}

#[derive(Debug, Default)]
struct InnerState {
    active_model: Option<String>,
    live_model_id: Option<String>,
    /// Monotonic epoch incremented on every model change or cache invalidation,
    /// guarding asynchronous `/v1/models` probes against writing stale IDs.
    epoch: u64,
    switching_to: Option<String>,
    last_switch: Option<Instant>,
    in_flight: usize,
}

#[derive(Debug, Default)]
pub(crate) struct LeaseTracker {
    inner: Mutex<InnerState>,
    drained: Notify,
    metrics: Option<Arc<Metrics>>,
}

impl LeaseTracker {
    fn new(metrics: Option<Arc<Metrics>>) -> Self {
        Self {
            inner: Mutex::new(InnerState::default()),
            drained: Notify::new(),
            metrics,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, InnerState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn publish_in_flight(&self, count: usize) {
        if let Some(metrics) = &self.metrics {
            metrics.set(
                "llama_gate_switcher_in_flight_leases",
                String::new(),
                count as f64,
            );
        }
    }

    fn acquire_lease(self: &Arc<Self>, model: Option<String>) -> ModelLease {
        let count = {
            let mut inner = self.lock();
            inner.in_flight += 1;
            inner.in_flight
        };
        self.publish_in_flight(count);
        ModelLease {
            tracker: self.clone(),
            model,
        }
    }

    fn try_acquire_current(self: &Arc<Self>) -> Option<ModelLease> {
        let (count, model) = {
            let mut inner = self.lock();
            if inner.switching_to.is_some() {
                return None;
            }
            inner.in_flight += 1;
            (inner.in_flight, inner.active_model.clone())
        };
        self.publish_in_flight(count);
        Some(ModelLease {
            tracker: self.clone(),
            model,
        })
    }

    fn acquire_current(self: &Arc<Self>) -> ModelLease {
        let (count, model) = {
            let mut inner = self.lock();
            inner.in_flight += 1;
            (inner.in_flight, inner.active_model.clone())
        };
        self.publish_in_flight(count);
        ModelLease {
            tracker: self.clone(),
            model,
        }
    }

    /// Reconciles cached model state when an external swap is observed on a backend.
    fn reconcile_external(
        &self,
        config: &SwitcherConfig,
        reported_names: &[String],
        live_id: Option<String>,
    ) {
        let mut inner = self.lock();
        if inner.switching_to.is_some() {
            return;
        }
        let matched = reported_names
            .iter()
            .find_map(|name| config.resolve_model(name))
            .map(|entry| entry.id.clone());
        let live_id = live_id.filter(|value| !value.is_empty());
        match matched {
            Some(canonical) => {
                if inner.active_model.as_deref() != Some(canonical.as_str()) {
                    inner.active_model = Some(canonical);
                    inner.live_model_id = live_id;
                    inner.epoch = inner.epoch.wrapping_add(1);
                } else if inner.live_model_id.is_none() && live_id.is_some() {
                    inner.live_model_id = live_id;
                }
            }
            None => {
                if inner.active_model.is_some() || inner.live_model_id.is_some() {
                    inner.active_model = None;
                    inner.live_model_id = None;
                    inner.epoch = inner.epoch.wrapping_add(1);
                }
            }
        }
    }
}

/// Shared lease tracker and switch mutex preserved across configuration
/// reloads (`POST /gate/reload`, `SIGHUP`) so active streams remain protected.
#[derive(Debug, Default)]
pub(crate) struct SwitcherSharedState {
    tracker: Arc<LeaseTracker>,
    lock: Arc<tokio::sync::Mutex<()>>,
    metrics: Option<Arc<Metrics>>,
}

impl SwitcherSharedState {
    pub(crate) fn new(metrics: Option<Arc<Metrics>>) -> Self {
        Self {
            tracker: Arc::new(LeaseTracker::new(metrics.clone())),
            lock: Arc::new(tokio::sync::Mutex::new(())),
            metrics,
        }
    }

    pub(crate) fn active_model(&self) -> Option<String> {
        self.tracker.lock().active_model.clone()
    }

    /// Reconciles cached switcher state when a backend watcher observes a model
    /// change that happened outside `Switcher` (e.g. manual host swap).
    pub(crate) fn reconcile_external(
        &self,
        config: &SwitcherConfig,
        reported_names: &[String],
        live_id: Option<String>,
    ) {
        self.tracker
            .reconcile_external(config, reported_names, live_id);
    }
}

/// RAII read-lease held by an active inference session on the current model.
///
/// While at least one [`ModelLease`] is alive, any switch to a different model
/// waits for all in-flight leases to drop before instructing the host switcher
/// to replace the running backend process.
#[must_use]
#[derive(Debug)]
pub struct ModelLease {
    tracker: Arc<LeaseTracker>,
    model: Option<String>,
}

impl ModelLease {
    /// Canonical switcher model ID this lease was acquired for, if known.
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let (count, notify) = {
            let mut inner = self.tracker.lock();
            inner.in_flight = inner.in_flight.saturating_sub(1);
            (inner.in_flight, inner.in_flight == 0)
        };
        self.tracker.publish_in_flight(count);
        if notify {
            self.tracker.drained.notify_waiters();
        }
    }
}

/// Coordinates on-demand model swaps with serialized locking, detached swap
/// execution, active-session draining, watcher/engine synchronization, caching,
/// and cooldown enforcement.
pub struct Switcher {
    config: SwitcherConfig,
    transport: Arc<dyn SwitchTransport>,
    sync: Option<Arc<dyn BackendSync>>,
    metrics: Option<Arc<Metrics>>,
    lock: Arc<tokio::sync::Mutex<()>>,
    tracker: Arc<LeaseTracker>,
}

impl fmt::Debug for Switcher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Switcher")
            .field("url", &self.config.url)
            .field("models", &self.config.models.len())
            .field("active_model", &self.active_model())
            .field("switching_to", &self.switching_to())
            .field("in_flight", &self.in_flight())
            .finish()
    }
}

impl Switcher {
    /// Creates a new switcher backed by [`HttpTransport`].
    pub fn new(config: SwitcherConfig) -> Result<Self, reqwest::Error> {
        let transport = HttpTransport::new(&config)?;
        Ok(Self::with_transport(config, Arc::new(transport)))
    }

    /// Creates a new switcher with a custom [`SwitchTransport`].
    pub fn with_transport(config: SwitcherConfig, transport: Arc<dyn SwitchTransport>) -> Self {
        Self {
            config,
            transport,
            sync: None,
            metrics: None,
            lock: Arc::new(tokio::sync::Mutex::new(())),
            tracker: Arc::new(LeaseTracker::default()),
        }
    }

    /// Creates a new switcher backed by [`HttpTransport`] and sharing its lease
    /// tracker, switch lock, backend sync barrier, and metrics with the runtime.
    pub(crate) fn from_config_with_runtime(
        config: SwitcherConfig,
        shared: &SwitcherSharedState,
        sync: Option<Arc<dyn BackendSync>>,
    ) -> Result<Self, reqwest::Error> {
        let transport = HttpTransport::new(&config)?;
        Ok(Self::with_runtime(
            config,
            Arc::new(transport),
            shared,
            sync,
        ))
    }

    /// Creates a new switcher sharing its lease tracker, switch lock, backend
    /// synchronization barrier, and metrics with the running gate (preserving
    /// active leases across configuration reloads).
    pub(crate) fn with_runtime(
        config: SwitcherConfig,
        transport: Arc<dyn SwitchTransport>,
        shared: &SwitcherSharedState,
        sync: Option<Arc<dyn BackendSync>>,
    ) -> Self {
        // If a reload removed the previously cached active model from the
        // configured list, clear only the cached model identity without
        // disturbing `in_flight` leases or `switching_to`.
        {
            let mut inner = shared.tracker.lock();
            if inner.switching_to.is_none()
                && let Some(active) = inner.active_model.as_deref()
                && config.resolve_model(active).is_none()
            {
                inner.active_model = None;
                inner.live_model_id = None;
                inner.epoch = inner.epoch.wrapping_add(1);
            }
        }
        Self {
            config,
            transport,
            sync,
            metrics: shared.metrics.clone(),
            lock: shared.lock.clone(),
            tracker: shared.tracker.clone(),
        }
    }

    /// Attaches a [`BackendSync`] barrier invoked under the switch lock after
    /// each swap.
    pub fn with_sync(mut self, sync: Arc<dyn BackendSync>) -> Self {
        self.sync = Some(sync);
        self
    }

    /// Resolves a model ID or alias (case-insensitively) to its configured entry.
    pub fn resolve(&self, model: &str) -> Option<&SwitcherModel> {
        self.config.resolve_model(model)
    }

    /// Configured canonical model IDs advertised in `/v1/models`.
    pub fn advertised_models(&self) -> Vec<&str> {
        self.config
            .models
            .iter()
            .map(|model| model.id.as_str())
            .collect()
    }

    /// Configured model entries.
    pub fn models(&self) -> &[SwitcherModel] {
        &self.config.models
    }

    /// Currently cached active model ID, if known.
    pub fn active_model(&self) -> Option<String> {
        self.tracker.lock().active_model.clone()
    }

    /// Currently cached backend live model ID, if known.
    pub fn live_model_id(&self) -> Option<String> {
        self.tracker.lock().live_model_id.clone()
    }

    /// Current model epoch, incremented whenever the active model changes or
    /// is invalidated.
    pub fn epoch(&self) -> u64 {
        self.tracker.lock().epoch
    }

    /// Updates the cached backend live model ID only if `expected_epoch` still
    /// matches the current epoch (preventing stale `/v1/models` probes from
    /// overwriting a newer model's live ID after a swap).
    pub fn set_live_model_id_for_epoch(&self, expected_epoch: u64, id: String) -> bool {
        if id.is_empty() {
            return false;
        }
        let mut inner = self.tracker.lock();
        if inner.epoch != expected_epoch {
            return false;
        }
        inner.live_model_id = Some(id);
        true
    }

    /// Atomically returns either the cached backend live model ID or the
    /// current epoch under a single lock, avoiding a double lock before probing.
    pub(crate) fn live_model_id_or_epoch(&self) -> Result<String, u64> {
        let inner = self.tracker.lock();
        match &inner.live_model_id {
            Some(id) => Ok(id.clone()),
            None => Err(inner.epoch),
        }
    }

    /// Sets the cached backend live model ID when no switch is in flight
    /// (ignored while `switching_to` is set or `id` is empty). Use
    /// [`Self::set_live_model_id_for_epoch`] when a concurrent switch must win
    /// across an asynchronous probe.
    pub fn set_live_model_id(&self, id: String) {
        if id.is_empty() {
            return;
        }
        let mut inner = self.tracker.lock();
        if inner.switching_to.is_some() {
            return;
        }
        inner.live_model_id = Some(id);
    }

    /// Reconciles cached state when an external swap is observed on the backend.
    pub fn reconcile_external(&self, reported_names: &[String], live_id: Option<String>) {
        self.tracker
            .reconcile_external(&self.config, reported_names, live_id);
    }

    /// Model currently being switched to, if a switch is in flight.
    pub fn switching_to(&self) -> Option<String> {
        self.tracker.lock().switching_to.clone()
    }

    /// Number of active inference sessions currently holding a [`ModelLease`].
    pub fn in_flight(&self) -> usize {
        self.tracker.lock().in_flight
    }

    /// Status summary for `GET /gate/status`.
    pub fn status_snapshot(&self) -> SwitcherStatus {
        let inner = self.tracker.lock();
        SwitcherStatus {
            active_model: inner.active_model.clone(),
            switching_to: inner.switching_to.clone(),
            in_flight: inner.in_flight,
            models: self
                .config
                .models
                .iter()
                .map(|model| model.id.clone())
                .collect(),
        }
    }

    /// Acquires a [`ModelLease`] on whatever model is currently active (waiting
    /// if a switch is already in progress), used for requests that omit `"model"`
    /// or pass through without naming a switchable model.
    pub async fn lease_current(&self) -> ModelLease {
        if let Some(lease) = self.tracker.try_acquire_current() {
            return lease;
        }
        let _guard = self.lock.lock().await;
        self.tracker.acquire_current()
    }

    /// Ensures `requested` is active and atomically returns an active [`ModelLease`]
    /// that prevents any subsequent switch from tearing down the backend while
    /// this session runs.
    pub async fn acquire(
        &self,
        requested: &str,
        force: bool,
    ) -> Result<(SwitchOutcome, ModelLease), SwitchError> {
        let (outcome, lease) = self.run_switch(requested, force, true).await?;
        debug_assert!(lease.is_some());
        let model = outcome.model.clone();
        Ok((
            outcome,
            lease.unwrap_or_else(|| self.tracker.acquire_lease(Some(model))),
        ))
    }

    /// Ensures the requested model (ID or alias) is active on the backend,
    /// draining any in-flight sessions on a previous model first.
    pub async fn ensure_model(
        &self,
        requested: &str,
        force: bool,
    ) -> Result<SwitchOutcome, SwitchError> {
        self.run_switch(requested, force, false)
            .await
            .map(|(outcome, _)| outcome)
    }

    async fn run_switch(
        &self,
        requested: &str,
        force: bool,
        take_lease: bool,
    ) -> Result<(SwitchOutcome, Option<ModelLease>), SwitchError> {
        let Some(target) = self.resolve(requested) else {
            return Err(SwitchError::UnknownModel(requested.to_owned()));
        };
        let target_id = target.id.clone();

        // Atomic fast path: target is already active and no switch is waiting to drain.
        if let Some(hit) = self.try_acquire_active(&target_id, take_lease, true) {
            return Ok(hit);
        }

        let guard = self.lock.clone().lock_owned().await;

        // Re-check under the serialized lock in case a prior caller (or its
        // detached switch task) just switched to `target_id` and finished
        // synchronizing `Engine` + `Measurer`.
        if let Some(hit) = self.try_acquire_active(&target_id, take_lease, false) {
            return Ok(hit);
        }

        // If we haven't learned which model is active yet, probe GET /status first.
        if self.active_model().is_none()
            && self.probe_remote_status().await
            && let Some(hit) = self.try_acquire_active(&target_id, take_lease, false)
        {
            return Ok(hit);
        }

        // Enforce cooldown unless forced (checked before setting `switching_to` so
        // cooldown rejections never block fast-path requests on the active model).
        self.check_cooldown(&target_id, force)?;

        let switching_guard = SwitchingGuard::new(self.tracker.clone(), target_id.clone());
        self.drain_in_flight(&target_id).await?;

        info!(model = %target_id, force, "requesting model switch");

        // Run the actual host switch + watcher/engine synchronization barrier
        // in a detached task that owns the lock and `SwitchingGuard`. Even if
        // the originating HTTP handler is dropped mid-swap, the task finishes
        // updating `active_model`, `live_model_id`, `epoch`, and `Engine`
        // before releasing the lock to coalesced waiters.
        let (tx, rx) = oneshot::channel();
        let job = DetachedSwitch {
            switching: switching_guard,
            guard,
            target_id,
            take_lease,
            transport: self.transport.clone(),
            sync: self.sync.clone(),
            tracker: self.tracker.clone(),
            metrics: self.metrics.clone(),
            config: self.config.clone(),
        };
        tokio::spawn(async move {
            job.execute(tx).await;
        });

        rx.await.unwrap_or_else(|_| {
            Err(SwitchError::Transport(
                "detached model switch task aborted".into(),
            ))
        })
    }

    async fn probe_remote_status(&self) -> bool {
        match self.transport.status().await {
            Ok(remote) => {
                let mut inner = self.tracker.lock();
                if let Some(active) = remote.active_model.filter(|value| !value.is_empty()) {
                    let canonical = self
                        .resolve(&active)
                        .map_or(active, |entry| entry.id.clone());
                    inner.active_model = Some(canonical);
                    inner.epoch = inner.epoch.wrapping_add(1);
                }
                if let Some(live) = remote.live_model_id.filter(|value| !value.is_empty()) {
                    inner.live_model_id = Some(live);
                }
                true
            }
            Err(error) => {
                warn!(%error, "switcher /status probe failed; falling back to /switch");
                false
            }
        }
    }

    fn check_cooldown(&self, target_id: &str, force: bool) -> Result<(), SwitchError> {
        let cooldown = self.config.cooldown.0;
        if force || cooldown.is_zero() {
            return Ok(());
        }
        let Some(last) = self.last_switch() else {
            return Ok(());
        };
        let elapsed = last.elapsed();
        if elapsed < cooldown {
            record_switch_outcome(self.metrics.as_deref(), target_id, "cooldown");
            return Err(SwitchError::Cooldown {
                active: self.active_model(),
                requested: target_id.to_owned(),
                remaining: cooldown - elapsed,
            });
        }
        Ok(())
    }

    async fn drain_in_flight(&self, target_id: &str) -> Result<(), SwitchError> {
        let drain_started = Instant::now();
        let waited_for_drain = self.in_flight() > 0;
        if let Err(problem) = self.wait_for_drain(target_id).await {
            record_switch_outcome(self.metrics.as_deref(), target_id, "busy");
            return Err(problem);
        }
        if waited_for_drain && let Some(metrics) = &self.metrics {
            metrics.observe(
                Timing::ModelSwitchDrain,
                drain_started.elapsed().as_secs_f64(),
            );
        }
        Ok(())
    }

    fn try_acquire_active(
        &self,
        target_id: &str,
        take_lease: bool,
        require_not_switching: bool,
    ) -> Option<(SwitchOutcome, Option<ModelLease>)> {
        let (canonical, live_id, count) = {
            let mut inner = self.tracker.lock();
            if require_not_switching && inner.switching_to.is_some() {
                return None;
            }
            let matches = inner
                .active_model
                .as_deref()
                .is_some_and(|active| active.eq_ignore_ascii_case(target_id));
            if !matches {
                return None;
            }
            let live_id = inner.live_model_id.clone();
            let canonical = inner
                .active_model
                .clone()
                .unwrap_or_else(|| target_id.to_owned());
            let count = if take_lease {
                inner.in_flight += 1;
                Some(inner.in_flight)
            } else {
                None
            };
            (canonical, live_id, count)
        };
        if let Some(count) = count {
            self.tracker.publish_in_flight(count);
        }
        let lease = take_lease.then(|| ModelLease {
            tracker: self.tracker.clone(),
            model: Some(canonical.clone()),
        });
        Some((
            SwitchOutcome {
                status: SwitchStatus::AlreadyActive,
                model: canonical,
                live_id,
                elapsed_s: 0.0,
            },
            lease,
        ))
    }

    async fn wait_for_drain(&self, target_id: &str) -> Result<(), SwitchError> {
        let timeout = self.config.effective_drain_timeout();
        let deadline = Instant::now() + timeout;
        loop {
            let notified = self.tracker.drained.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let current = self.in_flight();
            if current == 0 {
                return Ok(());
            }

            let now = Instant::now();
            if now >= deadline {
                return Err(SwitchError::Busy {
                    active: self.active_model(),
                    requested: target_id.to_owned(),
                    in_flight: current,
                });
            }

            if tokio::time::timeout(deadline - now, notified)
                .await
                .is_err()
            {
                let remaining = self.in_flight();
                if remaining == 0 {
                    return Ok(());
                }
                return Err(SwitchError::Busy {
                    active: self.active_model(),
                    requested: target_id.to_owned(),
                    in_flight: remaining,
                });
            }
        }
    }

    fn last_switch(&self) -> Option<Instant> {
        self.tracker.lock().last_switch
    }
}

fn record_switch_outcome(metrics: Option<&Metrics>, model: &str, outcome: &str) {
    if let Some(metrics) = metrics {
        metrics.count(
            "llama_gate_model_switches_total",
            labels(&[("model", model), ("outcome", outcome)]),
            1,
        );
    }
}

/// Owns the switch mutex and [`SwitchingGuard`] inside a detached task so a
/// client disconnect mid-swap cannot abandon state updates or backend sync.
///
/// Field declaration order is load-bearing: Rust drops struct fields in
/// declaration order, so `switching` must be declared before `guard` to ensure
/// `switching_to` is cleared before `self.lock` is released if `DetachedSwitch`
/// is dropped before `execute()` is first polled.
struct DetachedSwitch {
    switching: SwitchingGuard,
    guard: tokio::sync::OwnedMutexGuard<()>,
    target_id: String,
    take_lease: bool,
    transport: Arc<dyn SwitchTransport>,
    sync: Option<Arc<dyn BackendSync>>,
    tracker: Arc<LeaseTracker>,
    metrics: Option<Arc<Metrics>>,
    config: SwitcherConfig,
}

impl DetachedSwitch {
    async fn execute(
        self,
        tx: oneshot::Sender<Result<(SwitchOutcome, Option<ModelLease>), SwitchError>>,
    ) {
        // Local variables drop in reverse declaration order: bind `_guard`
        // before `_switching` so `switching_to` is cleared before `self.lock`
        // is released when `execute()` exits or is cancelled.
        let _guard = self.guard;
        let _switching = self.switching;
        let Self {
            switching: _,
            guard: _,
            target_id,
            take_lease,
            transport,
            sync,
            tracker,
            metrics,
            config,
        } = self;
        let started = Instant::now();
        let remote = match transport.switch(&target_id).await {
            Ok(remote) => remote,
            Err(error) => {
                {
                    let mut inner = tracker.lock();
                    inner.active_model = None;
                    inner.live_model_id = None;
                    inner.epoch = inner.epoch.wrapping_add(1);
                }
                record_switch_outcome(metrics.as_deref(), &target_id, "error");
                let _ = tx.send(Err(error));
                return;
            }
        };

        let switched = !remote.status.eq_ignore_ascii_case("already_active");
        let resolved_model = remote
            .model
            .filter(|value| !value.is_empty())
            .map(|value| {
                config
                    .resolve_model(&value)
                    .map_or(value, |entry| entry.id.clone())
            })
            .unwrap_or_else(|| target_id.clone());
        let live_id = remote.live_id.filter(|value| !value.is_empty());

        // Update active model & epoch BEFORE triggering Watcher/Engine sync
        // so per-model overrides resolve for the newly activated model.
        {
            let mut inner = tracker.lock();
            inner.active_model = Some(resolved_model.clone());
            inner.live_model_id = live_id.clone();
            inner.epoch = inner.epoch.wrapping_add(1);
            if switched {
                inner.last_switch = Some(Instant::now());
            }
        }

        if let Some(sync) = &sync {
            sync.sync_after_switch(&resolved_model, switched, config.ready_timeout.0)
                .await;
        }

        let total_elapsed = started.elapsed();
        let elapsed_s = remote.elapsed_s.unwrap_or(total_elapsed.as_secs_f64());

        let outcome_label = if switched {
            "switched"
        } else {
            "already_active"
        };
        record_switch_outcome(metrics.as_deref(), &resolved_model, outcome_label);
        if switched && let Some(metrics) = &metrics {
            metrics.observe(Timing::ModelSwitch, total_elapsed.as_secs_f64());
        }

        let lease = take_lease.then(|| tracker.acquire_lease(Some(resolved_model.clone())));

        if switched {
            info!(
                model = %resolved_model,
                live_id = ?live_id,
                elapsed_s,
                "model switch completed"
            );
        }

        let outcome = SwitchOutcome {
            status: if switched {
                SwitchStatus::Switched
            } else {
                SwitchStatus::AlreadyActive
            },
            model: resolved_model,
            live_id,
            elapsed_s,
        };
        // If the originating caller disconnected mid-swap, `tx.send` returns
        // `Err((outcome, lease))` which immediately drops `lease` before
        // `_switching` and `_guard` release, so no in-flight lease is leaked.
        let _ = tx.send(Ok((outcome, lease)));
    }
}

/// Clears `switching_to` on drop, even if the switch task fails or panics.
struct SwitchingGuard {
    tracker: Arc<LeaseTracker>,
}

impl SwitchingGuard {
    fn new(tracker: Arc<LeaseTracker>, target: String) -> Self {
        tracker.lock().switching_to = Some(target);
        Self { tracker }
    }
}

impl Drop for SwitchingGuard {
    fn drop(&mut self) {
        self.tracker.lock().switching_to = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::Span;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct MockTransport {
        active: Mutex<Option<String>>,
        status_calls: AtomicUsize,
        switch_calls: AtomicUsize,
        delay: Duration,
    }

    impl MockTransport {
        fn new(initial: Option<&str>, delay: Duration) -> Self {
            Self {
                active: Mutex::new(initial.map(str::to_owned)),
                status_calls: AtomicUsize::new(0),
                switch_calls: AtomicUsize::new(0),
                delay,
            }
        }
    }

    impl SwitchTransport for MockTransport {
        fn status(&self) -> BoxFuture<'_, Result<RemoteStatus, SwitchError>> {
            Box::pin(async move {
                self.status_calls.fetch_add(1, Ordering::SeqCst);
                let active = self.active.lock().unwrap().clone();
                let live = active.as_ref().map(|m| format!("live/{m}"));
                Ok(RemoteStatus {
                    active_model: active,
                    live_model_id: live,
                })
            })
        }

        fn switch<'a>(
            &'a self,
            model: &'a str,
        ) -> BoxFuture<'a, Result<RemoteSwitch, SwitchError>> {
            Box::pin(async move {
                self.switch_calls.fetch_add(1, Ordering::SeqCst);
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                let mut active = self.active.lock().unwrap();
                let already = active.as_deref() == Some(model);
                *active = Some(model.to_owned());
                Ok(RemoteSwitch {
                    status: if already {
                        "already_active".into()
                    } else {
                        "switched".into()
                    },
                    model: Some(model.to_owned()),
                    live_id: Some(format!("live/{model}")),
                    elapsed_s: Some(self.delay.as_secs_f64()),
                })
            })
        }
    }

    fn test_config(cooldown: Span) -> SwitcherConfig {
        SwitcherConfig {
            url: "http://127.0.0.1:8089".into(),
            token: None,
            token_env: String::new(),
            timeout: Span::secs(30),
            status_timeout: Span::secs(5),
            drain_timeout: None,
            ready_timeout: Span::secs(5),
            cooldown,
            models: vec![
                SwitcherModel {
                    id: "model-alpha".into(),
                    aliases: vec!["coder".into(), "default".into()],
                    ..SwitcherModel::default()
                },
                SwitcherModel {
                    id: "model-beta".into(),
                    aliases: vec!["planner".into(), "architect".into()],
                    ..SwitcherModel::default()
                },
            ],
        }
    }

    #[test]
    fn alias_resolution_is_case_insensitive() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport);

        assert_eq!(switcher.resolve("model-alpha").unwrap().id, "model-alpha");
        assert_eq!(switcher.resolve("MODEL-ALPHA").unwrap().id, "model-alpha");
        assert_eq!(switcher.resolve("planner").unwrap().id, "model-beta");
        assert_eq!(switcher.resolve("ARCHITECT").unwrap().id, "model-beta");
        assert!(switcher.resolve("unknown").is_none());
        assert_eq!(
            switcher.advertised_models(),
            vec!["model-alpha", "model-beta"]
        );
    }

    #[tokio::test]
    async fn active_model_returns_immediately_without_calling_switch() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport.clone());

        // First call probes /status and sees model-alpha is already active.
        let first = switcher.ensure_model("coder", false).await.unwrap();
        assert_eq!(first.status, SwitchStatus::AlreadyActive);
        assert_eq!(first.model, "model-alpha");
        assert_eq!(first.live_id.as_deref(), Some("live/model-alpha"));
        assert_eq!(transport.status_calls.load(Ordering::SeqCst), 1);
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 0);

        // Second call hits the lock-free cache with zero transport calls.
        let second = switcher.ensure_model("model-alpha", false).await.unwrap();
        assert_eq!(second.status, SwitchStatus::AlreadyActive);
        assert_eq!(transport.status_calls.load(Ordering::SeqCst), 1);
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn concurrent_requests_for_unloaded_model_coalesce_into_one_switch() {
        let transport = Arc::new(MockTransport::new(
            Some("model-alpha"),
            Duration::from_millis(60),
        ));
        let switcher = Arc::new(Switcher::with_transport(
            test_config(Span::secs(0)),
            transport.clone(),
        ));

        let mut tasks = Vec::new();
        for _ in 0..5 {
            let s = switcher.clone();
            tasks.push(tokio::spawn(async move {
                s.ensure_model("planner", false).await.unwrap()
            }));
        }
        let mut switched_count = 0;
        let mut already_count = 0;
        for task in tasks {
            let outcome = task.await.unwrap();
            assert_eq!(outcome.model, "model-beta");
            assert_eq!(outcome.live_id.as_deref(), Some("live/model-beta"));
            match outcome.status {
                SwitchStatus::Switched => switched_count += 1,
                SwitchStatus::AlreadyActive => already_count += 1,
            }
        }
        assert_eq!(switched_count, 1, "exactly one caller performs the swap");
        assert_eq!(already_count, 4, "all other callers coalesce onto it");
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 1);
        assert!(switcher.switching_to().is_none());
    }

    #[tokio::test]
    async fn cooldown_blocks_automatic_swap_but_force_bypasses_it() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(60)), transport.clone());

        // First swap succeeds.
        let outcome = switcher.ensure_model("planner", false).await.unwrap();
        assert_eq!(outcome.status, SwitchStatus::Switched);

        // Immediate automatic swap back is rejected by cooldown.
        let err = switcher.ensure_model("coder", false).await.unwrap_err();
        assert!(
            matches!(err, SwitchError::Cooldown { ref requested, .. } if requested == "model-alpha"),
            "unexpected error: {err:?}"
        );
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 1);

        // Forced swap bypasses cooldown.
        let forced = switcher.ensure_model("coder", true).await.unwrap();
        assert_eq!(forced.status, SwitchStatus::Switched);
        assert_eq!(forced.model, "model-alpha");
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn switch_waits_for_in_flight_leases_to_drain_without_starvation() {
        let transport = Arc::new(MockTransport::new(
            Some("model-alpha"),
            Duration::from_millis(10),
        ));
        let switcher = Arc::new(Switcher::with_transport(
            test_config(Span::secs(0)),
            transport.clone(),
        ));

        let (_, lease1) = switcher.acquire("coder", false).await.unwrap();
        let (_, lease2) = switcher.acquire("model-alpha", false).await.unwrap();
        assert_eq!(switcher.in_flight(), 2);

        // Request a swap to model-beta while two model-alpha leases are active.
        let s_beta = switcher.clone();
        let beta_task =
            tokio::spawn(async move { s_beta.acquire("planner", false).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(30)).await;

        // Swap has NOT fired yet because two leases are still in flight.
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 0);
        assert_eq!(switcher.switching_to().as_deref(), Some("model-beta"));

        // A late arrival for model-alpha must queue behind the pending switch
        // rather than starving model-beta indefinitely.
        let s_late = switcher.clone();
        let late_alpha = tokio::spawn(async move { s_late.acquire("coder", false).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            switcher.in_flight(),
            2,
            "late arrival must not bypass pending switch"
        );

        // Dropping only the first lease still keeps the engine pinned.
        drop(lease1);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 0);

        // Dropping the final lease immediately unblocks the switch to model-beta.
        drop(lease2);
        let (beta_outcome, beta_lease) = beta_task.await.unwrap();
        assert_eq!(beta_outcome.status, SwitchStatus::Switched);
        assert_eq!(beta_outcome.model, "model-beta");
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 1);

        // Once beta finishes, the queued late_alpha switches back cleanly.
        drop(beta_lease);
        let (alpha_outcome, alpha_lease) = late_alpha.await.unwrap();
        assert_eq!(alpha_outcome.status, SwitchStatus::Switched);
        assert_eq!(alpha_outcome.model, "model-alpha");
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 2);
        drop(alpha_lease);
        assert_eq!(switcher.in_flight(), 0);
    }

    #[tokio::test]
    async fn drain_timeout_returns_busy_and_restores_fast_path() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let mut cfg = test_config(Span::secs(0));
        cfg.timeout = Span(Duration::from_millis(40));
        let switcher = Switcher::with_transport(cfg, transport.clone());

        let (_, held_lease) = switcher.acquire("coder", false).await.unwrap();
        let err = switcher.acquire("planner", false).await.unwrap_err();
        assert!(
            matches!(
                err,
                SwitchError::Busy {
                    in_flight: 1,
                    ref requested,
                    ..
                } if requested == "model-beta"
            ),
            "expected Busy error, got {err:?}"
        );
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 0);
        assert!(switcher.switching_to().is_none());

        // Fast path on model-alpha works immediately after timeout clears `switching_to`.
        let (hit, second_lease) = switcher.acquire("coder", false).await.unwrap();
        assert_eq!(hit.status, SwitchStatus::AlreadyActive);
        drop(second_lease);
        drop(held_lease);
    }

    #[derive(Debug)]
    struct GateSyncMock {
        delay: Duration,
        calls: AtomicUsize,
        completed: AtomicUsize,
    }

    impl GateSyncMock {
        fn new(delay: Duration) -> Self {
            Self {
                delay,
                calls: AtomicUsize::new(0),
                completed: AtomicUsize::new(0),
            }
        }
    }

    impl BackendSync for GateSyncMock {
        fn sync_after_switch<'a>(
            &'a self,
            _model: &'a str,
            _switched: bool,
            _timeout: Duration,
        ) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                self.completed.fetch_add(1, Ordering::SeqCst);
            })
        }
    }

    #[tokio::test]
    async fn detached_switch_completes_when_caller_cancels_and_syncs_coalesced_waiters() {
        let transport = Arc::new(MockTransport::new(
            Some("model-alpha"),
            Duration::from_millis(80),
        ));
        let sync = Arc::new(GateSyncMock::new(Duration::from_millis(60)));
        let switcher = Arc::new(
            Switcher::with_transport(test_config(Span::secs(0)), transport.clone())
                .with_sync(sync.clone()),
        );

        // Prime cache with model-alpha.
        assert_eq!(
            switcher.ensure_model("coder", false).await.unwrap().model,
            "model-alpha"
        );

        // Start Caller A switching to model-beta, then abort Caller A mid-swap!
        let s_a = switcher.clone();
        let caller_a = tokio::spawn(async move { s_a.acquire("planner", false).await });
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(switcher.switching_to().as_deref(), Some("model-beta"));

        // Caller B coalesces while Caller A's swap is in flight.
        let s_b = switcher.clone();
        let caller_b = tokio::spawn(async move { s_b.acquire("planner", false).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(15)).await;

        // Drop Caller A mid-swap (simulating HTTP client disconnect!).
        caller_a.abort();
        let _ = caller_a.await;

        // Caller B MUST wait for the detached task to complete BOTH transport.switch
        // AND BackendSync before proceeding!
        let (outcome_b, lease_b) = caller_b.await.unwrap();
        assert_eq!(outcome_b.model, "model-beta");
        assert_eq!(outcome_b.live_id.as_deref(), Some("live/model-beta"));
        assert_eq!(
            sync.completed.load(Ordering::SeqCst),
            1,
            "coalesced waiter must not proceed until BackendSync completed"
        );
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(switcher.active_model().as_deref(), Some("model-beta"));
        assert!(switcher.switching_to().is_none());
        // Only Caller B's lease is held; Caller A's lease was dropped on send error!
        assert_eq!(switcher.in_flight(), 1);
        drop(lease_b);
        assert_eq!(switcher.in_flight(), 0);
    }

    #[tokio::test]
    async fn epoch_guard_rejects_stale_live_id_and_external_reconcile_bumps_epoch() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport);

        let _ = switcher.ensure_model("coder", false).await.unwrap();
        let epoch_alpha = switcher.epoch();

        // Switch to model-beta -> epoch advances.
        let _ = switcher.ensure_model("planner", false).await.unwrap();
        let epoch_beta = switcher.epoch();
        assert!(epoch_beta > epoch_alpha);

        // Stale /v1/models write from alpha's epoch is rejected.
        assert!(!switcher.set_live_model_id_for_epoch(epoch_alpha, "stale-alpha".into()));
        assert_eq!(switcher.live_model_id().as_deref(), Some("live/model-beta"));

        // Current epoch write succeeds.
        assert!(switcher.set_live_model_id_for_epoch(epoch_beta, "fresh-beta".into()));
        assert_eq!(switcher.live_model_id().as_deref(), Some("fresh-beta"));

        // External swap back to alpha reconciles active_model & advances epoch.
        switcher.reconcile_external(&["model-alpha".into()], Some("ext-alpha".into()));
        assert_eq!(switcher.active_model().as_deref(), Some("model-alpha"));
        assert_eq!(switcher.live_model_id().as_deref(), Some("ext-alpha"));
        assert!(switcher.epoch() > epoch_beta);
    }

    #[tokio::test]
    async fn shared_state_preserves_in_flight_leases_and_records_metrics() {
        let metrics = Arc::new(Metrics::default());
        let shared = SwitcherSharedState::new(Some(metrics.clone()));
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher_v1 =
            Switcher::with_runtime(test_config(Span::secs(0)), transport.clone(), &shared, None);

        let (_, lease_v1) = switcher_v1.acquire("coder", false).await.unwrap();
        assert_eq!(switcher_v1.in_flight(), 1);

        // Simulate reload building a new Switcher sharing the same SwitcherSharedState.
        let switcher_v2 = Arc::new(Switcher::with_runtime(
            test_config(Span::secs(0)),
            transport.clone(),
            &shared,
            None,
        ));
        assert_eq!(
            switcher_v2.in_flight(),
            1,
            "reloaded Switcher must see pre-reload in-flight leases"
        );

        let s2 = switcher_v2.clone();
        let swap_task =
            tokio::spawn(async move { s2.ensure_model("planner", false).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(
            transport.switch_calls.load(Ordering::SeqCst),
            0,
            "reloaded Switcher must not swap while pre-reload lease is alive"
        );

        drop(lease_v1);
        let outcome = swap_task.await.unwrap();
        assert_eq!(outcome.status, SwitchStatus::Switched);
        assert_eq!(transport.switch_calls.load(Ordering::SeqCst), 1);

        let rendered = metrics.render();
        assert!(
            rendered.contains(
                "llama_gate_model_switches_total{model=\"model-beta\",outcome=\"switched\"} 1"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains("llama_gate_model_switch_duration_seconds_count 1"),
            "{rendered}"
        );
        assert!(
            rendered.contains("llama_gate_model_switch_drain_seconds_count 1"),
            "{rendered}"
        );
        assert!(
            rendered.contains("llama_gate_switcher_in_flight_leases 0"),
            "{rendered}"
        );
    }

    #[test]
    fn http_transport_debug_redacts_secret_token() {
        let mut cfg = test_config(Span::secs(0));
        cfg.token = Some(crate::config::Secret::new("top-secret-bearer"));
        let transport = HttpTransport::new(&cfg).unwrap();
        let debug = format!("{transport:?}");
        assert!(
            !debug.contains("top-secret-bearer"),
            "HttpTransport Debug leaked token: {debug}"
        );
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }

    #[tokio::test]
    async fn live_model_id_or_epoch_tracks_cache_and_advances_across_switches_and_reconciles() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport);

        // Initially unset: returns Err(0).
        let initial_epoch = switcher.live_model_id_or_epoch().unwrap_err();
        assert_eq!(initial_epoch, switcher.epoch());

        // Setting a live ID returns Ok(id).
        switcher.set_live_model_id("live/custom".into());
        assert_eq!(
            switcher.live_model_id_or_epoch().as_deref(),
            Ok("live/custom")
        );

        // External reconciliation to another model without a live ID clears the
        // cached ID and advances the epoch.
        switcher.reconcile_external(&["model-beta".into()], None);
        let after_reconcile = switcher.live_model_id_or_epoch().unwrap_err();
        assert!(after_reconcile > initial_epoch);
        assert_eq!(after_reconcile, switcher.epoch());

        // Switching populates the new model's live ID and advances the epoch again.
        let _ = switcher.ensure_model("coder", false).await.unwrap();
        let after_switch = switcher.epoch();
        assert!(after_switch > after_reconcile);
        assert_eq!(
            switcher.live_model_id_or_epoch().as_deref(),
            Ok("live/model-alpha")
        );

        // External reconciliation to an unknown model clears both active and live IDs
        // and advances the epoch.
        switcher.reconcile_external(&["unconfigured-model".into()], None);
        let after_clear = switcher.live_model_id_or_epoch().unwrap_err();
        assert!(after_clear > after_switch);
        assert_eq!(after_clear, switcher.epoch());
    }

    #[test]
    fn set_live_model_id_sets_when_idle_and_ignores_empty_or_in_flight_switch() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport);

        // Empty ID is ignored.
        switcher.set_live_model_id(String::new());
        assert_eq!(switcher.live_model_id(), None);

        // Idle write succeeds.
        switcher.set_live_model_id("live/alpha".into());
        assert_eq!(switcher.live_model_id().as_deref(), Some("live/alpha"));

        // While a switch is in flight (`switching_to.is_some()`), writes are ignored.
        let switching = SwitchingGuard::new(switcher.tracker.clone(), "model-beta".into());
        assert_eq!(switcher.switching_to().as_deref(), Some("model-beta"));
        switcher.set_live_model_id("stale-mid-switch".into());
        assert_eq!(switcher.live_model_id().as_deref(), Some("live/alpha"));

        // Once the switch finishes and `switching_to` clears, writes succeed again.
        drop(switching);
        assert_eq!(switcher.switching_to(), None);
        switcher.set_live_model_id("live/beta".into());
        assert_eq!(switcher.live_model_id().as_deref(), Some("live/beta"));
    }

    #[test]
    fn detached_switch_clears_switching_to_before_releasing_lock_if_dropped_unpolled() {
        let transport = Arc::new(MockTransport::new(Some("model-alpha"), Duration::ZERO));
        let switcher = Switcher::with_transport(test_config(Span::secs(0)), transport.clone());

        let guard = switcher.lock.clone().try_lock_owned().unwrap();
        let switching = SwitchingGuard::new(switcher.tracker.clone(), "model-beta".into());
        let job = DetachedSwitch {
            switching,
            guard,
            target_id: "model-beta".into(),
            take_lease: false,
            transport,
            sync: None,
            tracker: switcher.tracker.clone(),
            metrics: None,
            config: test_config(Span::secs(0)),
        };

        // Hold `tracker.lock()` so `SwitchingGuard::drop` blocks when `job` is
        // dropped on another thread. If `guard` were declared before `switching`,
        // `guard` would already have been released while `SwitchingGuard::drop`
        // is blocked, causing `switcher.lock.try_lock()` to succeed.
        let tracker_guard = switcher.tracker.lock();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            drop(job);
        });
        ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(25));

        assert!(
            switcher.lock.try_lock().is_err(),
            "switch lock must remain held until SwitchingGuard clears switching_to"
        );

        drop(tracker_guard);
        dropper.join().unwrap();

        assert!(switcher.lock.try_lock().is_ok());
        assert!(switcher.switching_to().is_none());
    }
}
