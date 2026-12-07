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
use serde::{Deserialize, Serialize};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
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

/// HTTP implementation of [`SwitchTransport`].
#[derive(Debug)]
pub struct HttpTransport {
    base_url: String,
    token: Option<String>,
    client: reqwest::Client,
}

impl HttpTransport {
    pub fn new(config: &SwitcherConfig) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .timeout(config.timeout.0)
            .build()?;
        Ok(Self {
            base_url: config.url.trim_end_matches('/').to_owned(),
            token: config.resolved_token(),
            client,
        })
    }
}

impl SwitchTransport for HttpTransport {
    fn status(&self) -> BoxFuture<'_, Result<RemoteStatus, SwitchError>> {
        Box::pin(async move {
            let url = format!("{}/status", self.base_url);
            let response = self
                .client
                .get(&url)
                .send()
                .await
                .map_err(|error| SwitchError::Transport(error.to_string()))?;
            let code = response.status();
            if !code.is_success() {
                let body = response.text().await.unwrap_or_default();
                return Err(SwitchError::Remote {
                    status: code.as_u16(),
                    message: body,
                });
            }
            response
                .json::<RemoteStatus>()
                .await
                .map_err(|error| SwitchError::Protocol(error.to_string()))
        })
    }

    fn switch<'a>(&'a self, model: &'a str) -> BoxFuture<'a, Result<RemoteSwitch, SwitchError>> {
        Box::pin(async move {
            let url = format!("{}/switch", self.base_url);
            let mut request = self
                .client
                .post(&url)
                .json(&serde_json::json!({ "model": model }));
            if let Some(token) = &self.token {
                request = request.header(SWITCHER_TOKEN_HEADER, token);
            }
            let response = request
                .send()
                .await
                .map_err(|error| SwitchError::Transport(error.to_string()))?;
            let code = response.status();
            if !code.is_success() {
                let body = response.text().await.unwrap_or_default();
                return Err(SwitchError::Remote {
                    status: code.as_u16(),
                    message: body,
                });
            }
            response
                .json::<RemoteSwitch>()
                .await
                .map_err(|error| SwitchError::Protocol(error.to_string()))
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
    switching_to: Option<String>,
    last_switch: Option<Instant>,
    in_flight: usize,
}

#[derive(Debug, Default)]
struct LeaseTracker {
    inner: Mutex<InnerState>,
    drained: Notify,
}

impl LeaseTracker {
    fn lock(&self) -> std::sync::MutexGuard<'_, InnerState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
        let notify = {
            let mut inner = self.tracker.lock();
            inner.in_flight = inner.in_flight.saturating_sub(1);
            inner.in_flight == 0
        };
        if notify {
            self.tracker.drained.notify_waiters();
        }
    }
}

/// Coordinates on-demand model swaps with serialized locking, active-session
/// draining, caching, and cooldown enforcement.
pub struct Switcher {
    config: SwitcherConfig,
    transport: Arc<dyn SwitchTransport>,
    lock: tokio::sync::Mutex<()>,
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
            lock: tokio::sync::Mutex::new(()),
            tracker: Arc::new(LeaseTracker::default()),
        }
    }

    /// Resolves a model ID or alias (case-insensitively) to its configured entry.
    pub fn resolve(&self, model: &str) -> Option<&SwitcherModel> {
        self.config
            .models
            .iter()
            .find(|entry| entry.id.eq_ignore_ascii_case(model))
            .or_else(|| {
                self.config.models.iter().find(|entry| {
                    entry
                        .aliases
                        .iter()
                        .any(|alias| alias.eq_ignore_ascii_case(model))
                })
            })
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

    /// Updates the cached backend live model ID (for example after querying
    /// `/v1/models` on the backend when the switcher does not report `live_id`).
    pub fn set_live_model_id(&self, id: String) {
        if id.is_empty() {
            return;
        }
        self.tracker.lock().live_model_id = Some(id);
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
    /// if a switch is already in progress), used for requests that omit `"model"`.
    pub async fn lease_current(&self) -> ModelLease {
        {
            let mut inner = self.tracker.lock();
            if inner.switching_to.is_none() {
                inner.in_flight += 1;
                return ModelLease {
                    tracker: self.tracker.clone(),
                    model: inner.active_model.clone(),
                };
            }
        }
        let _guard = self.lock.lock().await;
        let mut inner = self.tracker.lock();
        inner.in_flight += 1;
        ModelLease {
            tracker: self.tracker.clone(),
            model: inner.active_model.clone(),
        }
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
            lease.unwrap_or_else(|| {
                self.tracker.lock().in_flight += 1;
                ModelLease {
                    tracker: self.tracker.clone(),
                    model: Some(model),
                }
            }),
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

        let _guard = self.lock.lock().await;

        // Re-check under the serialized lock in case a prior caller just switched to `target_id`.
        if let Some(hit) = self.try_acquire_active(&target_id, take_lease, false) {
            return Ok(hit);
        }

        // If we haven't learned which model is active yet, probe GET /status first.
        if self.active_model().is_none() {
            match self.transport.status().await {
                Ok(remote) => {
                    {
                        let mut inner = self.tracker.lock();
                        if let Some(active) = remote.active_model.filter(|value| !value.is_empty())
                        {
                            let canonical = self
                                .resolve(&active)
                                .map_or(active, |entry| entry.id.clone());
                            inner.active_model = Some(canonical);
                        }
                        if let Some(live) = remote.live_model_id.filter(|value| !value.is_empty()) {
                            inner.live_model_id = Some(live);
                        }
                    }
                    if let Some(hit) = self.try_acquire_active(&target_id, take_lease, false) {
                        return Ok(hit);
                    }
                }
                Err(error) => {
                    warn!(%error, "switcher /status probe failed; falling back to /switch");
                }
            }
        }

        // Enforce cooldown unless forced (checked before setting `switching_to` so
        // cooldown rejections never block fast-path requests on the active model).
        let cooldown = self.config.cooldown.0;
        if !force
            && !cooldown.is_zero()
            && let Some(last) = self.last_switch()
        {
            let elapsed = last.elapsed();
            if elapsed < cooldown {
                return Err(SwitchError::Cooldown {
                    active: self.active_model(),
                    requested: target_id,
                    remaining: cooldown - elapsed,
                });
            }
        }

        let _in_flight = SwitchingGuard::new(&self.tracker, target_id.clone());

        // Drain all active sessions on the previous model before tearing down the engine.
        self.wait_for_drain(&target_id).await?;

        info!(model = %target_id, force, "requesting model switch");
        let started = Instant::now();
        let remote = self.transport.switch(&target_id).await?;
        let elapsed_s = remote
            .elapsed_s
            .unwrap_or_else(|| started.elapsed().as_secs_f64());

        let switched = !remote.status.eq_ignore_ascii_case("already_active");
        let resolved_model = remote
            .model
            .filter(|value| !value.is_empty())
            .map(|value| self.resolve(&value).map_or(value, |entry| entry.id.clone()))
            .unwrap_or_else(|| target_id.clone());
        let live_id = remote.live_id.filter(|value| !value.is_empty());

        let lease = {
            let mut inner = self.tracker.lock();
            inner.active_model = Some(resolved_model.clone());
            inner.live_model_id = live_id.clone();
            if switched {
                inner.last_switch = Some(Instant::now());
            }
            take_lease.then(|| {
                inner.in_flight += 1;
                ModelLease {
                    tracker: self.tracker.clone(),
                    model: Some(resolved_model.clone()),
                }
            })
        };

        if switched {
            info!(
                model = %resolved_model,
                live_id = ?live_id,
                elapsed_s,
                "model switch completed"
            );
        }

        Ok((
            SwitchOutcome {
                status: if switched {
                    SwitchStatus::Switched
                } else {
                    SwitchStatus::AlreadyActive
                },
                model: resolved_model,
                live_id,
                elapsed_s,
            },
            lease,
        ))
    }

    fn try_acquire_active(
        &self,
        target_id: &str,
        take_lease: bool,
        require_not_switching: bool,
    ) -> Option<(SwitchOutcome, Option<ModelLease>)> {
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
        let lease = take_lease.then(|| {
            inner.in_flight += 1;
            ModelLease {
                tracker: self.tracker.clone(),
                model: Some(canonical.clone()),
            }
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
        let timeout = self.config.timeout.0;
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

/// Clears `switching_to` on drop, even if the switch future fails or is cancelled.
struct SwitchingGuard<'a> {
    tracker: &'a LeaseTracker,
}

impl<'a> SwitchingGuard<'a> {
    fn new(tracker: &'a LeaseTracker, target: String) -> Self {
        tracker.lock().switching_to = Some(target);
        Self { tracker }
    }
}

impl Drop for SwitchingGuard<'_> {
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
            token: String::new(),
            token_env: String::new(),
            timeout: Span::secs(30),
            cooldown,
            models: vec![
                SwitcherModel {
                    id: "model-alpha".into(),
                    aliases: vec!["coder".into(), "default".into()],
                },
                SwitcherModel {
                    id: "model-beta".into(),
                    aliases: vec!["planner".into(), "architect".into()],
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
}
