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
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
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
    pub models: Vec<String>,
}

/// Coordinates on-demand model swaps with serialized locking, caching, and
/// cooldown enforcement.
pub struct Switcher {
    config: SwitcherConfig,
    transport: Arc<dyn SwitchTransport>,
    lock: tokio::sync::Mutex<()>,
    active_model: RwLock<Option<String>>,
    live_model_id: RwLock<Option<String>>,
    switching_to: RwLock<Option<String>>,
    last_switch: RwLock<Option<Instant>>,
}

impl fmt::Debug for Switcher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Switcher")
            .field("url", &self.config.url)
            .field("models", &self.config.models.len())
            .field("active_model", &self.active_model())
            .field("switching_to", &self.switching_to())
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
            active_model: RwLock::new(None),
            live_model_id: RwLock::new(None),
            switching_to: RwLock::new(None),
            last_switch: RwLock::new(None),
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
        self.active_model
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Currently cached backend live model ID, if known.
    pub fn live_model_id(&self) -> Option<String> {
        self.live_model_id
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Updates the cached backend live model ID (for example after querying
    /// `/v1/models` on the backend when the switcher does not report `live_id`).
    pub fn set_live_model_id(&self, id: String) {
        if id.is_empty() {
            return;
        }
        let mut live = self
            .live_model_id
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *live = Some(id);
    }

    /// Model currently being switched to, if a switch is in flight.
    pub fn switching_to(&self) -> Option<String> {
        self.switching_to
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Status summary for `GET /gate/status`.
    pub fn status_snapshot(&self) -> SwitcherStatus {
        SwitcherStatus {
            active_model: self.active_model(),
            switching_to: self.switching_to(),
            models: self
                .config
                .models
                .iter()
                .map(|model| model.id.clone())
                .collect(),
        }
    }

    /// Ensures the requested model (ID or alias) is active on the backend.
    ///
    /// - Returns immediately with zero network overhead when the cached active
    ///   model already matches.
    /// - Serializes concurrent switches under a mutex so multiple requests for
    ///   the same unloaded model trigger only one switch.
    /// - Enforces `[switcher].cooldown` unless `force` is `true`.
    pub async fn ensure_model(
        &self,
        requested: &str,
        force: bool,
    ) -> Result<SwitchOutcome, SwitchError> {
        let Some(target) = self.resolve(requested) else {
            return Err(SwitchError::UnknownModel(requested.to_owned()));
        };
        let target_id = target.id.clone();

        // Fast path: already active in cache.
        if self.is_active(&target_id) {
            return Ok(SwitchOutcome {
                status: SwitchStatus::AlreadyActive,
                model: target_id,
                live_id: self.live_model_id(),
                elapsed_s: 0.0,
            });
        }

        let _guard = self.lock.lock().await;

        // Re-check under the lock in case another caller just completed this switch.
        if self.is_active(&target_id) {
            return Ok(SwitchOutcome {
                status: SwitchStatus::AlreadyActive,
                model: target_id,
                live_id: self.live_model_id(),
                elapsed_s: 0.0,
            });
        }

        // If we haven't learned which model is active yet, probe GET /status first.
        if self.active_model().is_none() {
            match self.transport.status().await {
                Ok(remote) => {
                    if let Some(active) = remote.active_model.filter(|value| !value.is_empty()) {
                        let canonical = self
                            .resolve(&active)
                            .map_or(active, |entry| entry.id.clone());
                        self.set_active_model(Some(canonical));
                    }
                    if let Some(live) = remote.live_model_id.filter(|value| !value.is_empty()) {
                        self.set_live_model_id(live);
                    }
                    if self.is_active(&target_id) {
                        return Ok(SwitchOutcome {
                            status: SwitchStatus::AlreadyActive,
                            model: target_id,
                            live_id: self.live_model_id(),
                            elapsed_s: 0.0,
                        });
                    }
                }
                Err(error) => {
                    warn!(%error, "switcher /status probe failed; falling back to /switch");
                }
            }
        }

        // Enforce cooldown unless forced.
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

        let _in_flight = SwitchingGuard::new(&self.switching_to, target_id.clone());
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

        self.set_active_model(Some(resolved_model.clone()));
        self.replace_live_model_id(live_id.clone());
        if switched {
            self.set_last_switch(Instant::now());
            info!(
                model = %resolved_model,
                live_id = ?live_id,
                elapsed_s,
                "model switch completed"
            );
        }

        Ok(SwitchOutcome {
            status: if switched {
                SwitchStatus::Switched
            } else {
                SwitchStatus::AlreadyActive
            },
            model: resolved_model,
            live_id,
            elapsed_s,
        })
    }

    fn is_active(&self, target_id: &str) -> bool {
        self.active_model()
            .is_some_and(|active| active.eq_ignore_ascii_case(target_id))
    }

    fn set_active_model(&self, model: Option<String>) {
        let mut active = self
            .active_model
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = model;
    }

    fn replace_live_model_id(&self, id: Option<String>) {
        let mut live = self
            .live_model_id
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *live = id;
    }

    fn last_switch(&self) -> Option<Instant> {
        *self
            .last_switch
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set_last_switch(&self, at: Instant) {
        let mut last = self
            .last_switch
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *last = Some(at);
    }
}

/// Clears `switching_to` on drop, even if the switch future fails or is cancelled.
struct SwitchingGuard<'a> {
    slot: &'a RwLock<Option<String>>,
}

impl<'a> SwitchingGuard<'a> {
    fn new(slot: &'a RwLock<Option<String>>, target: String) -> Self {
        let mut guard = slot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(target);
        Self { slot }
    }
}

impl Drop for SwitchingGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .slot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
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
}
