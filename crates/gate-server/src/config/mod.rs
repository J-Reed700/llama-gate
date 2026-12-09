//! Configuration: one TOML file, every key optional.
//!
//! Defaults suit a single llama.cpp server with a unified KV cache. Run
//! `llama-gate --print-config` for a complete, commented file.
mod secret;
mod validate;

pub use secret::Secret;
pub use validate::ConfigError;

use crate::units::{Size, Span};
use ipnet::IpNet;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

/// Minimum allowed `queue.tick` interval in milliseconds (enforced by both
/// config validation and the engine tick loop).
pub const MIN_QUEUE_TICK_MS: u64 = 10;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    /// The llama.cpp servers. Empty: one, at `server.upstream`.
    pub backends: Vec<BackendConfig>,
    pub kv: KvConfig,
    pub admission: AdmissionConfig,
    pub queue: QueueConfig,
    pub eviction: EvictionConfig,
    /// Scheduling classes by name. A `standard` class (priority 0) is added
    /// when none is configured.
    pub classes: BTreeMap<String, ClassConfig>,
    pub clients: ClientsConfig,
    pub auth: AuthConfig,
    pub observe: ObserveConfig,
    /// Optional external model switcher for swapping the backend's loaded model
    /// on demand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switcher: Option<SwitcherConfig>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Schedule every generative request (the point of the gate).
    Enforce,
    /// Measure and log decisions, but forward everything at once. For
    /// trying the gate on live traffic before trusting it.
    Observe,
    /// A plain reverse proxy.
    Bypass,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Address clients connect to.
    pub listen: SocketAddr,
    /// The llama.cpp server, when no `[[backends]]` are listed.
    pub upstream: String,
    pub mode: Mode,
    /// Largest request body accepted (images arrive base64-encoded).
    pub max_body: Size,
    /// How long a client may take to send its request body.
    pub body_timeout: Span,
    /// How long a client may take to send its request headers.
    pub header_timeout: Span,
    /// Request bodies the gate holds at once (requests waiting or running
    /// keep theirs, to resend after a pause). Past it, new requests are
    /// refused with 503 until some finish; one request is always admitted.
    pub max_held_bytes: Size,
    /// Open client connections at once; further ones wait to be accepted.
    pub max_connections: usize,
    /// How long running requests may finish after a shutdown signal.
    pub drain: Span,
    /// Request headers removed before forwarding. `x-conversation-id` makes
    /// llama.cpp keep generating after the client disconnects, which would
    /// hide work from the gate.
    pub strip_request_headers: Vec<String>,
    /// Let clients use the slot API (`/slots/{id}?action=...`) through the
    /// gate. Off by default: the gate owns the slots.
    pub allow_slot_actions: bool,
    /// How often each server's health is checked.
    pub health_interval: Span,
    /// How long a request waits while no server of its model is up (for
    /// example while one restarts) before it is refused. Nothing has reached
    /// a server yet, so waiting is safe. 0 waits indefinitely.
    pub upstream_wait: Span,
    /// The model requests that name none (or an unknown one) go to.
    /// Default: the first backend's.
    pub default_model: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: SocketAddr::from(([0, 0, 0, 0], 8080)),
            upstream: "http://127.0.0.1:8081".into(),
            mode: Mode::Enforce,
            max_body: Size(64 << 20),
            body_timeout: Span::secs(120),
            header_timeout: Span::secs(30),
            max_held_bytes: Size(256 << 20),
            max_connections: 1024,
            drain: Span::secs(30),
            strip_request_headers: vec!["x-conversation-id".into()],
            allow_slot_actions: false,
            health_interval: Span::secs(2),
            upstream_wait: Span::secs(120),
            default_model: None,
        }
    }
}

/// One llama.cpp server.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct BackendConfig {
    /// For logs, metrics, and the status page. Default: `backend-N`.
    pub name: String,
    pub url: String,
    /// The model's name, as clients ask for it. Backends with the same model
    /// are interchangeable replicas. Default: the backend's name; whatever
    /// the server reports is also accepted.
    pub model: String,
    /// More names clients may use for the model.
    pub aliases: Vec<String>,
    /// The server runs in router mode (several models behind one URL): send
    /// `model` with every call so the router picks this one.
    pub router: bool,
    /// Bearer token the server expects (`llama-server --api-key`).
    pub api_key: Option<Secret>,
    /// Override `[kv]` for this server.
    pub layout: Option<LayoutKind>,
    pub capacity: Option<u64>,
    pub margin: Option<u64>,
    /// The server's `--slot-save-path`, as this process sees it. Each
    /// backend needs its own.
    pub snapshots: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutKind {
    /// One pool shared by all slots (`--kv-unified`, llama.cpp's default when
    /// the slot count is automatic). The safe assumption when unsure.
    Unified,
    /// Each slot owns `n_ctx / n_parallel` cells.
    Split,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvConfig {
    /// llama.cpp does not report whether its cache is unified; say so here
    /// (or let `llama-gate -- llama-server ...` read it from the server's flags).
    pub layout: LayoutKind,
    /// Total cells (unified) or cells per slot (split). 0 discovers the
    /// value from the server.
    pub capacity: u64,
    /// Cells never handed out, as a safety margin.
    pub margin: u64,
}

impl Default for KvConfig {
    fn default() -> Self {
        Self {
            layout: LayoutKind::Unified,
            capacity: 0,
            margin: 1024,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionConfig {
    /// New tokens reserved for a request that sets no limit. Must cover a
    /// reasoning model's thinking budget plus its answer.
    pub default_generation: u64,
    /// Ceiling on any one request's reservation (0: only the pool limits it).
    pub max_generation: u64,
    /// Requests whose prompt leaves less room than this are refused.
    pub min_generation: u64,
    /// Write the granted generation limit into each request, so a request can
    /// never outgrow its reservation. Turn off only if every client already
    /// sets a limit you trust.
    pub enforce_generation: bool,
    /// Tokens assumed per image or audio item.
    pub media_tokens: u64,
    /// Bytes per token assumed when the server cannot tokenize.
    pub bytes_per_token: f64,
    /// Tokens per prefix block for cache affinity and snapshots.
    pub prefix_block: usize,
    /// Tokenize only what is new since a conversation's previous turn.
    pub incremental: bool,
    /// Tokens of conversation heads kept for that.
    pub token_cache: usize,
    /// Check one incremental result in this many against a full
    /// tokenization (the first few are always checked).
    pub verify_every: u64,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        let measurer = gate_llama::MeasurerConfig::default();
        let cache = gate_llama::TokenCache::default();
        Self {
            default_generation: 32_768,
            max_generation: 0,
            min_generation: 256,
            enforce_generation: true,
            media_tokens: measurer.media_tokens,
            bytes_per_token: measurer.bytes_per_token,
            prefix_block: measurer.block,
            incremental: true,
            token_cache: cache.capacity(),
            verify_every: cache.verify_every(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueOrderKind {
    /// Virtual Token Counter fair queueing between clients.
    Vtc,
    /// First come, first served.
    Fifo,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct QueueConfig {
    pub order: QueueOrderKind,
    /// VTC cost of a prompt token.
    pub input_weight: f64,
    /// VTC cost of a cached prompt token. Defaults to `0.1 * input_weight`.
    pub cached_input_weight: Option<f64>,
    /// VTC cost of a generated token.
    pub output_weight: f64,
    pub backfill: BackfillConfig,
    /// A streaming request queued longer than this starts receiving SSE
    /// comment pings so clients and proxies keep the connection open.
    pub keepalive_after: Span,
    /// Interval of those pings. 0 disables them.
    pub keepalive_interval: Span,
    /// `Retry-After` sent with 429 and 503 refusals.
    pub retry_after: Span,
    /// How often queue timeouts and retries are evaluated.
    pub tick: Span,
    /// How often one request may be paused for more urgent work.
    pub max_preemptions: u32,
}

impl Default for QueueConfig {
    fn default() -> Self {
        Self {
            order: QueueOrderKind::Vtc,
            input_weight: 1.0,
            cached_input_weight: None,
            output_weight: 2.0,
            backfill: BackfillConfig::default(),
            keepalive_after: Span::secs(5),
            keepalive_interval: Span::secs(15),
            retry_after: Span::secs(5),
            tick: Span(Duration::from_millis(500)),
            max_preemptions: 3,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct BackfillConfig {
    pub enabled: bool,
    /// Only requests needing at most this many tokens may run ahead of a
    /// blocked one.
    pub max_tokens: u64,
    /// ...and only until the blocked request has waited this long.
    pub window: Span,
}

impl Default for BackfillConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tokens: 16_384,
            window: Span::secs(60),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvictionMode {
    /// Save idle contexts to disk (`--slot-save-path`) before clearing them,
    /// and restore them when their conversation returns.
    Swap,
    /// Clear idle contexts; a returning conversation is recomputed.
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VictimKind {
    LeastRecentlyUsed,
    Smallest,
    Largest,
    CostBenefit,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct EvictionConfig {
    pub mode: EvictionMode,
    pub victim: VictimKind,
    /// The server's `--slot-save-path`, as this process sees it (the same
    /// directory, mounted into both), when no `[[backends]]` are listed.
    /// Swap needs it to manage the files; without it the gate discards.
    pub directory: Option<PathBuf>,
    /// Disk space each backend's snapshots may use; the least recently used
    /// go first.
    pub budget: Size,
    pub min_snapshot_tokens: u64,
    pub min_restore_gain: u64,
    /// Reuse contexts that share only the start of a prompt (a common system
    /// prompt), not just exact continuations. Turned off by itself on a
    /// server whose model cannot rewind to them.
    pub partial_reuse: bool,
    /// Wait before retrying a slot the server failed to clear.
    pub retry: Span,
}

impl Default for EvictionConfig {
    fn default() -> Self {
        let core = gate_core::EvictionPolicy::default();
        Self {
            mode: EvictionMode::Swap,
            victim: VictimKind::LeastRecentlyUsed,
            directory: None,
            budget: Size(core.snapshot_budget),
            min_snapshot_tokens: core.min_snapshot_tokens,
            min_restore_gain: core.min_restore_gain,
            partial_reuse: core.partial,
            retry: Span(Duration::from_millis(core.retry_after)),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassConfig {
    /// Higher priorities are served first.
    pub priority: i32,
    /// Share among clients of the same priority.
    pub weight: f64,
    /// Refuse requests that waited longer than this.
    pub max_wait: Option<Span>,
    pub max_queued_per_client: Option<usize>,
    /// Override [`AdmissionConfig::default_generation`] for this class.
    pub default_generation: Option<u64>,
    /// Override [`AdmissionConfig::max_generation`] for this class.
    pub max_generation: Option<u64>,
    /// Requests of this class may be paused for a request of a higher
    /// priority while they have produced no output (still reading their
    /// prompt, or not streaming). Their progress is saved, and they resume
    /// where they stopped.
    pub preemptible: bool,
}

impl Default for ClassConfig {
    fn default() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            max_wait: None,
            max_queued_per_client: None,
            default_generation: None,
            max_generation: None,
            preemptible: false,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClientsConfig {
    /// Class for requests no rule matches.
    pub default_class: String,
    /// Header naming the client (its fairness flow). Unset: clients are told
    /// apart by key, rule, the OpenAI `user` field, then address.
    pub identity_header: Option<String>,
    /// Header naming the class. Only honoured when `trust_class_header`.
    pub class_header: Option<String>,
    pub trust_class_header: bool,
    /// Tell clients apart by the OpenAI `user` field when no rule matches.
    pub use_openai_user: bool,
    /// Never place one client's request on another client's cached context
    /// or snapshot, so no client can learn from cache timings what another
    /// sent.
    pub isolate: bool,
    /// How often rule host names are re-resolved.
    pub resolve_interval: Span,
    pub rules: Vec<ClientRule>,
}

impl Default for ClientsConfig {
    fn default() -> Self {
        Self {
            default_class: "standard".into(),
            identity_header: Some("x-gate-client".into()),
            class_header: Some("x-gate-class".into()),
            trust_class_header: false,
            use_openai_user: true,
            isolate: false,
            resolve_interval: Span::secs(30),
            rules: Vec::new(),
        }
    }
}

/// Matches requests by where they come from. The first matching rule wins.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClientRule {
    /// Client name, used for fairness and in metrics.
    pub name: String,
    pub class: Option<String>,
    /// Source networks.
    pub cidrs: Vec<IpNet>,
    /// Host names whose addresses are sources (for example container names).
    pub hosts: Vec<String>,
    /// Header name and value that identify the client.
    pub header: Option<HeaderMatch>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HeaderMatch {
    pub name: String,
    pub value: String,
}

/// API keys: `Authorization: Bearer <key>` or `x-api-key: <key>`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthConfig {
    /// Refuse requests without a known key (401). Otherwise keys only name
    /// their clients, and requests without one are identified by rule.
    pub required: bool,
    pub keys: Vec<KeyConfig>,
    /// Keys for the gate's own endpoints (status, events, metrics, reload).
    /// Empty: those are open to anyone who can reach the gate.
    pub admin_keys: Vec<Secret>,
    /// Let `/gate/metrics` be scraped without an admin key.
    pub public_metrics: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KeyConfig {
    pub key: Secret,
    /// The client this key identifies.
    pub client: String,
    pub class: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    Text,
    Json,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObserveConfig {
    /// Prefix of the gate's own endpoints (`/status`, `/metrics`, `/health`,
    /// `/events`, `/reload`, and the dashboard at `/`).
    pub path_prefix: String,
    pub log_format: LogFormat,
    /// Default log filter (overridden by `RUST_LOG`).
    pub log_level: String,
    /// Serve the live dashboard.
    pub dashboard: bool,
    /// Log one line per finished request (timings, tokens, cache reuse).
    pub access_log: bool,
    /// Finished requests kept for the status page.
    pub recent: usize,
}

impl Default for ObserveConfig {
    fn default() -> Self {
        Self {
            path_prefix: "/gate".into(),
            log_format: LogFormat::Text,
            log_level: "info".into(),
            dashboard: true,
            access_log: true,
            recent: 200,
        }
    }
}

/// Coordinates on-demand model swaps with an external HTTP switcher service.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SwitcherConfig {
    /// Base URL of the switcher HTTP service (for example `http://127.0.0.1:8089`).
    pub url: String,
    /// Optional shared secret sent in the `X-Switcher-Token` header on `POST /switch`.
    /// Accepts a literal value or `"env:VAR"`; redacted in `Debug` and serialization.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_secret"
    )]
    pub token: Option<Secret>,
    /// Optional environment variable name holding the shared secret when `token` is unset.
    pub token_env: String,
    /// HTTP timeout for `POST /switch` requests.
    pub timeout: Span,
    /// HTTP timeout for `GET /status` probes.
    pub status_timeout: Span,
    /// Maximum time to wait for in-flight requests to drain before a switch.
    /// When unset, defaults to `min(60s, timeout)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_timeout: Option<Span>,
    /// Maximum time to wait after a switch for the backend watcher and engine
    /// to observe and apply the newly loaded backend shape.
    pub ready_timeout: Span,
    /// Minimum time between automatic switches (`0s` disables cooldown).
    pub cooldown: Span,
    /// Models the switcher can load on demand.
    pub models: Vec<SwitcherModel>,
}

/// Default cap for drain waiting when `switcher.drain_timeout` is unset.
pub const DEFAULT_SWITCHER_DRAIN_TIMEOUT: Duration = Duration::from_secs(60);

fn deserialize_optional_secret<'de, D>(deserializer: D) -> Result<Option<Secret>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<String>::deserialize(deserializer)?;
    match raw {
        None => Ok(None),
        Some(text) if text.is_empty() => Ok(None),
        Some(text) => Secret::parse(&text)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

impl Default for SwitcherConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            token: None,
            token_env: String::new(),
            timeout: Span::secs(210),
            status_timeout: Span::secs(5),
            drain_timeout: None,
            ready_timeout: Span::secs(15),
            cooldown: Span::secs(0),
            models: Vec::new(),
        }
    }
}

impl SwitcherConfig {
    /// Resolves the shared secret from `token`, falling back to `token_env`.
    pub fn resolved_token(&self) -> Option<String> {
        if let Some(plain) = self.token.as_ref().and_then(Secret::reveal)
            && !plain.is_empty()
        {
            return Some(plain.to_owned());
        }
        if !self.token_env.is_empty() {
            return std::env::var(&self.token_env)
                .ok()
                .filter(|value| !value.is_empty());
        }
        None
    }

    /// Effective timeout for waiting on in-flight leases to drain before a swap.
    pub fn effective_drain_timeout(&self) -> Duration {
        self.drain_timeout
            .map(|span| span.0)
            .unwrap_or_else(|| DEFAULT_SWITCHER_DRAIN_TIMEOUT.min(self.timeout.0))
    }

    /// Resolves a model ID or alias (case-insensitively) to its configured entry.
    pub fn resolve_model(&self, model: &str) -> Option<&SwitcherModel> {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|entry| entry.id.eq_ignore_ascii_case(trimmed))
            .or_else(|| {
                self.models.iter().find(|entry| {
                    entry
                        .aliases
                        .iter()
                        .any(|alias| alias.eq_ignore_ascii_case(trimmed))
                })
            })
    }

    /// Matches a backend's active model or reported `/props` names to a
    /// configured [`SwitcherModel`] so per-model KV/eviction overrides apply.
    pub fn resolve_for_backend(
        &self,
        active_model: Option<&str>,
        reported_model: Option<&str>,
        reported_alias: Option<&str>,
    ) -> Option<&SwitcherModel> {
        if let Some(active) = active_model
            && let Some(entry) = self.resolve_model(active)
        {
            return Some(entry);
        }
        for raw in [reported_alias, reported_model].into_iter().flatten() {
            if let Some(entry) = self.resolve_model(raw) {
                return Some(entry);
            }
            for candidate in crate::models::reported_names(raw) {
                if let Some(entry) = self.resolve_model(&candidate) {
                    return Some(entry);
                }
            }
        }
        None
    }

    /// Whether any configured model explicitly requests `eviction_mode = "swap"`.
    pub fn any_model_swaps(&self) -> bool {
        self.models
            .iter()
            .any(|model| model.eviction_mode == Some(EvictionMode::Swap))
    }
}

/// One model managed by the external switcher.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SwitcherModel {
    /// Canonical model ID advertised in `/v1/models` and sent to `POST /switch`.
    pub id: String,
    /// Alternative names or role labels that resolve to this model (case-insensitive).
    pub aliases: Vec<String>,
    /// Optional per-model KV layout override (`unified` or `split`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<LayoutKind>,
    /// Optional per-model KV capacity override (`0` discovers from the server).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity: Option<u64>,
    /// Optional per-model KV safety margin override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<u64>,
    /// Optional per-model eviction mode override (`swap` or `discard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eviction_mode: Option<EvictionMode>,
    /// Optional per-model partial prefix reuse override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_reuse: Option<bool>,
    /// Optional per-model fallback bytes-per-token estimate when `/tokenize` is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_token: Option<f64>,
}

impl Config {
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let mut config: Config =
            toml::from_str(text).map_err(|error| ConfigError::Parse(error.to_string()))?;
        config.normalize();
        config.validate()?;
        Ok(config)
    }

    /// Adds the default class when none is configured.
    pub fn normalize(&mut self) {
        if self.classes.is_empty() {
            self.classes
                .insert("standard".into(), ClassConfig::default());
        }
    }

    /// Returns a copy of `self` with ONLY hot-reloadable fields (and `[kv]`,
    /// which applies as backends next reconnect) updated from `next`. Every
    /// startup-immutable field keeps its live running value so status reports
    /// stay truthful and subsequent reloads diff against the true running
    /// configuration.
    pub fn apply_reload_onto(&self, next: Config) -> Config {
        let Config {
            server,
            backends: _restart_only_backends,
            kv,
            admission,
            queue,
            eviction,
            classes,
            clients,
            auth,
            observe,
            switcher,
        } = next;

        let ServerConfig {
            listen: _,
            upstream: _,
            mode: _,
            max_body,
            body_timeout,
            header_timeout: _,
            max_held_bytes,
            max_connections: _,
            drain: _,
            strip_request_headers,
            allow_slot_actions,
            health_interval: _,
            upstream_wait,
            default_model: _,
        } = server;

        let AdmissionConfig {
            default_generation,
            max_generation,
            min_generation,
            enforce_generation,
            media_tokens: _,
            bytes_per_token: _,
            prefix_block: _,
            incremental: _,
            token_cache: _,
            verify_every: _,
        } = admission;

        let QueueConfig {
            order: _,
            input_weight: _,
            cached_input_weight: _,
            output_weight: _,
            backfill,
            keepalive_after,
            keepalive_interval,
            retry_after,
            tick: _,
            max_preemptions,
        } = queue;

        let EvictionConfig {
            mode: _,
            victim: _,
            directory: _,
            budget,
            min_snapshot_tokens,
            min_restore_gain,
            partial_reuse,
            retry,
        } = eviction;

        let ObserveConfig {
            path_prefix: _,
            log_format: _,
            log_level: _,
            dashboard: _,
            access_log,
            recent,
        } = observe;

        let mut merged = self.clone();
        merged.server.max_body = max_body;
        merged.server.body_timeout = body_timeout;
        merged.server.max_held_bytes = max_held_bytes;
        merged.server.strip_request_headers = strip_request_headers;
        merged.server.allow_slot_actions = allow_slot_actions;
        merged.server.upstream_wait = upstream_wait;
        merged.kv = kv;
        merged.admission.default_generation = default_generation;
        merged.admission.max_generation = max_generation;
        merged.admission.min_generation = min_generation;
        merged.admission.enforce_generation = enforce_generation;
        merged.queue.backfill = backfill;
        merged.queue.keepalive_after = keepalive_after;
        merged.queue.keepalive_interval = keepalive_interval;
        merged.queue.retry_after = retry_after;
        merged.queue.max_preemptions = max_preemptions;
        merged.eviction.budget = budget;
        merged.eviction.min_snapshot_tokens = min_snapshot_tokens;
        merged.eviction.min_restore_gain = min_restore_gain;
        merged.eviction.partial_reuse = partial_reuse;
        merged.eviction.retry = retry;
        merged.classes = classes;
        merged.clients = clients;
        merged.auth = auth;
        merged.observe.access_log = access_log;
        merged.observe.recent = recent;
        merged.switcher = switcher;
        merged
    }

    /// The backends to run: those listed, or one at `server.upstream` (with
    /// `eviction.directory` for its snapshots). Names and models filled in.
    pub fn effective_backends(&self) -> Vec<BackendConfig> {
        let mut backends = if self.backends.is_empty() {
            vec![BackendConfig {
                name: "default".into(),
                url: self.server.upstream.clone(),
                snapshots: self.eviction.directory.clone(),
                ..BackendConfig::default()
            }]
        } else {
            self.backends.clone()
        };
        for (index, backend) in backends.iter_mut().enumerate() {
            if backend.name.trim().is_empty() {
                backend.name = format!("backend-{index}");
            }
            if backend.model.trim().is_empty() {
                backend.model = backend.name.clone();
            }
        }
        backends
    }

    /// Class names in a stable order; a class's index is its id.
    pub fn class_names(&self) -> Vec<String> {
        self.classes.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_file_is_a_valid_configuration() {
        let config = Config::from_toml("").unwrap();
        assert_eq!(config.class_names(), vec!["standard"]);
        assert_eq!(config.server.mode, Mode::Enforce);
        let backends = config.effective_backends();
        assert_eq!(backends.len(), 1);
        assert_eq!(backends[0].url, "http://127.0.0.1:8081");
        assert_eq!(backends[0].model, "default");
    }

    #[test]
    fn mistakes_are_reported_together() {
        let error = Config::from_toml(
            r#"
            [clients]
            default_class = "missing"
            [[clients.rules]]
            name = "nothing"
            [[backends]]
            url = "llama:8080"
            snapshots = "/slots"
            [[backends]]
            url = "http://other:8080"
            snapshots = "/slots"
            "#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("default_class"), "{error}");
        assert!(error.contains("matches nothing"), "{error}");
        assert!(error.contains("http:// or https://"), "{error}");
        assert!(error.contains("shared by two backends"), "{error}");
    }

    #[test]
    fn the_shipped_configurations_parse() {
        Config::from_toml(crate::EXAMPLE_CONFIG).unwrap();
        Config::from_toml(include_str!("../../../../deploy/llama-gate.toml")).unwrap();
    }

    #[test]
    fn example_config_matches_defaults() {
        let example = Config::from_toml(crate::EXAMPLE_CONFIG).unwrap();
        let mut defaults = Config::default();
        defaults.normalize();
        assert_eq!(
            serde_json::to_value(&example).unwrap(),
            serde_json::to_value(&defaults).unwrap(),
            "examples/llama-gate.toml drifted from Config::default()"
        );
    }

    #[test]
    fn unknown_keys_are_refused() {
        assert!(Config::from_toml("[server]\nlisten_port = 1").is_err());
    }

    #[test]
    fn the_printed_defaults_parse_back() {
        let printed = toml::to_string(&{
            let mut config = Config::default();
            config.normalize();
            config
        })
        .unwrap();
        Config::from_toml(&printed).unwrap();
    }

    #[test]
    fn keys_are_kept_as_digests_and_never_printed() {
        let config = Config::from_toml(
            r#"
            [auth]
            required = true
            admin_keys = ["sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"]
            [[auth.keys]]
            key = "sk-desktop"
            client = "desktop-app"
            "#,
        )
        .unwrap();
        assert!(config.auth.admin_keys[0].matches("test"));
        assert!(!config.auth.admin_keys[0].matches("tests"));
        assert!(config.auth.keys[0].key.matches("sk-desktop"));
        let printed = toml::to_string(&config).unwrap();
        assert!(!printed.contains("sk-desktop"), "{printed}");
        Config::from_toml(&printed).unwrap();
    }

    #[test]
    fn values_that_would_misbehave_at_runtime_are_refused() {
        // Parsing validates; validating again must agree.
        let refused = |toml: &str| {
            Config::from_toml(toml)
                .and_then(|config| config.validate())
                .expect_err(toml)
                .to_string()
        };
        assert!(refused("[observe]\npath_prefix = \"//\"").contains("path_prefix"));
        assert!(refused("[server]\nhealth_interval = \"0s\"").contains("health_interval"));
        assert!(refused("[clients]\nresolve_interval = \"0s\"").contains("resolve_interval"));
        assert!(refused("[queue]\ninput_weight = -1.0").contains("input_weight"));
        assert!(refused("[queue]\ncached_input_weight = -0.1").contains("cached_input_weight"));
        assert!(refused("[queue]\ncached_input_weight = nan").contains("cached_input_weight"));
        assert!(refused("[kv]\ncapacity = 1000\nmargin = 1000").contains("margin"));
        assert!(
            refused("[admission]\ndefault_generation = 100\nmax_generation = 50")
                .contains("default_generation")
        );
        assert!(
            refused(&format!("[queue]\ntick = \"{}ms\"", MIN_QUEUE_TICK_MS - 1))
                .contains("queue.tick")
        );
        assert!(
            Config::from_toml(&format!("[queue]\ntick = \"{MIN_QUEUE_TICK_MS}ms\""))
                .unwrap()
                .validate()
                .is_ok()
        );
        assert!(
            Config::from_toml("[observe]\npath_prefix = \"/gate/\"")
                .unwrap()
                .validate()
                .is_ok()
        );
        let tuned = Config::from_toml(
            "[queue]\ncached_input_weight = 0.25\n[eviction]\nvictim = \"cost_benefit\"\n",
        )
        .unwrap();
        assert_eq!(tuned.queue.cached_input_weight, Some(0.25));
        assert_eq!(tuned.eviction.victim, VictimKind::CostBenefit);
    }

    #[test]
    fn apply_reload_onto_preserves_restart_only_fields_and_updates_hot_ones() {
        let live = Config::from_toml("").unwrap();
        let next = Config::from_toml(
            r#"
            [server]
            mode = "observe"
            health_interval = "5s"
            max_connections = 64
            max_body = "8MiB"
            [admission]
            incremental = false
            default_generation = 4096
            [queue]
            tick = "2s"
            max_preemptions = 7
            [eviction]
            mode = "discard"
            min_snapshot_tokens = 8192
            [observe]
            dashboard = false
            recent = 50
            [kv]
            margin = 2048
            [classes.standard]
            [classes.vip]
            priority = 10
            "#,
        )
        .unwrap();

        let merged = live.apply_reload_onto(next.clone());

        // Restart-only fields stay pinned to the live startup values.
        assert_eq!(merged.server.mode, live.server.mode);
        assert_eq!(
            merged.server.health_interval.0,
            live.server.health_interval.0
        );
        assert_eq!(merged.server.max_connections, live.server.max_connections);
        assert_eq!(merged.admission.incremental, live.admission.incremental);
        assert_eq!(merged.queue.tick.0, live.queue.tick.0);
        assert_eq!(merged.eviction.mode, live.eviction.mode);
        assert_eq!(merged.observe.dashboard, live.observe.dashboard);

        // Hot-reloadable fields (and [kv]) take the new values.
        assert_eq!(merged.server.max_body.0, next.server.max_body.0);
        assert_eq!(merged.admission.default_generation, 4096);
        assert_eq!(merged.queue.max_preemptions, 7);
        assert_eq!(merged.eviction.min_snapshot_tokens, 8192);
        assert_eq!(merged.observe.recent, 50);
        assert_eq!(merged.kv.margin, 2048);
        assert!(merged.classes.contains_key("vip"));

        // A second reload against the same file still sees every restart-only diff.
        let notes = crate::engine::restart_notes(&merged, &next).join("\n");
        assert!(notes.contains("admission.incremental"), "{notes}");
        assert!(notes.contains("server.mode"), "{notes}");
        assert!(notes.contains("queue.tick"), "{notes}");
        assert!(notes.contains("eviction.mode"), "{notes}");
        assert!(notes.contains("observe.dashboard"), "{notes}");
        assert!(!notes.contains("[kv]"), "kv already staged: {notes}");
    }

    #[test]
    fn switcher_config_parses_and_validates() {
        let config = Config::from_toml(
            r#"
            [switcher]
            url = "http://127.0.0.1:8089"
            token = "secret-token"
            timeout = "180s"
            cooldown = "30s"
            models = [
                { id = "model-a", aliases = ["coder", "default"] },
                { id = "model-b", aliases = ["planner"] },
            ]
            "#,
        )
        .unwrap();
        let switcher = config.switcher.as_ref().unwrap();
        assert_eq!(switcher.url, "http://127.0.0.1:8089");
        assert_eq!(switcher.resolved_token().as_deref(), Some("secret-token"));
        assert_eq!(switcher.timeout.0, Duration::from_secs(180));
        assert_eq!(switcher.cooldown.0, Duration::from_secs(30));
        assert_eq!(switcher.models.len(), 2);

        // Invalid switcher configs are rejected with clear messages.
        let bad_url = Config::from_toml("[switcher]\nurl = \"localhost:8089\"")
            .unwrap_err()
            .to_string();
        assert!(bad_url.contains("switcher.url"), "{bad_url}");

        let bad_timeout =
            Config::from_toml("[switcher]\nurl = \"http://127.0.0.1:8089\"\ntimeout = \"0s\"")
                .unwrap_err()
                .to_string();
        assert!(bad_timeout.contains("switcher.timeout"), "{bad_timeout}");

        let dup_alias = Config::from_toml(
            r#"
            [switcher]
            url = "http://127.0.0.1:8089"
            models = [
                { id = "model-a", aliases = ["shared"] },
                { id = "model-b", aliases = ["SHARED"] },
            ]
            "#,
        )
        .unwrap_err()
        .to_string();
        assert!(dup_alias.contains("collides"), "{dup_alias}");
    }

    #[test]
    fn switcher_token_is_redacted_and_per_model_overrides_validate() {
        let config = Config::from_toml(
            r#"
            [switcher]
            url = "http://127.0.0.1:8089"
            token = "super-secret-switcher-token"
            timeout = "180s"
            status_timeout = "3s"
            drain_timeout = "45s"
            ready_timeout = "10s"
            models = [
                { id = "strata-35b", aliases = ["coder"], layout = "split", capacity = 262144, margin = 1024, eviction_mode = "discard", partial_reuse = false, bytes_per_token = 3.0 },
                { id = "llama-27b", aliases = ["planner"], layout = "unified", capacity = 0, margin = 512, eviction_mode = "swap", partial_reuse = true, bytes_per_token = 2.5 },
            ]
            "#,
        )
        .unwrap();
        let switcher = config.switcher.as_ref().unwrap();
        assert_eq!(
            switcher.resolved_token().as_deref(),
            Some("super-secret-switcher-token")
        );
        assert_eq!(switcher.status_timeout.0, Duration::from_secs(3));
        assert_eq!(switcher.effective_drain_timeout(), Duration::from_secs(45));
        assert_eq!(switcher.ready_timeout.0, Duration::from_secs(10));
        assert_eq!(switcher.models[0].layout, Some(LayoutKind::Split));
        assert_eq!(switcher.models[0].capacity, Some(262_144));
        assert_eq!(
            switcher.models[0].eviction_mode,
            Some(EvictionMode::Discard)
        );
        assert_eq!(switcher.models[0].partial_reuse, Some(false));
        assert_eq!(switcher.models[1].layout, Some(LayoutKind::Unified));
        assert_eq!(switcher.models[1].capacity, Some(0));
        assert_eq!(switcher.models[1].eviction_mode, Some(EvictionMode::Swap));
        assert!(switcher.any_model_swaps());

        // Plaintext secret MUST NOT appear in Debug or TOML serialization!
        let debug_str = format!("{switcher:?}");
        assert!(
            !debug_str.contains("super-secret-switcher-token"),
            "Debug leaked switcher token: {debug_str}"
        );
        let serialized = toml::to_string(&config).unwrap();
        assert!(
            !serialized.contains("super-secret-switcher-token"),
            "Serialize leaked switcher token: {serialized}"
        );

        // Empty token string is accepted as None for backward compatibility.
        let empty_tok =
            Config::from_toml("[switcher]\nurl = \"http://127.0.0.1:8089\"\ntoken = \"\"\n")
                .unwrap();
        assert!(empty_tok.switcher.unwrap().token.is_none());

        // Digest token is refused because the switcher needs the plain token.
        let digest_err = Config::from_toml(
            "[switcher]\nurl = \"http://127.0.0.1:8089\"\ntoken = \"sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08\"\n",
        )
        .unwrap_err()
        .to_string();
        assert!(digest_err.contains("switcher.token"), "{digest_err}");

        // Invalid per-model overrides and zero timeouts are rejected.
        let bad_bpt = Config::from_toml(
            "[switcher]\nurl = \"http://127.0.0.1:8089\"\nmodels = [{ id = \"m\", bytes_per_token = 0.0 }]\n",
        )
        .unwrap_err()
        .to_string();
        assert!(bad_bpt.contains("bytes_per_token"), "{bad_bpt}");

        let bad_margin = Config::from_toml(
            "[switcher]\nurl = \"http://127.0.0.1:8089\"\nmodels = [{ id = \"m\", capacity = 4096, margin = 4096 }]\n",
        )
        .unwrap_err()
        .to_string();
        assert!(bad_margin.contains("margin"), "{bad_margin}");

        let bad_status_timeout = Config::from_toml(
            "[switcher]\nurl = \"http://127.0.0.1:8089\"\nstatus_timeout = \"0s\"\n",
        )
        .unwrap_err()
        .to_string();
        assert!(
            bad_status_timeout.contains("status_timeout"),
            "{bad_status_timeout}"
        );
    }
}
