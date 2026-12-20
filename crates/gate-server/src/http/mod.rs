//! The HTTP data plane.
//!
//! A generative request is a session: identified, measured, queued, then
//! sent to the slot the engine grants. A session may span several attempts:
//! its server may refuse the connection (the request is placed again,
//! perhaps on another server), or the engine may pause it for more urgent
//! work before its output begins (it waits, then resumes where it stopped).
//! The client sees one response throughout, and however the session ends it
//! is reported to the engine exactly once. Everything else passes through.
use crate::clients::{Caller, Identify, Identity, Names};
use crate::config::{Config, Mode};
use crate::control::Control;
use crate::engine::{Arrival, BackendLink, Grant, Handle, Report};
use crate::models::Models;
use crate::switcher::{
    BackendSync, HttpTransport, ModelLease, SwitchError, Switcher, SwitcherSharedState,
};
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::{Bytes, BytesMut};
use futures_util::{Stream, StreamExt};
use gate_core::{Demand, ModelId, Rejection, SlotId, TicketId, Tokens};
use gate_llama::stream::{Kind, Reader, WholeReader};
use gate_llama::usage::Usage;
use gate_llama::{Dialect, Dialects, Health, Method as Tokenization};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{info, warn};

mod admin;
mod errors;
mod relay;
mod session;

#[cfg(unix)]
pub use admin::apply_reload;
use admin::*;
use errors::*;
use relay::*;
use session::*;

pub struct AppState {
    /// The configuration and the identification built from it, replaced
    /// together on reload so a request never sees one without the other.
    pub live: RwLock<Arc<Live>>,
    /// Broadcasts reloaded configurations to backend watchers.
    pub config_tx: watch::Sender<Arc<Config>>,
    /// Shared switcher lease tracker & mutex preserved across reloads.
    pub switcher_state: Arc<SwitcherSharedState>,
    /// Coordinates watcher probes + engine barrier after swaps.
    pub backend_sync: Arc<dyn BackendSync>,
    pub handle: Handle,
    pub backends: Vec<Arc<BackendLink>>,
    pub models: Arc<Models>,
    pub dialects: Dialects,
    /// Client names, kept across reloads.
    pub names: Arc<Mutex<Names>>,
    /// The program supplied its own identification: reloads keep it.
    pub custom_identify: bool,
    pub tickets: AtomicU64,
    pub request_ids: AtomicU64,
    /// Bytes of request bodies held by requests in the gate.
    pub held: Arc<AtomicU64>,
    /// The configuration file, for reloads.
    pub source: Option<PathBuf>,
    /// Reloads run one at a time.
    pub reloading: tokio::sync::Mutex<()>,
}

/// What a request is served under: one configuration, its rules, and optional
/// model switcher.
pub struct Live {
    pub config: Arc<Config>,
    pub identify: Arc<dyn Identify>,
    pub switcher: Option<Arc<Switcher>>,
}

impl AppState {
    /// The configuration and identification in force, as one snapshot.
    pub fn live(&self) -> Arc<Live> {
        self.live
            .read()
            .map(|live| live.clone())
            .unwrap_or_else(|poisoned| poisoned.into_inner().clone())
    }

    pub fn config(&self) -> Arc<Config> {
        self.live().config.clone()
    }

    pub fn identify(&self) -> Arc<dyn Identify> {
        self.live().identify.clone()
    }

    pub fn switcher(&self) -> Option<Arc<Switcher>> {
        self.live().switcher.clone()
    }

    /// Puts a reloaded configuration and its rules in force together.
    pub fn replace(&self, live: Live) {
        let mut current = self
            .live
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *current = Arc::new(live);
    }

    /// A backend of `model` to measure with or forward to: an online one
    /// if there is one.
    fn backend_for(&self, model: Option<ModelId>) -> Option<Arc<BackendLink>> {
        let candidates: Vec<&Arc<BackendLink>> = self
            .backends
            .iter()
            .filter(|link| model.is_none_or(|model| link.model == model))
            .collect();
        candidates
            .iter()
            .find(|link| *link.health.borrow() == Health::Ready)
            .or_else(|| candidates.first())
            .map(|link| (*link).clone())
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    let config = state.config();
    let prefix = config.observe.path_prefix.trim_end_matches('/').to_owned();
    let mut router = Router::new()
        .route(&format!("{prefix}/status"), get(status))
        .route(&format!("{prefix}/metrics"), get(metrics))
        .route(&format!("{prefix}/health"), get(health))
        .route(&format!("{prefix}/events"), get(events))
        .route(&format!("{prefix}/reload"), post(reload))
        .route(&format!("{prefix}/switch"), post(switch_model))
        .route("/v1/models", get(models))
        .route("/v1/models/{*model}", get(model_info));
    if config.observe.dashboard {
        let to = format!("{prefix}/");
        router = router
            .route(&format!("{prefix}/"), get(dashboard))
            .route(&format!("{prefix}/dashboard"), get(dashboard))
            .route(&format!("{prefix}/demo.js"), get(dashboard_demo))
            .route(
                &prefix,
                get(move || async move {
                    (StatusCode::PERMANENT_REDIRECT, [(header::LOCATION, to)]).into_response()
                }),
            );
    }
    router.fallback(proxy).with_state(state)
}

pub(super) const REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-request-id");

pub(super) fn request_id_for(state: &AppState, headers: &HeaderMap) -> String {
    if let Some(value) = headers.get(&REQUEST_ID_HEADER)
        && let Some(valid) = valid_request_id(value)
    {
        return valid.to_owned();
    }
    let next = state.request_ids.fetch_add(1, Ordering::Relaxed) + 1;
    format!("req-{next}")
}

fn valid_request_id(value: &HeaderValue) -> Option<&str> {
    let bytes = value.as_bytes();
    ((1..=128).contains(&bytes.len()) && bytes.iter().all(|byte| (0x21..=0x7E).contains(byte)))
        .then(|| std::str::from_utf8(bytes).ok())
        .flatten()
}

async fn proxy(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response {
    // One snapshot for the whole request: a reload meanwhile cannot pair
    // this configuration with other rules.
    let live = state.live();
    let config = live.config.clone();
    let (parts, body) = request.into_parts();
    let peer_ip = peer.ip();
    let mode = config.server.mode;
    let request_id = request_id_for(&state, &parts.headers);

    if mode != Mode::Bypass
        && is_slot_action(&parts.method, parts.uri.path())
        && !config.server.allow_slot_actions
    {
        return with_request_id(
            error(
                StatusCode::FORBIDDEN,
                "permission_error",
                "slot actions are managed by llama-gate (set server.allow_slot_actions to permit them)"
                    .into(),
            ),
            &request_id,
        );
    }

    if let Err(denied) = live.identify.precheck(peer_ip, &parts.headers) {
        return with_request_id(
            error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                denied.message().into(),
            ),
            &request_id,
        );
    }

    let max_body = config.server.max_body.0 as usize;
    let bytes =
        match tokio::time::timeout(config.server.body_timeout.0, to_bytes(body, max_body)).await {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(_)) => {
                return with_request_id(
                    error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "invalid_request_error",
                        format!("request body exceeds {}", config.server.max_body),
                    ),
                    &request_id,
                );
            }
            Err(_) => {
                return with_request_id(
                    error(
                        StatusCode::REQUEST_TIMEOUT,
                        "invalid_request_error",
                        "the request body did not arrive in time".into(),
                    ),
                    &request_id,
                );
            }
        };
    let mut body = if parts.method == Method::POST {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    let identity = match live.identify.identify(Caller {
        peer: peer_ip,
        headers: &parts.headers,
        body: &body,
    }) {
        Ok(identity) => identity,
        Err(denied) => {
            return with_request_id(
                error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    denied.message().into(),
                ),
                &request_id,
            );
        }
    };

    let dialect = (mode != Mode::Bypass && parts.method == Method::POST)
        .then(|| state.dialects.find(parts.uri.path()))
        .flatten();
    let owns_key = live.identify.owns_key(&parts.headers);
    let requested_model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| query_value(&parts.uri, "model"));
    let model = state.models.resolve(requested_model.as_deref());
    let (Some(dialect), true) = (dialect, body.is_object()) else {
        // Not scheduled (e.g. `/tokenize`, `Mode::Bypass`, etc.): still acquire
        // a switcher lease so backend swaps wait for pass-through requests and
        // streams to finish before tearing down the engine.
        let (passthrough_lease, forward_bytes) = match &live.switcher {
            Some(switcher) => {
                if mode == Mode::Bypass
                    && body.is_object()
                    && let Some(requested) = requested_model.as_deref()
                    && switcher.resolve(requested).is_some()
                {
                    match switcher.acquire(requested, false).await {
                        Ok((outcome, lease)) => {
                            let rewritten = rewrite_request_model(
                                &state,
                                model,
                                switcher,
                                &mut body,
                                outcome.live_id,
                            )
                            .await;
                            let out = if rewritten {
                                Bytes::from(serde_json::to_vec(&body).unwrap_or_default())
                            } else {
                                bytes
                            };
                            (Some(lease), out)
                        }
                        Err(problem) => {
                            return with_request_id(switch_error_response(problem), &request_id);
                        }
                    }
                } else {
                    let lease = switcher.lease_current().await;
                    let out = if mode == Mode::Bypass
                        && body.is_object()
                        && should_rewrite_untagged(&state, requested_model.as_deref())
                        && rewrite_request_model(&state, model, switcher, &mut body, None).await
                    {
                        Bytes::from(serde_json::to_vec(&body).unwrap_or_default())
                    } else {
                        bytes
                    };
                    (Some(lease), out)
                }
            }
            None => (None, bytes),
        };
        let Some(link) = state.backend_for(model) else {
            return with_request_id(
                error(StatusCode::BAD_GATEWAY, "server_error", "no backend".into()),
                &request_id,
            );
        };
        return relay(
            &state,
            Forward {
                link: &link,
                method: &parts.method,
                uri: &parts.uri,
                headers: &parts.headers,
                peer,
                body: forward_bytes,
                owns_key,
                request_id: &request_id,
            },
            passthrough_lease,
        )
        .await;
    };
    let Some(model) = model else {
        return with_request_id(
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "no models are configured".into(),
            ),
            &request_id,
        );
    };
    let model_lease = match &live.switcher {
        Some(switcher) => match requested_model.as_deref() {
            Some(requested) if switcher.resolve(requested).is_some() => {
                match switcher.acquire(requested, false).await {
                    Ok((outcome, lease)) => {
                        let _ = rewrite_request_model(
                            &state,
                            Some(model),
                            switcher,
                            &mut body,
                            outcome.live_id,
                        )
                        .await;
                        Some(lease)
                    }
                    Err(problem) => {
                        return with_request_id(switch_error_response(problem), &request_id);
                    }
                }
            }
            _ => {
                let lease = switcher.lease_current().await;
                if should_rewrite_untagged(&state, requested_model.as_deref()) {
                    let _ =
                        rewrite_request_model(&state, Some(model), switcher, &mut body, None).await;
                }
                Some(lease)
            }
        },
        None => None,
    };
    // From here the parsed body is all the request needs.
    let size = bytes.len();
    drop(bytes);
    let Some(held) = Held::take(&state.held, size as u64, config.server.max_held_bytes.0) else {
        return with_request_id(busy(config.queue.retry_after.0), &request_id);
    };
    generate(GenerateRequest {
        state,
        config,
        parts,
        peer,
        dialect,
        body,
        size,
        held,
        model_lease,
        identity,
        model,
        owns_key,
        request_id,
    })
    .await
}

/// Bytes of request bodies held by requests in the gate (each keeps its
/// body to resend after a pause), given back when the request ends.
pub(super) struct Held {
    counter: Arc<AtomicU64>,
    size: u64,
}

impl Held {
    /// Takes `size` from the budget, unless that would pass `limit` while
    /// something else is held: one request is always admitted.
    fn take(counter: &Arc<AtomicU64>, size: u64, limit: u64) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current > 0 && current.saturating_add(size) > limit {
                return None;
            }
            match counter.compare_exchange_weak(
                current,
                current + size,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Self {
                        counter: counter.clone(),
                        size,
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.size, Ordering::AcqRel);
    }
}

fn query_value(uri: &Uri, key: &str) -> Option<String> {
    uri.query()?.split('&').find_map(|pair| {
        let (name, value) = pair.split_once('=')?;
        (name == key).then(|| decode(value))
    })
}

/// Decodes a percent-encoded query value.
fn decode(value: &str) -> String {
    fn hex(byte: u8) -> Option<u8> {
        (byte as char).to_digit(16).map(|digit| digit as u8)
    }
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        let escaped = (byte == b'%')
            .then(|| Some(hex(*bytes.get(index + 1)?)? << 4 | hex(*bytes.get(index + 2)?)?))
            .flatten();
        match escaped {
            Some(decoded) => {
                out.push(decoded);
                index += 3;
            }
            None => {
                out.push(if byte == b'+' { b' ' } else { byte });
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_slot_action(method: &Method, path: &str) -> bool {
    *method == Method::POST && path.starts_with("/slots/")
}

/// Request timeout for querying `/v1/models` on the backend while holding a
/// [`ModelLease`], so a wedged backend never stalls model switches indefinitely.
const LIVE_MODEL_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

fn should_rewrite_untagged(state: &AppState, requested_model: Option<&str>) -> bool {
    requested_model.is_none_or(|model| model.trim().is_empty()) || state.backends.len() == 1
}

async fn rewrite_request_model(
    state: &AppState,
    model: Option<ModelId>,
    switcher: &Switcher,
    body: &mut Value,
    outcome_live_id: Option<String>,
) -> bool {
    if let Some(live_id) = resolve_live_model_id(state, model, switcher, outcome_live_id).await
        && let Some(object) = body.as_object_mut()
    {
        object.insert("model".into(), Value::String(live_id));
        return true;
    }
    false
}

async fn resolve_live_model_id(
    state: &AppState,
    model: Option<ModelId>,
    switcher: &Switcher,
    outcome_live_id: Option<String>,
) -> Option<String> {
    if let Some(id) = outcome_live_id.filter(|value| !value.is_empty()) {
        return Some(id);
    }
    if let Some(id) = switcher.live_model_id() {
        return Some(id);
    }
    let epoch = switcher.epoch();
    let link = state.backend_for(model)?;
    let url = format!("{}/v1/models", link.server.base());
    let mut request = link
        .server
        .http()
        .get(&url)
        .timeout(LIVE_MODEL_PROBE_TIMEOUT);
    if let Some(key) = &link.api_key {
        request = request.bearer_auth(key);
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let payload: Value = tokio::time::timeout(LIVE_MODEL_PROBE_TIMEOUT, response.json())
        .await
        .ok()?
        .ok()?;
    let id = payload
        .get("data")
        .and_then(Value::as_array)?
        .first()?
        .get("id")
        .and_then(Value::as_str)?
        .to_owned();
    if id.is_empty() {
        return None;
    }
    let _ = switcher.set_live_model_id_for_epoch(epoch, id.clone());
    Some(id)
}

pub(super) fn switch_error_response(problem: SwitchError) -> Response {
    match problem {
        SwitchError::UnknownModel(_) => error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            problem.to_string(),
        ),
        SwitchError::Cooldown { remaining, .. } => {
            let mut response = error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                problem.to_string(),
            );
            let retry_after = remaining.as_secs().max(1).to_string();
            if let Ok(value) = HeaderValue::from_str(&retry_after) {
                response.headers_mut().insert(header::RETRY_AFTER, value);
            }
            response
        }
        SwitchError::Busy { .. } => {
            let mut response = error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                problem.to_string(),
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
            response
        }
        SwitchError::Transport(_) | SwitchError::Remote { .. } | SwitchError::Protocol(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            problem.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_values_are_found_and_decoded() {
        let uri: Uri = "/props?model=ggml-org%2Fgemma%3AQ4&x=1".parse().unwrap();
        assert_eq!(
            query_value(&uri, "model").as_deref(),
            Some("ggml-org/gemma:Q4")
        );
        assert_eq!(query_value(&uri, "missing"), None);
    }

    #[test]
    fn request_id_validation_accepts_printable_ascii_and_rejects_control_or_oversized() {
        assert_eq!(
            valid_request_id(&HeaderValue::from_static("req_abc-123.XYZ")),
            Some("req_abc-123.XYZ")
        );
        let max = "a".repeat(128);
        assert_eq!(
            valid_request_id(&HeaderValue::from_str(&max).unwrap()),
            Some(max.as_str())
        );
        assert_eq!(valid_request_id(&HeaderValue::from_static("")), None);
        let too_long = "a".repeat(129);
        assert_eq!(
            valid_request_id(&HeaderValue::from_str(&too_long).unwrap()),
            None
        );
        assert_eq!(valid_request_id(&HeaderValue::from_static("bad id")), None);
        assert_eq!(valid_request_id(&HeaderValue::from_static("bad\tid")), None);
        assert!(HeaderValue::from_bytes(b"bad\x7fid").is_err());
        assert_eq!(
            valid_request_id(&HeaderValue::from_bytes(b"bad\xc3\xa9").unwrap()),
            None
        );
    }
}
