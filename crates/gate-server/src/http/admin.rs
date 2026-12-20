//! The gate's own endpoints: dashboard, status, metrics, health, live
//! events, reload, and the model list.

use super::*;
use crate::clients::Caller;
use crate::engine::ReloadError;
use axum::extract::Path;
use std::sync::LazyLock;

/// The dashboard page, compiled into the binary.
pub(super) const DASHBOARD: &str = include_str!("../../assets/dashboard.html");

/// On-demand demo simulator, loaded only when `?demo` is requested.
static DASHBOARD_DEMO: LazyLock<String> = LazyLock::new(|| {
    include_str!("../../assets/dashboard-demo.js")
        .replace("__GATE_VERSION__", env!("CARGO_PKG_VERSION"))
});

/// The refusal for a caller without an admin key, when admin keys are
/// configured.
pub(super) fn not_admin(state: &AppState, headers: &HeaderMap) -> Option<Response> {
    (!state.identify().is_admin(headers)).then(|| {
        error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "an admin key is required".into(),
        )
    })
}

pub(super) async fn dashboard() -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        DASHBOARD,
    )
        .into_response()
}

pub(super) async fn dashboard_demo() -> Response {
    (
        [
            (
                header::CONTENT_TYPE,
                "application/javascript; charset=utf-8",
            ),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        DASHBOARD_DEMO.as_str(),
    )
        .into_response()
}

/// Splices `"switcher": <snapshot>` into a pre-serialized JSON object without
/// deserializing or re-serializing the engine's status document.
fn splice_switcher_status(raw: Bytes, snapshot: &crate::switcher::SwitcherStatus) -> Bytes {
    let Ok(encoded) = serde_json::to_vec(snapshot) else {
        return raw;
    };
    let trimmed = raw.trim_ascii_end();
    if trimmed == b"{}" {
        let mut out = BytesMut::with_capacity(encoded.len() + 14);
        out.extend_from_slice(b"{\"switcher\":");
        out.extend_from_slice(&encoded);
        out.extend_from_slice(b"}");
        return out.freeze();
    }
    if trimmed.starts_with(b"{") && trimmed.ends_with(b"}") {
        let prefix = &trimmed[..trimmed.len() - 1];
        let mut out = BytesMut::with_capacity(prefix.len() + encoded.len() + 14);
        out.extend_from_slice(prefix);
        out.extend_from_slice(b",\"switcher\":");
        out.extend_from_slice(&encoded);
        out.extend_from_slice(b"}");
        return out.freeze();
    }
    raw
}

pub(super) async fn status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(denied) = not_admin(&state, &headers) {
        return denied;
    }
    let raw = state.handle.status();
    let body = match state.switcher() {
        Some(switcher) => splice_switcher_status(raw, &switcher.status_snapshot()),
        None => raw,
    };
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

pub(super) async fn metrics(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !state.config().auth.public_metrics
        && let Some(denied) = not_admin(&state, &headers)
    {
        return denied;
    }
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.handle.metrics.render(),
    )
        .into_response()
}

pub(super) async fn health(State(state): State<Arc<AppState>>) -> Response {
    let backends: Vec<Value> = state
        .backends
        .iter()
        .map(|link| json!({"name": link.name, "state": *link.health.borrow()}))
        .collect();
    let now = state.handle.clock.now();
    match state.handle.vitals.trouble(now) {
        None => axum::Json(json!({"status": "ok", "backends": backends})).into_response(),
        Some(trouble) => (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"status": "unavailable", "reason": trouble, "backends": backends})),
        )
            .into_response(),
    }
}

/// Live events as Server-Sent Events.
pub(super) async fn events(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(denied) = not_admin(&state, &headers) {
        return denied;
    }
    let receiver = state.handle.subscribe();
    let vitals = state.handle.vitals.clone();
    // Ends when the gate starts shutting down, so an open dashboard does not
    // hold the shutdown for the whole drain period.
    let stream = futures_util::stream::unfold(
        (
            receiver,
            true,
            tokio::time::interval(Duration::from_secs(15)),
        ),
        move |(mut receiver, first, mut ping)| {
            let vitals = vitals.clone();
            async move {
                if first {
                    let hello = Bytes::from_static(b": connected\n\n");
                    return Some((Ok::<_, std::io::Error>(hello), (receiver, false, ping)));
                }
                loop {
                    tokio::select! {
                        () = vitals.drained() => return None,
                        event = receiver.recv() => match event {
                            Ok(event) => {
                                let chunk = Bytes::from(format!("data: {event}\n\n"));
                                return Some((Ok(chunk), (receiver, false, ping)));
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                        },
                        _ = ping.tick() => {
                            return Some((Ok(Bytes::from_static(b": ping\n\n")), (receiver, false, ping)));
                        }
                    }
                }
            }
        },
    );
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Re-reads the configuration file and applies what can change live.
pub(super) async fn reload(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(denied) = not_admin(&state, &headers) {
        return denied;
    }
    match apply_reload(&state).await {
        Ok(notes) => axum::Json(json!({"reloaded": true, "notes": notes})).into_response(),
        Err(problem) => error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            problem.to_string(),
        ),
    }
}

/// Reloads the configuration from its file: the engine first, then the
/// data plane's settings and client rules.
pub async fn apply_reload(state: &AppState) -> Result<Vec<String>, ReloadError> {
    let Some(path) = &state.source else {
        return Err(ReloadError::NoSource);
    };
    // One reload at a time: a SIGHUP and a POST together would otherwise
    // leave the engine and the request path on different files.
    let _one_at_a_time = state.reloading.lock().await;
    let text = tokio::fs::read_to_string(path)
        .await
        .map_err(|source| ReloadError::Read {
            path: path.clone(),
            source,
        })?;
    let parsed = Config::from_toml(&text)?;
    let current = state.live();
    let notes = crate::engine::restart_notes(&current.config, &parsed);
    let config = Arc::new(current.config.apply_reload_onto(parsed));
    // The slow part first (resolving host names), so the engine and the
    // request path switch over at nearly the same moment.
    let identify: Arc<dyn Identify> = if state.custom_identify {
        current.identify.clone()
    } else {
        let rules = crate::clients::Rules::new(
            &config.clients,
            &config.auth,
            &config.class_names(),
            state.names.clone(),
        );
        rules.resolve().await;
        Arc::new(rules)
    };
    let switcher = if config.switcher == current.config.switcher {
        current.switcher.clone()
    } else {
        config
            .switcher
            .clone()
            .map(|switcher_config| {
                Switcher::from_config_with_runtime(
                    switcher_config,
                    &state.switcher_state,
                    Some(state.backend_sync.clone()),
                )
                .map(Arc::new)
                .map_err(|error| {
                    ReloadError::Config(crate::config::ConfigError::Invalid(vec![format!(
                        "switcher: {error}"
                    )]))
                })
            })
            .transpose()?
    };
    state.handle.reconfigure(config.clone()).await?;
    state.config_tx.send_replace(config.clone());
    state.replace(Live {
        config,
        identify,
        switcher,
    });
    Ok(notes)
}

/// Switches the active model on demand (`POST {prefix}/switch`), bypassing
/// any automatic cooldown.
pub(super) async fn switch_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if let Some(denied) = not_admin(&state, &headers) {
        return denied;
    }
    let Some(switcher) = state.switcher() else {
        return error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model switching is not configured".into(),
        );
    };
    let Ok(bytes) = to_bytes(body, 64 * 1024).await else {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "request body is too large or unreadable".into(),
        );
    };
    let payload: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "expected JSON body {\"model\": \"...\"}".into(),
            );
        }
    };
    let Some(requested) = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing non-empty \"model\" field".into(),
        );
    };
    match switcher.ensure_model(requested, true).await {
        Ok(outcome) => axum::Json(outcome).into_response(),
        Err(problem) => switch_error_response(problem),
    }
}

fn not_caller(state: &AppState, peer: SocketAddr, headers: &HeaderMap) -> Option<Response> {
    let identify = state.identify();
    let denied = identify
        .precheck(peer.ip(), headers)
        .and_then(|()| {
            identify.identify(Caller {
                peer: peer.ip(),
                headers,
                body: &Value::Null,
            })
        })
        .err()?;
    Some(error(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        denied.message().into(),
    ))
}

/// The models clients may ask for. With one backend, the server's own
/// answer; with several, the gate's model names. When `[switcher]` is
/// configured, all switchable models are merged into the list.
pub(super) async fn models(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response {
    let (parts, _) = request.into_parts();
    let request_id = request_id_for(&state, &parts.headers);
    if let Some(denied) = not_caller(&state, peer, &parts.headers) {
        return with_request_id(denied, &request_id);
    }
    let switcher = state.switcher();
    if switcher.is_none()
        && state.backends.len() == 1
        && let Some(link) = state.backend_for(None)
    {
        let owns_key = state.identify().owns_key(&parts.headers);
        return relay(
            &state,
            Forward {
                link: &link,
                method: &parts.method,
                uri: &parts.uri,
                headers: &parts.headers,
                peer,
                body: Bytes::new(),
                owns_key,
                request_id: &request_id,
            },
            None,
        )
        .await;
    }
    let mut data: Vec<Value> = if state.backends.len() == 1
        && let Some(link) = state.backend_for(None)
    {
        let owns_key = state.identify().owns_key(&parts.headers);
        let upstream = upstream_request(
            &state,
            Forward {
                link: &link,
                method: &parts.method,
                uri: &parts.uri,
                headers: &parts.headers,
                peer,
                body: Bytes::new(),
                owns_key,
                request_id: &request_id,
            },
        );
        probe_upstream_models(upstream, LIVE_MODEL_PROBE_TIMEOUT).await
    } else {
        state
            .models
            .list()
            .into_iter()
            .map(|model| {
                let backends: Vec<&str> = state
                    .backends
                    .iter()
                    .filter(|link| link.model == model.id)
                    .map(|link| link.name.as_str())
                    .collect();
                json!({
                    "id": model.name,
                    "object": "model",
                    "owned_by": "llama-gate",
                    "aliases": model.aliases,
                    "backends": backends,
                })
            })
            .collect()
    };
    if let Some(switcher) = &switcher {
        merge_switcher_models(&mut data, switcher, state.config().kv.capacity);
    }
    with_request_id(
        axum::Json(json!({"object": "list", "data": data})).into_response(),
        &request_id,
    )
}

/// Queries a single backend's `/v1/models` with a total request timeout
/// covering connect, response headers, and body read, falling back to an empty
/// list on timeout, error, or malformed JSON.
async fn probe_upstream_models(upstream: reqwest::RequestBuilder, timeout: Duration) -> Vec<Value> {
    match upstream.timeout(timeout).send().await {
        Ok(response) if response.status().is_success() => response
            .json::<Value>()
            .await
            .ok()
            .and_then(|value| value.get("data").and_then(Value::as_array).cloned())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn model_entry_json(id: &str, capacity: u64) -> Value {
    let mut obj = json!({
        "id": id,
        "object": "model",
        "created": 0,
        "owned_by": "llama-gate",
    });
    if capacity > 0 {
        obj["context_length"] = json!(capacity);
        obj["meta"] = json!({ "n_ctx": capacity });
    }
    obj
}

fn merge_switcher_models(data: &mut Vec<Value>, switcher: &Switcher, default_capacity: u64) {
    let existing_len = data.len();
    for entry in switcher.models() {
        let already_present = data[..existing_len].iter().any(|present| {
            present
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| id.eq_ignore_ascii_case(&entry.id))
        });
        if already_present {
            continue;
        }
        let capacity = entry.capacity.unwrap_or(default_capacity);
        data.push(model_entry_json(&entry.id, capacity));
    }
}

/// Single-model lookup (`GET /v1/models/{model}`), matching OpenAI and vLLM.
pub(super) async fn model_info(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Path(model): Path<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = request_id_for(&state, &headers);
    if let Some(denied) = not_caller(&state, peer, &headers) {
        return with_request_id(denied, &request_id);
    }
    let default_capacity = state.config().kv.capacity;
    let resolved = state
        .models
        .find(&model)
        .map(|id| (state.models.name(id), default_capacity))
        .or_else(|| {
            state.switcher().and_then(|switcher| {
                switcher
                    .resolve(&model)
                    .map(|entry| (entry.id.clone(), entry.capacity.unwrap_or(default_capacity)))
            })
        });
    let response = match resolved {
        Some((name, capacity)) => axum::Json(model_entry_json(&name, capacity)).into_response(),
        None => error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("the model '{model}' does not exist"),
        ),
    };
    with_request_id(response, &request_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::switcher::SwitcherStatus;

    #[test]
    fn splice_switcher_status_handles_empty_and_populated_json_without_deserializing() {
        let snapshot = SwitcherStatus {
            active_model: Some("model-alpha".into()),
            switching_to: None,
            in_flight: 2,
            models: vec!["model-alpha".into(), "model-beta".into()],
        };

        let from_empty = splice_switcher_status(Bytes::from_static(b"{}"), &snapshot);
        let parsed_empty: Value = serde_json::from_slice(&from_empty).unwrap();
        assert_eq!(parsed_empty["switcher"]["active_model"], "model-alpha");
        assert_eq!(parsed_empty["switcher"]["in_flight"], 2);

        let from_doc = splice_switcher_status(
            Bytes::from_static(b"{\"ready\":true,\"mode\":\"enforce\"}"),
            &snapshot,
        );
        let parsed_doc: Value = serde_json::from_slice(&from_doc).unwrap();
        assert_eq!(parsed_doc["ready"], true);
        assert_eq!(parsed_doc["mode"], "enforce");
        assert_eq!(parsed_doc["switcher"]["active_model"], "model-alpha");
        assert_eq!(
            parsed_doc["switcher"]["models"],
            json!(["model-alpha", "model-beta"])
        );
    }

    #[test]
    fn model_entry_json_advertises_context_capacity_when_nonzero() {
        let with_ctx = model_entry_json("muse-glimmer", 262_144);
        assert_eq!(with_ctx["id"], "muse-glimmer");
        assert_eq!(with_ctx["context_length"], 262_144);
        assert_eq!(with_ctx["meta"]["n_ctx"], 262_144);

        let without_ctx = model_entry_json("unknown-ctx", 0);
        assert_eq!(without_ctx["id"], "unknown-ctx");
        assert!(without_ctx.get("context_length").is_none());
        assert!(without_ctx.get("meta").is_none());
    }

    #[tokio::test]
    async fn probe_upstream_models_falls_back_on_header_or_body_timeout_and_merges_switcher_models()
    {
        use crate::config::{SwitcherConfig, SwitcherModel};
        use crate::switcher::{BoxFuture, RemoteStatus, RemoteSwitch, SwitchTransport};
        use crate::units::Span;

        #[derive(Debug)]
        struct DummyTransport;
        impl SwitchTransport for DummyTransport {
            fn status(&self) -> BoxFuture<'_, Result<RemoteStatus, SwitchError>> {
                Box::pin(async { Ok(RemoteStatus::default()) })
            }
            fn switch<'a>(
                &'a self,
                _: &'a str,
            ) -> BoxFuture<'a, Result<RemoteSwitch, SwitchError>> {
                Box::pin(async { Ok(RemoteSwitch::default()) })
            }
        }

        let app = Router::new()
            .route(
                "/stall-headers",
                get(|| async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    axum::Json(json!({"data": [{"id": "too-late"}]}))
                }),
            )
            .route(
                "/stall-body",
                get(|| async {
                    let stream = futures_util::stream::unfold(0u8, |step| async move {
                        match step {
                            0 => Some((
                                Ok::<_, std::io::Error>(Bytes::from_static(b"{\"data\":[")),
                                1,
                            )),
                            _ => {
                                tokio::time::sleep(Duration::from_secs(5)).await;
                                None
                            }
                        }
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from_stream(stream))
                        .unwrap()
                }),
            )
            .route(
                "/ok",
                get(|| async {
                    axum::Json(json!({
                        "data": [{"id": "Model-Alpha", "object": "model", "owned_by": "backend"}]
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let switcher = Switcher::with_transport(
            SwitcherConfig {
                url: "http://127.0.0.1:8089".into(),
                token: None,
                token_env: String::new(),
                timeout: Span::secs(30),
                status_timeout: Span::secs(5),
                drain_timeout: None,
                ready_timeout: Span::secs(5),
                cooldown: Span::secs(0),
                models: vec![
                    SwitcherModel {
                        id: "model-alpha".into(),
                        capacity: Some(65_536),
                        ..SwitcherModel::default()
                    },
                    SwitcherModel {
                        id: "model-beta".into(),
                        capacity: None,
                        ..SwitcherModel::default()
                    },
                ],
            },
            Arc::new(DummyTransport),
        );

        let client = reqwest::Client::new();
        let short_timeout = Duration::from_millis(100);

        // Stalling before headers times out promptly and falls back to switcher models.
        let started = Instant::now();
        let mut header_timeout_data = probe_upstream_models(
            client.get(format!("http://{addr}/stall-headers")),
            short_timeout,
        )
        .await;
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "header stall probe took {:?}",
            started.elapsed()
        );
        assert!(header_timeout_data.is_empty());
        merge_switcher_models(&mut header_timeout_data, &switcher, 32_768);
        assert_eq!(header_timeout_data.len(), 2);
        assert_eq!(header_timeout_data[0]["id"], "model-alpha");
        assert_eq!(header_timeout_data[0]["context_length"], 65_536);
        assert_eq!(header_timeout_data[1]["id"], "model-beta");
        assert_eq!(header_timeout_data[1]["context_length"], 32_768);

        // Stalling after 200 OK headers also times out under the single reqwest timeout.
        let started = Instant::now();
        let mut body_timeout_data = probe_upstream_models(
            client.get(format!("http://{addr}/stall-body")),
            short_timeout,
        )
        .await;
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "body stall probe took {:?}",
            started.elapsed()
        );
        assert!(body_timeout_data.is_empty());
        merge_switcher_models(&mut body_timeout_data, &switcher, 32_768);
        assert_eq!(body_timeout_data.len(), 2);

        // Healthy upstream entry is preserved and deduplicated case-insensitively.
        let mut ok_data = probe_upstream_models(
            client.get(format!("http://{addr}/ok")),
            LIVE_MODEL_PROBE_TIMEOUT,
        )
        .await;
        merge_switcher_models(&mut ok_data, &switcher, 32_768);
        assert_eq!(ok_data.len(), 2);
        assert_eq!(ok_data[0]["id"], "Model-Alpha");
        assert_eq!(ok_data[0]["owned_by"], "backend");
        assert_eq!(ok_data[1]["id"], "model-beta");

        server.abort();
    }
}
