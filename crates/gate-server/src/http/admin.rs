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

pub(super) async fn status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(denied) = not_admin(&state, &headers) {
        return denied;
    }
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        state.handle.status(),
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
    state.handle.reconfigure(config.clone()).await?;
    state.replace(Live { config, identify });
    Ok(notes)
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
/// answer; with several, the gate's model names.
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
    if state.backends.len() == 1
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
        )
        .await;
    }
    let data: Vec<Value> = state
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
        .collect();
    with_request_id(
        axum::Json(json!({"object": "list", "data": data})).into_response(),
        &request_id,
    )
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
    let response = match state.models.find(&model) {
        Some(id) => axum::Json(json!({
            "id": state.models.name(id),
            "object": "model",
            "created": 0,
            "owned_by": "llama-gate",
        }))
        .into_response(),
        None => error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("the model '{model}' does not exist"),
        ),
    };
    with_request_id(response, &request_id)
}
