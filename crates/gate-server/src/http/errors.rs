//! Error bodies and refusals, as clients of each API expect them.

use super::*;

/// Status, error type, and message for a refusal.
pub(super) fn describe(rejection: &Rejection) -> (StatusCode, &'static str, String) {
    let status = crate::engine::rejection_status(rejection);
    let (kind, message) = match rejection {
        Rejection::TooLarge { prompt, limit } => (
            "invalid_request_error",
            format!(
                "the request needs {prompt} prompt tokens, but the server's context holds {limit}"
            ),
        ),
        Rejection::Timeout { waited } => (
            "rate_limit_error",
            format!("no slot became free within {}s", waited / 1000),
        ),
        Rejection::QueueFull { queued } => (
            "rate_limit_error",
            format!("this client already has {queued} requests waiting"),
        ),
        Rejection::UnknownClass => (
            "server_error",
            "the request was assigned to an unknown class".into(),
        ),
        Rejection::Unavailable { waited } => (
            "server_error",
            format!(
                "no server for this model was available within {}s",
                waited / 1000
            ),
        ),
        Rejection::ShuttingDown => ("server_error", "llama-gate is shutting down".into()),
    };
    (status, kind, message)
}

pub(super) fn refusal(rejection: &Rejection, retry_after: Duration) -> Response {
    let (status, kind, message) = describe(rejection);
    // A prompt that cannot fit carries OpenAI's `context_length_exceeded`
    // code, so clients can compact and retry.
    let code = match rejection {
        Rejection::TooLarge { .. } => json!("context_length_exceeded"),
        _ => json!(status.as_u16()),
    };
    let mut response = error_with_code(status, kind, message, code);
    let reason = crate::engine::rejection_reason(rejection);
    response
        .headers_mut()
        .insert("x-gate-rejected-reason", HeaderValue::from_static(reason));
    if matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    ) {
        let seconds = retry_after.as_secs().max(1).to_string();
        if let Ok(value) = HeaderValue::from_str(&seconds) {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
    }
    response
}

/// The gate holds as many request bodies as it may: try again shortly.
pub(super) fn busy(retry_after: Duration) -> Response {
    let mut response = error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "the gate is holding as many requests as it may; retry shortly".into(),
    );
    let headers = response.headers_mut();
    headers.insert("x-gate-rejected-reason", HeaderValue::from_static("busy"));
    if let Ok(value) = HeaderValue::from_str(&retry_after.as_secs().max(1).to_string()) {
        headers.insert(header::RETRY_AFTER, value);
    }
    response
}

/// An OpenAI-style error body, its code the HTTP status.
pub(super) fn error(status: StatusCode, kind: &str, message: String) -> Response {
    error_with_code(status, kind, message, json!(status.as_u16()))
}

pub(super) fn error_with_code(
    status: StatusCode,
    kind: &str,
    message: String,
    code: Value,
) -> Response {
    (
        status,
        axum::Json(json!({"error": {"message": message, "type": kind, "code": code}})),
    )
        .into_response()
}

pub(super) fn with_request_id(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(request_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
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
