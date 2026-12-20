//! Forwarding to a server: the upstream request, and unscheduled pass-through.

use super::*;

/// Parameters for forwarding an HTTP request to a backend server.
pub(super) struct Forward<'a> {
    pub(super) link: &'a BackendLink,
    pub(super) method: &'a Method,
    pub(super) uri: &'a Uri,
    pub(super) headers: &'a HeaderMap,
    pub(super) peer: SocketAddr,
    pub(super) body: Bytes,
    pub(super) owns_key: bool,
    pub(super) request_id: &'a str,
}

/// Builds the request to a backend: hop-by-hop and configured headers
/// removed, the gate's own credentials replaced by the server's, the
/// client's address added.
pub(super) fn upstream_request(state: &AppState, forward: Forward<'_>) -> reqwest::RequestBuilder {
    let Forward {
        link,
        method,
        uri,
        headers,
        peer,
        body,
        owns_key,
        request_id,
    } = forward;
    let url = format!(
        "{}{}",
        link.server.base(),
        uri.path_and_query().map_or("/", |path| path.as_str())
    );
    let config = state.config();
    let strip = &config.server.strip_request_headers;
    let mut request = link.server.http().request(method.clone(), &url).body(body);
    for (name, value) in headers {
        let lowered = name.as_str();
        let credential = matches!(lowered, "authorization" | "x-api-key");
        if is_hop_by_hop(lowered)
            || *name == REQUEST_ID_HEADER
            || strip
                .iter()
                .any(|strip| strip.eq_ignore_ascii_case(lowered))
            || (credential && (owns_key || link.api_key.is_some()))
        {
            continue;
        }
        request = request.header(name, value);
    }
    if let Some(key) = &link.api_key {
        request = request.bearer_auth(key);
    }
    if let Ok(value) = HeaderValue::from_str(request_id) {
        request = request.header(REQUEST_ID_HEADER, value);
    }
    request.header(
        HeaderName::from_static("x-forwarded-for"),
        HeaderValue::from_str(&peer.ip().to_string())
            .unwrap_or(HeaderValue::from_static("unknown")),
    )
}

/// A relayed response stream that holds an optional [`ModelLease`] until the
/// stream finishes or the client disconnects.
struct LeasedRelayStream<S> {
    inner: S,
    _lease: Option<ModelLease>,
}

impl<S> Stream for LeasedRelayStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.poll_next_unpin(context)
    }
}

/// Forwards a request the gate does not schedule and streams the answer,
/// keeping `lease` alive until the response stream ends.
pub(super) async fn relay(
    state: &AppState,
    forward: Forward<'_>,
    lease: Option<ModelLease>,
) -> Response {
    let request_id = forward.request_id;
    let request = upstream_request(state, forward);
    let response = match request.send().await {
        Ok(response) => response,
        Err(problem) => {
            return with_request_id(
                error(
                    StatusCode::BAD_GATEWAY,
                    "server_error",
                    format!("upstream request failed: {problem}"),
                ),
                request_id,
            );
        }
    };
    let builder = mirror_headers(&response, request_id);
    let stream = LeasedRelayStream {
        inner: response.bytes_stream(),
        _lease: lease,
    };
    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| with_request_id(StatusCode::BAD_GATEWAY.into_response(), request_id))
}

/// Copies an upstream response's status and end-to-end headers onto a new
/// response builder and attaches `x-request-id`.
pub(super) fn mirror_headers(
    response: &reqwest::Response,
    request_id: &str,
) -> axum::http::response::Builder {
    let mut builder = Response::builder().status(response.status().as_u16());
    for (name, value) in response.headers() {
        if !is_hop_by_hop(name.as_str()) && *name != REQUEST_ID_HEADER {
            builder = builder.header(name.as_str(), value.as_bytes());
        }
    }
    if let Ok(value) = HeaderValue::from_str(request_id) {
        builder = builder.header(REQUEST_ID_HEADER, value);
    }
    builder
}

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
];

pub(super) fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP_HEADERS
        .iter()
        .any(|header| name.eq_ignore_ascii_case(header))
}
