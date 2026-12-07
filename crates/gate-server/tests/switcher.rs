//! End-to-end integration tests for the on-demand model-swap coordinator
//! (`[switcher]`): local mock HTTP switcher server + real `Gate` + fake backend.
#![allow(clippy::unwrap_used, clippy::expect_used)]
mod support;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gate_server::config::{Config, EvictionMode, SwitcherConfig, SwitcherModel};
use gate_server::switcher::SWITCHER_TOKEN_HEADER;
use gate_server::units::Span;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use support::Fake;

struct MockSwitcherState {
    active_model: Mutex<String>,
    required_token: Option<String>,
    switch_delay: Duration,
    status_calls: AtomicUsize,
    switch_calls: AtomicUsize,
    switch_history: Mutex<Vec<String>>,
}

struct MockSwitcher {
    url: String,
    state: Arc<MockSwitcherState>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for MockSwitcher {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl MockSwitcher {
    async fn start(initial_model: &str, token: Option<&str>, switch_delay: Duration) -> Self {
        let state = Arc::new(MockSwitcherState {
            active_model: Mutex::new(initial_model.to_owned()),
            required_token: token.map(str::to_owned),
            switch_delay,
            status_calls: AtomicUsize::new(0),
            switch_calls: AtomicUsize::new(0),
            switch_history: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/status", get(mock_status))
            .route("/switch", post(mock_switch))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self { url, state, task }
    }
}

async fn mock_status(State(state): State<Arc<MockSwitcherState>>) -> Json<Value> {
    state.status_calls.fetch_add(1, Ordering::SeqCst);
    let active = state.active_model.lock().unwrap().clone();
    Json(json!({
        "status": "ok",
        "active_model": active,
        "live_model_id": format!("live-{active}"),
        "switching": false,
        "switching_to": null,
    }))
}

async fn mock_switch(
    State(state): State<Arc<MockSwitcherState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Some(expected) = &state.required_token {
        let presented = headers
            .get(SWITCHER_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok());
        if presented != Some(expected.as_str()) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "invalid switcher token"})),
            )
                .into_response();
        }
    }
    let Some(target) = body.get("model").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "missing model"})),
        )
            .into_response();
    };
    state.switch_calls.fetch_add(1, Ordering::SeqCst);
    state.switch_history.lock().unwrap().push(target.to_owned());
    if !state.switch_delay.is_zero() {
        tokio::time::sleep(state.switch_delay).await;
    }
    let mut active = state.active_model.lock().unwrap();
    let already = *active == target;
    *active = target.to_owned();
    Json(json!({
        "status": if already { "already_active" } else { "switched" },
        "model": target,
        "live_id": format!("live-{target}"),
        "elapsed_s": state.switch_delay.as_secs_f64(),
    }))
    .into_response()
}

struct RunningGate {
    url: String,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for RunningGate {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        self.task.abort();
    }
}

async fn start_gate(fake: &Fake, switcher: Option<SwitcherConfig>) -> RunningGate {
    let mut config = Config::from_toml("").unwrap();
    config.server.upstream = fake.url.clone();
    config.server.health_interval = Span(Duration::from_millis(50));
    config.server.upstream_wait = Span(Duration::from_secs(5));
    config.kv.margin = 0;
    config.queue.tick = Span(Duration::from_millis(20));
    config.admission.min_generation = 1;
    config.eviction.mode = EvictionMode::Discard;
    config.switcher = switcher;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        gate_server::Gate::new(config)
            .serve(listener, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();
    for _ in 0..200 {
        if let Ok(response) = client.get(format!("{url}/gate/status")).send().await
            && let Ok(status) = response.json::<Value>().await
            && status["ready"] == true
        {
            return RunningGate {
                url,
                stop: Some(stop),
                task,
            };
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("the gate never became ready");
}

fn switcher_config(url: &str, token: &str, cooldown: Span) -> SwitcherConfig {
    SwitcherConfig {
        url: url.to_owned(),
        token: token.to_owned(),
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

#[tokio::test]
async fn models_endpoint_merges_active_and_unloaded_models() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::ZERO).await;
    let gate = start_gate(&fake, Some(switcher_config(&mock.url, "", Span::secs(0)))).await;

    let client = reqwest::Client::new();
    let list: Value = client
        .get(format!("{}/v1/models", gate.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["object"], "list");
    let data = list["data"].as_array().unwrap();
    let ids: Vec<&str> = data.iter().filter_map(|item| item["id"].as_str()).collect();
    // Active model is deduplicated; unloaded model is appended cleanly.
    assert_eq!(ids, vec!["model-alpha", "model-beta"]);
    assert_eq!(data[1]["object"], "model");
    assert_eq!(data[1]["owned_by"], "llama-gate");

    // Single-model lookup resolves aliases for unloaded switchable models too.
    let info_resp = client
        .get(format!("{}/v1/models/planner", gate.url))
        .send()
        .await
        .unwrap();
    assert_eq!(info_resp.status(), StatusCode::OK);
    let info: Value = info_resp.json().await.unwrap();
    assert_eq!(info["id"], "model-beta");
}

#[tokio::test]
async fn automatic_swap_coalesces_concurrent_requests_and_rewrites_alias() {
    let fake = Fake::start_as("model-alpha", 4096, 4, None, Duration::from_millis(5)).await;
    let mock = MockSwitcher::start(
        "model-alpha",
        Some("test-secret"),
        Duration::from_millis(80),
    )
    .await;
    let gate = start_gate(
        &fake,
        Some(switcher_config(&mock.url, "test-secret", Span::secs(0))),
    )
    .await;

    let client = reqwest::Client::new();
    let mut tasks = Vec::new();
    for index in 0..4 {
        let client = client.clone();
        let url = format!("{}/v1/chat/completions", gate.url);
        tasks.push(tokio::spawn(async move {
            client
                .post(&url)
                .json(&json!({
                    "model": "planner",
                    "messages": [{"role": "user", "content": format!("hello {index}")}],
                    "max_tokens": 4,
                    "stream": false
                }))
                .send()
                .await
                .unwrap()
        }));
    }
    for task in tasks {
        let response = task.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    // All 4 concurrent requests coalesced into exactly 1 POST /switch.
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *mock.state.switch_history.lock().unwrap(),
        vec!["model-beta"]
    );

    // Every upstream request had its "planner" alias rewritten to the live ID.
    let seen = fake.state.seen_models.lock().unwrap().clone();
    assert_eq!(seen.len(), 4);
    assert!(
        seen.iter().all(|model| model == "live-model-beta"),
        "expected live-model-beta, got {seen:?}"
    );

    // GET /gate/status exposes the switcher state.
    let status: Value = client
        .get(format!("{}/gate/status", gate.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["switcher"]["active_model"], "model-beta");
    assert!(status["switcher"]["switching_to"].is_null());
    assert_eq!(
        status["switcher"]["models"],
        json!(["model-alpha", "model-beta"])
    );
}

#[tokio::test]
async fn cooldown_blocks_automatic_swap_and_control_endpoint_bypasses_it() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::ZERO).await;
    let gate = start_gate(&fake, Some(switcher_config(&mock.url, "", Span::secs(60)))).await;

    let client = reqwest::Client::new();
    // First request switches to model-beta.
    let first = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "planner",
            "messages": [{"role": "user", "content": "plan something"}],
            "max_tokens": 4,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);

    // Immediate automatic switch back to model-alpha is rejected by cooldown.
    let blocked = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "code something"}],
            "max_tokens": 4,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(blocked.headers().contains_key("retry-after"));
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);

    // POST /gate/switch forces the swap despite cooldown.
    let forced = client
        .post(format!("{}/gate/switch", gate.url))
        .json(&json!({ "model": "coder" }))
        .send()
        .await
        .unwrap();
    assert_eq!(forced.status(), StatusCode::OK);
    let body: Value = forced.json().await.unwrap();
    assert_eq!(body["status"], "switched");
    assert_eq!(body["model"], "model-alpha");
    assert_eq!(body["live_id"], "live-model-alpha");
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 2);

    // Now inference for "coder" succeeds with zero additional switches.
    let after = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "code now"}],
            "max_tokens": 4,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(after.status(), StatusCode::OK);
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn without_switcher_config_behavior_is_unchanged() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    let gate = start_gate(&fake, None).await;

    let client = reqwest::Client::new();
    let status: Value = client
        .get(format!("{}/gate/status", gate.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status.get("switcher").is_none());

    let switch = client
        .post(format!("{}/gate/switch", gate.url))
        .json(&json!({ "model": "model-alpha" }))
        .send()
        .await
        .unwrap();
    assert_eq!(switch.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn switch_waits_for_in_flight_sse_stream_to_complete_before_swapping_backend() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(35)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::from_millis(20)).await;
    let gate = start_gate(&fake, Some(switcher_config(&mock.url, "", Span::secs(0)))).await;
    let client = reqwest::Client::new();

    // Start a streaming SSE generation on "coder" (model-alpha) taking ~280ms across 8 tokens.
    let mut stream_resp = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "stream eight tokens please"}],
            "max_tokens": 8,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);

    // Read the first chunk so we know the spawned SSE pump is actively mid-stream.
    let first_chunk = stream_resp.chunk().await.unwrap().expect("first SSE chunk");
    assert!(!first_chunk.is_empty());

    // Concurrently fire a request for "planner" (model-beta).
    let planner_client = client.clone();
    let planner_url = format!("{}/v1/chat/completions", gate.url);
    let planner_task = tokio::spawn(async move {
        planner_client
            .post(&planner_url)
            .json(&json!({
                "model": "planner",
                "messages": [{"role": "user", "content": "plan after stream finishes"}],
                "max_tokens": 3,
                "stream": false
            }))
            .send()
            .await
            .unwrap()
    });

    // Give planner_task time to reach Switcher::acquire and block on drain.
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(
        mock.state.switch_calls.load(Ordering::SeqCst),
        0,
        "must NOT tear down model-alpha while an SSE stream is still pumping!"
    );

    // Drain the remaining SSE stream on model-alpha and verify it completes cleanly.
    let mut full_sse = String::from_utf8_lossy(&first_chunk).into_owned();
    while let Some(chunk) = stream_resp.chunk().await.unwrap() {
        full_sse.push_str(&String::from_utf8_lossy(&chunk));
    }
    assert!(
        full_sse.contains("[DONE]"),
        "in-flight SSE stream was truncated instead of completing cleanly: {full_sse}"
    );

    // Now planner_task completes the swap to model-beta and succeeds!
    let planner_resp = planner_task.await.unwrap();
    assert_eq!(planner_resp.status(), StatusCode::OK);
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);

    // Upstream received the first request as live-model-alpha and the second as live-model-beta.
    let seen = fake.state.seen_models.lock().unwrap().clone();
    assert_eq!(seen, vec!["live-model-alpha", "live-model-beta"]);
}
