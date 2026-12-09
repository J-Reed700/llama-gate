//! End-to-end integration tests for the on-demand model-swap coordinator
//! (`[switcher]`): local mock HTTP switcher server + real `Gate` + fake backend.
#![allow(clippy::unwrap_used, clippy::expect_used)]
mod support;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gate_server::config::{
    Config, EvictionMode, LayoutKind, Mode, Secret, SwitcherConfig, SwitcherModel,
};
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
        token: (!token.is_empty()).then(|| Secret::new(token)),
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

async fn start_gate_custom(
    mut config: Config,
    reload_source: Option<std::path::PathBuf>,
) -> RunningGate {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    config.normalize();
    let task = tokio::spawn(async move {
        let mut gate = gate_server::Gate::new(config);
        if let Some(path) = reload_source {
            gate = gate.reload_from(path);
        }
        gate.serve(listener, async {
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

#[tokio::test]
async fn swap_barrier_applies_per_model_overrides_even_with_long_health_interval() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::ZERO).await;

    let mut config = Config::from_toml("").unwrap();
    config.server.upstream = fake.url.clone();
    // Very long health interval proves the explicit Watcher probe + Engine
    // generation barrier works without waiting on periodic health polling.
    config.server.health_interval = Span::secs(30);
    config.server.upstream_wait = Span::secs(5);
    config.kv.layout = LayoutKind::Split;
    config.kv.capacity = 262_144;
    config.kv.margin = 0;
    config.queue.tick = Span(Duration::from_millis(20));
    config.admission.min_generation = 1;
    config.eviction.mode = EvictionMode::Discard;
    config.switcher = Some(SwitcherConfig {
        url: mock.url.clone(),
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
                aliases: vec!["coder".into()],
                layout: Some(LayoutKind::Split),
                capacity: Some(16_384),
                margin: Some(0),
                eviction_mode: Some(EvictionMode::Discard),
                partial_reuse: Some(true),
                bytes_per_token: Some(3.0),
            },
            SwitcherModel {
                id: "model-beta".into(),
                aliases: vec!["planner".into()],
                layout: Some(LayoutKind::Unified),
                capacity: Some(0), // discover from backend (4096), overriding global 262144!
                margin: Some(256),
                eviction_mode: Some(EvictionMode::Discard),
                partial_reuse: Some(false),
                bytes_per_token: Some(2.0),
            },
        ],
    });

    let gate = start_gate_custom(config, None).await;
    let client = reqwest::Client::new();

    // Switch to model-beta via POST /gate/switch; the barrier applies overrides
    // before the response returns.
    let resp = client
        .post(format!("{}/gate/switch", gate.url))
        .json(&json!({ "model": "planner" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Inspect /gate/status immediately: unified layout with capacity 4096 - 256 = 3840
    // and partial_reuse = false MUST already be active!
    let status: Value = client
        .get(format!("{}/gate/status", gate.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let backend = &status["backends"][0];
    assert_eq!(
        backend["capacity"], 3840,
        "expected discovered 4096 - 256 margin, got {backend}"
    );
    assert_eq!(
        backend["partial_reuse"], false,
        "expected per-model partial_reuse=false, got {backend}"
    );
    assert_eq!(status["switcher"]["active_model"], "model-beta");
}

#[tokio::test]
async fn reload_preserves_in_flight_model_leases_and_does_not_kill_active_stream() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(35)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::from_millis(20)).await;
    let dir = tempfile::tempdir().unwrap();
    let cfg_path = dir.path().join("gate.toml");

    let make_toml = |cooldown: &str| {
        format!(
            r#"
[server]
upstream = "{upstream}"
health_interval = "50ms"
upstream_wait = "5s"

[kv]
margin = 0

[queue]
tick = "20ms"

[admission]
min_generation = 1

[eviction]
mode = "discard"

[switcher]
url = "{switcher_url}"
timeout = "30s"
cooldown = "{cooldown}"
models = [
  {{ id = "model-alpha", aliases = ["coder"] }},
  {{ id = "model-beta", aliases = ["planner"] }},
]
"#,
            upstream = fake.url,
            switcher_url = mock.url,
            cooldown = cooldown,
        )
    };
    std::fs::write(&cfg_path, make_toml("0s")).unwrap();
    let config = Config::from_toml(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    let gate = start_gate_custom(config, Some(cfg_path.clone())).await;
    let client = reqwest::Client::new();

    // Start an active SSE stream on model-alpha.
    let mut stream_resp = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "stream while reloading"}],
            "max_tokens": 8,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let first = stream_resp.chunk().await.unwrap().expect("first chunk");
    assert!(!first.is_empty());

    // Change [switcher] in the config file and trigger POST /gate/reload!
    std::fs::write(&cfg_path, make_toml("1s")).unwrap();
    let reload = client
        .post(format!("{}/gate/reload", gate.url))
        .send()
        .await
        .unwrap();
    assert_eq!(reload.status(), StatusCode::OK);

    // Concurrently request a forced switch to model-beta on the reloaded Switcher.
    let c2 = client.clone();
    let switch_url = format!("{}/gate/switch", gate.url);
    let swap_task = tokio::spawn(async move {
        c2.post(&switch_url)
            .json(&json!({ "model": "planner" }))
            .send()
            .await
            .unwrap()
    });

    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(
        mock.state.switch_calls.load(Ordering::SeqCst),
        0,
        "reloaded Switcher must NOT reset in_flight=0 and tear down pre-reload stream!"
    );

    // Finish reading the pre-reload stream cleanly.
    let mut body = String::from_utf8_lossy(&first).into_owned();
    while let Some(chunk) = stream_resp.chunk().await.unwrap() {
        body.push_str(&String::from_utf8_lossy(&chunk));
    }
    assert!(body.contains("[DONE]"), "{body}");

    // Now the switch completes cleanly.
    let swap_resp = swap_task.await.unwrap();
    assert_eq!(swap_resp.status(), StatusCode::OK);
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn observe_mode_holds_model_lease_until_stream_finishes() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(35)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::from_millis(20)).await;

    let mut config = Config::from_toml("").unwrap();
    config.server.upstream = fake.url.clone();
    config.server.mode = Mode::Observe;
    config.server.health_interval = Span(Duration::from_millis(50));
    config.kv.margin = 0;
    config.queue.tick = Span(Duration::from_millis(20));
    config.admission.min_generation = 1;
    config.eviction.mode = EvictionMode::Discard;
    config.switcher = Some(switcher_config(&mock.url, "", Span::secs(0)));

    let gate = start_gate_custom(config, None).await;
    let client = reqwest::Client::new();

    let mut stream_resp = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "observe mode stream"}],
            "max_tokens": 8,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);
    let first = stream_resp.chunk().await.unwrap().expect("first chunk");
    assert!(!first.is_empty());

    let c2 = client.clone();
    let switch_url = format!("{}/gate/switch", gate.url);
    let swap_task = tokio::spawn(async move {
        c2.post(&switch_url)
            .json(&json!({ "model": "planner" }))
            .send()
            .await
            .unwrap()
    });

    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(
        mock.state.switch_calls.load(Ordering::SeqCst),
        0,
        "Mode::Observe must keep ModelLease alive until the response stream ends!"
    );

    let mut body = String::from_utf8_lossy(&first).into_owned();
    while let Some(chunk) = stream_resp.chunk().await.unwrap() {
        body.push_str(&String::from_utf8_lossy(&chunk));
    }
    assert!(body.contains("[DONE]"), "{body}");

    let swap_resp = swap_task.await.unwrap();
    assert_eq!(swap_resp.status(), StatusCode::OK);
    assert_eq!(mock.state.switch_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn client_disconnect_during_prefill_releases_model_lease_promptly() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    fake.set_prefill(Duration::from_secs(5));
    let mock = MockSwitcher::start("model-alpha", None, Duration::ZERO).await;
    let gate = start_gate(&fake, Some(switcher_config(&mock.url, "", Span::secs(0)))).await;
    let client = reqwest::Client::new();

    // Start a streaming request whose backend will spend 5s in prefill.
    let stream_resp = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "coder",
            "messages": [{"role": "user", "content": "long prefill"}],
            "max_tokens": 4,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);

    // Wait briefly so the pump task is waiting on prefill, then disconnect the client!
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(stream_resp);

    // A switch to model-beta must complete promptly (< 2s), NOT wait 5s for prefill!
    let started = std::time::Instant::now();
    let swap = client
        .post(format!("{}/gate/switch", gate.url))
        .json(&json!({ "model": "planner" }))
        .send()
        .await
        .unwrap();
    assert_eq!(swap.status(), StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "switch stalled {:?} after client disconnect during prefill",
        started.elapsed()
    );
}

#[tokio::test]
async fn report_model_logs_switched_model_untagged_rewrites_and_metrics_exported() {
    let fake = Fake::start_as("model-alpha", 4096, 2, None, Duration::from_millis(5)).await;
    let mock = MockSwitcher::start("model-alpha", None, Duration::ZERO).await;
    let gate = start_gate(&fake, Some(switcher_config(&mock.url, "", Span::secs(0)))).await;
    let client = reqwest::Client::new();

    // Switch to model-beta via a named request.
    let first = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "model": "planner",
            "messages": [{"role": "user", "content": "hello beta"}],
            "max_tokens": 4,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);

    // Send an untagged request (omitting "model") -> lease_current() must still
    // rewrite "model" to the live ID ("live-model-beta")!
    let untagged = client
        .post(format!("{}/v1/chat/completions", gate.url))
        .json(&json!({
            "messages": [{"role": "user", "content": "untagged request"}],
            "max_tokens": 4,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(untagged.status(), StatusCode::OK);

    let seen = fake.state.seen_models.lock().unwrap().clone();
    assert_eq!(seen, vec!["live-model-beta", "live-model-beta"]);

    // Wait briefly for engine status publish and check Report.model is "model-beta", not "default".
    tokio::time::sleep(Duration::from_millis(150)).await;
    let status: Value = client
        .get(format!("{}/gate/status", gate.url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let recent = status["recent"].as_array().unwrap();
    assert!(
        recent.iter().any(|r| r["model"] == "model-beta"),
        "expected Report.model == \"model-beta\", got {recent:?}"
    );
    assert!(
        recent.iter().all(|r| r["model"] != "default"),
        "Report.model must not log \"default\" when switcher resolved a model: {recent:?}"
    );

    // Verify Prometheus metrics include switcher counters, histograms, and in-flight gauge.
    let metrics = client
        .get(format!("{}/gate/metrics", gate.url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics.contains(
            "llama_gate_model_switches_total{model=\"model-beta\",outcome=\"switched\"} 1"
        ),
        "{metrics}"
    );
    assert!(
        metrics.contains("llama_gate_model_switch_duration_seconds_count 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("llama_gate_switcher_in_flight_leases 0"),
        "{metrics}"
    );
}
