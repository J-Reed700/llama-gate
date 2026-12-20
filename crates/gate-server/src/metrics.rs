//! Prometheus metrics, named after the conventions of vLLM and llm-d so
//! existing dashboards translate directly.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Mutex, MutexGuard};

/// Latency buckets in seconds, from interactive to batch scale.
const BUCKETS: [f64; 16] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 900.0,
];

/// Help text and type for every metric the gate exports.
const CATALOG: &[(&str, &str, &str)] = &[
    (
        "llama_gate_requests_total",
        "counter",
        "Scheduled requests by class and outcome, counted once when they end.",
    ),
    (
        "llama_gate_dispatches_total",
        "counter",
        "Times requests were sent to a server, by class (a paused or bounced request is sent again).",
    ),
    (
        "llama_gate_rejections_total",
        "counter",
        "Requests refused, by class and reason.",
    ),
    (
        "llama_gate_overruns_total",
        "counter",
        "Contexts that finished larger than their reservation, by backend.",
    ),
    (
        "llama_gate_prompt_tokens_total",
        "counter",
        "Prompt tokens admitted, by measurement (exact, incremental, estimated).",
    ),
    (
        "llama_gate_cached_prompt_tokens_total",
        "counter",
        "Prompt tokens servers reused from their cache.",
    ),
    (
        "llama_gate_prefix_cache_queries_total",
        "counter",
        "Requests with prompt tokens checked for prefix cache reuse.",
    ),
    (
        "llama_gate_prefix_cache_hits_total",
        "counter",
        "Requests that reused at least one cached prompt token.",
    ),
    (
        "llama_gate_generated_tokens_total",
        "counter",
        "Tokens generated, by class.",
    ),
    (
        "llama_gate_evictions_total",
        "counter",
        "Idle contexts cleared to make room, by outcome.",
    ),
    (
        "llama_gate_restores_total",
        "counter",
        "Snapshot restores, by outcome.",
    ),
    (
        "llama_gate_preemptions_total",
        "counter",
        "Requests paused for more urgent work, by outcome (paused, declined).",
    ),
    (
        "llama_gate_bounces_total",
        "counter",
        "Requests placed again because their server refused the connection.",
    ),
    (
        "llama_gate_upstream_resets_total",
        "counter",
        "Times a server restarted or changed shape.",
    ),
    (
        "llama_gate_model_switches_total",
        "counter",
        "Model switches attempted, by target model and outcome.",
    ),
    (
        "llama_gate_requests_waiting",
        "gauge",
        "Requests waiting for a slot.",
    ),
    (
        "llama_gate_requests_running",
        "gauge",
        "Requests running on a server.",
    ),
    (
        "llama_gate_switcher_in_flight_leases",
        "gauge",
        "Active requests currently holding a model switcher lease.",
    ),
    (
        "llama_gate_kv_capacity_tokens",
        "gauge",
        "KV cells the gate schedules on each backend (after the margin).",
    ),
    (
        "llama_gate_kv_reserved_tokens",
        "gauge",
        "KV cells held or promised on each backend.",
    ),
    (
        "llama_gate_kv_usage_ratio",
        "gauge",
        "Reserved over capacity per backend, 0 to 1 (like vllm:kv_cache_usage_perc).",
    ),
    (
        "llama_gate_snapshots",
        "gauge",
        "Saved contexts on disk per backend.",
    ),
    (
        "llama_gate_snapshot_bytes",
        "gauge",
        "Bytes of saved contexts on disk per backend.",
    ),
    (
        "llama_gate_upstream_up",
        "gauge",
        "1 when the backend's server is ready.",
    ),
];

/// Histograms: name and help.
const HISTOGRAMS: &[(&str, &str)] = &[
    (
        "llama_gate_request_queue_time_seconds",
        "Time requests waited for a slot.",
    ),
    (
        "llama_gate_time_to_first_token_seconds",
        "Time from arrival to the first output reaching the client.",
    ),
    (
        "llama_gate_request_duration_seconds",
        "Time from arrival to the end of the response.",
    ),
    (
        "llama_gate_measure_seconds",
        "Time spent measuring prompts (template and tokenization).",
    ),
    (
        "llama_gate_time_per_output_token_seconds",
        "Time per output token after the first token.",
    ),
    (
        "llama_gate_request_prefill_time_seconds",
        "Time spent in prefill from dispatch to the first output.",
    ),
    (
        "llama_gate_request_decode_time_seconds",
        "Time spent decoding from the first output to completion.",
    ),
    (
        "llama_gate_model_switch_duration_seconds",
        "Time spent performing a model switch including backend readiness sync.",
    ),
    (
        "llama_gate_model_switch_drain_seconds",
        "Time spent waiting for in-flight leases to drain before a model switch.",
    ),
];

#[derive(Debug, Default)]
pub struct Metrics {
    counters: Mutex<BTreeMap<(&'static str, String), u64>>,
    gauges: Mutex<BTreeMap<(&'static str, String), f64>>,
    histograms: [Histogram; HISTOGRAMS.len()],
}

/// One histogram, updated and read whole, so a scrape never sees a bucket
/// above the total or a bucket above the next one.
#[derive(Debug, Default)]
struct Histogram {
    data: Mutex<HistogramData>,
}

#[derive(Clone, Copy, Debug, Default)]
struct HistogramData {
    counts: [u64; BUCKETS.len()],
    total: u64,
    /// Sum in microseconds.
    sum_micros: u64,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Histogram {
    fn observe(&self, seconds: f64) {
        let mut data = lock_unpoisoned(&self.data);
        for (bucket, count) in BUCKETS.iter().zip(&mut data.counts) {
            if seconds <= *bucket {
                *count += 1;
            }
        }
        data.total += 1;
        data.sum_micros += (seconds.max(0.0) * 1e6) as u64;
    }

    fn read(&self) -> HistogramData {
        *lock_unpoisoned(&self.data)
    }
}

/// The histograms the gate records.
#[derive(Clone, Copy, Debug)]
pub enum Timing {
    QueueTime = 0,
    TimeToFirstToken = 1,
    Duration = 2,
    Measure = 3,
    TimePerOutputToken = 4,
    PrefillTime = 5,
    DecodeTime = 6,
    ModelSwitch = 7,
    ModelSwitchDrain = 8,
}

impl Metrics {
    pub fn count(&self, name: &'static str, labels: impl Into<String>, by: u64) {
        let mut counters = lock_unpoisoned(&self.counters);
        *counters.entry((name, labels.into())).or_default() += by;
    }

    pub fn set(&self, name: &'static str, labels: impl Into<String>, value: f64) {
        let mut gauges = lock_unpoisoned(&self.gauges);
        gauges.insert((name, labels.into()), value);
    }

    pub fn observe(&self, timing: Timing, seconds: f64) {
        self.histograms[timing as usize].observe(seconds);
    }

    /// The Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(4096);
        let counters = lock_unpoisoned(&self.counters).clone();
        let gauges = lock_unpoisoned(&self.gauges).clone();
        for (name, kind, help) in CATALOG {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            if *kind == "counter" {
                write_series(&mut out, name, &counters);
            } else {
                write_series(&mut out, name, &gauges);
            }
        }
        for ((name, help), histogram) in HISTOGRAMS.iter().zip(&self.histograms) {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
            let data = histogram.read();
            for (bucket, count) in BUCKETS.iter().zip(&data.counts) {
                let _ = writeln!(out, "{name}_bucket{{le=\"{bucket}\"}} {count}");
            }
            let total = data.total;
            let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {total}");
            let sum = data.sum_micros as f64 / 1e6;
            let _ = writeln!(out, "{name}_sum {sum}\n{name}_count {total}");
        }
        out
    }
}

fn write_series<V: std::fmt::Display>(
    out: &mut String,
    name: &'static str,
    map: &BTreeMap<(&'static str, String), V>,
) {
    for ((_, series_labels), value) in map
        .range((name, String::new())..)
        .take_while(|((key, _), _)| *key == name)
    {
        if series_labels.is_empty() {
            let _ = writeln!(out, "{name} {value}");
        } else {
            let _ = writeln!(out, "{name}{{{series_labels}}} {value}");
        }
    }
}

/// Formats Prometheus labels, escaping values.
pub fn labels(pairs: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (index, (key, value)) in pairs.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(key);
        out.push_str("=\"");
        for ch in value.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                other => out.push(other),
            }
        }
        out.push('"');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposition_includes_labels_buckets_and_help() {
        let metrics = Metrics::default();
        metrics.count(
            "llama_gate_requests_total",
            labels(&[("class", "a\"b"), ("outcome", "dispatched")]),
            2,
        );
        metrics.set(
            "llama_gate_kv_usage_ratio",
            labels(&[("backend", "gpu0")]),
            0.5,
        );
        metrics.observe(Timing::QueueTime, 0.2);
        metrics.observe(Timing::TimeToFirstToken, 1.5);
        metrics.observe(Timing::TimePerOutputToken, 0.04);
        metrics.observe(Timing::PrefillTime, 0.4);
        metrics.observe(Timing::DecodeTime, 0.8);
        metrics.count("llama_gate_prefix_cache_queries_total", String::new(), 3);
        metrics.count("llama_gate_prefix_cache_hits_total", String::new(), 2);
        let text = metrics.render();
        assert!(
            text.contains("llama_gate_requests_total{class=\"a\\\"b\",outcome=\"dispatched\"} 2"),
            "{text}"
        );
        assert!(text.contains("llama_gate_kv_usage_ratio{backend=\"gpu0\"} 0.5"));
        assert!(text.contains("llama_gate_request_queue_time_seconds_bucket{le=\"0.25\"} 1"));
        assert!(text.contains("llama_gate_request_queue_time_seconds_bucket{le=\"0.1\"} 0"));
        assert!(text.contains("llama_gate_time_to_first_token_seconds_bucket{le=\"2.5\"} 1"));
        assert!(text.contains("llama_gate_time_per_output_token_seconds_count 1"));
        assert!(text.contains("llama_gate_request_prefill_time_seconds_count 1"));
        assert!(text.contains("llama_gate_request_decode_time_seconds_count 1"));
        assert!(text.contains("llama_gate_prefix_cache_queries_total 3"));
        assert!(text.contains("llama_gate_prefix_cache_hits_total 2"));
        assert!(text.contains("# TYPE llama_gate_requests_waiting gauge"));
    }

    #[test]
    fn write_series_isolates_shared_name_prefixes_and_handles_empty_vs_labeled_series() {
        let mut map = BTreeMap::new();
        map.insert(("bar", String::new()), 1u64);
        map.insert(("foo", String::new()), 2u64);
        map.insert(("foo", labels(&[("a", "1")])), 3u64);
        map.insert(("foo_total", String::new()), 4u64);
        map.insert(("foo_total", labels(&[("a", "2")])), 5u64);
        map.insert(("foobar", String::new()), 6u64);

        let mut foo_out = String::new();
        write_series(&mut foo_out, "foo", &map);
        assert_eq!(foo_out, "foo 2\nfoo{a=\"1\"} 3\n");

        let mut foo_total_out = String::new();
        write_series(&mut foo_total_out, "foo_total", &map);
        assert_eq!(foo_total_out, "foo_total 4\nfoo_total{a=\"2\"} 5\n");

        let mut missing_out = String::new();
        write_series(&mut missing_out, "fo", &map);
        assert!(missing_out.is_empty());
    }

    #[test]
    fn render_isolates_catalog_metrics_with_shared_prefixes_and_empty_vs_non_empty_labels() {
        let metrics = Metrics::default();
        metrics.count("llama_gate_requests_total", String::new(), 1);
        metrics.count(
            "llama_gate_requests_total",
            labels(&[("class", "interactive")]),
            4,
        );
        metrics.set("llama_gate_requests_waiting", String::new(), 2.0);
        metrics.set("llama_gate_requests_running", String::new(), 3.0);
        metrics.set("llama_gate_snapshots", labels(&[("backend", "b0")]), 7.0);
        metrics.set(
            "llama_gate_snapshot_bytes",
            labels(&[("backend", "b0")]),
            4096.0,
        );

        let text = metrics.render();
        assert!(text.contains("# TYPE llama_gate_requests_total counter\nllama_gate_requests_total 1\nllama_gate_requests_total{class=\"interactive\"} 4\n"), "{text}");
        assert!(
            text.contains(
                "# TYPE llama_gate_requests_waiting gauge\nllama_gate_requests_waiting 2\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "# TYPE llama_gate_requests_running gauge\nllama_gate_requests_running 3\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "# TYPE llama_gate_snapshots gauge\nllama_gate_snapshots{backend=\"b0\"} 7\n"
            ),
            "{text}"
        );
        assert!(text.contains("# TYPE llama_gate_snapshot_bytes gauge\nllama_gate_snapshot_bytes{backend=\"b0\"} 4096\n"), "{text}");
    }

    #[test]
    fn labels_escapes_backslashes_quotes_and_newlines() {
        assert_eq!(labels(&[]), "");
        assert_eq!(
            labels(&[("path", r#"C:\tmp\a"b"#), ("note", "line1\nline2\\end\"ok"),]),
            r#"path="C:\\tmp\\a\"b",note="line1\nline2\\end\"ok""#
        );
    }
}
