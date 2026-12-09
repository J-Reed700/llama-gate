#!/usr/bin/env python3
"""Unit and HTTP tests for deploy/strata-switcher/strata-switcher.py."""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODULE_PATH = Path(__file__).resolve().parent / "strata-switcher.py"
_SPEC = importlib.util.spec_from_file_location("strata_switcher", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ss = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ss
_SPEC.loader.exec_module(ss)


class FakeProber(ss.EndpointProber):
    """In-memory /v1/models + /health prober controllable by tests."""

    def __init__(
        self,
        initial_live_id: str | None = None,
        ready_after_polls: int = 0,
    ) -> None:
        super().__init__(timeout_s=1.0)
        self.up = initial_live_id is not None
        self.live_id = initial_live_id
        self.ready = initial_live_id is not None
        self.ready_after_polls = ready_after_polls
        self.ready_polls = 0

    def probe_models(self, base_url: str) -> tuple[bool, str | None]:
        del base_url
        return self.up, (self.live_id if self.up else None)

    def is_ready(self, base_url: str, health_path: str = "/health") -> bool:
        del base_url, health_path
        self.ready_polls += 1
        if self.ready:
            return True
        if self.ready_after_polls > 0 and self.ready_polls >= self.ready_after_polls:
            self.ready = True
            self.up = True
            return True
        return False


class FakePopen:
    """Mock subprocess.Popen for LlamaServerDriver tests."""

    def __init__(
        self,
        cmd: list[str],
        exit_immediately: int | None = None,
        stderr_text: str = "",
        on_stop: Any = None,
        pid: int = 99999,
    ) -> None:
        self.cmd = cmd
        self.pid = pid
        self._returncode = exit_immediately
        self.stderr = io.StringIO(stderr_text)
        self.terminated = False
        self.killed = False
        self._on_stop = on_stop

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        self._returncode = 0
        if self._on_stop:
            self._on_stop()

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9
        if self._on_stop:
            self._on_stop()

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


class ModelMatchingTests(unittest.TestCase):
    def test_normalizes_paths_gguf_extensions_and_tags(self) -> None:
        cfg = {
            "models": [
                {
                    "id": "Qwen4-27B-Q4_K_M",
                    "engine": "llama-server",
                    "args": ["-m", "/models/Qwen4-27B-Q4_K_M.gguf"],
                    "aliases": ["planner", "27b"],
                },
                {
                    "id": "Qwen4-35B-A3B",
                    "profile": "qwen35b",
                    "aliases": ["coder", "default"],
                },
            ]
        }
        state = ss.SwitcherState(cfg, prober=FakeProber())

        self.assertEqual(
            state.resolve_model("/models/Qwen4-27B-Q4_K_M.gguf")["id"],
            "Qwen4-27B-Q4_K_M",
        )
        self.assertEqual(
            state.resolve_model("Qwen4-27B-Q4_K_M.gguf")["id"],
            "Qwen4-27B-Q4_K_M",
        )
        self.assertEqual(
            state.resolve_model("org/Qwen4-35B-A3B:Q4_K_M")["id"],
            "Qwen4-35B-A3B",
        )
        self.assertEqual(state.resolve_model("PLANNER")["id"], "Qwen4-27B-Q4_K_M")
        self.assertIsNone(state.resolve_model("nonexistent-model"))

    def test_omitted_engine_defaults_to_strata_for_backward_compat(self) -> None:
        self.assertEqual(ss.model_engine({"id": "m1", "profile": "p1"}), "strata")
        self.assertEqual(ss.model_engine({"id": "m2", "engine": "llama_server"}), "llama-server")
        self.assertEqual(ss.model_engine({"id": "m3", "engine": "DOCKER"}), "docker")

    def test_default_timeouts_fit_within_llama_gate_budget(self) -> None:
        state = ss.SwitcherState({"models": []}, prober=FakeProber())
        self.assertLessEqual(state.stop_timeout_s + state.start_timeout_s, 210.0)


class ThreeModelStopBugTests(unittest.TestCase):
    def test_three_models_stops_only_active_profile_avoiding_502(self) -> None:
        """Regression test: B (stopped) is listed before A (running); switching to C
        must stop ONLY A and never abort 502 on already-stopped B."""
        prober = FakeProber(initial_live_id="model-a")
        commands: list[list[str]] = []

        def fake_runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del timeout_s
            commands.append(args)
            if args[1:3] == ["runtime", "stop"]:
                profile = args[4]
                if profile == "prof-b":
                    return ss.CommandResult(returncode=1, output="profile prof-b not running")
                if profile == "prof-a":
                    prober.up = False
                    prober.live_id = None
                    return ss.CommandResult(returncode=0, output="stopped prof-a")
            if args[1:3] == ["runtime", "start"]:
                profile = args[4]
                prober.up = True
                prober.live_id = "model-c"
                return ss.CommandResult(returncode=0, output=f"started {profile}")
            return ss.CommandResult(returncode=1, output="unexpected command")

        cfg = {
            "strata_url": "http://127.0.0.1:8080",
            "models": [
                {"id": "model-b", "profile": "prof-b"},
                {"id": "model-a", "profile": "prof-a"},
                {"id": "model-c", "profile": "prof-c"},
            ],
        }
        state = ss.SwitcherState(
            cfg,
            prober=prober,
            drivers={"strata": ss.StrataDriver("strata", runner=fake_runner)},
        )

        code, payload = state.switch_to("model-c")
        self.assertEqual(code, 200, payload)
        self.assertEqual(payload["status"], "switched")
        self.assertEqual(payload["model"], "model-c")
        self.assertEqual(payload["live_id"], "model-c")

        # Verify prof-b was NEVER stopped, only active prof-a was stopped.
        stop_profiles = [c[4] for c in commands if c[1:3] == ["runtime", "stop"]]
        self.assertEqual(stop_profiles, ["prof-a"])

    def test_three_models_fallback_sweep_tolerates_stopped_profile_before_active(self) -> None:
        """Even when /v1/models reports an unrecognized ID (active_entry() is None),
        sweeping B (non-zero) then A (stops endpoint) succeeds instead of aborting 502."""
        prober = FakeProber(initial_live_id="unrecognized-external-id")
        commands: list[list[str]] = []

        def fake_runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del timeout_s
            commands.append(args)
            if args[1:3] == ["runtime", "stop"]:
                profile = args[4]
                if profile == "prof-b":
                    return ss.CommandResult(returncode=1, output="already stopped")
                if profile == "prof-a":
                    prober.up = False
                    prober.live_id = None
                    return ss.CommandResult(returncode=0, output="stopped prof-a")
            if args[1:3] == ["runtime", "start"]:
                prober.up = True
                prober.live_id = "model-c"
                return ss.CommandResult(returncode=0, output="started prof-c")
            return ss.CommandResult(returncode=1, output="unexpected")

        cfg = {
            "models": [
                {"id": "model-b", "profile": "prof-b"},
                {"id": "model-a", "profile": "prof-a"},
                {"id": "model-c", "profile": "prof-c"},
            ]
        }
        state = ss.SwitcherState(
            cfg,
            prober=prober,
            drivers={"strata": ss.StrataDriver("strata", runner=fake_runner)},
        )

        code, payload = state.switch_to("model-c")
        self.assertEqual(code, 200, payload)
        self.assertEqual(payload["status"], "switched")
        stop_profiles = [c[4] for c in commands if c[1:3] == ["runtime", "stop"]]
        self.assertEqual(stop_profiles, ["prof-b", "prof-a"])

    def test_stop_failure_while_endpoint_stays_up_returns_502(self) -> None:
        prober = FakeProber(initial_live_id="model-a")

        def failing_stop(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del args, timeout_s
            return ss.CommandResult(returncode=1, output="permission denied stopping runtime")

        cfg = {
            "models": [
                {"id": "model-a", "profile": "prof-a"},
                {"id": "model-b", "profile": "prof-b"},
            ]
        }
        state = ss.SwitcherState(
            cfg,
            prober=prober,
            drivers={"strata": ss.StrataDriver("strata", runner=failing_stop)},
        )

        code, payload = state.switch_to("model-b")
        self.assertEqual(code, 502)
        self.assertEqual(payload["status"], "failed")
        self.assertIn("permission denied", payload["error"])
        self.assertIsNotNone(state.snapshot()["last_error"])


class MultiEngineDriverTests(unittest.TestCase):
    def test_strata_to_llama_server_to_docker_and_back(self) -> None:
        prober = FakeProber(initial_live_id="Qwen4-35B-A3B")
        strata_cmds: list[list[str]] = []
        docker_cmds: list[list[str]] = []
        docker_running = {"llama-27b-ctr": False}
        spawned_procs: list[FakePopen] = []

        def strata_runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            strata_cmds.append(args)
            if args[1:3] == ["runtime", "stop"]:
                prober.up = False
                prober.ready = False
                prober.live_id = None
                return ss.CommandResult(returncode=0, output="stopped")
            if args[1:3] == ["runtime", "start"]:
                # Verify `--wait` stays strictly below subprocess timeout.
                wait_val = int(args[args.index("--wait") + 1])
                self.assertLess(wait_val, timeout_s)
                prober.up = True
                prober.ready = True
                prober.live_id = "Qwen4-35B-A3B"
                return ss.CommandResult(returncode=0, output="started")
            return ss.CommandResult(returncode=1, output="bad strata cmd")

        def docker_runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del timeout_s
            docker_cmds.append(args)
            if args[1] == "inspect":
                ctr = args[-1]
                return ss.CommandResult(
                    returncode=0,
                    output="true\n" if docker_running.get(ctr) else "false\n",
                )
            if args[1] == "start":
                ctr = args[-1]
                docker_running[ctr] = True
                prober.up = True
                prober.ready = True
                prober.live_id = "/models/Qwen4-Docker.gguf"
                return ss.CommandResult(returncode=0, output=ctr)
            if args[1] == "stop":
                ctr = args[-1]
                docker_running[ctr] = False
                prober.up = False
                prober.ready = False
                prober.live_id = None
                return ss.CommandResult(returncode=0, output=ctr)
            return ss.CommandResult(returncode=1, output="bad docker cmd")

        def fake_popen(cmd: list[str], **_kw: Any) -> FakePopen:
            def on_stop() -> None:
                prober.up = False
                prober.ready = False
                prober.live_id = None

            proc = FakePopen(cmd, on_stop=on_stop)
            spawned_procs.append(proc)
            # Simulate readiness after 2 health polls with normalized path model ID.
            prober.ready = False
            prober.ready_polls = 0
            prober.ready_after_polls = 2
            prober.live_id = "/models/Qwen4-27B-Q4_K_M.gguf"
            return proc

        llama_driver = ss.LlamaServerDriver(
            llama_server_bin="/usr/local/bin/llama-server",
            prober=prober,
            poll_interval_s=0.05,
            popen_factory=fake_popen,
            sleep_fn=lambda _s: None,
        )
        # Avoid sending real signals to fake PID in unit test.
        llama_driver._signal_process = lambda proc, sig: (  # type: ignore[method-assign]
            proc.kill() if sig == ss.signal.SIGKILL else proc.terminate()
        )

        cfg = {
            "endpoint_url": "http://127.0.0.1:8080",
            "stop_timeout_s": 20,
            "start_timeout_s": 120,
            "models": [
                {
                    "id": "Qwen4-35B-A3B",
                    "engine": "strata",
                    "profile": "qwen35b",
                    "aliases": ["coder"],
                },
                {
                    "id": "Qwen4-27B-Q4_K_M",
                    "engine": "llama-server",
                    "args": ["-m", "/models/Qwen4-27B-Q4_K_M.gguf", "--port", "8080"],
                    "aliases": ["planner"],
                },
                {
                    "id": "Qwen4-Docker",
                    "engine": "docker",
                    "container": "llama-27b-ctr",
                    "aliases": ["docker-model"],
                },
            ],
        }
        state = ss.SwitcherState(
            cfg,
            prober=prober,
            drivers={
                "strata": ss.StrataDriver("strata", runner=strata_runner),
                "llama-server": llama_driver,
                "docker": ss.DockerDriver(
                    "docker",
                    prober=prober,
                    poll_interval_s=0.05,
                    runner=docker_runner,
                    sleep_fn=lambda _s: None,
                ),
            },
        )

        # 1. Strata -> llama-server
        code, res = state.switch_to("planner")
        self.assertEqual(code, 200, res)
        self.assertEqual(res["status"], "switched")
        self.assertEqual(res["model"], "Qwen4-27B-Q4_K_M")
        self.assertEqual(res["engine"], "llama-server")
        self.assertEqual(res["live_id"], "/models/Qwen4-27B-Q4_K_M.gguf")
        self.assertEqual(len(spawned_procs), 1)
        self.assertTrue(llama_driver.is_running(cfg["models"][1]))

        # Requesting same llama-server model again returns already_active (normalized match!).
        code, again = state.switch_to("Qwen4-27B-Q4_K_M")
        self.assertEqual(code, 200, again)
        self.assertEqual(again["status"], "already_active")

        # 2. llama-server -> docker
        code, res2 = state.switch_to("docker-model")
        self.assertEqual(code, 200, res2)
        self.assertEqual(res2["status"], "switched")
        self.assertEqual(res2["engine"], "docker")
        self.assertTrue(spawned_procs[0].terminated)
        self.assertFalse(llama_driver.is_running(cfg["models"][1]))
        self.assertTrue(docker_running["llama-27b-ctr"])

        # 3. docker -> strata
        code, res3 = state.switch_to("coder")
        self.assertEqual(code, 200, res3)
        self.assertEqual(res3["status"], "switched")
        self.assertEqual(res3["engine"], "strata")
        self.assertFalse(docker_running["llama-27b-ctr"])
        self.assertTrue(any(c[1:3] == ["runtime", "start"] for c in strata_cmds))
        self.assertTrue(any(c[1] == "stop" for c in docker_cmds))

    def test_llama_server_early_exit_fails_fast_with_stderr(self) -> None:
        prober = FakeProber(initial_live_id=None)

        def crashing_popen(cmd: list[str], **_kw: Any) -> FakePopen:
            return FakePopen(cmd, exit_immediately=137, stderr_text="CUDA out of memory")

        driver = ss.LlamaServerDriver(
            llama_server_bin="llama-server",
            prober=prober,
            poll_interval_s=0.05,
            popen_factory=crashing_popen,
            sleep_fn=lambda _s: None,
        )
        entry = {"id": "big-model", "engine": "llama-server", "args": ["-m", "big.gguf"]}
        res = driver.start(entry, endpoint_url="http://127.0.0.1:8080", timeout_s=10.0)
        self.assertFalse(res.ok)
        self.assertIn("137", res.error or "")
        self.assertIn("CUDA out of memory", res.error or "")
        self.assertFalse(driver.is_running(entry))

    def test_llama_server_drains_large_stderr_without_deadlock_while_running(self) -> None:
        """Real subprocess writing >128 KiB to stderr both before and after readiness
        must never block on the 64 KiB OS pipe buffer, and stop() closes the stream."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ready_marker = Path(tmpdir) / "ready"
            drained_marker = Path(tmpdir) / "drained"

            child_code = (
                "import pathlib, sys, time\n"
                "ready_p, drained_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
                "line = ('X' * 127) + '\\n'\n"
                "for _ in range(700): sys.stderr.write(line)\n"  # ~90 KiB before ready
                "sys.stderr.flush()\n"
                "ready_p.write_text('ready')\n"
                "for _ in range(1300): sys.stderr.write(line)\n"  # ~166 KiB after ready
                "sys.stderr.flush()\n"
                "drained_p.write_text('drained')\n"
                "while True: time.sleep(0.05)\n"
            )

            class MarkerProber(ss.EndpointProber):
                def is_ready(self, base_url: str, health_path: str = "/health") -> bool:
                    del base_url, health_path
                    return ready_marker.exists()

            driver = ss.LlamaServerDriver(
                llama_server_bin=sys.executable,
                prober=MarkerProber(timeout_s=1.0),
                poll_interval_s=0.05,
            )
            entry = {
                "id": "chatty-model",
                "engine": "llama-server",
                "command": [
                    sys.executable,
                    "-c",
                    child_code,
                    str(ready_marker),
                    str(drained_marker),
                ],
            }
            try:
                start_res = driver.start(
                    entry,
                    endpoint_url="http://127.0.0.1:8080",
                    timeout_s=10.0,
                )
                self.assertTrue(start_res.ok, start_res.error)
                self.assertTrue(driver.is_running(entry))

                # Wait for post-ready >160 KiB stderr burst to finish without blocking.
                deadline = time.monotonic() + 5.0
                while not drained_marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(
                    drained_marker.exists(),
                    "child deadlocked writing >128 KiB to stderr after readiness",
                )

                with driver._proc_lock:
                    managed = driver._procs.get("chatty-model")
                self.assertIsNotNone(managed)
                assert managed is not None
                proc = managed.proc
                drain = managed.stderr_drain
                self.assertIsNotNone(drain)
                assert drain is not None
                with drain._lock:
                    self.assertLessEqual(len(drain._chunks), ss.STDERR_RING_MAX_LINES)
                    self.assertLessEqual(drain._total_chars, ss.STDERR_RING_MAX_CHARS)

                stop_res = driver.stop(entry, timeout_s=5.0)
                self.assertTrue(stop_res.ok, stop_res.error)
                self.assertFalse(driver.is_running(entry))
                assert proc.stderr is not None
                self.assertTrue(proc.stderr.closed)
            finally:
                driver.stop(entry, timeout_s=5.0)

    def test_llama_server_early_exit_after_large_stderr_reports_tail(self) -> None:
        """Real subprocess writing >128 KiB to stderr before crashing must not
        deadlock and must include the exact stderr tail in the early-exit error."""
        child_code = (
            "import sys\n"
            "for i in range(2000):\n"
            "    sys.stderr.write(f'noise-line-{i:04d}-' + ('Y' * 80) + '\\n')\n"
            "sys.stderr.write('FATAL: OOM_SENTINEL_XYZ_999\\n')\n"
            "sys.stderr.flush()\n"
            "sys.exit(42)\n"
        )
        prober = FakeProber(initial_live_id=None)
        driver = ss.LlamaServerDriver(
            llama_server_bin=sys.executable,
            prober=prober,
            poll_interval_s=0.05,
        )
        entry = {
            "id": "crashy-chatty-model",
            "engine": "llama-server",
            "command": [sys.executable, "-c", child_code],
        }
        res = driver.start(entry, endpoint_url="http://127.0.0.1:8080", timeout_s=10.0)
        self.assertFalse(res.ok)
        self.assertIn("42", res.error or "")
        self.assertIn("FATAL: OOM_SENTINEL_XYZ_999", res.error or "")
        self.assertNotIn("noise-line-0000", res.error or "")
        self.assertFalse(driver.is_running(entry))

    def test_docker_compose_driver_commands(self) -> None:
        prober = FakeProber(initial_live_id=None)
        seen: list[list[str]] = []

        def runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del timeout_s
            seen.append(args)
            if "up" in args:
                prober.ready = True
                prober.up = True
            return ss.CommandResult(returncode=0, output="ok")

        driver = ss.DockerDriver(
            "docker",
            prober=prober,
            poll_interval_s=0.05,
            runner=runner,
            sleep_fn=lambda _s: None,
        )
        entry = {
            "id": "compose-model",
            "engine": "docker",
            "compose_file": "/srv/docker-compose.yml",
            "compose_service": "llama-27b",
        }
        start_res = driver.start(entry, endpoint_url="http://127.0.0.1:8080", timeout_s=10.0)
        self.assertTrue(start_res.ok)
        stop_res = driver.stop(entry, timeout_s=10.0)
        self.assertTrue(stop_res.ok)
        self.assertEqual(
            seen[0],
            ["docker", "compose", "-f", "/srv/docker-compose.yml", "up", "-d", "llama-27b"],
        )
        self.assertEqual(
            seen[1][:5],
            ["docker", "compose", "-f", "/srv/docker-compose.yml", "stop"],
        )


class HttpEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.prober = FakeProber(initial_live_id="model-a")

        def runner(args: list[str], timeout_s: float, **_kw: Any) -> ss.CommandResult:
            del timeout_s
            if args[1:3] == ["runtime", "stop"]:
                self.prober.up = False
                self.prober.live_id = None
                return ss.CommandResult(returncode=0, output="stopped")
            if args[1:3] == ["runtime", "start"]:
                self.prober.up = True
                self.prober.live_id = "model-b"
                return ss.CommandResult(returncode=0, output="started")
            return ss.CommandResult(returncode=1, output="unexpected")

        cfg = {
            "token": "secret-123",
            "models": [
                {"id": "model-a", "profile": "prof-a", "aliases": ["a"]},
                {"id": "model-b", "profile": "prof-b", "aliases": ["b"]},
            ],
        }
        self.state = ss.SwitcherState(
            cfg,
            prober=self.prober,
            drivers={"strata": ss.StrataDriver("strata", runner=runner)},
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ss.make_handler(self.state))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_health_status_auth_and_switch_flow(self) -> None:
        code, health = self._request("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code, status = self._request("GET", "/status")
        self.assertEqual(code, 200)
        self.assertEqual(status["active_model"], "model-a")
        self.assertEqual(status["active_engine"], "strata")

        # Unauthorized without token
        code, _ = self._request(
            "POST",
            "/switch",
            body=json.dumps({"model": "b"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(code, 401)

        # Unknown model -> 404
        code, unknown = self._request(
            "POST",
            "/switch",
            body=json.dumps({"model": "nope"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Switcher-Token": "secret-123",
            },
        )
        self.assertEqual(code, 404)
        self.assertIn("available", unknown)

        # Valid switch -> 200
        code, switched = self._request(
            "POST",
            "/switch",
            body=json.dumps({"model": "b"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Switcher-Token": "secret-123",
            },
        )
        self.assertEqual(code, 200, switched)
        self.assertEqual(switched["status"], "switched")
        self.assertEqual(switched["model"], "model-b")

    def test_switch_rejects_non_dict_json_bodies_with_400(self) -> None:
        headers = {
            "Content-Type": "application/json",
            "X-Switcher-Token": "secret-123",
        }
        for raw_body in (b"[]", b'"model-b"', b"123", b"null"):
            with self.subTest(body=raw_body):
                code, payload = self._request(
                    "POST",
                    "/switch",
                    body=raw_body,
                    headers=headers,
                )
                self.assertEqual(code, 400, payload)
                self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
