#!/usr/bin/env python3
"""Host-side multi-engine model switcher daemon for llama-gate.

Listens on HTTP (default 127.0.0.1:8089, configurable via config or env) so
a containerized llama-gate proxy can trigger clean model swaps across
heterogeneous engines (`strata`, `llama-server`, `docker`) without needing host
root or Docker socket access.
"""

from __future__ import annotations

import abc
import collections
import dataclasses
import hmac
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

CONFIG_PATH = Path(
    os.environ.get(
        "STRATA_SWITCHER_CONFIG",
        str(Path.home() / ".config/strata-switcher/config.json"),
    )
)

# Default timeouts aligned with llama-gate's 210s default POST /switch timeout:
# stopping the active engine (<=30s) + starting/warming target (<=150s) <= 180s.
DEFAULT_STOP_TIMEOUT_S = 30.0
DEFAULT_START_TIMEOUT_S = 150.0
DEFAULT_PROBE_TIMEOUT_S = 3.0
DEFAULT_POLL_INTERVAL_S = 0.5
SUPPORTED_ENGINES = ("strata", "llama-server", "docker")

STDERR_RING_MAX_LINES = 200
STDERR_RING_MAX_CHARS = 16384
STDERR_READ_CHUNK_CHARS = 4096

MODEL_FILE_SUFFIXES = (".gguf", ".bin", ".safetensors")


@dataclasses.dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str
    timed_out: bool = False


@dataclasses.dataclass(frozen=True)
class DriverActionResult:
    ok: bool
    error: str | None = None
    already_stopped: bool = False


def normalize_model_variants(raw: str) -> set[str]:
    """Produces normalized matching keys for a model identifier or file path.

    Handles path prefixes (`/models/Foo-Q4.gguf`), file extensions (`.gguf`),
    quant/tag suffixes (`org/model:q4`), and casing differences so `/v1/models`
    IDs reported by Strata, llama-server, and Docker engines resolve reliably.
    """
    cleaned = raw.strip().lower()
    if not cleaned:
        return set()

    variants: set[str] = {cleaned}
    # Normalize Windows-style separators just in case.
    slash_norm = cleaned.replace("\\", "/")
    variants.add(slash_norm)

    base = slash_norm.rsplit("/", 1)[-1]
    if base:
        variants.add(base)

    expanded: set[str] = set()
    for item in list(variants):
        for suffix in MODEL_FILE_SUFFIXES:
            if item.endswith(suffix) and len(item) > len(suffix):
                expanded.add(item[: -len(suffix)])
        if ":" in item:
            head = item.split(":", 1)[0]
            if head:
                expanded.add(head)
    variants.update(expanded)

    # Also strip file suffixes after splitting `:tag` if both were present.
    for item in list(variants):
        if "/" in item:
            tail = item.rsplit("/", 1)[-1]
            if tail:
                variants.add(tail)
    return {v for v in variants if v}


def run_command(
    args: list[str],
    timeout_s: float,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> CommandResult:
    """Runs a subprocess synchronously and captures combined stdout/stderr."""
    merged_env: dict[str, str] | None = None
    if env:
        merged_env = os.environ.copy()
        merged_env.update({k: str(v) for k, v in env.items()})
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
            env=merged_env,
            cwd=cwd,
        )
        return CommandResult(
            returncode=proc.returncode,
            output=(proc.stdout or "")[-1000:],
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = ""
        if isinstance(exc.stdout, bytes):
            out = exc.stdout.decode("utf-8", errors="replace")
        elif isinstance(exc.stdout, str):
            out = exc.stdout
        return CommandResult(
            returncode=-1,
            output=f"timed out after {timeout_s:.1f}s: {out[-500:]}".strip(),
            timed_out=True,
        )
    except OSError as exc:
        return CommandResult(returncode=-1, output=str(exc), timed_out=False)


class EndpointProber:
    """HTTP prober for `/health` and `/v1/models` on the active inference engine."""

    def __init__(self, timeout_s: float = DEFAULT_PROBE_TIMEOUT_S) -> None:
        self.timeout_s = max(0.5, float(timeout_s))

    def probe_models(self, base_url: str) -> tuple[bool, str | None]:
        """Returns `(endpoint_up, first_model_id)` from `GET /v1/models`."""
        url = f"{base_url.rstrip('/')}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                up = resp.status < 500
                body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            items = data.get("data") or []
            if items and isinstance(items, list):
                first = items[0]
                if isinstance(first, dict):
                    model_id = str(first.get("id") or "").strip()
                    return up, (model_id or None)
            return up, None
        except urllib.error.HTTPError as exc:
            # 4xx means an HTTP server is still bound & responding; 5xx means unhealthy/down.
            return exc.code < 500, None
        except Exception:
            return False, None

    def is_ready(self, base_url: str, health_path: str = "/health") -> bool:
        """Returns True when the engine reports ready on `health_path` or `/v1/models`."""
        root = base_url.rstrip("/")
        path = health_path if health_path.startswith("/") else f"/{health_path}"
        try:
            with urllib.request.urlopen(f"{root}{path}", timeout=self.timeout_s) as resp:
                if 200 <= resp.status < 300:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                up, _ = self.probe_models(root)
                return up
            return False
        except Exception:
            return False
        return False


class EngineDriver(abc.ABC):
    """Pluggable lifecycle driver for one inference engine kind."""

    name: str = ""

    @abc.abstractmethod
    def is_running(self, entry: dict[str, Any]) -> bool:
        """Best-effort check whether this entry's process/container is currently running."""

    @abc.abstractmethod
    def stop(self, entry: dict[str, Any], timeout_s: float) -> DriverActionResult:
        """Stops this entry cleanly within `timeout_s`."""

    @abc.abstractmethod
    def start(
        self,
        entry: dict[str, Any],
        endpoint_url: str,
        timeout_s: float,
    ) -> DriverActionResult:
        """Starts this entry and waits until it is ready within `timeout_s`."""


class StrataDriver(EngineDriver):
    """Driver for Strata runtime profiles (`strata runtime stop/start`)."""

    name = "strata"

    def __init__(
        self,
        strata_bin: str,
        runner: Callable[..., CommandResult] = run_command,
    ) -> None:
        self.strata_bin = strata_bin
        self.runner = runner

    def _profile(self, entry: dict[str, Any]) -> str:
        profile = str(entry.get("profile") or "").strip()
        if not profile:
            raise ValueError(f"strata model '{entry.get('id')}' is missing 'profile'")
        return profile

    def is_running(self, entry: dict[str, Any]) -> bool:
        # Strata runtime liveness is determined via `/v1/models` active entry matching.
        return False

    def stop(self, entry: dict[str, Any], timeout_s: float) -> DriverActionResult:
        profile = self._profile(entry)
        res = self.runner(
            [self.strata_bin, "runtime", "stop", "--profile", profile],
            timeout_s=timeout_s,
        )
        if res.returncode == 0:
            return DriverActionResult(ok=True)
        lowered = res.output.lower()
        already_stopped = (
            "not running" in lowered
            or "already stopped" in lowered
            or "no such" in lowered
        )
        return DriverActionResult(
            ok=False,
            already_stopped=already_stopped,
            error=(
                f"strata runtime stop --profile {profile} exited {res.returncode}: "
                f"{res.output[-500:]}"
            ),
        )

    def start(
        self,
        entry: dict[str, Any],
        endpoint_url: str,
        timeout_s: float,
    ) -> DriverActionResult:
        del endpoint_url
        profile = self._profile(entry)
        # Keep strata's internal `--wait` safely below the subprocess timeout so
        # strata can report a clean error before subprocess.run kills it.
        default_wait = max(10, int(timeout_s) - 10)
        wait_s = int(entry.get("wait_s") or default_wait)
        wait_s = max(1, min(wait_s, max(1, int(timeout_s) - 1)))
        res = self.runner(
            [
                self.strata_bin,
                "runtime",
                "start",
                "--profile",
                profile,
                "--wait",
                str(wait_s),
            ],
            timeout_s=timeout_s,
        )
        if res.returncode != 0:
            return DriverActionResult(
                ok=False,
                error=(
                    f"strata runtime start --profile {profile} exited {res.returncode}: "
                    f"{res.output[-500:]}"
                ),
            )
        return DriverActionResult(ok=True)


class _StderrDrain:
    """Continuously drains a child's stderr pipe into a bounded ring buffer."""

    def __init__(
        self,
        stream: Any,
        max_lines: int = STDERR_RING_MAX_LINES,
        max_chars: int = STDERR_RING_MAX_CHARS,
    ) -> None:
        self._stream = stream
        self._max_chars = max(1, int(max_chars))
        self._lock = threading.Lock()
        self._chunks: collections.deque[str] = collections.deque(maxlen=max(1, int(max_lines)))
        self._total_chars = 0
        self._thread = threading.Thread(
            target=self._drain_loop,
            name="llama-server-stderr-drain",
            daemon=True,
        )
        self._thread.start()

    def _append(self, chunk: str) -> None:
        if len(chunk) > self._max_chars:
            chunk = chunk[-self._max_chars :]
        with self._lock:
            if self._chunks.maxlen is not None and len(self._chunks) == self._chunks.maxlen:
                dropped = self._chunks.popleft()
                self._total_chars -= len(dropped)
            self._chunks.append(chunk)
            self._total_chars += len(chunk)
            while self._total_chars > self._max_chars and len(self._chunks) > 1:
                dropped = self._chunks.popleft()
                self._total_chars -= len(dropped)

    def _drain_loop(self) -> None:
        stream = self._stream
        try:
            while True:
                chunk = stream.readline(STDERR_READ_CHUNK_CHARS)
                if not chunk:
                    break
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8", errors="replace")
                self._append(chunk)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def join(self, timeout_s: float = 2.0) -> None:
        self._thread.join(timeout=timeout_s)

    def tail(self, max_chars: int = 500) -> str:
        with self._lock:
            combined = "".join(self._chunks)
        return combined[-max_chars:] if max_chars > 0 else ""


@dataclasses.dataclass
class _ManagedProcess:
    proc: subprocess.Popen[Any]
    stderr_drain: _StderrDrain | None = None


class LlamaServerDriver(EngineDriver):
    """Driver supervising a host `llama-server` subprocess directly."""

    name = "llama-server"

    def __init__(
        self,
        llama_server_bin: str,
        prober: EndpointProber,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        popen_factory: Callable[..., subprocess.Popen[Any]] = subprocess.Popen,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.llama_server_bin = llama_server_bin
        self.prober = prober
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.popen_factory = popen_factory
        self.sleep_fn = sleep_fn
        self._proc_lock = threading.Lock()
        self._procs: dict[str, _ManagedProcess] = {}

    def _build_command(self, entry: dict[str, Any]) -> list[str]:
        if entry.get("command"):
            cmd = [str(part) for part in entry["command"]]
            if not cmd:
                raise ValueError(f"llama-server model '{entry.get('id')}' has empty 'command'")
            return cmd
        binary = str(entry.get("binary") or self.llama_server_bin)
        raw_args = entry.get("args")
        if not isinstance(raw_args, list) or not raw_args:
            raise ValueError(
                f"llama-server model '{entry.get('id')}' requires 'command' or non-empty 'args'"
            )
        return [binary, *[str(arg) for arg in raw_args]]

    def is_running(self, entry: dict[str, Any]) -> bool:
        model_id = str(entry["id"])
        with self._proc_lock:
            managed = self._procs.get(model_id)
            if managed is None:
                return False
            if managed.proc.poll() is None:
                return True
            self._procs.pop(model_id, None)
            return False

    def stop(self, entry: dict[str, Any], timeout_s: float) -> DriverActionResult:
        model_id = str(entry["id"])
        with self._proc_lock:
            managed = self._procs.pop(model_id, None)
        if managed is None:
            return DriverActionResult(ok=True, already_stopped=True)

        proc = managed.proc
        drain = managed.stderr_drain
        if proc.poll() is not None:
            if drain is not None:
                drain.join(timeout_s=1.0)
            return DriverActionResult(ok=True, already_stopped=True)

        try:
            self._signal_process(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=max(1.0, timeout_s))
            except subprocess.TimeoutExpired:
                self._signal_process(proc, signal.SIGKILL)
                proc.wait(timeout=5.0)
            if drain is not None:
                drain.join(timeout_s=1.0)
            return DriverActionResult(ok=True)
        except Exception as exc:
            return DriverActionResult(
                ok=False,
                error=f"failed to stop llama-server for '{model_id}': {exc}",
            )

    @staticmethod
    def _signal_process(proc: subprocess.Popen[Any], sig: signal.Signals) -> None:
        if os.name == "posix" and hasattr(os, "killpg"):
            try:
                os.killpg(proc.pid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.terminate()

    def start(
        self,
        entry: dict[str, Any],
        endpoint_url: str,
        timeout_s: float,
    ) -> DriverActionResult:
        model_id = str(entry["id"])
        cmd = self._build_command(entry)
        merged_env: dict[str, str] | None = None
        if entry.get("env"):
            merged_env = os.environ.copy()
            merged_env.update({str(k): str(v) for k, v in entry["env"].items()})
        cwd = str(entry["cwd"]) if entry.get("cwd") else None

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "text": True,
            "errors": "replace",
            "env": merged_env,
            "cwd": cwd,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True

        try:
            proc = self.popen_factory(cmd, **popen_kwargs)
        except OSError as exc:
            return DriverActionResult(
                ok=False,
                error=f"failed to spawn llama-server for '{model_id}': {exc}",
            )

        stderr_drain = _StderrDrain(proc.stderr) if proc.stderr is not None else None
        managed = _ManagedProcess(proc=proc, stderr_drain=stderr_drain)
        with self._proc_lock:
            self._procs[model_id] = managed

        health_path = str(entry.get("health_path") or "/health")
        deadline = time.monotonic() + max(1.0, timeout_s)
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                with self._proc_lock:
                    if self._procs.get(model_id) is managed:
                        self._procs.pop(model_id, None)
                stderr_tail = ""
                if stderr_drain is not None:
                    stderr_drain.join(timeout_s=2.0)
                    stderr_tail = stderr_drain.tail(500)
                return DriverActionResult(
                    ok=False,
                    error=(
                        f"llama-server for '{model_id}' exited early with code {rc}: "
                        f"{stderr_tail}"
                    ).strip(),
                )
            if self.prober.is_ready(endpoint_url, health_path=health_path):
                return DriverActionResult(ok=True)
            self.sleep_fn(self.poll_interval_s)

        # Timed out waiting for readiness: terminate the stuck child so VRAM is freed.
        self.stop(entry, timeout_s=10.0)
        return DriverActionResult(
            ok=False,
            error=f"llama-server for '{model_id}' did not become ready within {timeout_s:.1f}s",
        )


class DockerDriver(EngineDriver):
    """Driver managing a Docker container or Docker Compose service."""

    name = "docker"

    def __init__(
        self,
        docker_bin: str,
        prober: EndpointProber,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        runner: Callable[..., CommandResult] = run_command,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.docker_bin = docker_bin
        self.prober = prober
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.runner = runner
        self.sleep_fn = sleep_fn

    def _container(self, entry: dict[str, Any]) -> str:
        container = str(entry.get("container") or entry.get("compose_service") or "").strip()
        if not container:
            raise ValueError(
                f"docker model '{entry.get('id')}' requires 'container' or 'compose_service'"
            )
        return container

    def is_running(self, entry: dict[str, Any]) -> bool:
        container = str(entry.get("container") or "").strip()
        if not container:
            return False
        res = self.runner(
            [self.docker_bin, "inspect", "-f", "{{.State.Running}}", container],
            timeout_s=5.0,
        )
        return res.returncode == 0 and res.output.strip().lower() == "true"

    def stop(self, entry: dict[str, Any], timeout_s: float) -> DriverActionResult:
        grace_s = max(1, min(int(entry.get("stop_grace_s") or 15), max(1, int(timeout_s) - 2)))
        compose_file = entry.get("compose_file")
        compose_service = entry.get("compose_service")
        if compose_file and compose_service:
            cmd = [
                self.docker_bin,
                "compose",
                "-f",
                str(compose_file),
                "stop",
                "-t",
                str(grace_s),
                str(compose_service),
            ]
            label = f"compose service {compose_service}"
        else:
            container = self._container(entry)
            cmd = [self.docker_bin, "stop", "-t", str(grace_s), container]
            label = f"container {container}"

        res = self.runner(cmd, timeout_s=timeout_s)
        if res.returncode == 0:
            return DriverActionResult(ok=True)
        lowered = res.output.lower()
        already_stopped = "is not running" in lowered or "no such container" in lowered
        return DriverActionResult(
            ok=False,
            already_stopped=already_stopped,
            error=f"docker stop {label} exited {res.returncode}: {res.output[-500:]}",
        )

    def start(
        self,
        entry: dict[str, Any],
        endpoint_url: str,
        timeout_s: float,
    ) -> DriverActionResult:
        compose_file = entry.get("compose_file")
        compose_service = entry.get("compose_service")
        if compose_file and compose_service:
            cmd = [
                self.docker_bin,
                "compose",
                "-f",
                str(compose_file),
                "up",
                "-d",
                str(compose_service),
            ]
            label = f"compose service {compose_service}"
        else:
            container = self._container(entry)
            cmd = [self.docker_bin, "start", container]
            label = f"container {container}"

        started_at = time.monotonic()
        res = self.runner(cmd, timeout_s=min(timeout_s, 60.0))
        if res.returncode != 0:
            return DriverActionResult(
                ok=False,
                error=f"docker start {label} exited {res.returncode}: {res.output[-500:]}",
            )

        health_path = str(entry.get("health_path") or "/health")
        deadline = started_at + max(1.0, timeout_s)
        while time.monotonic() < deadline:
            if self.prober.is_ready(endpoint_url, health_path=health_path):
                return DriverActionResult(ok=True)
            self.sleep_fn(self.poll_interval_s)

        return DriverActionResult(
            ok=False,
            error=f"docker {label} started but did not become ready within {timeout_s:.1f}s",
        )


def model_engine(entry: dict[str, Any]) -> str:
    """Returns the engine name for a model entry (defaults to `strata`)."""
    engine = str(entry.get("engine") or "strata").strip().lower()
    if engine == "llama_server":
        return "llama-server"
    return engine


class SwitcherState:
    """Thread-safe coordinator managing multi-engine model swaps."""

    def __init__(
        self,
        cfg: dict[str, Any],
        prober: EndpointProber | None = None,
        drivers: dict[str, EngineDriver] | None = None,
    ) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.switching = False
        self.switching_to: str | None = None
        self.last_switch_at: float = 0.0
        self.last_error: str | None = None
        self.active_model_id: str | None = None

        probe_timeout = float(cfg.get("probe_timeout_s") or DEFAULT_PROBE_TIMEOUT_S)
        poll_interval = float(cfg.get("poll_interval_s") or DEFAULT_POLL_INTERVAL_S)
        self.stop_timeout_s = float(cfg.get("stop_timeout_s") or DEFAULT_STOP_TIMEOUT_S)
        self.start_timeout_s = float(cfg.get("start_timeout_s") or DEFAULT_START_TIMEOUT_S)
        self.prober = prober or EndpointProber(timeout_s=probe_timeout)

        if drivers is not None:
            self.drivers = dict(drivers)
        else:
            strata_bin = str(
                cfg.get("strata_bin")
                or shutil.which("strata")
                or (Path.home() / ".local/bin/strata")
            )
            llama_server_bin = str(
                cfg.get("llama_server_bin")
                or shutil.which("llama-server")
                or "llama-server"
            )
            docker_bin = str(cfg.get("docker_bin") or shutil.which("docker") or "docker")
            self.drivers = {
                "strata": StrataDriver(strata_bin=strata_bin),
                "llama-server": LlamaServerDriver(
                    llama_server_bin=llama_server_bin,
                    prober=self.prober,
                    poll_interval_s=poll_interval,
                ),
                "docker": DockerDriver(
                    docker_bin=docker_bin,
                    prober=self.prober,
                    poll_interval_s=poll_interval,
                ),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "switching": self.switching,
                "switching_to": self.switching_to,
                "last_switch_at": self.last_switch_at,
                "last_error": self.last_error,
            }

    def _default_endpoint_url(self) -> str:
        return str(
            self.cfg.get("endpoint_url")
            or self.cfg.get("strata_url")
            or os.environ.get("STRATA_URL", "http://127.0.0.1:8080")
        ).rstrip("/")

    def _entry_endpoint_url(self, entry: dict[str, Any] | None = None) -> str:
        if entry and entry.get("endpoint_url"):
            return str(entry["endpoint_url"]).rstrip("/")
        return self._default_endpoint_url()

    def _driver_for(self, entry: dict[str, Any]) -> EngineDriver:
        engine = model_engine(entry)
        driver = self.drivers.get(engine)
        if driver is None:
            raise ValueError(
                f"unsupported engine '{engine}' for model '{entry.get('id')}' "
                f"(supported: {', '.join(sorted(self.drivers))})"
            )
        return driver

    def resolve_model(self, requested: str) -> dict[str, Any] | None:
        key = requested.strip().lower()
        if not key:
            return None

        models = self.cfg.get("models", [])
        # Pass 1: exact case-insensitive match on id, aliases, or explicit live_id/match_ids.
        for entry in models:
            if str(entry["id"]).strip().lower() == key:
                return entry
            for alias in entry.get("aliases", []):
                if str(alias).strip().lower() == key:
                    return entry
            for extra in self._extra_match_ids(entry):
                if extra.strip().lower() == key:
                    return entry

        # Pass 2: normalized `/v1/models` matching (strips paths, `.gguf`, `:tag`, etc.).
        req_variants = normalize_model_variants(requested)
        if not req_variants:
            return None
        for entry in models:
            candidates: set[str] = set()
            candidates.update(normalize_model_variants(str(entry["id"])))
            for alias in entry.get("aliases", []):
                candidates.update(normalize_model_variants(str(alias)))
            for extra in self._extra_match_ids(entry):
                candidates.update(normalize_model_variants(extra))
            if req_variants & candidates:
                return entry
        return None

    @staticmethod
    def _extra_match_ids(entry: dict[str, Any]) -> list[str]:
        extras: list[str] = []
        if entry.get("live_id"):
            extras.append(str(entry["live_id"]))
        for item in entry.get("match_ids", []):
            extras.append(str(item))
        return extras

    def _endpoint_up(self, entry: dict[str, Any] | None = None) -> bool:
        up, _ = self.prober.probe_models(self._entry_endpoint_url(entry))
        return up

    def probe_live_model_id(self, entry: dict[str, Any] | None = None) -> str | None:
        _, live_id = self.prober.probe_models(self._entry_endpoint_url(entry))
        return live_id

    def active_entry(self) -> dict[str, Any] | None:
        live_id = self.probe_live_model_id()
        if live_id:
            matched = self.resolve_model(live_id)
            if matched is not None:
                return matched
        # Fallback: check whether any driver is actively supervising a known entry.
        for entry in self.cfg.get("models", []):
            try:
                driver = self._driver_for(entry)
            except ValueError:
                continue
            if driver.is_running(entry):
                return entry
        return None

    def _same_entry(self, left: dict[str, Any], right: dict[str, Any]) -> bool:
        if str(left["id"]).lower() == str(right["id"]).lower():
            return True
        if model_engine(left) == "strata" and model_engine(right) == "strata":
            return left.get("profile") and left.get("profile") == right.get("profile")
        return False

    def _stop_active_engines(self, target: dict[str, Any]) -> DriverActionResult:
        """Stops only the currently active/running non-target engine(s).

        Fixes the 3+ model bug where stopping an already-stopped non-active
        profile returned non-zero while the real active profile was still up.
        """
        models = self.cfg.get("models", [])
        target_endpoint = self._entry_endpoint_url(target)

        # Build prioritized list of running/active entries to stop.
        ordered_active: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        current = self.active_entry()
        if current is not None and not self._same_entry(current, target):
            ordered_active.append(current)
            seen_ids.add(str(current["id"]).lower())

        # Include last-known switched model if tracked and still not in list.
        if self.active_model_id:
            remembered = self.resolve_model(self.active_model_id)
            if (
                remembered is not None
                and not self._same_entry(remembered, target)
                and str(remembered["id"]).lower() not in seen_ids
            ):
                ordered_active.append(remembered)
                seen_ids.add(str(remembered["id"]).lower())

        # Include any other entry whose driver reports it is actively running.
        for entry in models:
            if self._same_entry(entry, target):
                continue
            key = str(entry["id"]).lower()
            if key in seen_ids:
                continue
            try:
                driver = self._driver_for(entry)
            except ValueError:
                continue
            if driver.is_running(entry):
                ordered_active.append(entry)
                seen_ids.add(key)

        errors: list[str] = []
        for entry in ordered_active:
            driver = self._driver_for(entry)
            res = driver.stop(entry, timeout_s=self.stop_timeout_s)
            if not res.ok and not res.already_stopped and res.error:
                errors.append(res.error)

        # If the target's endpoint is still responding (e.g. an untracked profile
        # was already running before the switcher started and `/v1/models` didn't
        # match a known entry), sweep remaining non-target entries tolerating
        # already-stopped failures and only check endpoint status AFTER the sweep.
        if self._endpoint_up(target):
            for entry in models:
                if self._same_entry(entry, target):
                    continue
                key = str(entry["id"]).lower()
                if key in seen_ids:
                    continue
                try:
                    driver = self._driver_for(entry)
                except ValueError:
                    continue
                res = driver.stop(entry, timeout_s=self.stop_timeout_s)
                if not res.ok and not res.already_stopped and res.error:
                    errors.append(res.error)

        if self._endpoint_up(target):
            detail = "; ".join(errors) if errors else f"{target_endpoint}/v1/models is still up"
            return DriverActionResult(
                ok=False,
                error=f"failed to stop active engine before starting '{target['id']}': {detail}",
            )
        return DriverActionResult(ok=True)

    def switch_to(self, requested: str) -> tuple[int, dict[str, Any]]:
        target = self.resolve_model(requested)
        if target is None:
            return 404, {
                "error": f"unknown model '{requested}'",
                "available": [m["id"] for m in self.cfg.get("models", [])],
            }

        try:
            target_driver = self._driver_for(target)
        except ValueError as exc:
            return 500, {"status": "error", "error": str(exc)}

        target_engine = model_engine(target)
        with self.lock:
            current = self.active_entry()
            if current is not None and self._same_entry(current, target):
                payload: dict[str, Any] = {
                    "status": "already_active",
                    "model": target["id"],
                    "engine": target_engine,
                    "live_id": self.probe_live_model_id(target),
                }
                if target.get("profile"):
                    payload["profile"] = target["profile"]
                return 200, payload

            with self._state_lock:
                self.switching = True
                self.switching_to = target["id"]
                self.last_error = None
            t0 = time.monotonic()
            try:
                stop_res = self._stop_active_engines(target)
                if not stop_res.ok:
                    elapsed = round(time.monotonic() - t0, 2)
                    err = stop_res.error or "failed to stop active engine"
                    with self._state_lock:
                        self.last_error = err
                    fail_payload: dict[str, Any] = {
                        "status": "failed",
                        "model": target["id"],
                        "engine": target_engine,
                        "elapsed_s": elapsed,
                        "error": err,
                    }
                    if target.get("profile"):
                        fail_payload["profile"] = target["profile"]
                    return 502, fail_payload

                start_res = target_driver.start(
                    target,
                    endpoint_url=self._entry_endpoint_url(target),
                    timeout_s=self.start_timeout_s,
                )
                elapsed = round(time.monotonic() - t0, 2)
                if not start_res.ok:
                    err = start_res.error or f"failed to start '{target['id']}'"
                    with self._state_lock:
                        self.last_error = err
                    fail_payload = {
                        "status": "failed",
                        "model": target["id"],
                        "engine": target_engine,
                        "elapsed_s": elapsed,
                        "error": err,
                    }
                    if target.get("profile"):
                        fail_payload["profile"] = target["profile"]
                    return 502, fail_payload

                self.active_model_id = str(target["id"])
                with self._state_lock:
                    self.last_switch_at = time.time()
                ok_payload: dict[str, Any] = {
                    "status": "switched",
                    "model": target["id"],
                    "engine": target_engine,
                    "live_id": self.probe_live_model_id(target),
                    "elapsed_s": elapsed,
                }
                if target.get("profile"):
                    ok_payload["profile"] = target["profile"]
                return 200, ok_payload
            except Exception as exc:
                err = str(exc)
                with self._state_lock:
                    self.last_error = err
                return 500, {"status": "error", "error": err}
            finally:
                with self._state_lock:
                    self.switching = False
                    self.switching_to = None


def make_handler(state: SwitcherState):
    expected_token = str(
        state.cfg.get("token") or os.environ.get("STRATA_SWITCHER_TOKEN") or ""
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[strata-switcher] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            got = self.headers.get("X-Switcher-Token", "")
            return hmac.compare_digest(got, expected_token)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/status":
                live_id = state.probe_live_model_id()
                active = state.resolve_model(live_id) if live_id else state.active_entry()
                snap = state.snapshot()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "active_model": active["id"] if active else None,
                        "active_engine": model_engine(active) if active else None,
                        "active_profile": active.get("profile") if active else None,
                        "live_model_id": live_id,
                        "switching": snap["switching"],
                        "switching_to": snap["switching_to"],
                        "last_error": snap["last_error"],
                        "models": [
                            {
                                "id": m["id"],
                                "aliases": m.get("aliases", []),
                                "engine": model_engine(m),
                                **({"profile": m["profile"]} if m.get("profile") else {}),
                            }
                            for m in state.cfg.get("models", [])
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/switch":
                self._send_json(404, {"error": "not found"})
                return
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or raw_len.strip() == "":
                length = 0
            else:
                try:
                    length = int(raw_len.strip())
                except ValueError:
                    self._send_json(400, {"error": "invalid Content-Length"})
                    return
                if length < 0 or length > 65536:
                    self._send_json(400, {"error": "invalid Content-Length"})
                    return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "json body must be an object"})
                return
            model = str(body.get("model") or "").strip()
            if not model:
                self._send_json(400, {"error": "missing 'model' field"})
                return
            code, payload = state.switch_to(model)
            self._send_json(code, payload)

    return Handler


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    state = SwitcherState(cfg)
    host = str(cfg.get("listen") or os.environ.get("STRATA_SWITCHER_HOST", "127.0.0.1"))
    port = int(cfg.get("port") or os.environ.get("STRATA_SWITCHER_PORT", 8089))
    server = ThreadingHTTPServer((host, port), make_handler(state))
    sys.stderr.write(f"[strata-switcher] listening on http://{host}:{port}\n")
    sys.stderr.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
