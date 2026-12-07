#!/usr/bin/env python3
"""Host-side Strata model switcher daemon for llama-gate.

Listens on HTTP (default 127.0.0.1:8089, configurable via config or env) so
a containerized llama-gate proxy can trigger clean Strata runtime profile swaps
without needing host root or Docker socket access.
"""

from __future__ import annotations

import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(
    os.environ.get(
        "STRATA_SWITCHER_CONFIG",
        str(Path.home() / ".config/strata-switcher/config.json"),
    )
)


class SwitcherState:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.switching = False
        self.switching_to: str | None = None
        self.last_switch_at: float = 0.0
        self.last_error: str | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "switching": self.switching,
                "switching_to": self.switching_to,
                "last_switch_at": self.last_switch_at,
                "last_error": self.last_error,
            }

    def resolve_model(self, requested: str) -> dict[str, Any] | None:
        key = requested.strip().lower()
        for entry in self.cfg.get("models", []):
            if entry["id"].lower() == key:
                return entry
            for alias in entry.get("aliases", []):
                if alias.lower() == key:
                    return entry
        return None

    def _strata_url(self) -> str:
        return str(
            self.cfg.get("strata_url")
            or os.environ.get("STRATA_URL", "http://127.0.0.1:8080")
        ).rstrip("/")

    def _strata_endpoint_up(self) -> bool:
        url = self._strata_url()
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=3) as resp:
                return resp.status < 500
        except Exception:
            return False

    def probe_live_model_id(self) -> str | None:
        url = self._strata_url()
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if items:
                return str(items[0].get("id") or "")
        except Exception:
            return None
        return None

    def active_entry(self) -> dict[str, Any] | None:
        live_id = self.probe_live_model_id()
        if not live_id:
            return None
        return self.resolve_model(live_id)

    def switch_to(self, requested: str) -> tuple[int, dict[str, Any]]:
        target = self.resolve_model(requested)
        if target is None:
            return 404, {
                "error": f"unknown model '{requested}'",
                "available": [m["id"] for m in self.cfg.get("models", [])],
            }

        with self.lock:
            current = self.active_entry()
            if current and current["profile"] == target["profile"]:
                return 200, {
                    "status": "already_active",
                    "model": target["id"],
                    "profile": target["profile"],
                }

            with self._state_lock:
                self.switching = True
                self.switching_to = target["id"]
                self.last_error = None
            t0 = time.monotonic()
            strata_bin = str(
                self.cfg.get("strata_bin")
                or shutil.which("strata")
                or (Path.home() / ".local/bin/strata")
            )
            try:
                # Stop all other configured profiles cleanly before starting target.
                for entry in self.cfg.get("models", []):
                    if entry["profile"] == target["profile"]:
                        continue
                    try:
                        stop_proc = subprocess.run(
                            [strata_bin, "runtime", "stop", "--profile", entry["profile"]],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        stop_rc = stop_proc.returncode
                        stop_tail = (stop_proc.stdout or "")[-500:]
                    except subprocess.TimeoutExpired:
                        stop_rc = -1
                        stop_tail = "timed out after 60s"
                    if stop_rc != 0 and self._strata_endpoint_up():
                        elapsed = round(time.monotonic() - t0, 2)
                        err = (
                            f"strata runtime stop --profile {entry['profile']} "
                            f"exited {stop_rc} while /v1/models is still up: {stop_tail}"
                        )
                        with self._state_lock:
                            self.last_error = err
                        return 502, {
                            "status": "failed",
                            "model": target["id"],
                            "profile": target["profile"],
                            "elapsed_s": elapsed,
                            "error": err,
                        }

                proc = subprocess.run(
                    [
                        strata_bin,
                        "runtime",
                        "start",
                        "--profile",
                        target["profile"],
                        "--wait",
                        "180",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=210,
                    check=False,
                )
                elapsed = round(time.monotonic() - t0, 2)
                if proc.returncode != 0:
                    tail = (proc.stdout or "")[-500:]
                    err = f"strata runtime start exited {proc.returncode}: {tail}"
                    with self._state_lock:
                        self.last_error = err
                    return 502, {
                        "status": "failed",
                        "model": target["id"],
                        "profile": target["profile"],
                        "elapsed_s": elapsed,
                        "error": err,
                    }

                with self._state_lock:
                    self.last_switch_at = time.time()
                return 200, {
                    "status": "switched",
                    "model": target["id"],
                    "profile": target["profile"],
                    "live_id": self.probe_live_model_id(),
                    "elapsed_s": elapsed,
                }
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
    expected_token = str(state.cfg.get("token") or "")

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
                active = state.resolve_model(live_id) if live_id else None
                snap = state.snapshot()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "active_model": active["id"] if active else None,
                        "active_profile": active["profile"] if active else None,
                        "live_model_id": live_id,
                        "switching": snap["switching"],
                        "switching_to": snap["switching_to"],
                        "last_error": snap["last_error"],
                        "models": [
                            {
                                "id": m["id"],
                                "aliases": m.get("aliases", []),
                                "profile": m["profile"],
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
