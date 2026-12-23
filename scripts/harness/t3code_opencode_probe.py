"""Offline OpenCode wire probe and isolated T3 preparation helpers.

This module never contacts a model service. The upstream must be a loopback fake
server supplied by the caller; managed T3 Codex environments are refused because
they remove OPENAI_BASE_URL.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import urlparse


class ProbeRefused(ValueError):
    """The probe configuration would violate the offline boundary."""


def reject_managed_codex(env: dict[str, str] | None = None) -> None:
    values = os.environ if env is None else env
    managed = values.get("T3_MANAGED_CODEX", "").lower() in {"1", "true", "yes"}
    managed = managed or values.get("T3_AGENT_PROVIDER", "").lower() in {"codex", "managed-codex"}
    if managed:
        raise ProbeRefused("managed T3 Codex is unsupported: it removes OPENAI_BASE_URL")


def validate_upstream(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ProbeRefused("fake upstream must use an http loopback address")
    if not parsed.port:
        raise ProbeRefused("fake upstream URL must include an explicit port")
    return url


def isolated_environment(home: Path, upstream_url: str, *, session_id: str) -> dict[str, str]:
    reject_managed_codex()
    validate_upstream(upstream_url)
    home = home.resolve()
    for name in ("config", "data", "cache", "state"):
        (home / name).mkdir(parents=True, exist_ok=True)
    return {
        "HOME": str(home), "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"), "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_STATE_HOME": str(home / "state"), "OPENAI_BASE_URL": upstream_url,
        "OPENCODE_PROVIDER": "epyc", "OPENCODE_MODEL": "frontdoor",
        "OPENCODE_SESSION_ID": session_id, "OPENCODE_TOOL_MODE": "client",
        "OPENCODE_MEMORY": "off", "OPENCODE_BACKGROUND_COMPACTION": "false",
        "OPENCODE_TELEMETRY": "disabled", "OPENCODE_COMPACTION_OPT_OUT": "explicit",
    }


def provider_config(upstream_url: str, *, session_id: str) -> dict:
    validate_upstream(upstream_url)
    return {
        "provider": {"epyc": {"npm": "@ai-sdk/openai-compatible", "name": "EPYC fake upstream",
                                "options": {"baseURL": upstream_url, "apiKey": "offline-probe"},
                                "models": {"frontdoor": {"name": "fake", "tool_call": True}}}},
        "model": "epyc/frontdoor", "small_model": "epyc/frontdoor",
        "metadata": {"x_tool_mode": "client", "x_memory": "off", "x_session_id": session_id},
        "compaction": {"auto": False, "prune": False}, "telemetry": {"enabled": False},
    }


def prepare_isolated_worktree(repo: Path, destination: Path, ref: str = "HEAD") -> dict[str, str]:
    repo, destination = repo.resolve(), destination.resolve()
    if destination.exists():
        raise ProbeRefused(f"disposable worktree destination already exists: {destination}")
    result = subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(destination), ref],
                            capture_output=True, text=True, check=True)
    return {"repo": str(repo), "worktree": str(destination), "ref": ref, "stdout": result.stdout.strip()}


@dataclass
class FakeUpstream:
    """Local OpenAI-compatible endpoint with scripted responses and request capture."""
    requests: list[dict]
    status: int = 200
    response: dict | None = None
    _server: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    def __enter__(self) -> "FakeUpstream":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                payload["_probe_headers"] = {key.lower(): self.headers.get(key) for key in
                                             ("x_tool_mode", "x_memory", "x_session_id")}
                owner.requests.append(payload)
                body = json.dumps(owner.response or {"id": "fake", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                 "finish_reason": "stop"}]}).encode()
                self.send_response(owner.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("fake upstream is not running")
        return f"http://127.0.0.1:{self._server.server_port}/v1/chat/completions"

    def __exit__(self, *_):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=2)


def send_probe_request(url: str, body: dict, *, session_id: str) -> dict:
    validate_upstream(url)
    headers = {"Content-Type": "application/json", "x_tool_mode": "client", "x_memory": "off",
               "x_session_id": session_id, "x_compaction_opt_out": "explicit"}
    request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=5) as response:
            return {"status": response.status, "body": json.loads(response.read()), "cancelled": False}
    except HTTPError as exc:
        return {"status": exc.code, "body": json.loads(exc.read()), "cancelled": False}

