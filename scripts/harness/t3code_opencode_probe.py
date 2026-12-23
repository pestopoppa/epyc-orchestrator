"""Offline OpenCode wire probe and isolated T3 preparation helpers.

This module never contacts a model service. The upstream must be a loopback fake
server supplied by the caller; managed T3 Codex environments are refused because
they remove OPENAI_BASE_URL.
"""
from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import urlparse

from src.reviewer.t3code_evidence_boundary import AuditRecord, authorize_action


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


def send_probe_request(url: str, body: dict, *, session_id: str,
                       audit_persist: Callable[[AuditRecord], None] | None = None,
                       server_approval: str = "pending") -> dict:
    validate_upstream(url)
    authorize_dispatch(session_id, {"op": "probe_request", "url": url}, audit_persist,
                       server_approval=server_approval)
    body = {**body, "x_tool_mode": "client", "x_memory": "off", "x_session_id": session_id}
    headers = {"Content-Type": "application/json", "x_tool_mode": "client", "x_memory": "off",
               "x_session_id": session_id, "x_compaction_opt_out": "explicit"}
    request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=5) as response:
            return {"status": response.status, "body": json.loads(response.read()), "cancelled": False}
    except HTTPError as exc:
        return {"status": exc.code, "body": json.loads(exc.read()), "cancelled": False}


# ---- fail-closed evidence wire -------------------------------------------------------------

def authorize_dispatch(session_id: str, action: dict, persist: Callable[[AuditRecord], None] | None,
                       *, server_approval: str = "pending") -> str:
    """Persist an intent record then a verdict; raise before any side effect on failure/deny."""
    if persist is None:
        raise ProbeRefused("audit sink required: refusing to dispatch without evidence persistence")
    intent_id = f"intent-{uuid.uuid4().hex[:12]}"
    try:
        persist(AuditRecord.artifact(session_id, f"{intent_id}-intent", name="probe_intent",
                                     content=json.dumps(action, sort_keys=True, default=str).encode()))
        allowed = authorize_action(session_id=session_id, intent_id=intent_id,
                                   event_id=f"{intent_id}-verdict", action=action,
                                   server_approval=server_approval, persist=persist)  # type: ignore[arg-type]
    except Exception as exc:
        raise ProbeRefused(f"audit persistence/authorization failed closed: {exc}") from exc
    if not allowed:
        raise ProbeRefused("action denied by evidence boundary")
    return intent_id


# ---- CLI hardening -------------------------------------------------------------------------

_FORBIDDEN_TOKENS = ("--lan", "0.0.0.0", "full-access")


def harden_cli_args(args: list[str]) -> list[str]:
    for arg in args:
        low = str(arg).lower()
        if any(tok in low for tok in _FORBIDDEN_TOKENS):
            raise ProbeRefused(f"refused CLI argument {arg!r}: LAN/0.0.0.0/full-access are forbidden")
    return list(args) if "--no-connect" in args else [*args, "--no-connect"]


def isolated_t3code_home(base: Path) -> Path:
    """Per-run T3CODE_HOME with 0700 enforced and asserted on userdata/secrets dirs."""
    home = base.resolve()
    for sub in ("", "userdata", "secrets"):
        d = home / sub if sub else home
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o700)
        if stat.S_IMODE(d.stat().st_mode) != 0o700:
            raise ProbeRefused(f"{d} is not mode 0700")
    return home


def auth_metadata() -> dict[str, str | int]:
    return {"app_plane": "dpop", "cli_plane": "cli_bearer", "link_expiry_days": 30}


def cgroup_scope_prefix(unit: str, *, memory_high: str = "2G", memory_max: str = "3G") -> list[str]:
    """Transient user scope (never a .slice, never OOMPolicy=) bounding memory via cgroup v2."""
    if unit.endswith(".slice"):
        raise ProbeRefused("transient scope required, not a slice")
    return ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}",
            "-p", f"MemoryHigh={memory_high}", "-p", f"MemoryMax={memory_max}", "--"]


def spawn_cli(args: list[str], *, home: Path, upstream_url: str, session_id: str,
              audit_persist: Callable[[AuditRecord], None] | None, use_cgroup: bool = True,
              memory_high: str = "2G", memory_max: str = "3G", server_approval: str = "pending",
              **run_kwargs) -> dict:
    """Authorize (fail-closed), then run the CLI with DEVNULL stdin inside a bounded scope."""
    safe = harden_cli_args(args)
    t3home = isolated_t3code_home(home / "t3code")
    env = {**isolated_environment(home, upstream_url, session_id=session_id), "T3CODE_HOME": str(t3home)}
    cmd = safe
    if use_cgroup:
        cmd = [*cgroup_scope_prefix(f"t3probe-{uuid.uuid4().hex[:8]}", memory_high=memory_high,
                                    memory_max=memory_max), *safe]
    authorize_dispatch(session_id, {"op": "spawn_cli", "argv": cmd}, audit_persist,
                       server_approval=server_approval)
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=env, capture_output=True, **run_kwargs)
    return {"argv": cmd, "argv_str": shlex.join(cmd), "returncode": proc.returncode,
            "auth": auth_metadata(), "t3code_home": str(t3home)}
