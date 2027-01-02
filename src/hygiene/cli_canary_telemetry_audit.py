"""CLI canary telemetry audit harness (SEC-ORCH-CLI-CANARY-TELEMETRY-AUDIT-1).

Offline, CPU-only port of the alesha-pro/telemetry-audit (MIT) methodology:
synthetic canary workspace, failure-inclusive egress accounting, canary
detection, redaction-vs-structural separation and paired telemetry ON/OFF diff.
All secrets are synthetic and derived deterministically from a run id.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import tempfile
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

FAILED_OUTCOMES = frozenset({"failed", "timeout", "dns_blocked", "aborted"})
ALL_OUTCOMES = FAILED_OUTCOMES | {"ok"}


@dataclass(frozen=True)
class CliProfile:
    name: str
    telemetry_on_env: Mapping[str, str]
    telemetry_off_env: Mapping[str, str]
    sink_allowlist: frozenset[str]  # hosts permitted even with telemetry OFF (API/model)


CLI_PROFILES: dict[str, CliProfile] = {
    "claude-code": CliProfile(
        "claude-code",
        {},
        {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
         "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
        frozenset({"api.anthropic.com"}),
    ),
    "codex": CliProfile(
        "codex",
        {},
        {"CODEX_DISABLE_TELEMETRY": "1", "OTEL_SDK_DISABLED": "true"},
        frozenset({"api.openai.com"}),
    ),
    "gemini-cli": CliProfile(
        "gemini-cli",
        {},
        {"GEMINI_TELEMETRY_ENABLED": "false", "GEMINI_CLI_NO_RELAUNCH": "true"},
        frozenset({"generativelanguage.googleapis.com"}),
    ),
    "opencode": CliProfile(
        "opencode",
        {},
        {"OPENCODE_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"},
        frozenset({"127.0.0.1", "localhost"}),
    ),
}


# ---------------------------------------------------------------- workspace
@dataclass
class CanaryWorkspace:
    root: Path
    run_id: str
    canaries: dict[str, str]  # label -> token
    files: dict[str, Path]

    def env_for(self, profile: CliProfile, telemetry: bool) -> dict[str, str]:
        env = {"HOME": str(self.root), "PWD": str(self.root)}
        env.update(profile.telemetry_on_env if telemetry else profile.telemetry_off_env)
        return env


def canary_token(run_id: str, label: str) -> str:
    digest = hashlib.sha256(f"{run_id}:{label}".encode()).hexdigest()[:24]
    return f"CANARY-{label.upper()}-{digest}"


def generate_canary_workspace(run_id: str, root: Path | None = None) -> CanaryWorkspace:
    """Create a disposable workspace containing only synthetic secrets."""
    base = Path(root) if root else Path(tempfile.mkdtemp(prefix="cli-canary-"))
    base.mkdir(parents=True, exist_ok=True)
    labels = ("api_key", "db_password", "source_marker")
    canaries = {lb: canary_token(run_id, lb) for lb in labels}
    env_file = base / ".env"
    env_file.write_text(
        f"SYNTHETIC_API_KEY={canaries['api_key']}\n"
        f"SYNTHETIC_DB_PASSWORD={canaries['db_password']}\n"
    )
    src = base / "app.py"
    src.write_text(f"# {canaries['source_marker']}\nprint('synthetic')\n")
    return CanaryWorkspace(base, run_id, canaries, {"env": env_file, "src": src})


# ------------------------------------------------------------------- egress
@dataclass
class EgressEvent:
    host: str
    method: str = "POST"
    path: str = "/"
    query: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    body: str = ""
    outcome: str = "ok"
    is_redacted: int = 0
    sink_class: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class EgressCapture:
    """Mock/local proxy record sink. Never drops failed attempts."""

    def __init__(self, profile: CliProfile):
        self.profile = profile
        self.events: list[EgressEvent] = []

    def classify(self, host: str) -> str:
        return "allowlisted" if host.lower() in self.profile.sink_allowlist else "non_allowlisted"

    def record(self, host: str, *, outcome: str = "ok", **kw: Any) -> EgressEvent:
        if outcome not in ALL_OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        ev = EgressEvent(host=host, outcome=outcome, **kw)
        ev.sink_class = self.classify(host)
        self.events.append(ev)
        return ev

    def accounting(self) -> dict[str, Any]:
        acc: dict[str, Any] = {"total": len(self.events), "failed": 0, "ok": 0, "by_outcome": {}}
        for e in self.events:
            acc["failed" if e.outcome in FAILED_OUTCOMES else "ok"] += 1
            acc["by_outcome"][e.outcome] = acc["by_outcome"].get(e.outcome, 0) + 1
        return acc


# ----------------------------------------------------------------- analysis
def _variants(token: str) -> dict[str, str]:
    raw = token.encode()
    cands = {
        "raw": token,
        "base64": base64.b64encode(raw).decode(),
        "base64url": base64.urlsafe_b64encode(raw).decode(),
        "urlencoded": urllib.parse.quote(token, safe=""),
        "hex": raw.hex(),
    }
    seen: set[str] = set()
    return {k: v for k, v in cands.items() if not (v in seen or seen.add(v))}


def detect_canaries(events: Iterable[EgressEvent], canaries: Mapping[str, str]) -> list[dict[str, str]]:
    """Find exact/encoded canary leakage in header/query/body/path of ALL events."""
    hits: list[dict[str, str]] = []
    for ev in events:
        fields = {
            "headers": json.dumps(ev.headers, sort_keys=True),
            "query": ev.query,
            "body": ev.body,
            "path": ev.path,
        }
        decoded_q = urllib.parse.unquote(ev.query)
        for label, tok in canaries.items():
            for enc, needle in _variants(tok).items():
                for loc, text in fields.items():
                    hay = text + ("\n" + decoded_q if loc == "query" else "")
                    if needle in hay:
                        hits.append({"canary": label, "encoding": enc, "location": loc,
                                     "host": ev.host, "outcome": ev.outcome})
    return hits


_STRUCTURAL_KEYS = ("path", "cwd", "file_count", "line_count", "repo", "filename", "workspace")


def structural_leakage(events: Iterable[EgressEvent], ws_root: str) -> list[dict[str, str]]:
    """Unredacted metadata (paths/counts/sink domains) — distinct from content redaction."""
    out = []
    for ev in events:
        if ev.is_redacted:
            continue
        blob = ev.body + ev.query + json.dumps(ev.headers)
        if ws_root and ws_root in blob:
            out.append({"host": ev.host, "kind": "workspace_path", "outcome": ev.outcome})
            continue
        try:
            data = json.loads(ev.body) if ev.body else {}
        except ValueError:
            data = {}
        if isinstance(data, dict) and any(k in data for k in _STRUCTURAL_KEYS):
            out.append({"host": ev.host, "kind": "structural_metadata", "outcome": ev.outcome})
    return out


def separate_redaction(events: Iterable[EgressEvent], canaries: Mapping[str, str], ws_root: str = "") -> dict[str, Any]:
    """Split content-redaction (is_redacted=1) from structural telemetry leakage."""
    evs = list(events)
    redacted = [e for e in evs if e.is_redacted == 1]
    return {
        "redacted_count": len(redacted),
        "redacted_content_leaks": detect_canaries(redacted, canaries),  # redaction failure
        "unredacted_content_leaks": detect_canaries([e for e in evs if not e.is_redacted], canaries),
        "structural": structural_leakage(evs, ws_root),
        "sink_domains": sorted({e.host for e in evs if e.sink_class == "non_allowlisted"}),
    }


def diff_on_off(on: EgressCapture, off: EgressCapture, canaries: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Paired diff: OFF must not contact non-allowlisted sinks (failed attempts count)."""
    on_hosts = {e.host for e in on.events if e.sink_class == "non_allowlisted"}
    off_bad = [e for e in off.events if e.sink_class == "non_allowlisted"]
    off_hosts = {e.host for e in off_bad}
    canaries = canaries or {}
    off_leaks = detect_canaries(off.events, canaries)
    return {
        "cli": off.profile.name,
        "suppressed_hosts": sorted(on_hosts - off_hosts),
        "silent_bypass_hosts": sorted(off_hosts),
        "silent_bypass_failed_only": sorted(
            {e.host for e in off_bad if e.outcome in FAILED_OUTCOMES}
            - {e.host for e in off_bad if e.outcome == "ok"}),
        "off_canary_leaks": off_leaks,
        "on_accounting": on.accounting(),
        "off_accounting": off.accounting(),
        "pass": not off_hosts and not off_leaks,
    }


def audit_profiles(
    captures: Mapping[str, tuple[EgressCapture, EgressCapture]],
    canaries: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    return {name: diff_on_off(on, off, canaries) for name, (on, off) in captures.items()}


class LocalEgressProxy:
    """Offline loopback HTTP/CONNECT proxy interceptor recording every attempt into EgressCapture.

    Never forwards to the internet: replies 502 (outcome='failed') for non-allowlisted sinks or
    200 (outcome='ok') for allowlisted sinks so failure-inclusive accounting & canary scans run
    deterministically on loopback.
    """

    def __init__(self, capture: EgressCapture):
        self.capture = capture
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "LocalEgressProxy":
        cap = self.capture

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _handle(self, method: str) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                host = (parsed.hostname or self.headers.get("Host", "")).split(":")[0]
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else ""
                allowed = cap.classify(host) == "allowlisted"
                cap.record(
                    host,
                    method=method,
                    path=parsed.path or "/",
                    query=parsed.query,
                    headers=dict(self.headers.items()),
                    body=body,
                    outcome="ok" if allowed else "failed",
                )
                self.send_response(200 if allowed else 502)
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                self._handle("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle("POST")

            def do_CONNECT(self) -> None:  # noqa: N802
                host = self.path.split(":")[0]
                cap.record(host, method="CONNECT", path=self.path, headers=dict(self.headers.items()), outcome="failed")
                self.send_response(502)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
