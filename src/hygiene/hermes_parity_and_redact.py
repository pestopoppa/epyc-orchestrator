"""Overhead benchmark (instant loopback mock), parity-map linter, secret redaction,
credential-free env builder, and versioned stdio plugin hook contract.

Pure Python hardening/measurement; no network beyond 127.0.0.1 ephemeral port.
"""

from __future__ import annotations

import json
import re
import statistics
import threading
import time
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.request import Request, urlopen

# ---------------------------------------------------------------- (a) benchmark


class _InstantHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0") or 0)
        self.rfile.read(n)
        body = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a: Any) -> None:  # silence
        return


def start_instant_mock() -> tuple[ThreadingHTTPServer, int]:
    """Start instant-response mock on loopback, ephemeral port. Caller must shutdown()."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _InstantHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def run_overhead_benchmark(iterations: int = 50) -> dict[str, Any]:
    """Measure startup/routing/tool-dispatch/JSON ms with zero model latency."""
    t0 = time.perf_counter()
    srv, port = start_instant_mock()
    startup_ms = _ms(t0)
    tools = {"echo": lambda a: a, "len": lambda a: len(json.dumps(a))}
    routes = {f"role{i}": ("echo" if i % 2 else "len") for i in range(32)}
    route_s: list[float] = []
    disp_s: list[float] = []
    json_s: list[float] = []
    rt_s: list[float] = []
    try:
        for i in range(iterations):
            payload = {"messages": [{"role": "user", "content": "x" * 64}], "i": i}
            t = time.perf_counter()
            tool = routes[f"role{i % 32}"]
            route_s.append(_ms(t))
            t = time.perf_counter()
            tools[tool](payload)
            disp_s.append(_ms(t))
            t = time.perf_counter()
            raw = json.dumps(payload).encode()
            json.loads(raw)
            json_s.append(_ms(t))
            t = time.perf_counter()
            req = Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=raw,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=5) as r:  # noqa: S310 (loopback only)
                json.loads(r.read())
            rt_s.append(_ms(t))
    finally:
        srv.shutdown()
        srv.server_close()

    def stat(v: list[float]) -> dict[str, float]:
        return {"mean_ms": statistics.fmean(v), "max_ms": max(v)}

    return {
        "iterations": iterations,
        "loopback_port": port,
        "startup_ms": startup_ms,
        "routing": stat(route_s),
        "tool_dispatch": stat(disp_s),
        "json_serialization": stat(json_s),
        "mock_roundtrip": stat(rt_s),
    }


# ---------------------------------------------------------------- (b) parity map

_PROOF_RE = re.compile(r"^(test:[\w./\-:\[\]]+|receipt:[\w./\-]+)$")
_UNPORTED = {"unported", "gap"}


def lint_parity_map(pmap: Mapping[str, Any]) -> list[str]:
    """Return violations. Fail-closed: a tick needs a test:/receipt: proof, else state must
    be 'unported'/'gap'. Schema: {"capabilities": [{"id","ported":bool,"proof":str,"state":str}]}"""
    errs: list[str] = []
    caps = pmap.get("capabilities") if isinstance(pmap, Mapping) else None
    if not isinstance(caps, list) or not caps:
        return ["capabilities: missing or empty"]
    seen: set[str] = set()
    for i, c in enumerate(caps):
        if not isinstance(c, Mapping) or not isinstance(c.get("id"), str) or not c["id"]:
            errs.append(f"[{i}]: missing id")
            continue
        cid = c["id"]
        if cid in seen:
            errs.append(f"{cid}: duplicate id")
        seen.add(cid)
        ported = c.get("ported")
        if ported is True:
            proof = c.get("proof")
            if not isinstance(proof, str) or not _PROOF_RE.match(proof):
                errs.append(f"{cid}: ticked without valid proof (test:<path> or receipt:<path>)")
        elif ported is False:
            if c.get("state") not in _UNPORTED:
                errs.append(f"{cid}: unticked requires state 'unported' or 'gap'")
        else:
            errs.append(f"{cid}: 'ported' must be bool")
    return errs


# ---------------------------------------------------------------- (c) redaction

_REDACTED = "[REDACTED]"
_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"(?i)\b(authorization|x-api-key|proxy-authorization)\b(\s*[:=]\s*)(?:bearer\s+|basic\s+)?[^\s,;\"']+"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
]
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/:@]+:[^\s/@]+@")
_SECRET_KEY = re.compile(r"(?i)(password|passwd|secret|token|api[_-]?key|authorization|credential)")


def redact_text(s: str) -> str:
    """Scrub secrets from a string (use pre-model, pre-log, pre-DB)."""
    s = _URL_CRED.sub(lambda m: f"{m.group(1)}{_REDACTED}@", s)
    for i, p in enumerate(_PATTERNS):
        if i == 1:
            s = p.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", s)
        else:
            s = p.sub(_REDACTED, s)
    return s


def redact_value(v: Any) -> Any:
    """Recursively redact strings in dicts/lists/tuples; secret-named keys fully masked."""
    if isinstance(v, str):
        return redact_text(v)
    if isinstance(v, Mapping):
        return {
            k: (_REDACTED if isinstance(k, str) and _SECRET_KEY.search(k) and isinstance(val, str)
                else redact_value(val))
            for k, val in v.items()
        }
    if isinstance(v, (list, tuple)):
        return type(v)(redact_value(x) for x in v)
    return v


def redact_params(params: Any) -> Any:
    """Redact SQLite bind params (sequence or mapping) before execute()."""
    return redact_value(params)


_ENV_ALLOW = frozenset(
    {"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "TMPDIR", "USER", "SHELL",
     "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV"}
)


def build_clean_env(
    parent: Mapping[str, str], extra_allow: Iterator[str] | tuple[str, ...] = ()
) -> dict[str, str]:
    """Allowlist-first child env; secret-looking names and values are always dropped."""
    allow = _ENV_ALLOW | frozenset(extra_allow)
    out: dict[str, str] = {}
    for k, val in parent.items():
        if k not in allow or _SECRET_KEY.search(k):
            continue
        if redact_text(val) != val:
            continue
        out[k] = val
    return out


# ---------------------------------------------------------------- stdio hook contract

HOOK_SCHEMA_VERSION = "1.0"


class HookContractError(ValueError):
    """Raised (fail-closed) on unknown version or malformed payload."""


def _parse(line: str | bytes) -> dict[str, Any]:
    try:
        obj = json.loads(line)
    except (ValueError, TypeError) as e:
        raise HookContractError(f"malformed json: {e}") from e
    if not isinstance(obj, dict):
        raise HookContractError("payload must be an object")
    if obj.get("schema_version") != HOOK_SCHEMA_VERSION:
        raise HookContractError(f"unsupported schema_version: {obj.get('schema_version')!r}")
    return obj


def validate_hook_request(line: str | bytes) -> dict[str, Any]:
    """Request JSON line: {schema_version, hook:str, payload:object}."""
    o = _parse(line)
    if not isinstance(o.get("hook"), str) or not o["hook"]:
        raise HookContractError("hook must be non-empty string")
    if not isinstance(o.get("payload"), dict):
        raise HookContractError("payload must be object")
    return o


def validate_hook_response(line: str | bytes) -> dict[str, Any]:
    """Response JSON line: {schema_version, ok:bool, result?:object, error?:str}."""
    o = _parse(line)
    if not isinstance(o.get("ok"), bool):
        raise HookContractError("ok must be bool")
    if o["ok"] and not isinstance(o.get("result", {}), dict):
        raise HookContractError("result must be object")
    if not o["ok"] and not isinstance(o.get("error"), str):
        raise HookContractError("error must be string when ok=false")
    return o
