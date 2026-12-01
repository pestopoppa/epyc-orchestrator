"""Shared immutable evidence I/O and live health/probe helpers for baseline collectors."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = REPO_ROOT / "orchestration" / "autopilot_state.json"
AUTOPILOT_LOCK = REPO_ROOT / "orchestration" / ".autopilot.lock"
API_URL = "http://127.0.0.1:8000"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _health_status() -> dict[str, Any]:
    with urllib.request.urlopen(f"{API_URL}/health", timeout=10) as response:
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"orchestrator /health returned {response.status}")
    payload = json.loads(body)
    return {"http_status": 200, "body": payload}


def _validate_generation_probe_response(body: dict[str, Any]) -> str:
    answer = str(body.get("answer") or "").strip()
    if body.get("mock_mode") is not False or body.get("real_mode") is not True:
        raise RuntimeError(
            "generation probe did not attest real inference: "
            f"mock_mode={body.get('mock_mode')!r}, real_mode={body.get('real_mode')!r}"
        )
    if answer.lstrip().startswith("[MOCK]"):
        raise RuntimeError(f"generation probe returned mock content: {answer!r}")
    if "4" not in answer:
        raise RuntimeError(f"generation probe returned an untrustworthy answer: {answer!r}")
    return answer


def _generation_probe() -> dict[str, Any]:
    payload = {
        "prompt": "What is 2+2? Reply with only the number.",
        "mock_mode": False,
        "real_mode": True,
        "force_role": "frontdoor",
        "force_mode": "direct",
        "allow_delegation": False,
        "max_tokens": 8,
        "max_turns": 1,
        "cache_prompt": False,
    }
    request = urllib.request.Request(
        f"{API_URL}/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"generation probe returned {response.status}")
    answer = _validate_generation_probe_response(body)
    return {"http_status": 200, "answer": answer}


def _write_immutable(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def canonical_json_sha256(value: Any) -> str:
    """Return the SHA-256 hex digest of the canonical (sorted-keys, compact) JSON encoding."""
    encoded = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


utc_now = _utc_now
json_safe = _json_safe
health_status = _health_status
validate_generation_probe_response = _validate_generation_probe_response
generation_probe = _generation_probe
write_immutable = _write_immutable
