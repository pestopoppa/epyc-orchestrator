"""v15.0 StopHarm runtime control: default-OFF payload override + SSE telemetry parsing."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STOPHARM_ALPHA_LEVELS = ("off", "shadow", "0.01", "0.02", "0.05")
STOPHARM_ENFORCE_ALPHAS = frozenset({"0.01", "0.02", "0.05"})
STOPHARM_ALPHA_ENV = "ORCHESTRATOR_STOPHARM_ALPHA"
STOPHARM_MANIFEST_ENV = "ORCHESTRATOR_STOPHARM_MANIFEST"

DEFAULT_STOPHARM_MANIFEST_PATH = "/mnt/raid0/llm/artifacts/stopharm_predictor_27b_v1/stopharm_threshold_manifest.json"
DEFAULT_STOPHARM_ALPHA = "0.02"

_MANIFEST_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def parse_stopharm_alpha(raw: Any, *, strict: bool = True) -> str:
    """Normalize an alpha spec to one of STOPHARM_ALPHA_LEVELS."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "off"
    try:
        if isinstance(raw, bool):
            raise ValueError(f"invalid StopHarm alpha {raw!r}")
        if isinstance(raw, int):
            if 0 <= raw < len(STOPHARM_ALPHA_LEVELS):
                return STOPHARM_ALPHA_LEVELS[raw]
            raise ValueError(f"invalid StopHarm alpha ordinal {raw!r}")
        if isinstance(raw, str):
            s = raw.strip().lower()
            if s in STOPHARM_ALPHA_LEVELS:
                return s
            if s in {"0", "1", "2", "3", "4"}:
                return STOPHARM_ALPHA_LEVELS[int(s)]
        raise ValueError(f"invalid StopHarm alpha {raw!r}")
    except ValueError as exc:
        if strict:
            raise
        logger.warning("%s; failing closed to 'off'", exc)
        return "off"


def alpha_to_level(alpha: Any) -> int:
    return STOPHARM_ALPHA_LEVELS.index(parse_stopharm_alpha(alpha, strict=True))


def level_to_alpha(level: int) -> str:
    return parse_stopharm_alpha(level, strict=True)


def _pos_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def load_stopharm_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load + validate a StopHarm manifest, cached by (path, mtime_ns, size)."""
    try:
        path = Path(manifest_path).resolve()
        st = path.stat()
        key = str(path)
        with _CACHE_LOCK:
            hit = _MANIFEST_CACHE.get(key)
            if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
                return hit[2]
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"unreadable StopHarm manifest {manifest_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("StopHarm manifest must be a JSON object")
    th = data.get("thresholds")
    if not isinstance(th, dict) or not th:
        raise ValueError("StopHarm manifest needs non-empty 'thresholds'")
    if not _pos_int(data.get("hidden_size")) or not _pos_int(data.get("layer_index")):
        raise ValueError("StopHarm manifest needs positive int hidden_size/layer_index")
    cs = data.get("close_suffix")
    if not isinstance(cs, str) or not cs:
        raise ValueError("StopHarm manifest needs non-empty close_suffix")
    with _CACHE_LOCK:
        _MANIFEST_CACHE[key] = (st.st_mtime_ns, st.st_size, data)
    return data


def resolve_stopharm_override(
    alpha: Any = None,
    *,
    manifest_path: str | Path | None = None,
    strict: bool = False,
) -> dict[str, Any] | None:
    if alpha is None:
        alpha = os.environ.get(STOPHARM_ALPHA_ENV, "").strip() or None
    explicit = alpha is not None
    if manifest_path is None:
        manifest_path = os.environ.get(STOPHARM_MANIFEST_ENV, "").strip() or None
    if manifest_path is None and Path(DEFAULT_STOPHARM_MANIFEST_PATH).is_file():
        manifest_path = DEFAULT_STOPHARM_MANIFEST_PATH
    if not explicit:
        try:
            present = bool(manifest_path) and Path(manifest_path).is_file()
        except OSError:
            present = False
        if not present:
            return None
        alpha = DEFAULT_STOPHARM_ALPHA
    a = parse_stopharm_alpha(alpha, strict=strict)
    if a == "off":
        return None
    manifest: dict[str, Any] | None = None
    try:
        if manifest_path:
            manifest = load_stopharm_manifest(manifest_path)
        if a == "shadow":
            return {"stopharm_mode": "shadow"}
        if manifest is None:
            return {"stopharm_mode": "enforce", "stopharm_alpha": a}
        entry = manifest["thresholds"].get(a)
        tau = entry.get("tau") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or entry.get("certified") is not True
            or isinstance(tau, bool)
            or not isinstance(tau, Real)
            or not math.isfinite(float(tau))
            or not 0.0 <= float(tau) <= 1.0
        ):
            raise ValueError(f"StopHarm alpha {a} is not certified in manifest")
        return {"stopharm_mode": "enforce", "stopharm_alpha": a, "stopharm_tau": float(tau)}
    except ValueError as exc:
        if strict:
            raise
        logger.warning("StopHarm disabled (fail closed): %s", exc)
        return None


def _is_structured_or_tool_payload(payload: Mapping[str, Any]) -> bool:
    """True when injecting a free-text close_suffix ('</think>\\nFinal Answer:') would corrupt output."""
    if payload.get("tools") or payload.get("tool_choice") or payload.get("grammar") or payload.get("json_schema"):
        return True
    rf = payload.get("response_format")
    if isinstance(rf, Mapping):
        rf_type = str(rf.get("type") or "").strip().lower()
        if rf_type and rf_type != "text":
            return True
    elif rf:
        return True
    return False


def apply_stopharm_to_payload(payload: dict[str, Any], request: Any | None = None) -> dict[str, Any] | None:
    alpha = getattr(request, "stopharm_alpha", None)
    if alpha is None:
        alpha = os.environ.get(STOPHARM_ALPHA_ENV, "").strip() or None
    manifest = getattr(request, "stopharm_manifest", None)
    override = resolve_stopharm_override(alpha, manifest_path=manifest, strict=False)
    if override is None:
        return None
    if override.get("stopharm_mode") == "enforce" and _is_structured_or_tool_payload(payload):
        return None
    payload.update(override)
    return override


def extract_stopharm_sse_fields(evt: Any) -> tuple[float, bool] | None:
    if not isinstance(evt, Mapping) or "stop_harm_prob" not in evt:
        return None
    prob = evt.get("stop_harm_prob")
    if isinstance(prob, bool) or not isinstance(prob, Real) or not math.isfinite(float(prob)):
        return None
    return float(prob), bool(evt.get("stop_harm_triggered", False))


class StopHarmStreamTracker:
    """Aggregates per-checkpoint StopHarm SSE telemetry for one stream."""

    def __init__(self) -> None:
        self.checkpoints = 0
        self.last_prob: float | None = None
        self.min_prob: float | None = None
        self.max_prob: float | None = None
        self.triggered = False
        self.trigger_checkpoint_idx: int | None = None
        self.trigger_prob: float | None = None

    def observe_event(self, evt: Any) -> bool:
        fields = extract_stopharm_sse_fields(evt)
        if fields is None:
            return False
        prob, trig = fields
        idx = self.checkpoints
        self.checkpoints += 1
        self.last_prob = prob
        self.min_prob = prob if self.min_prob is None else min(self.min_prob, prob)
        self.max_prob = prob if self.max_prob is None else max(self.max_prob, prob)
        if trig and not self.triggered:
            self.triggered = True
            self.trigger_checkpoint_idx = idx
            self.trigger_prob = prob
        return True

    def to_dict(self) -> dict[str, Any] | None:
        if self.checkpoints == 0:
            return None
        return {
            "checkpoints": self.checkpoints,
            "last_prob": self.last_prob,
            "min_prob": self.min_prob,
            "max_prob": self.max_prob,
            "triggered": self.triggered,
            "trigger_checkpoint_idx": self.trigger_checkpoint_idx,
            "trigger_prob": self.trigger_prob,
        }
