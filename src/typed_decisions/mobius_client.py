"""Opt-in native llama.cpp MOBIUS-1 Flash 2-to-1 Decision Model client.

Strictly opt-in via ``ORCHESTRATOR_DM_BACKEND=mobius_llamacpp``. Unset or
``llama_chat`` keeps the legacy two-sidecar (:8197/:8198) path untouched.

One server on :8198 serves both DM heads. ``adapted`` selects the LoRA'd
(A1 priority/triage) or base (A2 domain tiebreak) behaviour per request.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.typed_decisions.types import Decision, DecisionResult, Question

ENV_DM_BACKEND = "ORCHESTRATOR_DM_BACKEND"
BACKEND_LLAMA_CHAT = "llama_chat"
BACKEND_MOBIUS_LLAMACPP = "mobius_llamacpp"
ENV_MOBIUS_DM_URL = "ORCHESTRATOR_MOBIUS_DM_URL"
ENV_MOBIUS_A2_ADAPTED = "ORCHESTRATOR_MOBIUS_A2_ADAPTED"
ENV_MOBIUS_MODEL_PATH = "ORCHESTRATOR_MOBIUS_MODEL_PATH"
ENV_MOBIUS_LORA_PATH = "ORCHESTRATOR_MOBIUS_LORA_PATH"
ENV_MOBIUS_TEMPERATURES_JSON = "ORCHESTRATOR_MOBIUS_TEMPERATURES_JSON"
ENV_MOBIUS_CALIBRATION_PATH = "ORCHESTRATOR_MOBIUS_CALIBRATION_PATH"
ENV_MOBIUS_ABSTENTION_MAX_P_JSON = "ORCHESTRATOR_MOBIUS_ABSTENTION_MAX_P_JSON"
ENV_MOBIUS_ABSTENTION_MAX_P = "ORCHESTRATOR_MOBIUS_ABSTENTION_MAX_P"
DEFAULT_MOBIUS_DM_URL = "http://127.0.0.1:8198"
MOBIUS_DECIDE_PATH = "/v1/mobius/decide"

MOBIUS_FLASH_MODEL_RELPATH = "mobius_1_flash/gguf/mobius-1-flash-BF16.gguf"
MOBIUS_FLASH_LORA_V7_RELPATH = "mobius_1_flash/gguf/mobius-1-flash-dm-v7-lora-f16.gguf"
MOBIUS_FLASH_LORA_V5_RELPATH = "mobius_1_flash/gguf/mobius-1-flash-dm-v5-lora-f16.gguf"
MOBIUS_FLASH_LORA_V6_1_RELPATH = "mobius_1_flash/gguf/mobius-1-flash-dm-v6.1-lora-f16.gguf"
MOBIUS_FLASH_LORA_V6_RELPATH = "mobius_1_flash/gguf/mobius-1-flash-dm-v6-lora-f16.gguf"

# Calibrated per-head temperatures from proven S4 COLAB-MOBIUS-FLASH-DMLORA-V5-1
# (validation_calibration.json, 437 val rows; MI210 T4 gate 82.48% GO, Option 2 production pin).
MOBIUS_FLASH_V5_TEMPERATURES: dict[str, float] = {
    "fast_worker_gate": 1.4360,
    "route_tier": 1.1221,
    "thinking_tier": 1.1570,
    "post_frontdoor": 1.5701,
    "post_specialist": 1.8171,
}
MOBIUS_FLASH_V6_TEMPERATURES = MOBIUS_FLASH_V5_TEMPERATURES
MOBIUS_FLASH_V6_1_TEMPERATURES = {
    "fast_worker_gate": 1.3804,
    "route_tier": 1.1723,
    "thinking_tier": 1.2171,
    "post_frontdoor": 1.6739,
    "post_specialist": 1.8507,
}
MOBIUS_FLASH_V6_1_ABSTENTION_MAX_P_THRESHOLD = 0.63
MOBIUS_FLASH_V6_FAST_WORKER_GATE = ("enforce", 0.65)
MOBIUS_FLASH_V6_POST_SPECIALIST_THRESHOLD = 0.68

_TEMPERATURE_ENV_NAMES = {
    "fast_worker_gate": "ORCHESTRATOR_DM_FAST_WORKER_TEMPERATURE",
    "route_tier": "ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE",
    "thinking_tier": "ORCHESTRATOR_DM_THINKING_TIER_TEMPERATURE",
    "post_frontdoor": "ORCHESTRATOR_DM_POST_FRONTDOOR_TEMPERATURE",
    "post_specialist": "ORCHESTRATOR_DM_POST_SPECIALIST_TEMPERATURE",
}
_TRUE = ("1", "true", "yes", "on")

A1_FAMILIES = frozenset(
    {
        "routing_decider_priority", "priority", "triage", "ood", "fast_gate",
        "fast_worker_gate", "route_tier", "thinking_tier", "post_frontdoor", "post_specialist",
    }
)
A2_FAMILIES = frozenset(
    {
        "routing_decider_domain", "domain", "coherence", "tool_selection", "routing",
        "prepared_action", "tool_args", "codemode_tools", "credibility_judge", "sensitivity",
    }
)


class MobiusDecisionError(RuntimeError):
    """Fail-closed error: the Mobius response cannot be trusted."""


def active_dm_backend() -> str:
    raw = os.environ.get(ENV_DM_BACKEND, "").strip().lower()
    return BACKEND_MOBIUS_LLAMACPP if raw == BACKEND_MOBIUS_LLAMACPP else BACKEND_LLAMA_CHAT


def mobius_llamacpp_backend_active() -> bool:
    return active_dm_backend() == BACKEND_MOBIUS_LLAMACPP


def mobius_a2_adapted_enabled() -> bool:
    return os.environ.get(ENV_MOBIUS_A2_ADAPTED, "").strip().lower() in _TRUE


def resolve_mobius_adapted_flag(role_or_family: str) -> bool:
    key = str(role_or_family or "").strip().lower()
    if key in A1_FAMILIES:
        return True
    if key in A2_FAMILIES:
        return mobius_a2_adapted_enabled()
    return False


def resolve_mobius_dm_url(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    for name in (
        ENV_MOBIUS_DM_URL,
        "ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_SIDECAR_URL",
        "ORCHESTRATOR_TYPED_DECISIONS_PRIORITY_URL",
    ):
        raw = str(env.get(name, "") or "").strip()
        if raw:
            return raw.rstrip("/")
    return DEFAULT_MOBIUS_DM_URL


def resolve_mobius_artifact_paths(
    models_root: str, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    env = os.environ if environ is None else environ
    model = str(env.get(ENV_MOBIUS_MODEL_PATH, "") or "").strip() or os.path.join(
        models_root, MOBIUS_FLASH_MODEL_RELPATH
    )
    lora = str(env.get(ENV_MOBIUS_LORA_PATH, "") or "").strip() or os.path.join(
        models_root, MOBIUS_FLASH_LORA_V7_RELPATH
    )
    return model, lora


def _finite_config_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _temperature(value: Any) -> float | None:
    number = _finite_config_float(value)
    return min(10.0, max(0.25, number)) if number is not None else None


def _parse_abstention_thresholds(value: Any) -> dict[str, float]:
    entries = value if isinstance(value, dict) else {"*": value}
    return {
        head: threshold
        for head, raw in entries.items()
        if (threshold := _finite_config_float(raw)) is not None and 0 < threshold <= 1
    }


def load_mobius_calibration(path: str | Path) -> tuple[dict[str, float], dict[str, float]]:
    """Read per-head temperatures and maxP thresholds from a calibration file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}

    temperatures: dict[str, float] = {}
    if isinstance(entries := data.get("temperatures"), dict):
        for head, value in entries.items():
            if (temperature := _temperature(value)) is not None:
                temperatures[head] = temperature
    thresholds = _parse_abstention_thresholds(data.get("abstention_max_p_threshold"))
    if isinstance(entries := data.get("abstention_max_p_thresholds"), dict):
        thresholds.update(_parse_abstention_thresholds(entries))
    if isinstance(per_head := data.get("per_head"), dict):
        for head, entry in per_head.items():
            if not isinstance(entry, dict):
                continue
            if (temperature := _temperature(entry.get("temperature"))) is not None:
                temperatures[head] = temperature
            thresholds.update(
                _parse_abstention_thresholds({head: entry.get("abstention_max_p_threshold")})
            )
    return temperatures, thresholds


def mobius_abstention_thresholds(environ: Mapping[str, str] | None = None) -> dict[str, float]:
    """Resolve maxP thresholds from the calibration file and environment."""
    env = os.environ if environ is None else environ
    path = env.get(ENV_MOBIUS_CALIBRATION_PATH)
    thresholds = load_mobius_calibration(path)[1] if path else {}
    if raw_json := env.get(ENV_MOBIUS_ABSTENTION_MAX_P_JSON):
        try:
            thresholds.update(_parse_abstention_thresholds(json.loads(raw_json)))
        except ValueError:
            pass
    thresholds.update(_parse_abstention_thresholds(env.get(ENV_MOBIUS_ABSTENTION_MAX_P)))
    return thresholds


def mobius_temperatures(environ: Mapping[str, str] | None = None) -> dict[str, float]:
    """Resolve temperatures from defaults, calibration, JSON env, and per-edge env."""
    env = os.environ if environ is None else environ
    temps = dict(MOBIUS_FLASH_V6_TEMPERATURES)
    if path := env.get(ENV_MOBIUS_CALIBRATION_PATH):
        temps.update(load_mobius_calibration(path)[0])

    raw_json = str(env.get(ENV_MOBIUS_TEMPERATURES_JSON, "") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except ValueError:
            parsed = {}
        if isinstance(parsed, dict):
            for edge, v in parsed.items():
                f = _temperature(v)
                if f is not None:
                    temps[edge] = f
    for edge, name in _TEMPERATURE_ENV_NAMES.items():
        f = _temperature(env.get(name))
        if f is not None:
            temps[edge] = f
    return temps


def _softmax(values: Mapping[str, float], temperature: float = 1.0) -> dict[str, float]:
    t = temperature if temperature and temperature > 0 else 1.0
    scaled = {k: v / t for k, v in values.items()}
    m = max(scaled.values())
    exps = {k: math.exp(v - m) for k, v in scaled.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


@dataclass(frozen=True)
class MobiusQuestionResult:
    """One question's normalized result.

    ``raw_probabilities`` is T=1 (softmax of logits when logits present, else
    the server probabilities verbatim). ``calibrated_probabilities`` applies
    the requested temperature to logits only; with probabilities-only
    responses it equals ``raw_probabilities`` (never re-scaled -> no double
    scaling).
    """

    question_id: str
    answer: str
    raw_probabilities: dict[str, float]
    calibrated_probabilities: dict[str, float]
    logits: dict[str, float] | None = None
    temperature: float = 1.0
    latency_ms: float | None = None
    abstained_by_max_p: bool = False
    abstention_threshold: float | None = None


# Public alias: decide() returns the standard typed-decision result.
RunResult = DecisionResult


def _finite(x: Any) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise MobiusDecisionError(f"non-numeric value {x!r}")
    f = float(x)
    if not math.isfinite(f):
        raise MobiusDecisionError("non-finite number in response")
    return f


def _normalize_vector(raw: Any, options: Sequence[str], what: str) -> dict[str, float] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        if set(raw) != set(options):
            raise MobiusDecisionError(f"{what} keys do not match question options")
        return {o: _finite(raw[o]) for o in options}
    if isinstance(raw, (list, tuple)):
        if len(raw) != len(options):
            raise MobiusDecisionError(f"{what} length does not match question options")
        return {o: _finite(v) for o, v in zip(options, raw)}
    raise MobiusDecisionError(f"{what} has unsupported type")


class MobiusDecisionClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float = 12.0,
        http_post: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = (base_url or resolve_mobius_dm_url()).rstrip("/")
        self.timeout_s = float(timeout_s)
        self._http_post = http_post

    def _post(self, payload: dict[str, Any]) -> Any:
        url = f"{self.base_url}{MOBIUS_DECIDE_PATH}"
        post = self._http_post
        if post is None:
            import httpx

            post = httpx.post
        try:
            resp = post(url, json=payload, timeout=self.timeout_s)
        except Exception as exc:
            raise MobiusDecisionError(f"transport error: {exc}") from exc
        status = getattr(resp, "status_code", 200)
        if not isinstance(status, int) or not 200 <= status < 300:
            raise MobiusDecisionError(f"non-2xx status {status}")
        try:
            return resp.json()
        except Exception as exc:
            raise MobiusDecisionError("invalid JSON response") from exc

    def decide_raw(
        self,
        state: str | Mapping[str, Any],
        questions: Sequence[Question],
        adapted: bool,
        temperatures: Mapping[str, float] | None = None,
        *,
        abstention_thresholds: Mapping[str, float] | None = None,
        abstention_label: str = "unknown",
    ) -> dict[str, MobiusQuestionResult]:
        temps = {str(k): float(v) for k, v in (temperatures or {}).items()}
        thresholds = mobius_abstention_thresholds()
        if abstention_thresholds is not None:
            thresholds.update(abstention_thresholds)
        payload = {
            "state": state,
            "questions": [
                {"id": q.id, "prompt": q.text, "options": list(q.options)} for q in questions
            ],
            "adapted": bool(adapted),
            "temperatures": temps,
        }
        body = self._post(payload)
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, dict):
            raise MobiusDecisionError("response missing results object")
        out: dict[str, MobiusQuestionResult] = {}
        for q in questions:
            item = results.get(q.id)
            if not isinstance(item, dict):
                raise MobiusDecisionError(f"missing result for question {q.id!r}")
            options = tuple(q.options)
            logits = _normalize_vector(item.get("logits"), options, "logits")
            probs = _normalize_vector(item.get("probabilities"), options, "probabilities")
            temp = temps.get(q.id, 1.0)
            if logits is not None:
                raw = _softmax(logits, 1.0)
                cal = _softmax(logits, temp)
            elif probs is not None:
                z = sum(probs.values())
                if z <= 0 or any(v < 0 for v in probs.values()):
                    raise MobiusDecisionError("invalid probabilities")
                raw = {k: v / z for k, v in probs.items()}
                cal = dict(raw)
            else:
                raise MobiusDecisionError(f"no logits or probabilities for {q.id!r}")
            answer = item.get("answer")
            if answer is None:
                answer = max(raw, key=lambda k: raw[k])
            if answer not in options:
                raise MobiusDecisionError(f"answer {answer!r} not in options for {q.id!r}")
            threshold = thresholds.get(q.id, thresholds.get("*"))
            abstained = (
                threshold is not None
                and 0 < threshold <= 1
                and abstention_label in options
                and max(cal.values()) < threshold
            )
            if abstained:
                answer = abstention_label
            lat = item.get("latency_ms")
            out[q.id] = MobiusQuestionResult(
                question_id=q.id,
                answer=str(answer),
                raw_probabilities=raw,
                calibrated_probabilities=cal,
                logits=logits,
                temperature=temp,
                latency_ms=_finite(lat) if lat is not None else None,
                abstained_by_max_p=abstained,
                abstention_threshold=threshold if abstained else None,
            )
        return out

    def decide(
        self,
        state: str | Mapping[str, Any],
        questions: Sequence[Question],
        adapted: bool,
        temperatures: Mapping[str, float] | None = None,
        *,
        abstention_thresholds: Mapping[str, float] | None = None,
        abstention_label: str = "unknown",
    ) -> RunResult:
        started = time.monotonic()
        raw = self.decide_raw(
            state,
            questions,
            adapted,
            temperatures,
            abstention_thresholds=abstention_thresholds,
            abstention_label=abstention_label,
        )
        decisions = tuple(
            Decision(
                question_id=q.id,
                kind=q.kind,
                value=raw[q.id].answer,
                probabilities=dict(raw[q.id].raw_probabilities),
                confidence=max(raw[q.id].raw_probabilities.values()),
                mode="mobius_llamacpp",
            )
            for q in questions
        )
        return DecisionResult(
            decisions=decisions,
            failures=(),
            raw_text="",
            mode="mobius_llamacpp",
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            prompt_sha256="",
        )


__all__ = [
    "MobiusDecisionClient",
    "MobiusDecisionError",
    "MobiusQuestionResult",
    "RunResult",
    "active_dm_backend",
    "mobius_llamacpp_backend_active",
    "mobius_a2_adapted_enabled",
    "resolve_mobius_adapted_flag",
    "resolve_mobius_dm_url",
    "load_mobius_calibration",
    "mobius_abstention_thresholds",
    "mobius_temperatures",
    "MOBIUS_FLASH_LORA_V7_RELPATH",
]


def __getattr__(name: str) -> Any:
    # Lazy re-export (utility_router_v7 imports this module; avoids a cycle).
    if name in ("MobiusV7Calibration", "load_mobius_v7_calibration"):
        from src.typed_decisions import utility_router_v7

        return getattr(utility_router_v7, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
