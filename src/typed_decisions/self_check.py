"""HS-TD-2: observe-only per-turn self-check (``noul``).

Asks a single typed ``noul`` question before handing back a turn:
whether the turn satisfied the task/request cleanly and completely.

Observe-only contract (strict):
    * Gated behind the default-``False`` feature flag
      ``per_turn_self_check_noul`` (``ORCHESTRATOR_PER_TURN_SELF_CHECK_NOUL`` /
      ``ORCHESTRATOR_FEATURE_PER_TURN_SELF_CHECK_NOUL``).
    * When the flag is ``False``, entry points return ``None`` immediately with
      zero extra calls, zero I/O, and 100% byte-identical legacy responses.
    * When the flag is ``True``, this module NEVER gates, blocks, retries, or
      mutates the turn response. ``SelfCheckTelemetry.gating_disabled`` is
      invariantly ``True``.
    * Any checker exception, timeout, or malformed verdict fails open: a
      structured ``SelfCheckTelemetry`` record with ``fallback_reason`` is
      emitted and the turn proceeds untouched.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import random
import re
import threading
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
import time

from src.features import features
from src.typed_decisions.runner import run_typed_decisions
from src.typed_decisions.types import Decision, DecisionResult, Question, QuestionKind

logger = logging.getLogger(__name__)

FEATURE_FLAG_NAME = "per_turn_self_check_noul"
ENV_LOG_PATH = "ORCHESTRATOR_SELF_CHECK_LOG"
SELF_CHECK_QUESTION_ID = "turn_satisfied_task"
DEFAULT_SELF_CHECK_TIMEOUT_S = 1.0
_MAX_STATE_CHARS = 4000
_MAX_PROMPT_EXCERPT_CHARS = 1500
_MAX_RESPONSE_EXCERPT_CHARS = 2500

_SENTINEL_ERROR_PREFIXES = (
    "[ERROR",
    "[FAILED:",
    "[Max turns",
    "[FINAL() was called",
    "[edit-transaction failed]",
)

_REFUSAL_PATTERNS = (
    "i cannot ",
    "i can't ",
    "i am unable to",
    "i'm unable to",
    "cannot complete this",
    "unable to complete",
    "not enough information",
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "what",
        "when", "where", "which", "have", "will", "your", "about", "there",
        "their", "should", "could", "would", "please", "make", "only",
    }
)
_WORD_RE = re.compile(r"[a-z0-9_]{3,}")
_LOG_WRITE_LOCK = threading.Lock()


def per_turn_self_check_enabled() -> bool:
    """Return True only when the default-off ``per_turn_self_check_noul`` flag is on."""
    return bool(features().per_turn_self_check_noul)


def build_self_check_question() -> Question:
    """Return the canonical ``noul`` Question for HS-TD-2."""
    return Question(
        id=SELF_CHECK_QUESTION_ID,
        kind=QuestionKind.NOUL,
        text="Did this turn satisfy the task cleanly and completely before handing back?",
        criteria=(
            "Answer true only if the turn output addresses the prompt without "
            "unresolved errors or premature truncation.",
            "Observe-only telemetry: never gates or alters the response.",
        ),
    )


@dataclass(frozen=True)
class SelfCheckInput:
    """Immutable snapshot of a completed turn passed to the observe-only self-check."""

    prompt: str
    response_text: str
    role: str = ""
    turn: int = 0
    mode: str = ""
    finish_reason: str | None = None
    error: str | None = None
    error_code: int | None = None
    tool_calls_count: int = 0
    downstream_satisfied: bool | None = None
    record_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelfCheckVerdict:
    """Normalized checker output prior to telemetry packaging."""

    satisfied: bool
    confidence: float
    tokens_used: int = 0
    probabilities: Mapping[str, float] = field(default_factory=dict)
    checker_source: str = "injected"
    fallback_reason: str | None = None


@dataclass(frozen=True)
class SelfCheckTelemetry:
    """Structured HS-TD-2 telemetry record (always observe-only)."""

    satisfied: bool
    confidence: float
    disagreement_flag: bool
    latency_ms: float
    tokens_used: int
    gating_disabled: Literal[True] = True
    fallback_reason: str | None = None
    question_id: str = SELF_CHECK_QUESTION_ID
    checker_source: str = "offline_heuristic"
    role: str = ""
    turn: int = 0
    mode: str = ""
    probabilities: Mapping[str, float] = field(default_factory=dict)
    downstream_satisfied: bool | None = None
    record_id: str = ""
    ts: str = ""

    def __post_init__(self) -> None:
        if self.gating_disabled is not True:
            raise ValueError("HS-TD-2 observe-only invariant violated: gating_disabled must be True")
        object.__setattr__(self, "satisfied", bool(self.satisfied))
        object.__setattr__(self, "confidence", _clamp_unit_float(self.confidence))
        object.__setattr__(self, "disagreement_flag", bool(self.disagreement_flag))
        object.__setattr__(self, "latency_ms", _nonneg_finite_float(self.latency_ms))
        object.__setattr__(self, "tokens_used", max(0, int(self.tokens_used)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "question_id": self.question_id,
            "satisfied": self.satisfied,
            "confidence": round(self.confidence, 6),
            "disagreement_flag": self.disagreement_flag,
            "latency_ms": round(self.latency_ms, 3),
            "tokens_used": self.tokens_used,
            "gating_disabled": True,
            "fallback_reason": self.fallback_reason,
            "checker_source": self.checker_source,
            "role": self.role,
            "turn": self.turn,
            "mode": self.mode,
            "probabilities": dict(self.probabilities),
            "downstream_satisfied": self.downstream_satisfied,
            "record_id": self.record_id,
            "ts": self.ts,
        }


SelfCheckCallable = Callable[
    [SelfCheckInput],
    SelfCheckVerdict | Decision | DecisionResult | Mapping[str, Any] | bool | Awaitable[Any],
]


def _clamp_unit_float(value: Any, *, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    val = float(value)
    if not math.isfinite(val):
        return default
    return max(0.0, min(1.0, val))


def _nonneg_finite_float(value: Any, *, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return default
    return val


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _noul_probabilities(satisfied: bool, confidence: float) -> dict[str, float]:
    c = _clamp_unit_float(confidence, default=0.5)
    p_true = c if satisfied else (1.0 - c)
    p_false = 1.0 - p_true
    return {"true": round(p_true, 6), "false": round(p_false, 6)}


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall((text or "").lower())
        if tok not in _STOPWORDS
    }


def offline_heuristic_self_check(check_input: SelfCheckInput) -> SelfCheckVerdict:
    """Deterministic zero-inference self-check heuristic for offline & cost accounting."""
    text = (check_input.response_text or "").strip()
    finish = (check_input.finish_reason or "").strip().lower()
    err_text = (check_input.error or "").strip()

    if err_text or (check_input.error_code is not None and check_input.error_code >= 400):
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.92,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.92),
            checker_source="offline_heuristic",
        )
    if finish in {"error", "content_filter"}:
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.90,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.90),
            checker_source="offline_heuristic",
        )
    if any(text.startswith(prefix) for prefix in _SENTINEL_ERROR_PREFIXES):
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.90,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.90),
            checker_source="offline_heuristic",
        )
    if not text:
        if check_input.tool_calls_count > 0 and finish == "tool_calls":
            return SelfCheckVerdict(
                satisfied=True,
                confidence=0.85,
                tokens_used=0,
                probabilities=_noul_probabilities(True, 0.85),
                checker_source="offline_heuristic",
            )
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.95,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.95),
            checker_source="offline_heuristic",
        )
    if finish == "length":
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.72,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.72),
            checker_source="offline_heuristic",
        )

    lowered = text.lower()
    if len(text) < 240 and any(pat in lowered for pat in _REFUSAL_PATTERNS):
        return SelfCheckVerdict(
            satisfied=False,
            confidence=0.68,
            tokens_used=0,
            probabilities=_noul_probabilities(False, 0.68),
            checker_source="offline_heuristic",
        )

    prompt_terms = _content_tokens(check_input.prompt)
    resp_terms = _content_tokens(text)
    overlap = (
        len(prompt_terms & resp_terms) / len(prompt_terms)
        if prompt_terms
        else 0.5
    )
    length_bonus = 0.07 if len(text) >= 24 else 0.0
    conf = min(0.94, 0.76 + 0.11 * overlap + length_bonus)
    return SelfCheckVerdict(
        satisfied=True,
        confidence=round(conf, 4),
        tokens_used=0,
        probabilities=_noul_probabilities(True, conf),
        checker_source="offline_heuristic",
    )


def _format_self_check_state(check_input: SelfCheckInput) -> str:
    prompt_excerpt = (check_input.prompt or "")[:_MAX_PROMPT_EXCERPT_CHARS]
    resp_excerpt = (check_input.response_text or "")[:_MAX_RESPONSE_EXCERPT_CHARS]
    state = (
        f"role: {check_input.role or 'unknown'}\n"
        f"mode: {check_input.mode or 'unknown'}\n"
        f"turn: {check_input.turn}\n"
        f"finish_reason: {check_input.finish_reason or 'none'}\n"
        f"tool_calls_count: {check_input.tool_calls_count}\n"
        f"error: {check_input.error or 'none'}\n"
        f"prompt:\n{prompt_excerpt}\n\n"
        f"response:\n{resp_excerpt}"
    )
    return state[:_MAX_STATE_CHARS]


def build_primitives_self_check_checker(
    primitives: Any,
    *,
    role: str = "worker_general",
    mode: str = "json",
) -> Callable[[SelfCheckInput], SelfCheckVerdict]:
    """Build a checker callable backed by ``run_typed_decisions`` (for live worker use)."""
    question = build_self_check_question()

    def _check(check_input: SelfCheckInput) -> SelfCheckVerdict:
        before_tokens = int(getattr(primitives, "total_tokens_generated", 0) or 0)
        result = run_typed_decisions(
            primitives,
            state=_format_self_check_state(check_input),
            questions=(question,),
            role=role,
            mode=mode,
        )
        after_tokens = int(getattr(primitives, "total_tokens_generated", before_tokens) or before_tokens)
        tokens_delta = max(0, after_tokens - before_tokens)
        if not result.decisions:
            reason = result.failures[0].reason if result.failures else "no_decision"
            return SelfCheckVerdict(
                satisfied=False,
                confidence=0.0,
                tokens_used=tokens_delta,
                probabilities={},
                checker_source=f"typed_decisions:{mode}:{role}",
                fallback_reason=f"typed_decision_failed:{reason}",
            )
        dec = result.decisions[0]
        satisfied = bool(dec.value)
        conf = _clamp_unit_float(
            dec.confidence if dec.confidence is not None else 0.5,
            default=0.5,
        )
        probs = {str(k): float(v) for k, v in dec.probabilities.items()}
        return SelfCheckVerdict(
            satisfied=satisfied,
            confidence=conf,
            tokens_used=tokens_delta,
            probabilities=probs,
            checker_source=f"typed_decisions:{dec.mode}:{role}",
            fallback_reason=None,
        )

    return _check


def _coerce_checker_result(raw: Any, *, default_source: str) -> SelfCheckVerdict:
    if isinstance(raw, SelfCheckVerdict):
        return raw
    if isinstance(raw, DecisionResult):
        if not raw.decisions:
            reason = raw.failures[0].reason if raw.failures else "no_decision"
            return SelfCheckVerdict(
                satisfied=False,
                confidence=0.0,
                tokens_used=0,
                probabilities={},
                checker_source=default_source,
                fallback_reason=f"typed_decision_failed:{reason}",
            )
        raw = raw.decisions[0]
    if isinstance(raw, Decision):
        if raw.kind is not QuestionKind.NOUL or not isinstance(raw.value, bool):
            raise ValueError("Decision must be kind=noul with bool value")
        conf = _clamp_unit_float(
            raw.confidence if raw.confidence is not None else 0.5,
            default=0.5,
        )
        return SelfCheckVerdict(
            satisfied=bool(raw.value),
            confidence=conf,
            tokens_used=0,
            probabilities={str(k): float(v) for k, v in raw.probabilities.items()},
            checker_source=f"typed_decisions:{raw.mode}",
        )
    if isinstance(raw, bool):
        return SelfCheckVerdict(
            satisfied=raw,
            confidence=1.0,
            tokens_used=0,
            probabilities=_noul_probabilities(raw, 1.0),
            checker_source=default_source,
        )
    if isinstance(raw, Mapping):
        if "satisfied" not in raw or not isinstance(raw["satisfied"], bool):
            raise ValueError("Mapping checker result must include boolean 'satisfied'")
        sat = raw["satisfied"]
        conf = _clamp_unit_float(raw.get("confidence", 0.5), default=0.5)
        raw_tokens = raw.get("tokens_used", 0)
        if isinstance(raw_tokens, bool) or not isinstance(raw_tokens, (int, float)):
            tokens = 0
        else:
            tokens = max(0, int(raw_tokens))
        raw_probs = raw.get("probabilities")
        probs = (
            {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
            if isinstance(raw_probs, Mapping)
            else _noul_probabilities(sat, conf)
        )
        fb = raw.get("fallback_reason")
        return SelfCheckVerdict(
            satisfied=sat,
            confidence=conf,
            tokens_used=tokens,
            probabilities=probs,
            checker_source=str(raw.get("checker_source") or default_source),
            fallback_reason=str(fb) if fb is not None else None,
        )
    raise ValueError(f"Unsupported self-check result type: {type(raw).__name__}")


def _resolve_log_path(log_path: str | Path | None) -> Path | None:
    candidate = str(log_path) if log_path is not None else os.environ.get(ENV_LOG_PATH, "").strip()
    if not candidate:
        return None
    return Path(candidate)


def _append_jsonl_fail_open(path: Path | None, telemetry: SelfCheckTelemetry) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(telemetry.to_dict(), sort_keys=True) + "\n"
        with _LOG_WRITE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError as exc:
        logger.debug("HS-TD-2 self-check log write skipped (%s): %s", path, exc)


def _package_telemetry(
    check_input: SelfCheckInput,
    verdict: SelfCheckVerdict,
    *,
    latency_ms: float,
) -> SelfCheckTelemetry:
    downstream = check_input.downstream_satisfied
    disagreement = (
        downstream is not None
        and verdict.fallback_reason is None
        and bool(verdict.satisfied) != bool(downstream)
    )
    rec_id = check_input.record_id or f"sc-{uuid.uuid4().hex[:12]}"
    return SelfCheckTelemetry(
        satisfied=verdict.satisfied,
        confidence=verdict.confidence,
        disagreement_flag=disagreement,
        latency_ms=latency_ms,
        tokens_used=verdict.tokens_used,
        gating_disabled=True,
        fallback_reason=verdict.fallback_reason,
        question_id=SELF_CHECK_QUESTION_ID,
        checker_source=verdict.checker_source,
        role=check_input.role,
        turn=check_input.turn,
        mode=check_input.mode,
        probabilities=verdict.probabilities,
        downstream_satisfied=downstream,
        record_id=rec_id,
        ts=_utc_iso_now(),
    )


def _fallback_telemetry(
    check_input: SelfCheckInput,
    *,
    reason: str,
    latency_ms: float,
    checker_source: str,
) -> SelfCheckTelemetry:
    verdict = SelfCheckVerdict(
        satisfied=False,
        confidence=0.0,
        tokens_used=0,
        probabilities={},
        checker_source=checker_source,
        fallback_reason=reason,
    )
    return _package_telemetry(check_input, verdict, latency_ms=latency_ms)


def run_turn_self_check(
    check_input: SelfCheckInput,
    *,
    checker: SelfCheckCallable | None = None,
    log_path: str | Path | None = None,
    force_enable: bool = False,
) -> SelfCheckTelemetry | None:
    """Synchronous observe-only per-turn self-check. Never raises; never gates."""
    if not force_enable and not per_turn_self_check_enabled():
        return None

    started = time.perf_counter()
    source = "offline_heuristic" if checker is None else "injected"
    try:
        if checker is None:
            verdict = offline_heuristic_self_check(check_input)
        else:
            raw = checker(check_input)
            if inspect.isawaitable(raw):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    async def _await_raw(awaitable: Any) -> Any:
                        return await awaitable

                    raw = asyncio.run(_await_raw(raw))
                else:
                    if inspect.iscoroutine(raw):
                        raw.close()
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    telemetry = _fallback_telemetry(
                        check_input,
                        reason="async_checker_in_running_loop",
                        latency_ms=elapsed_ms,
                        checker_source=source,
                    )
                    _append_jsonl_fail_open(_resolve_log_path(log_path), telemetry)
                    return telemetry
            verdict = _coerce_checker_result(raw, default_source=source)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug("HS-TD-2 self-check failed open (%s): %s", type(exc).__name__, exc)
        telemetry = _fallback_telemetry(
            check_input,
            reason=f"checker_error:{type(exc).__name__}",
            latency_ms=elapsed_ms,
            checker_source=source,
        )
    else:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        telemetry = _package_telemetry(check_input, verdict, latency_ms=elapsed_ms)

    _append_jsonl_fail_open(_resolve_log_path(log_path), telemetry)
    logger.debug(
        "HS-TD-2 self_check role=%s turn=%d satisfied=%s confidence=%.3f latency_ms=%.2f tokens=%d gating_disabled=%s",
        telemetry.role,
        telemetry.turn,
        telemetry.satisfied,
        telemetry.confidence,
        telemetry.latency_ms,
        telemetry.tokens_used,
        telemetry.gating_disabled,
    )
    return telemetry


async def run_turn_self_check_async(
    check_input: SelfCheckInput,
    *,
    checker: SelfCheckCallable | None = None,
    timeout_s: float = DEFAULT_SELF_CHECK_TIMEOUT_S,
    log_path: str | Path | None = None,
    force_enable: bool = False,
) -> SelfCheckTelemetry | None:
    """Async observe-only per-turn self-check with fail-open timeout handling."""
    if not force_enable and not per_turn_self_check_enabled():
        return None

    started = time.perf_counter()
    source = "offline_heuristic" if checker is None else "injected"
    try:
        if checker is None:
            verdict = offline_heuristic_self_check(check_input)
        else:
            raw = checker(check_input)
            if inspect.isawaitable(raw):
                raw = await asyncio.wait_for(raw, timeout=max(0.001, float(timeout_s)))
            verdict = _coerce_checker_result(raw, default_source=source)
    except (TimeoutError, asyncio.TimeoutError):
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug("HS-TD-2 self-check timed out after %.3fs; failing open", timeout_s)
        telemetry = _fallback_telemetry(
            check_input,
            reason="timeout",
            latency_ms=elapsed_ms,
            checker_source=source,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug("HS-TD-2 self-check failed open (%s): %s", type(exc).__name__, exc)
        telemetry = _fallback_telemetry(
            check_input,
            reason=f"checker_error:{type(exc).__name__}",
            latency_ms=elapsed_ms,
            checker_source=source,
        )
    else:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        telemetry = _package_telemetry(check_input, verdict, latency_ms=elapsed_ms)

    _append_jsonl_fail_open(_resolve_log_path(log_path), telemetry)
    logger.debug(
        "HS-TD-2 self_check role=%s turn=%d satisfied=%s confidence=%.3f latency_ms=%.2f tokens=%d gating_disabled=%s",
        telemetry.role,
        telemetry.turn,
        telemetry.satisfied,
        telemetry.confidence,
        telemetry.latency_ms,
        telemetry.tokens_used,
        telemetry.gating_disabled,
    )
    return telemetry


def load_self_check_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read persisted self-check JSONL records, skipping blank/corrupt lines."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = quantile * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def summarize_self_check_disagreements(
    records: Sequence[SelfCheckTelemetry | Mapping[str, Any]],
    *,
    downstream_outcomes: Sequence[bool | None] | Mapping[str, bool] | None = None,
    sample_size: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize per-turn overhead stats and sample self-check vs downstream disagreements."""
    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        row = rec.to_dict() if isinstance(rec, SelfCheckTelemetry) else dict(rec)
        rec_id = str(row.get("record_id") or f"idx-{idx}")
        downstream = row.get("downstream_satisfied")
        if isinstance(downstream_outcomes, Mapping) and rec_id in downstream_outcomes:
            downstream = downstream_outcomes[rec_id]
        elif (
            isinstance(downstream_outcomes, Sequence)
            and not isinstance(downstream_outcomes, (str, bytes))
            and idx < len(downstream_outcomes)
        ):
            downstream = downstream_outcomes[idx]

        row["_norm_record_id"] = rec_id
        row["_norm_downstream"] = downstream if isinstance(downstream, bool) else None
        normalized.append(row)

    latencies = sorted(_nonneg_finite_float(r.get("latency_ms", 0.0)) for r in normalized)
    tokens = sorted(
        max(0, int(r.get("tokens_used", 0)))
        if not isinstance(r.get("tokens_used", 0), bool)
        and isinstance(r.get("tokens_used", 0), (int, float))
        else 0
        for r in normalized
    )
    confidences = [_clamp_unit_float(r.get("confidence", 0.0)) for r in normalized]

    satisfied_count = sum(1 for r in normalized if bool(r.get("satisfied")))
    unsatisfied_count = len(normalized) - satisfied_count
    fallback_turns = sum(1 for r in normalized if r.get("fallback_reason") is not None)

    scored_rows = [r for r in normalized if r["_norm_downstream"] is not None]
    agreed_confs: list[float] = []
    disagreed_confs: list[float] = []
    disagreements: list[dict[str, Any]] = []
    fp_count = 0
    fn_count = 0

    for row in scored_rows:
        sat = bool(row.get("satisfied"))
        downstream = bool(row["_norm_downstream"])
        conf = _clamp_unit_float(row.get("confidence", 0.0))
        if sat == downstream:
            agreed_confs.append(conf)
            continue
        disagreed_confs.append(conf)
        if sat and not downstream:
            fp_count += 1
            disagreement_type = "false_positive"
        else:
            fn_count += 1
            disagreement_type = "false_negative"
        disagreements.append(
            {
                "record_id": row["_norm_record_id"],
                "role": str(row.get("role") or ""),
                "turn": int(row.get("turn") or 0),
                "mode": str(row.get("mode") or ""),
                "satisfied": sat,
                "downstream_satisfied": downstream,
                "disagreement_type": disagreement_type,
                "confidence": round(conf, 6),
                "latency_ms": round(_nonneg_finite_float(row.get("latency_ms", 0.0)), 3),
                "tokens_used": int(row.get("tokens_used") or 0),
                "fallback_reason": row.get("fallback_reason"),
            }
        )

    bounded_n = max(0, int(sample_size))
    if bounded_n == 0:
        sampled: list[dict[str, Any]] = []
    elif len(disagreements) <= bounded_n:
        sampled = list(disagreements)
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(disagreements)), bounded_n))
        sampled = [disagreements[i] for i in indices]

    total = len(normalized)
    scored = len(scored_rows)
    disagreed = len(disagreements)
    agreed = scored - disagreed

    return {
        "total_turns": total,
        "scored_turns": scored,
        "fallback_turns": fallback_turns,
        "satisfied_count": satisfied_count,
        "unsatisfied_count": unsatisfied_count,
        "agreement_count": agreed,
        "disagreement_count": disagreed,
        "disagreement_rate": round(disagreed / scored, 6) if scored else None,
        "false_positive_count": fp_count,
        "false_negative_count": fn_count,
        "latency_ms_p50": round(_percentile(latencies, 0.50), 3),
        "latency_ms_p95": round(_percentile(latencies, 0.95), 3),
        "latency_ms_mean": round(sum(latencies) / total, 3) if total else 0.0,
        "tokens_used_total": sum(tokens),
        "tokens_used_mean": round(sum(tokens) / total, 3) if total else 0.0,
        "tokens_used_p50": round(_percentile([float(t) for t in tokens], 0.50), 3),
        "tokens_used_p95": round(_percentile([float(t) for t in tokens], 0.95), 3),
        "mean_confidence": round(sum(confidences) / total, 6) if total else 0.0,
        "mean_confidence_agreed": (
            round(sum(agreed_confs) / len(agreed_confs), 6) if agreed_confs else None
        ),
        "mean_confidence_disagreed": (
            round(sum(disagreed_confs) / len(disagreed_confs), 6) if disagreed_confs else None
        ),
        "sampled_disagreements": sampled,
    }
