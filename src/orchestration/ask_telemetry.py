"""RTG-ASK-TELEMETRY: per-episode ask-point entropy, escalate(), and consult logging.

Default OFF behind ``features().rtg_ask_telemetry``. When disabled, every public
emitter returns ``False`` immediately without reading monitor/probability state
or touching the progress logger.

When enabled, logs three dedicated progress-log event types per episode
(consumed by ``scripts/analysis/rtg_ask1_log_replay.py``):
  - ``ask_entropy``: ``avg_token_entropy`` and ``current_entropy`` at ask points
    (from ``GenerationMonitor`` or llama-server ``completion_probabilities``).
  - ``escalate_handoff``: model-initiated ``escalate()`` REPL tool hand-offs.
  - ``consult_event``: internal consult executions, denials, skips, and forced
    consultant calls.

All emitters swallow unexpected failures so telemetry can never disrupt serving
or REPL execution.
"""

from __future__ import annotations

import contextvars
import logging
import math
import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_ASK_TELEMETRY_N_PROBS = 20
_N_PROBS_ENV = "ORCHESTRATOR_RTG_ASK_TELEMETRY_N_PROBS"

_EPISODE_LOGGER_CTX: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "rtg_ask_telemetry_progress_logger",
    default=None,
)
_EPISODE_TASK_ID_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "rtg_ask_telemetry_task_id",
    default=None,
)


@dataclass(frozen=True)
class EntropySnapshot:
    """Normalized ask-point entropy snapshot from monitor or token logprobs."""

    avg_token_entropy: float
    current_entropy: float
    tokens_generated: int
    source: str
    max_entropy_spike: float | None = None
    aborted: bool = False
    abort_reason: str = ""
    failure_probability: float | None = None


def ask_telemetry_enabled() -> bool:
    """Return True iff the ``rtg_ask_telemetry`` feature flag is enabled."""
    from src.features import features

    return bool(getattr(features(), "rtg_ask_telemetry", False))


def ask_telemetry_n_probs() -> int:
    """Top-k probability count requested on non-architect calls while flag is ON.

    Defaults to 20 (llama-server's native top_logprobs default) and may be
    overridden via ``ORCHESTRATOR_RTG_ASK_TELEMETRY_N_PROBS`` (0 disables
    automatic payload injection while retaining explicit/monitor logging).
    """
    raw = os.environ.get(_N_PROBS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_ASK_TELEMETRY_N_PROBS
    try:
        value = int(raw.strip())
    except ValueError:
        return DEFAULT_ASK_TELEMETRY_N_PROBS
    return max(0, min(128, value))


@contextmanager
def episode_ask_telemetry_scope(progress_logger: Any, task_id: str | None):
    """Bind request-local progress logger and task id for nested ask emitters."""
    if not ask_telemetry_enabled():
        yield
        return
    t_pl = _EPISODE_LOGGER_CTX.set(progress_logger)
    t_tid = _EPISODE_TASK_ID_CTX.set(task_id)
    try:
        yield
    finally:
        _EPISODE_LOGGER_CTX.reset(t_pl)
        _EPISODE_TASK_ID_CTX.reset(t_tid)


def get_episode_ask_telemetry_context() -> tuple[Any | None, str | None]:
    """Return the bound ``(progress_logger, task_id)`` for the current context."""
    return _EPISODE_LOGGER_CTX.get(), _EPISODE_TASK_ID_CTX.get()


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def entropy_from_monitor(monitor: Any) -> EntropySnapshot | None:
    """Extract avg/current entropy from a ``GenerationMonitor`` instance."""
    if monitor is None:
        return None
    get_health = getattr(monitor, "get_health", None)
    if not callable(get_health):
        return None
    health = get_health()
    if health is None:
        return None
    tokens = int(getattr(health, "tokens_generated", 0) or 0)
    avg_ent = _finite_nonneg(getattr(health, "avg_token_entropy", None))
    cur_ent = _finite_nonneg(getattr(health, "current_entropy", None))
    if avg_ent is None or cur_ent is None:
        return None
    if tokens <= 0 and avg_ent == 0.0 and cur_ent == 0.0:
        return None
    max_spike = _finite_nonneg(getattr(health, "max_entropy_spike", None))
    fail_prob = _finite_nonneg(getattr(health, "estimated_failure_prob", None))
    aborted = False
    abort_reason = ""
    should_abort_fn = getattr(monitor, "should_abort", None)
    if callable(should_abort_fn):
        try:
            aborted_flag, reason_obj = should_abort_fn()
            aborted = bool(aborted_flag)
            abort_reason = getattr(reason_obj, "value", str(reason_obj)) if aborted else ""
        except Exception:
            aborted = False
            abort_reason = ""
    return EntropySnapshot(
        avg_token_entropy=avg_ent,
        current_entropy=cur_ent,
        tokens_generated=tokens,
        source="generation_monitor",
        max_entropy_spike=max_spike,
        aborted=aborted,
        abort_reason=abort_reason,
        failure_probability=fail_prob,
    )


def _row_distribution_entropy(row: Mapping[str, Any]) -> tuple[float | None, bool]:
    """Compute per-token Shannon entropy (nats) from one completion_probabilities row.

    Returns ``(entropy, used_topk)`` where ``used_topk`` is True when computed
    from a top-k candidate list (matching ``GenerationMonitor._compute_entropy``
    on those candidates) and False when computed from a single sampled-token
    logprob (surprisal ``-logprob``).
    """
    candidates = None
    for key in ("top_logprobs", "top_probs", "probs"):
        val = row.get(key)
        if isinstance(val, list) and val:
            candidates = val
            break

    if candidates:
        weights: list[float] = []
        for item in candidates:
            if not isinstance(item, Mapping):
                continue
            prob: float | None = None
            raw_lp = item.get("logprob")
            raw_p = item.get("prob")
            if isinstance(raw_lp, (int, float)) and not isinstance(raw_lp, bool):
                lp = float(raw_lp)
                if math.isfinite(lp):
                    prob = math.exp(min(0.0, lp))
            elif isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
                p = float(raw_p)
                if math.isfinite(p) and p > 0.0:
                    prob = p
            if prob is not None and prob > 0.0:
                weights.append(prob)
        if weights:
            total = sum(weights)
            if total > 0.0:
                entropy = 0.0
                for w in weights:
                    p = w / total
                    if p > 1e-10:
                        entropy -= p * math.log(p)
                return max(0.0, entropy), True

    # Single-token fallback: surprisal -logprob (in nats)
    raw_lp = row.get("logprob")
    if isinstance(raw_lp, (int, float)) and not isinstance(raw_lp, bool):
        lp = float(raw_lp)
        if math.isfinite(lp) and lp <= 0.0:
            return max(0.0, -lp), False
    raw_p = row.get("prob")
    if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
        p = float(raw_p)
        if math.isfinite(p) and 0.0 < p <= 1.0:
            return max(0.0, -math.log(p)), False
    return None, False


def entropy_from_completion_probabilities(
    rows: Sequence[Mapping[str, Any]] | None,
) -> EntropySnapshot | None:
    """Compute avg/current Shannon entropy (nats) from llama-server probability rows."""
    if not rows:
        return None
    entropies: list[float] = []
    any_topk = False
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ent, used_topk = _row_distribution_entropy(row)
        if ent is not None:
            entropies.append(ent)
            if used_topk:
                any_topk = True
    if not entropies:
        return None
    avg_ent = sum(entropies) / len(entropies)
    cur_ent = entropies[-1]
    max_spike = 0.0
    for i in range(1, len(entropies)):
        delta = entropies[i] - entropies[i - 1]
        if delta > max_spike:
            max_spike = delta
    return EntropySnapshot(
        avg_token_entropy=avg_ent,
        current_entropy=cur_ent,
        tokens_generated=len(entropies),
        source="completion_probabilities" if any_topk else "completion_probabilities_surprisal",
        max_entropy_spike=max_spike,
    )


def resolve_entropy_snapshot(
    *,
    monitor: Any = None,
    primitives: Any = None,
    inference_meta: Mapping[str, Any] | None = None,
) -> EntropySnapshot | None:
    """Resolve the best available ask-point entropy snapshot without running inference."""
    if monitor is not None:
        snap = entropy_from_monitor(monitor)
        if snap is not None:
            return snap

    if primitives is not None:
        getter = getattr(primitives, "get_last_entropy_snapshot", None)
        if callable(getter):
            snap = getter()
            if isinstance(snap, EntropySnapshot):
                return snap

    if isinstance(inference_meta, Mapping):
        rows = inference_meta.get("completion_probabilities")
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
            snap = entropy_from_completion_probabilities(rows)
            if snap is not None:
                return snap

    if primitives is not None:
        meta_getter = getattr(primitives, "get_last_inference_meta", None)
        meta = meta_getter() if callable(meta_getter) else getattr(primitives, "_last_inference_meta", None)
        if isinstance(meta, Mapping):
            rows = meta.get("completion_probabilities")
            if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                snap = entropy_from_completion_probabilities(rows)
                if snap is not None:
                    return snap
    return None


def _resolve_target(
    progress_logger: Any,
    task_id: str | None,
    primitives: Any = None,
) -> tuple[Any | None, str | None]:
    amb_pl, amb_tid = get_episode_ask_telemetry_context()
    pl = progress_logger if progress_logger is not None else amb_pl
    tid = task_id or amb_tid
    if not tid and primitives is not None:
        getter = getattr(primitives, "get_request_task_id", None)
        if callable(getter):
            tid = getter()
    return pl, tid


def emit_ask_entropy(
    *,
    progress_logger: Any = None,
    task_id: str | None = None,
    role: str = "unknown",
    ask_point: str = "ask_point",
    snapshot: EntropySnapshot | None = None,
    monitor: Any = None,
    primitives: Any = None,
    inference_meta: Mapping[str, Any] | None = None,
    turn: int | None = None,
) -> bool:
    """Log ``ask_entropy`` into the progress log when ``rtg_ask_telemetry`` is ON."""
    if not ask_telemetry_enabled():
        return False
    try:
        pl, tid = _resolve_target(progress_logger, task_id, primitives)
        if pl is None or not tid:
            return False
        resolved = snapshot or resolve_entropy_snapshot(
            monitor=monitor,
            primitives=primitives,
            inference_meta=inference_meta,
        )
        if resolved is None:
            return False
        log_fn = getattr(pl, "log_ask_entropy", None)
        if not callable(log_fn):
            return False
        log_fn(
            task_id=str(tid),
            role=str(role or "unknown"),
            ask_point=str(ask_point),
            avg_token_entropy=resolved.avg_token_entropy,
            current_entropy=resolved.current_entropy,
            max_entropy_spike=resolved.max_entropy_spike,
            tokens_generated=resolved.tokens_generated,
            source=resolved.source,
            aborted=resolved.aborted,
            abort_reason=resolved.abort_reason or None,
            failure_probability=resolved.failure_probability,
            turn=turn,
        )
        return True
    except Exception:
        log.debug("RTG-ASK-TELEMETRY ask_entropy emission failed", exc_info=True)
        return False


def emit_escalate_handoff(
    *,
    progress_logger: Any = None,
    task_id: str | None = None,
    from_role: str = "unknown",
    target_role: str | None = None,
    reason: str = "",
    source: str = "repl_escalate_tool",
    snapshot: EntropySnapshot | None = None,
    monitor: Any = None,
    primitives: Any = None,
    inference_meta: Mapping[str, Any] | None = None,
) -> bool:
    """Log ``escalate_handoff`` into the progress log when ``rtg_ask_telemetry`` is ON."""
    if not ask_telemetry_enabled():
        return False
    try:
        pl, tid = _resolve_target(progress_logger, task_id, primitives)
        if pl is None or not tid:
            return False
        log_fn = getattr(pl, "log_escalate_handoff", None)
        if not callable(log_fn):
            return False
        resolved = snapshot or resolve_entropy_snapshot(
            monitor=monitor,
            primitives=primitives,
            inference_meta=inference_meta,
        )
        log_fn(
            task_id=str(tid),
            from_role=str(from_role or "unknown"),
            target_role=str(target_role) if target_role else None,
            reason=str(reason or ""),
            source=str(source),
            avg_token_entropy=resolved.avg_token_entropy if resolved is not None else None,
            current_entropy=resolved.current_entropy if resolved is not None else None,
        )
        return True
    except Exception:
        log.debug("RTG-ASK-TELEMETRY escalate_handoff emission failed", exc_info=True)
        return False


def emit_consult_event(
    *,
    progress_logger: Any = None,
    task_id: str | None = None,
    skill: str,
    consultant_role: str,
    requester_role: str,
    outcome: str = "advisory",
    reason: str = "",
    skipped: bool = False,
    rerun_requested: bool | None = None,
    confidence: float | None = None,
    gate_reasons: Sequence[str] | None = None,
    snapshot: EntropySnapshot | None = None,
    monitor: Any = None,
    primitives: Any = None,
    inference_meta: Mapping[str, Any] | None = None,
) -> bool:
    """Log ``consult_event`` into the progress log when ``rtg_ask_telemetry`` is ON."""
    if not ask_telemetry_enabled():
        return False
    try:
        pl, tid = _resolve_target(progress_logger, task_id, primitives)
        if pl is None or not tid:
            return False
        log_fn = getattr(pl, "log_consult_event", None)
        if not callable(log_fn):
            return False
        resolved = snapshot or resolve_entropy_snapshot(
            monitor=monitor,
            primitives=primitives,
            inference_meta=inference_meta,
        )
        log_fn(
            task_id=str(tid),
            skill=str(skill),
            consultant_role=str(consultant_role),
            requester_role=str(requester_role),
            outcome=str(outcome),
            reason=str(reason or ""),
            skipped=bool(skipped),
            rerun_requested=rerun_requested,
            confidence=confidence,
            gate_reasons=list(gate_reasons) if gate_reasons is not None else None,
            avg_token_entropy=resolved.avg_token_entropy if resolved is not None else None,
            current_entropy=resolved.current_entropy if resolved is not None else None,
        )
        return True
    except Exception:
        log.debug("RTG-ASK-TELEMETRY consult_event emission failed", exc_info=True)
        return False
