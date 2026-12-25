"""Ordered 3-stage barge-in cancellation chain and latency metrics (CS-23).

Implements the explicit barge-in cancellation order required by CS-23 / CS-18:
  1. ``stop_queued_audio`` — immediately flush/stop queued audio playback.
  2. ``cancel_interlocutor_and_vocoder`` — cancel active interlocutor generation
     and vocoder/TTS synthesis concurrently so neither blocks on the other.
  3. ``cancel_orchestrator_call`` — cancel the downstream orchestrator
     ``/v1/voice/turn`` call per CS-18 policy without tripping degraded-mode
     circuit breakers.

Partial-stage failures are isolated: every remaining stage still executes in
strict 1 -> 2 -> 3 order and turn state is always released cleanly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any

from src.voice.contracts import RetainCancelChoice


STAGE_STOP_QUEUED_AUDIO = "stop_queued_audio"
STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER = "cancel_interlocutor_and_vocoder"
STAGE_CANCEL_ORCHESTRATOR_CALL = "cancel_orchestrator_call"

BARGE_IN_STAGE_ORDER: tuple[str, str, str] = (
    STAGE_STOP_QUEUED_AUDIO,
    STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER,
    STAGE_CANCEL_ORCHESTRATOR_CALL,
)
BARGE_IN_SLO_MS = 150.0


def _require_non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _nearest_rank_percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile matching repo telemetry conventions."""
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    idx = max(1, math.ceil((pct / 100.0) * len(sorted_values))) - 1
    return sorted_values[idx]


@dataclass(frozen=True)
class BargeInResult:
    """Per-barge-in stage ordering proof, monotonic latencies, and outcome."""

    session_id: str
    turn_id: str
    choice: RetainCancelChoice = RetainCancelChoice.CANCEL
    retained: bool = False
    had_active_turn: bool = True
    backend_name: str | None = None
    stage_order: tuple[str, ...] = ()
    audio_stopped_ms: float = 0.0
    interlocutor_vocoder_stopped_ms: float | None = None
    orchestrator_cancelled_ms: float | None = None
    total_cancel_ms: float = 0.0
    stage_durations_ms: dict[str, float] = field(default_factory=dict)
    stage_errors: dict[str, str] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    partial_failure: bool = False
    completed_cleanly: bool = True
    turn_released: bool = False
    circuit_tripped: bool = False

    def has_strict_stage_order(self) -> bool:
        """Verify stage execution order and monotonic non-decreasing timestamps."""
        if self.retained:
            return self.stage_order == ()
        if not self.had_active_turn:
            return self.stage_order == (STAGE_STOP_QUEUED_AUDIO,) and self.audio_stopped_ms >= 0.0
        if self.stage_order != BARGE_IN_STAGE_ORDER:
            return False
        if (
            self.interlocutor_vocoder_stopped_ms is None
            or self.orchestrator_cancelled_ms is None
        ):
            return False
        return (
            0.0
            <= self.audio_stopped_ms
            <= self.interlocutor_vocoder_stopped_ms
            <= self.orchestrator_cancelled_ms
            <= self.total_cancel_ms
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "choice": self.choice.value,
            "retained": self.retained,
            "had_active_turn": self.had_active_turn,
            "backend_name": self.backend_name,
            "stage_order": list(self.stage_order),
            "audio_stopped_ms": self.audio_stopped_ms,
            "interlocutor_vocoder_stopped_ms": self.interlocutor_vocoder_stopped_ms,
            "orchestrator_cancelled_ms": self.orchestrator_cancelled_ms,
            "total_cancel_ms": self.total_cancel_ms,
            "stage_durations_ms": dict(self.stage_durations_ms),
            "stage_errors": dict(self.stage_errors),
            "errors": list(self.errors),
            "partial_failure": self.partial_failure,
            "completed_cleanly": self.completed_cleanly,
            "turn_released": self.turn_released,
            "circuit_tripped": self.circuit_tripped,
            "strict_order_verified": self.has_strict_stage_order(),
        }


@dataclass(frozen=True)
class BargeInLatencySummary:
    """Aggregated p50 / p95 / max latency summary across barge-in trials."""

    count: int
    percentile_method: str
    p50_ms: float
    p95_ms: float
    max_ms: float
    min_ms: float
    mean_ms: float
    audio_stopped_p50_ms: float
    audio_stopped_p95_ms: float
    audio_stopped_max_ms: float
    interlocutor_vocoder_p50_ms: float
    interlocutor_vocoder_p95_ms: float
    interlocutor_vocoder_max_ms: float
    orchestrator_cancelled_p50_ms: float
    orchestrator_cancelled_p95_ms: float
    orchestrator_cancelled_max_ms: float
    all_ordered: bool
    all_clean: bool
    samples_ms: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "percentile_method": self.percentile_method,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "min_ms": self.min_ms,
            "mean_ms": self.mean_ms,
            "audio_stopped_ms": {
                "p50": self.audio_stopped_p50_ms,
                "p95": self.audio_stopped_p95_ms,
                "max": self.audio_stopped_max_ms,
            },
            "interlocutor_vocoder_stopped_ms": {
                "p50": self.interlocutor_vocoder_p50_ms,
                "p95": self.interlocutor_vocoder_p95_ms,
                "max": self.interlocutor_vocoder_max_ms,
            },
            "orchestrator_cancelled_ms": {
                "p50": self.orchestrator_cancelled_p50_ms,
                "p95": self.orchestrator_cancelled_p95_ms,
                "max": self.orchestrator_cancelled_max_ms,
            },
            "all_ordered": self.all_ordered,
            "all_clean": self.all_clean,
            "samples_ms": list(self.samples_ms),
        }


def summarize_barge_in_latencies(results: Sequence[BargeInResult]) -> BargeInLatencySummary:
    """Compute p50 / p95 / max latency statistics across active barge-in results."""
    if not results:
        raise ValueError("results must be non-empty")

    totals = sorted(r.total_cancel_ms for r in results)
    stage1 = sorted(r.audio_stopped_ms for r in results)
    stage2_raw = [
        r.interlocutor_vocoder_stopped_ms
        for r in results
        if r.interlocutor_vocoder_stopped_ms is not None
    ]
    stage3_raw = [
        r.orchestrator_cancelled_ms
        for r in results
        if r.orchestrator_cancelled_ms is not None
    ]
    stage2 = sorted(stage2_raw) if stage2_raw else [0.0]
    stage3 = sorted(stage3_raw) if stage3_raw else [0.0]

    return BargeInLatencySummary(
        count=len(results),
        percentile_method="nearest-rank",
        p50_ms=round(_nearest_rank_percentile(totals, 50.0), 4),
        p95_ms=round(_nearest_rank_percentile(totals, 95.0), 4),
        max_ms=round(totals[-1], 4),
        min_ms=round(totals[0], 4),
        mean_ms=round(sum(totals) / len(totals), 4),
        audio_stopped_p50_ms=round(_nearest_rank_percentile(stage1, 50.0), 4),
        audio_stopped_p95_ms=round(_nearest_rank_percentile(stage1, 95.0), 4),
        audio_stopped_max_ms=round(stage1[-1], 4),
        interlocutor_vocoder_p50_ms=round(_nearest_rank_percentile(stage2, 50.0), 4),
        interlocutor_vocoder_p95_ms=round(_nearest_rank_percentile(stage2, 95.0), 4),
        interlocutor_vocoder_max_ms=round(stage2[-1], 4),
        orchestrator_cancelled_p50_ms=round(_nearest_rank_percentile(stage3, 50.0), 4),
        orchestrator_cancelled_p95_ms=round(_nearest_rank_percentile(stage3, 95.0), 4),
        orchestrator_cancelled_max_ms=round(stage3[-1], 4),
        all_ordered=all(r.has_strict_stage_order() for r in results),
        all_clean=all(r.completed_cleanly for r in results),
        samples_ms=tuple(round(r.total_cancel_ms, 4) for r in results),
    )


def assert_barge_in_slo(
    summary: BargeInLatencySummary, max_ms: float = BARGE_IN_SLO_MS
) -> None:
    """Check audio stop and vocoder cancellation timing. Probe slot reuse separately."""
    if not (
        summary.all_clean
        and summary.all_ordered
        and 0 <= summary.audio_stopped_max_ms < max_ms
        and 0 <= summary.interlocutor_vocoder_max_ms < max_ms
    ):
        raise AssertionError(f"barge-in must stop audio and the vocoder in under {max_ms:g} ms")


def run_concurrent_stage2(
    cancel_generation: Callable[[], None] | None,
    cancel_vocoder: Callable[[], None] | None,
    *,
    timeout_s: float | None = None,
) -> dict[str, str]:
    """Cancel generation and vocoder concurrently so neither blocks on the other."""
    tasks: list[tuple[str, Callable[[], None]]] = []
    if cancel_generation is not None:
        tasks.append(("generation", cancel_generation))
    if cancel_vocoder is not None:
        tasks.append(("vocoder", cancel_vocoder))
    if not tasks:
        return {}
    if timeout_s is not None and (isinstance(timeout_s, bool) or timeout_s <= 0):
        raise ValueError("timeout_s must be > 0 when provided")

    sub_errors: dict[str, str] = {}
    lock = threading.Lock()
    workers: list[tuple[str, threading.Thread]] = []

    def _run(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            with lock:
                sub_errors[name] = f"{name} cancellation failed: {exc}"

    for name, fn in tasks:
        thread = threading.Thread(
            target=_run,
            args=(name, fn),
            name=f"voice-barge-in-{name}",
            daemon=True,
        )
        workers.append((name, thread))

    for _, thread in workers:
        thread.start()

    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
    for name, thread in workers:
        if deadline is None:
            thread.join()
        else:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                with lock:
                    sub_errors.setdefault(
                        name,
                        f"{name} cancellation timed out after {timeout_s:.3f}s",
                    )

    return sub_errors


class BargeInCancellationChain:
    """Explicit 3-stage ordered barge-in cancellation coordinator."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        concurrent_stage2: bool = True,
        stage2_timeout_s: float | None = None,
    ) -> None:
        self._clock = clock
        self._concurrent_stage2 = concurrent_stage2
        self._stage2_timeout_s = stage2_timeout_s

    def execute(
        self,
        *,
        session_id: str,
        turn_id: str,
        stop_queued_audio: Callable[[], None],
        cancel_generation: Callable[[], None] | None = None,
        cancel_vocoder: Callable[[], None] | None = None,
        cancel_orchestrator_call: Callable[[], None] | None = None,
        had_active_turn: bool = True,
        backend_name: str | None = None,
        concurrent_stage2: bool | None = None,
        stage2_timeout_s: float | None = None,
        on_cleanup_complete: Callable[[], bool] | None = None,
    ) -> BargeInResult:
        """Run Stage 1 -> Stage 2 -> Stage 3 in strict order, isolating stage errors."""
        _require_non_empty(session_id, "session_id")
        _require_non_empty(turn_id, "turn_id")

        use_concurrent = (
            self._concurrent_stage2 if concurrent_stage2 is None else concurrent_stage2
        )
        effective_timeout = (
            self._stage2_timeout_s if stage2_timeout_s is None else stage2_timeout_s
        )

        stage_order: list[str] = []
        stage_durations_ms: dict[str, float] = {}
        stage_errors: dict[str, str] = {}
        errors: list[str] = []

        t0 = self._clock()
        audio_stopped_ms = 0.0
        interlocutor_vocoder_stopped_ms: float | None = None
        orchestrator_cancelled_ms: float | None = None
        turn_released = not had_active_turn

        try:
            # Stage 1: stop queued audio playback immediately so the user hears silence first.
            try:
                stop_queued_audio()
            except Exception as exc:
                msg = f"queued audio cancellation failed: {exc}"
                stage_errors[STAGE_STOP_QUEUED_AUDIO] = msg
                errors.append(msg)
            t1 = self._clock()
            audio_stopped_ms = max(0.0, (t1 - t0) * 1000.0)
            stage_order.append(STAGE_STOP_QUEUED_AUDIO)
            stage_durations_ms[STAGE_STOP_QUEUED_AUDIO] = audio_stopped_ms

            if had_active_turn:
                # Stage 2: cancel interlocutor generation and vocoder without blocking on each other.
                stage2_start_ms = audio_stopped_ms
                if use_concurrent:
                    sub_errors = run_concurrent_stage2(
                        cancel_generation,
                        cancel_vocoder,
                        timeout_s=effective_timeout,
                    )
                    for sub_name, msg in sub_errors.items():
                        stage_errors[sub_name] = msg
                        errors.append(msg)
                else:
                    for sub_name, fn in (
                        ("generation", cancel_generation),
                        ("vocoder", cancel_vocoder),
                    ):
                        if fn is None:
                            continue
                        try:
                            fn()
                        except Exception as exc:
                            msg = f"{sub_name} cancellation failed: {exc}"
                            stage_errors[sub_name] = msg
                            errors.append(msg)

                t2 = self._clock()
                interlocutor_vocoder_stopped_ms = max(stage2_start_ms, (t2 - t0) * 1000.0)
                stage_order.append(STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER)
                stage_durations_ms[STAGE_CANCEL_INTERLOCUTOR_AND_VOCODER] = (
                    interlocutor_vocoder_stopped_ms - stage2_start_ms
                )

                # Stage 3: cancel downstream orchestrator /v1/voice/turn call per CS-18 policy.
                stage3_start_ms = interlocutor_vocoder_stopped_ms
                if cancel_orchestrator_call is not None:
                    try:
                        cancel_orchestrator_call()
                    except Exception as exc:
                        msg = f"orchestrator cancellation failed: {exc}"
                        stage_errors[STAGE_CANCEL_ORCHESTRATOR_CALL] = msg
                        errors.append(msg)
                t3 = self._clock()
                orchestrator_cancelled_ms = max(stage3_start_ms, (t3 - t0) * 1000.0)
                stage_order.append(STAGE_CANCEL_ORCHESTRATOR_CALL)
                stage_durations_ms[STAGE_CANCEL_ORCHESTRATOR_CALL] = (
                    orchestrator_cancelled_ms - stage3_start_ms
                )
        finally:
            if on_cleanup_complete is not None:
                try:
                    turn_released = bool(on_cleanup_complete())
                except Exception as exc:
                    msg = f"turn release failed: {exc}"
                    stage_errors["turn_release"] = msg
                    errors.append(msg)

        t_end = self._clock()
        last_stage_ms = (
            orchestrator_cancelled_ms
            if orchestrator_cancelled_ms is not None
            else (
                interlocutor_vocoder_stopped_ms
                if interlocutor_vocoder_stopped_ms is not None
                else audio_stopped_ms
            )
        )
        total_cancel_ms = max(last_stage_ms, (t_end - t0) * 1000.0)

        return BargeInResult(
            session_id=session_id,
            turn_id=turn_id,
            choice=RetainCancelChoice.CANCEL,
            retained=False,
            had_active_turn=had_active_turn,
            backend_name=backend_name,
            stage_order=tuple(stage_order),
            audio_stopped_ms=audio_stopped_ms,
            interlocutor_vocoder_stopped_ms=interlocutor_vocoder_stopped_ms,
            orchestrator_cancelled_ms=orchestrator_cancelled_ms,
            total_cancel_ms=total_cancel_ms,
            stage_durations_ms=stage_durations_ms,
            stage_errors=stage_errors,
            errors=tuple(errors),
            partial_failure=bool(errors),
            completed_cleanly=not errors,
            turn_released=turn_released,
            circuit_tripped=False,
        )
