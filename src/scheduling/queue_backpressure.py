"""HS-OD-9: Dynamic queue-state backpressure driven by the single admission ledger.

Replaces static Retry-After constants (5 s / 10 s / 30 s) behind the default-off
``dynamic_queue_backpressure`` feature flag. When enabled, backpressure delay is
derived from the single DAR-LAT-1 admission-ledger estimator
(``expected_wait_s`` / ``SlotCapacity``) with:

* Zero-delay pass-through when below queue/saturation thresholds.
* Exponential moving average (EMA) smoothing + Schmitt-trigger hysteresis to
  prevent oscillation around threshold boundaries.
* Bounded ``[min_delay_s, max_delay_s]`` clamping.
* Hold-within-budget vs 503 bounce decision (emitting ``Retry-After = ceil(s)``
  and ``retry-after-ms`` headers plus ``retry_after_basis = estimate|constant``
  beside — never inside — ``epyc.failure_provenance.v1``).
* Clean fail-safe fallback to the caller's static constant when DAR-LAT-1
  metrics are absent, stale, or non-finite.
* One ``VB-V1-BACKPRESSURE`` receipt per bounce (JSONL sink and/or progress log).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping

from src.api.admission import AdmissionController, SlotCapacity, WaitEstimate

logger = logging.getLogger(__name__)

BACKPRESSURE_RECEIPTS_ENV = "ORCHESTRATOR_BACKPRESSURE_RECEIPTS_PATH"
BACKPRESSURE_RECEIPT_SCHEMA = "epyc.vb_v1_backpressure.v1"

#: Default static fallback constants preserved from legacy handlers.
DEFAULT_CONTENTION_FALLBACK_S = 5.0
DEFAULT_OVERFLOW_FALLBACK_S = 10.0
DEFAULT_CHAT_503_FALLBACK_S = 30.0


def dynamic_backpressure_enabled() -> bool:
    """Return True when the HS-OD-9 feature flag is enabled."""
    from src.features import features

    return bool(getattr(features(), "dynamic_queue_backpressure", False))


@dataclass(frozen=True)
class DynamicBackpressureConfig:
    """Bounds, thresholds, smoothing, and staleness policy for HS-OD-9."""

    min_delay_s: float = 0.25
    max_delay_s: float = 60.0
    enter_saturation: float = 1.0
    exit_saturation: float = 0.75
    enter_delay_s: float = 0.10
    exit_delay_s: float = 0.05
    pass_through_max_queued: int = 0
    ema_alpha: float = 0.4
    deadband_s: float = 0.0
    stale_after_s: float = 15.0
    default_fallback_s: float = DEFAULT_CONTENTION_FALLBACK_S
    kv_pressure_threshold: float = 0.85
    kv_pressure_max_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.min_delay_s <= 0.0:
            raise ValueError("min_delay_s must be > 0")
        if self.max_delay_s < self.min_delay_s:
            raise ValueError("max_delay_s must be >= min_delay_s")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.exit_saturation > self.enter_saturation:
            raise ValueError("exit_saturation must be <= enter_saturation")
        if self.stale_after_s <= 0.0:
            raise ValueError("stale_after_s must be > 0")
        if self.default_fallback_s <= 0.0:
            raise ValueError("default_fallback_s must be > 0")


@dataclass(frozen=True)
class QueueMetrics:
    """Normalized queue + DAR-LAT-1 input consumed by the backpressure controller."""

    role: str = ""
    backend_url: str = ""
    queued: int = 0
    running: int = 0
    limit: int = 0
    kv_occupancy: float | None = None
    expected_latency_s: float | None = None
    expected_wait_s: float | None = None
    observed_at_monotonic: float | None = None
    basis: str = "dar_lat_1"
    source: str = "admission_ledger"
    stale: bool = False

    @classmethod
    def from_wait_estimate(cls, estimate: WaitEstimate) -> QueueMetrics:
        snap = estimate.snapshot
        return cls(
            role=snap.role if snap is not None else "",
            backend_url=snap.backend_url if snap is not None else "",
            queued=snap.queued if snap is not None else 0,
            running=snap.running if snap is not None else 0,
            limit=snap.limit if snap is not None else 0,
            kv_occupancy=snap.kv_occupancy if snap is not None else None,
            expected_latency_s=snap.expected_latency_s if snap is not None else None,
            expected_wait_s=estimate.expected_wait_s,
            observed_at_monotonic=snap.observed_at_monotonic if snap is not None else None,
            basis=estimate.basis,
            source=estimate.source,
            stale=estimate.stale,
        )

    @classmethod
    def from_slot_capacity(
        cls,
        snapshot: SlotCapacity,
        *,
        expected_wait_s: float | None = None,
    ) -> QueueMetrics:
        return cls(
            role=snapshot.role,
            backend_url=snapshot.backend_url,
            queued=snapshot.queued,
            running=snapshot.running,
            limit=snapshot.limit,
            kv_occupancy=snapshot.kv_occupancy,
            expected_latency_s=snapshot.expected_latency_s,
            expected_wait_s=expected_wait_s,
            observed_at_monotonic=snapshot.observed_at_monotonic,
            basis=snapshot.basis,
            source=snapshot.source,
            stale=False,
        )


@dataclass(frozen=True)
class BackpressureDecision:
    """Structured HS-OD-9 backpressure decision and telemetry payload."""

    delay_s: float
    delay_ms: int
    retry_after_s: int
    retry_after_ms: int
    retry_after_basis: str  # "estimate" | "constant" | "pass_through"
    action: str  # "pass_through" | "hold" | "bounce"
    should_hold: bool
    should_bounce: bool
    stale: bool
    fallback_reason: str | None
    queue_depth: int
    running: int
    limit: int
    saturation: float
    raw_delay_s: float | None
    smoothed_delay_s: float | None
    source: str
    basis: str
    hysteresis_active: bool

    def headers(self) -> dict[str, str]:
        """HTTP headers for a 503 bounce (empty on pass-through)."""
        if self.retry_after_s <= 0:
            return {}
        return {
            "Retry-After": str(self.retry_after_s),
            "retry-after-ms": str(self.retry_after_ms),
        }

    def telemetry(self) -> dict[str, Any]:
        """Structured telemetry dictionary (never mutates failure_provenance)."""
        return {
            "schema": "epyc.hs_od_9.backpressure.v1",
            "action": self.action,
            "delay_s": round(self.delay_s, 6),
            "delay_ms": self.delay_ms,
            "retry_after_s": self.retry_after_s,
            "retry_after_ms": self.retry_after_ms,
            "retry_after_basis": self.retry_after_basis,
            "stale": self.stale,
            "fallback_reason": self.fallback_reason,
            "queue_depth": self.queue_depth,
            "running": self.running,
            "limit": self.limit,
            "saturation": round(self.saturation, 6),
            "raw_delay_s": round(self.raw_delay_s, 6) if self.raw_delay_s is not None else None,
            "smoothed_delay_s": (
                round(self.smoothed_delay_s, 6) if self.smoothed_delay_s is not None else None
            ),
            "source": self.source,
            "basis": self.basis,
            "hysteresis_active": self.hysteresis_active,
        }


@dataclass
class _ChannelState:
    smoothed_delay_s: float | None = None
    active: bool = False
    last_reported_s: float | None = None
    last_updated_monotonic: float | None = None


def _is_valid_nonneg_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0.0
    )


def _is_valid_nonneg_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


class DynamicBackpressureController:
    """Stateful, thread-safe dynamic backpressure evaluator with EMA & hysteresis."""

    def __init__(
        self,
        config: DynamicBackpressureConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or DynamicBackpressureConfig()
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._channels: dict[str, _ChannelState] = {}

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._channels.clear()
            else:
                self._channels.pop(key, None)

    def _clamp(self, value: float) -> float:
        return min(self.config.max_delay_s, max(self.config.min_delay_s, float(value)))

    def _compute_raw_delay(
        self, metrics: QueueMetrics
    ) -> tuple[float | None, str | None, float]:
        """Validate metrics and derive raw delay (seconds) plus fallback reason if invalid."""
        if not _is_valid_nonneg_int(metrics.queued) or not _is_valid_nonneg_int(metrics.running):
            return None, "invalid", 0.0
        if not _is_valid_nonneg_int(metrics.limit):
            return None, "invalid", 0.0

        saturation = (
            float(metrics.running) / float(metrics.limit)
            if metrics.limit > 0
            else (1.0 if metrics.queued > 0 else 0.0)
        )

        if metrics.stale:
            return None, "stale", saturation

        now = self._clock()
        if metrics.observed_at_monotonic is not None:
            if not _is_valid_nonneg_number(metrics.observed_at_monotonic):
                return None, "invalid", saturation
            age_s = now - float(metrics.observed_at_monotonic)
            if age_s < -1.0 or age_s > self.config.stale_after_s:
                return None, "stale", saturation

        if metrics.kv_occupancy is not None:
            if (
                not _is_valid_nonneg_number(metrics.kv_occupancy)
                or float(metrics.kv_occupancy) > 1.0
            ):
                return None, "invalid", saturation

        if metrics.expected_wait_s is not None:
            if not _is_valid_nonneg_number(metrics.expected_wait_s):
                return None, "invalid", saturation
            return float(metrics.expected_wait_s), None, saturation

        # Derive from the single DAR-LAT-1 slot-capacity + latency parameters.
        if (
            metrics.limit > 0
            and metrics.running < metrics.limit
            and metrics.queued <= self.config.pass_through_max_queued
            and (
                metrics.kv_occupancy is None
                or metrics.kv_occupancy < self.config.kv_pressure_threshold
            )
        ):
            return 0.0, None, saturation

        if metrics.expected_latency_s is None:
            return None, "absent", saturation
        if not _is_valid_nonneg_number(metrics.expected_latency_s):
            return None, "invalid", saturation

        effective_limit = max(1, metrics.limit)
        in_flight_ahead = 1 if (metrics.limit == 0 or metrics.running >= effective_limit) else 0
        queue_ahead = metrics.queued + in_flight_ahead
        raw = float(metrics.expected_latency_s) * (queue_ahead / effective_limit)

        if (
            metrics.kv_occupancy is not None
            and metrics.kv_occupancy >= self.config.kv_pressure_threshold
            and self.config.kv_pressure_threshold < 1.0
        ):
            span = 1.0 - self.config.kv_pressure_threshold
            ratio = min(1.0, (float(metrics.kv_occupancy) - self.config.kv_pressure_threshold) / span)
            mult = 1.0 + ratio * (self.config.kv_pressure_max_multiplier - 1.0)
            raw *= mult

        return max(0.0, raw), None, saturation

    def evaluate(
        self,
        metrics: QueueMetrics | WaitEstimate | SlotCapacity | None,
        *,
        channel_key: str = "default",
        fallback_delay_s: float | None = None,
        wait_budget_s: float | None = None,
        for_bounce: bool = False,
    ) -> BackpressureDecision:
        """Evaluate queue metrics and return a bounded, smoothed backpressure decision."""
        cfg = self.config
        fallback_s = (
            float(fallback_delay_s)
            if fallback_delay_s is not None and _is_valid_nonneg_number(fallback_delay_s) and fallback_delay_s > 0
            else cfg.default_fallback_s
        )

        if metrics is None:
            return self._fallback_decision(
                fallback_s=fallback_s,
                reason="absent",
                queued=0,
                running=0,
                limit=0,
                saturation=0.0,
                source="fallback",
                basis="constant",
                for_bounce=for_bounce,
                wait_budget_s=wait_budget_s,
            )

        if isinstance(metrics, WaitEstimate):
            norm = QueueMetrics.from_wait_estimate(metrics)
        elif isinstance(metrics, SlotCapacity):
            norm = QueueMetrics.from_slot_capacity(metrics)
        else:
            norm = metrics

        raw_delay_s, invalid_reason, saturation = self._compute_raw_delay(norm)
        if raw_delay_s is None:
            return self._fallback_decision(
                fallback_s=fallback_s,
                reason=invalid_reason or "absent",
                queued=norm.queued if _is_valid_nonneg_int(norm.queued) else 0,
                running=norm.running if _is_valid_nonneg_int(norm.running) else 0,
                limit=norm.limit if _is_valid_nonneg_int(norm.limit) else 0,
                saturation=saturation,
                source=norm.source or "fallback",
                basis="constant",
                for_bounce=for_bounce,
                wait_budget_s=wait_budget_s,
            )

        with self._lock:
            state = self._channels.setdefault(channel_key, _ChannelState())
            if state.smoothed_delay_s is None:
                smoothed = raw_delay_s
            else:
                smoothed = (
                    cfg.ema_alpha * raw_delay_s
                    + (1.0 - cfg.ema_alpha) * state.smoothed_delay_s
                )
            state.smoothed_delay_s = smoothed
            state.last_updated_monotonic = self._clock()

            kv_pressured = (
                norm.kv_occupancy is not None
                and norm.kv_occupancy >= cfg.kv_pressure_threshold
            )
            over_enter = (
                norm.queued > cfg.pass_through_max_queued
                or saturation >= cfg.enter_saturation
                or raw_delay_s >= cfg.enter_delay_s
                or kv_pressured
            )
            under_exit = (
                norm.queued <= cfg.pass_through_max_queued
                and saturation <= cfg.exit_saturation
                and smoothed <= cfg.exit_delay_s
                and raw_delay_s <= cfg.exit_delay_s
                and not kv_pressured
            )

            if not state.active:
                active = over_enter
            else:
                active = not under_exit
            state.active = active

            if not active and not for_bounce:
                state.last_reported_s = 0.0
                return BackpressureDecision(
                    delay_s=0.0,
                    delay_ms=0,
                    retry_after_s=0,
                    retry_after_ms=0,
                    retry_after_basis="pass_through",
                    action="pass_through",
                    should_hold=False,
                    should_bounce=False,
                    stale=False,
                    fallback_reason=None,
                    queue_depth=norm.queued,
                    running=norm.running,
                    limit=norm.limit,
                    saturation=saturation,
                    raw_delay_s=raw_delay_s,
                    smoothed_delay_s=smoothed,
                    source=norm.source,
                    basis=norm.basis,
                    hysteresis_active=False,
                )

            clamped = self._clamp(smoothed)
            if (
                cfg.deadband_s > 0.0
                and state.last_reported_s is not None
                and state.last_reported_s > 0.0
                and abs(clamped - state.last_reported_s) < cfg.deadband_s
            ):
                delay_s = self._clamp(state.last_reported_s)
            else:
                delay_s = clamped
            state.last_reported_s = delay_s

        delay_ms = max(1, int(round(delay_s * 1000.0)))
        retry_after_s = max(1, int(math.ceil(delay_s)))

        can_hold = (
            not for_bounce
            and wait_budget_s is not None
            and _is_valid_nonneg_number(wait_budget_s)
            and delay_s <= float(wait_budget_s)
        )
        action = "hold" if can_hold else "bounce"
        return BackpressureDecision(
            delay_s=delay_s,
            delay_ms=delay_ms,
            retry_after_s=retry_after_s,
            retry_after_ms=delay_ms,
            retry_after_basis="estimate",
            action=action,
            should_hold=can_hold,
            should_bounce=not can_hold,
            stale=False,
            fallback_reason=None,
            queue_depth=norm.queued,
            running=norm.running,
            limit=norm.limit,
            saturation=saturation,
            raw_delay_s=raw_delay_s,
            smoothed_delay_s=smoothed,
            source=norm.source,
            basis=norm.basis,
            hysteresis_active=active,
        )

    def _fallback_decision(
        self,
        *,
        fallback_s: float,
        reason: str,
        queued: int,
        running: int,
        limit: int,
        saturation: float,
        source: str,
        basis: str,
        for_bounce: bool,
        wait_budget_s: float | None,
    ) -> BackpressureDecision:
        del wait_budget_s, for_bounce
        delay_ms = max(1, int(round(fallback_s * 1000.0)))
        retry_after_s = max(1, int(math.ceil(fallback_s)))
        return BackpressureDecision(
            delay_s=fallback_s,
            delay_ms=delay_ms,
            retry_after_s=retry_after_s,
            retry_after_ms=delay_ms,
            retry_after_basis="constant",
            action="bounce",
            should_hold=False,
            should_bounce=True,
            stale=(reason == "stale"),
            fallback_reason=reason,
            queue_depth=queued,
            running=running,
            limit=limit,
            saturation=saturation,
            raw_delay_s=None,
            smoothed_delay_s=None,
            source=source,
            basis=basis,
            hysteresis_active=False,
        )


_DEFAULT_CONTROLLER = DynamicBackpressureController()
_ESTIMATOR_LOCK = threading.Lock()
_CUSTOM_ESTIMATOR: Callable[[str, str], WaitEstimate | QueueMetrics | SlotCapacity | None] | None = None


def get_backpressure_controller() -> DynamicBackpressureController:
    """Return the process-wide ``DynamicBackpressureController`` singleton."""
    return _DEFAULT_CONTROLLER


def set_custom_wait_estimator(
    estimator: Callable[[str, str], WaitEstimate | QueueMetrics | SlotCapacity | None] | None,
) -> None:
    """Register or clear an injected DAR-LAT-1 wait estimator (for testing / wiring)."""
    global _CUSTOM_ESTIMATOR
    with _ESTIMATOR_LOCK:
        _CUSTOM_ESTIMATOR = estimator


def resolve_wait_metrics(
    *,
    admission: AdmissionController | None = None,
    role: str = "",
    backend_url: str = "",
    priority: str = "interactive",
) -> WaitEstimate | QueueMetrics | SlotCapacity | None:
    """Query the single DAR-LAT-1 / admission-ledger wait source."""
    with _ESTIMATOR_LOCK:
        custom = _CUSTOM_ESTIMATOR
    if custom is not None:
        return custom(role or backend_url or "default", priority)

    if admission is None:
        return None

    target = backend_url
    if not target:
        status = admission.get_status()
        if not status:
            return None
        # Aggregate worst saturated backend when no single URL is pinned.
        best_estimate: WaitEstimate | None = None
        for url in sorted(status):
            est = admission.expected_wait_s(url, priority=priority, role=role)
            if est.expected_wait_s is not None:
                if best_estimate is None or (
                    best_estimate.expected_wait_s is None
                    or est.expected_wait_s > best_estimate.expected_wait_s
                ):
                    best_estimate = est
            elif best_estimate is None:
                best_estimate = est
        return best_estimate

    return admission.expected_wait_s(target, priority=priority, role=role)


def resolve_backpressure_decision(
    *,
    admission: AdmissionController | None = None,
    role: str = "",
    backend_url: str = "",
    priority: str = "interactive",
    fallback_delay_s: float = DEFAULT_CONTENTION_FALLBACK_S,
    wait_budget_s: float | None = None,
    for_bounce: bool = True,
    controller: DynamicBackpressureController | None = None,
) -> BackpressureDecision:
    """Evaluate dynamic backpressure from the single admission-ledger source."""
    ctrl = controller or _DEFAULT_CONTROLLER
    metrics = resolve_wait_metrics(
        admission=admission,
        role=role,
        backend_url=backend_url,
        priority=priority,
    )
    key = role or backend_url or "default"
    return ctrl.evaluate(
        metrics,
        channel_key=key,
        fallback_delay_s=fallback_delay_s,
        wait_budget_s=wait_budget_s,
        for_bounce=for_bounce,
    )


def evaluate_predispatch_backpressure(
    *,
    admission: AdmissionController | None = None,
    role: str = "",
    backend_url: str = "",
    priority: str = "interactive",
    fallback_delay_s: float = DEFAULT_CONTENTION_FALLBACK_S,
    wait_budget_s: float | None = None,
    controller: DynamicBackpressureController | None = None,
) -> BackpressureDecision:
    """Pre-dispatch queue check: pass through when cold-start or below threshold.

    When DAR-LAT-1 latency metrics are absent AND the admission ledger has
    available slots with zero queued requests, cold-start traffic passes through
    with zero delay instead of failing closed into 503. When saturated (no free
    slots or queued > 0) with absent/stale metrics, it falls back safely to
    ``fallback_delay_s`` (``retry_after_basis = "constant"``).
    """
    ctrl = controller or _DEFAULT_CONTROLLER
    metrics = resolve_wait_metrics(
        admission=admission,
        role=role,
        backend_url=backend_url,
        priority=priority,
    )
    key = role or backend_url or "default"

    if metrics is None:
        return BackpressureDecision(
            delay_s=0.0,
            delay_ms=0,
            retry_after_s=0,
            retry_after_ms=0,
            retry_after_basis="pass_through",
            action="pass_through",
            should_hold=False,
            should_bounce=False,
            stale=False,
            fallback_reason="absent_cold_start",
            queue_depth=0,
            running=0,
            limit=0,
            saturation=0.0,
            raw_delay_s=None,
            smoothed_delay_s=None,
            source="admission_ledger",
            basis="pass_through",
            hysteresis_active=False,
        )

    decision = ctrl.evaluate(
        metrics,
        channel_key=key,
        fallback_delay_s=fallback_delay_s,
        wait_budget_s=wait_budget_s,
        for_bounce=False,
    )
    if (
        decision.retry_after_basis == "constant"
        and decision.queue_depth == 0
        and (decision.limit == 0 or decision.running < decision.limit)
    ):
        return BackpressureDecision(
            delay_s=0.0,
            delay_ms=0,
            retry_after_s=0,
            retry_after_ms=0,
            retry_after_basis="pass_through",
            action="pass_through",
            should_hold=False,
            should_bounce=False,
            stale=decision.stale,
            fallback_reason=decision.fallback_reason,
            queue_depth=decision.queue_depth,
            running=decision.running,
            limit=decision.limit,
            saturation=decision.saturation,
            raw_delay_s=decision.raw_delay_s,
            smoothed_delay_s=decision.smoothed_delay_s,
            source=decision.source,
            basis="pass_through",
            hysteresis_active=False,
        )
    return decision


async def hold_in_queue_if_budget_fits(
    decision: BackpressureDecision,
    *,
    wait_budget_s: float | None,
    recheck: Callable[[], BackpressureDecision] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    poll_interval_s: float = 0.05,
) -> tuple[bool, BackpressureDecision, float]:
    """Hold pre-stream when ``decision.should_hold`` is True.

    Returns ``(admitted, final_decision, waited_s)``.
    """
    if not decision.should_hold or wait_budget_s is None or wait_budget_s <= 0.0:
        return (not decision.should_bounce), decision, 0.0

    sleep = sleep_fn or asyncio.sleep
    started = time.monotonic()
    deadline = started + min(float(wait_budget_s), decision.delay_s)
    current = decision

    while time.monotonic() < deadline:
        if cancel_check is not None and cancel_check():
            return False, current, time.monotonic() - started
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        await sleep(min(poll_interval_s, remaining))
        if recheck is not None:
            current = recheck()
            if not current.should_bounce and not current.should_hold:
                return True, current, time.monotonic() - started

    waited_s = time.monotonic() - started
    if recheck is not None:
        current = recheck()
        if current.should_bounce:
            return False, current, waited_s
    return True, current, waited_s


def record_backpressure_bounce(
    decision: BackpressureDecision,
    *,
    route: str,
    error_kind: str,
    role: str = "",
    task_id: str = "",
    failure_provenance: Mapping[str, Any] | None = None,
    progress_logger: Any | None = None,
    receipts_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emit one ``VB-V1-BACKPRESSURE`` receipt per bounce (never raises).

    ``retry_after_ms`` and ``retry_after_basis`` are placed beside, never
    inside, ``failure_provenance``.
    """
    receipt: dict[str, Any] = {
        "schema": BACKPRESSURE_RECEIPT_SCHEMA,
        "event": "VB-V1-BACKPRESSURE",
        "ts_epoch": time.time(),
        "route": route,
        "error_kind": error_kind,
        "role": role,
        "task_id": task_id,
        "retry_after_s": decision.retry_after_s,
        "retry_after_ms": decision.retry_after_ms,
        "retry_after_basis": decision.retry_after_basis,
        "backpressure": decision.telemetry(),
    }
    if failure_provenance is not None:
        receipt["failure_provenance"] = dict(failure_provenance)

    target_path = receipts_path or os.environ.get(BACKPRESSURE_RECEIPTS_ENV, "").strip()
    if target_path:
        try:
            path = Path(target_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            line = (json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except Exception:
            logger.debug("Failed writing VB-V1-BACKPRESSURE receipt", exc_info=True)

    if progress_logger is not None:
        try:
            from orchestration.repl_memory.progress_logger import EventType, ProgressEntry

            progress_logger.log(
                ProgressEntry(
                    event_type=EventType.ROUTING_FALLBACK,
                    task_id=task_id or f"backpressure:{route}",
                    data={
                        "kind": "vb_v1_backpressure",
                        "route": route,
                        "error_kind": error_kind,
                        "role": role,
                        "retry_after_s": decision.retry_after_s,
                        "retry_after_ms": decision.retry_after_ms,
                        "retry_after_basis": decision.retry_after_basis,
                    },
                    outcome="failure",
                    outcome_details=f"{error_kind}: retry_after_ms={decision.retry_after_ms}",
                )
            )
            flush = getattr(progress_logger, "flush", None)
            if callable(flush):
                flush()
        except Exception:
            logger.debug("Failed logging VB-V1-BACKPRESSURE progress entry", exc_info=True)

    return receipt
