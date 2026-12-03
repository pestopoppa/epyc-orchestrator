"""AP-48 — backlog-aware adaptive full/split admission controller.

Chooses, at request boundaries, between ``homogeneous_native_batch`` (one
full instance serves the request) and ``mixed_role_split`` (complementary
frontdoor/worker halves). E13's guarded split policy is the conservative burst
anchor; this controller is a pure, side-effect-free policy:

* a full instance may be scheduled only while downstream pressure is absent
  AND the calibrated probability of a frontdoor-terminal answer is high enough;
* pressure is detected from arrival rate and physical frontdoor/worker queue
  depth, with enter/exit hysteresis plus a minimum calm dwell before returning
  to full admission (prevents flapping);
* when pressure appears while a full request is active, the active request is
  drained (never preempted) and subsequent admissions switch to split halves;
* telemetry is kept per arrival regime (direct-only, mixed-pipeline,
  random-paced) so they are evaluated separately;
* any live adoption opens a new execution/speed era: adaptive throughput rows
  are tagged with ``ADAPTIVE_ERA`` and :func:`assert_era_not_mixed` refuses to
  pool them with E13 questions/hour.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

MODE_FULL = "homogeneous_native_batch"
MODE_SPLIT = "mixed_role_split"
VALID_MODES = frozenset({MODE_FULL, MODE_SPLIT})

E13_ERA = "e13_guarded_split_burst"
ADAPTIVE_ERA = "ap48_adaptive_admission_v1"


class ArrivalRegime(str, Enum):
    DIRECT_ONLY = "direct_only"
    MIXED_PIPELINE = "mixed_pipeline"
    RANDOM_PACED = "random_paced"


class EraMixingError(ValueError):
    """Raised when E13 and adaptive-era throughput rows would be pooled."""


@dataclass(frozen=True)
class AdmissionConfig:
    """Thresholds; ``*_enter`` trips pressure, ``*_exit`` clears it (hysteresis)."""

    arrival_rate_enter: float = 0.5  # requests/second
    arrival_rate_exit: float = 0.25
    frontdoor_queue_enter: int = 2
    frontdoor_queue_exit: int = 0
    worker_queue_enter: int = 1
    worker_queue_exit: int = 0
    min_p_frontdoor_terminal: float = 0.6
    calm_dwell_decisions: int = 3
    start_mode: str = MODE_SPLIT  # conservative E13 anchor
    era: str = ADAPTIVE_ERA

    def __post_init__(self) -> None:
        for name in ("arrival_rate_enter", "arrival_rate_exit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        for name in (
            "frontdoor_queue_enter",
            "frontdoor_queue_exit",
            "worker_queue_enter",
            "worker_queue_exit",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        pairs = (
            ("arrival_rate", self.arrival_rate_exit, self.arrival_rate_enter),
            ("frontdoor_queue", self.frontdoor_queue_exit, self.frontdoor_queue_enter),
            ("worker_queue", self.worker_queue_exit, self.worker_queue_enter),
        )
        for name, exit_, enter in pairs:
            if exit_ >= enter:
                raise ValueError(f"{name}: exit threshold {exit_} must be < enter threshold {enter}")
        p = self.min_p_frontdoor_terminal
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"min_p_frontdoor_terminal must be in [0, 1], got {p!r}")
        if isinstance(self.calm_dwell_decisions, bool) or not isinstance(self.calm_dwell_decisions, int) or self.calm_dwell_decisions < 1:
            raise ValueError("calm_dwell_decisions must be an int >= 1")
        if self.start_mode not in VALID_MODES:
            raise ValueError(f"start_mode must be one of {sorted(VALID_MODES)}")
        if not self.era or self.era == E13_ERA:
            raise ValueError("adaptive admission must declare a non-E13 era")


@dataclass(frozen=True)
class AdmissionSignals:
    """Observation at a request boundary."""

    arrival_rate: float
    frontdoor_queue_depth: int
    worker_queue_depth: int
    p_frontdoor_terminal: float | None
    regime: ArrivalRegime
    active_full_requests: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.arrival_rate) or self.arrival_rate < 0:
            raise ValueError(f"arrival_rate must be finite and >= 0, got {self.arrival_rate!r}")
        for name in ("frontdoor_queue_depth", "worker_queue_depth", "active_full_requests"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        p = self.p_frontdoor_terminal
        if p is not None and (not math.isfinite(p) or not 0.0 <= p <= 1.0):
            raise ValueError(f"p_frontdoor_terminal must be in [0, 1] or None, got {p!r}")
        if not isinstance(self.regime, ArrivalRegime):
            raise ValueError(f"regime must be an ArrivalRegime, got {self.regime!r}")


@dataclass(frozen=True)
class AdmissionDecision:
    mode: str
    pressure: bool
    reasons: tuple[str, ...]
    drain_active_full: bool
    defer_until_drained: bool
    preempt_active: bool
    switched: bool
    regime: ArrivalRegime
    era: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "pressure": self.pressure,
            "reasons": list(self.reasons),
            "drain_active_full": self.drain_active_full,
            "defer_until_drained": self.defer_until_drained,
            "preempt_active": self.preempt_active,
            "switched": self.switched,
            "regime": self.regime.value,
            "era": self.era,
        }


@dataclass
class RegimeTelemetry:
    decisions: int = 0
    full_admissions: int = 0
    split_admissions: int = 0
    switches_to_split: int = 0
    switches_to_full: int = 0
    drains: int = 0
    deferred: int = 0
    pressure_decisions: int = 0
    low_p_terminal_blocks: int = 0

    def to_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class AdmissionTelemetry:
    era: str
    per_regime: dict[ArrivalRegime, RegimeTelemetry] = field(default_factory=dict)

    def bucket(self, regime: ArrivalRegime) -> RegimeTelemetry:
        return self.per_regime.setdefault(regime, RegimeTelemetry())

    def to_dict(self) -> dict[str, Any]:
        return {
            "era": self.era,
            "per_regime": {r.value: t.to_dict() for r, t in sorted(self.per_regime.items(), key=lambda kv: kv[0].value)},
        }


class AdaptiveAdmissionController:
    """Stateful hysteresis controller; call :meth:`decide` at each request boundary."""

    def __init__(self, config: AdmissionConfig | None = None) -> None:
        self.config = config or AdmissionConfig()
        self.mode = self.config.start_mode
        self.pressure = False
        self._calm_streak = 0
        self.telemetry = AdmissionTelemetry(era=self.config.era)

    def _pressure_reasons(self, s: AdmissionSignals) -> tuple[bool, list[str]]:
        cfg = self.config
        if not self.pressure:
            reasons = []
            if s.arrival_rate >= cfg.arrival_rate_enter:
                reasons.append("arrival_rate_enter")
            if s.frontdoor_queue_depth >= cfg.frontdoor_queue_enter:
                reasons.append("frontdoor_queue_enter")
            if s.worker_queue_depth >= cfg.worker_queue_enter:
                reasons.append("worker_queue_enter")
            return bool(reasons), reasons
        held = []
        if s.arrival_rate > cfg.arrival_rate_exit:
            held.append("arrival_rate_above_exit")
        if s.frontdoor_queue_depth > cfg.frontdoor_queue_exit:
            held.append("frontdoor_queue_above_exit")
        if s.worker_queue_depth > cfg.worker_queue_exit:
            held.append("worker_queue_above_exit")
        if held:
            return True, held
        return False, ["pressure_cleared"]

    def decide(self, signals: AdmissionSignals) -> AdmissionDecision:
        cfg = self.config
        tel = self.telemetry.bucket(signals.regime)
        tel.decisions += 1

        pressure, reasons = self._pressure_reasons(signals)
        self.pressure = pressure
        if pressure:
            tel.pressure_decisions += 1
            self._calm_streak = 0
        else:
            self._calm_streak += 1

        p = signals.p_frontdoor_terminal
        terminal_ok = p is not None and p >= cfg.min_p_frontdoor_terminal
        previous = self.mode

        if pressure:
            target = MODE_SPLIT
        elif not terminal_ok:
            target = MODE_SPLIT
            reasons.append("p_terminal_unknown" if p is None else "p_terminal_below_min")
            tel.low_p_terminal_blocks += 1
        elif previous == MODE_SPLIT and self._calm_streak < cfg.calm_dwell_decisions:
            target = MODE_SPLIT
            reasons.append(f"calm_dwell_{self._calm_streak}/{cfg.calm_dwell_decisions}")
        else:
            target = MODE_FULL
            reasons.append("no_downstream_pressure")

        drain = target == MODE_SPLIT and signals.active_full_requests > 0
        if drain:
            reasons.append("drain_active_full_no_preempt")
            tel.drains += 1
            tel.deferred += 1

        switched = target != previous
        if switched:
            if target == MODE_SPLIT:
                tel.switches_to_split += 1
            else:
                tel.switches_to_full += 1
        if target == MODE_FULL:
            tel.full_admissions += 1
        else:
            tel.split_admissions += 1
        self.mode = target

        return AdmissionDecision(
            mode=target,
            pressure=pressure,
            reasons=tuple(reasons),
            drain_active_full=drain,
            defer_until_drained=drain,
            preempt_active=False,
            switched=switched,
            regime=signals.regime,
            era=cfg.era,
        )


def assert_era_not_mixed(rows: Iterable[Mapping[str, Any]], *, era_key: str = "era") -> str:
    """Return the single era shared by ``rows``; refuse E13/adaptive pooling.

    Rows lacking an era are refused (an unlabelled denominator cannot be
    attributed to either era).
    """
    eras: set[str] = set()
    for i, row in enumerate(rows):
        era = row.get(era_key)
        if not era:
            raise EraMixingError(f"row {i} has no {era_key!r}; cannot attribute denominator")
        eras.add(str(era))
    if not eras:
        raise EraMixingError("no rows supplied")
    if len(eras) > 1:
        raise EraMixingError(f"refusing to pool questions/hour across eras: {sorted(eras)}")
    return next(iter(eras))
