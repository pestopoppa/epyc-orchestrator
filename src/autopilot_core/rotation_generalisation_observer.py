"""AP-70 (S3-AP-08): rotation-boundary generalisation drop, observe-only.

At every core eval-slice rotation boundary the outgoing incumbent is scored on
both the outgoing draw and the incoming draw.  The per-boundary drop is

    drop = q(outgoing rotation) - q(incoming rotation)

journalled with both rotation indices.  The study reports mean drop +/- SE over
K boundaries, where K is fixed (predeclared) before any boundary is read, and
flags a statistically significant generalisation drop with a one-sided
Student-t test (H1: mean drop > 0).

This module is pure and observe-only: it never touches fitness, archive,
baseline, or promotion state.  Every emitted record carries
``affects_selection=False``; a consumer that wants to act on the flag needs a
separately approved protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import fmean, stdev
from typing import Any

SCHEMA_VERSION = "ap70.rotation_generalisation.v1"
DROP_DEFINITION = "q_outgoing_rotation - q_incoming_rotation"
DEFAULT_ALPHA = 0.05

STATUS_INCOMPLETE = "incomplete"
STATUS_COMPLETE = "complete"


class RotationObserverError(ValueError):
    """Raised for contract violations (bad plan, out-of-order or duplicate boundary)."""


# ---------------------------------------------------------------------------
# Student-t one-sided p-value (no scipy dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: int) -> float:
    """Survival function P(T > t) for Student-t with ``df`` degrees of freedom."""
    if df < 1:
        raise RotationObserverError("df must be >= 1")
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * _reg_inc_beta(df / 2.0, 0.5, x)
    return tail if t >= 0 else 1.0 - tail


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _finite_score(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RotationObserverError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise RotationObserverError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class RotationPlan:
    """Predeclared study plan. K is fixed before any boundary is read."""

    study_id: str
    planned_k: int
    alpha: float = DEFAULT_ALPHA

    def __post_init__(self) -> None:
        if not isinstance(self.study_id, str) or not self.study_id.strip():
            raise RotationObserverError("study_id must be a non-empty string")
        if isinstance(self.planned_k, bool) or not isinstance(self.planned_k, int):
            raise RotationObserverError("planned_k must be an int")
        if self.planned_k < 2:
            raise RotationObserverError("planned_k must be >= 2 (SE needs two boundaries)")
        if not (0.0 < float(self.alpha) < 1.0):
            raise RotationObserverError("alpha must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "study_id": self.study_id,
            "planned_k": self.planned_k,
            "alpha": float(self.alpha),
            "drop_definition": DROP_DEFINITION,
            "test": "one_sided_student_t_mean_drop_gt_0",
            "affects_selection": False,
        }


@dataclass(frozen=True)
class BoundaryObservation:
    """One rotation boundary: outgoing incumbent scored on both draws."""

    boundary_index: int
    outgoing_rotation: int
    incoming_rotation: int
    q_outgoing: float
    q_incoming: float
    incumbent_id: str = ""

    @property
    def drop(self) -> float:
        return self.q_outgoing - self.q_incoming

    def to_dict(self, study_id: str) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event": "ap70_rotation_boundary",
            "study_id": study_id,
            "boundary_index": self.boundary_index,
            "outgoing_rotation": self.outgoing_rotation,
            "incoming_rotation": self.incoming_rotation,
            "incumbent_id": self.incumbent_id,
            "q_outgoing": self.q_outgoing,
            "q_incoming": self.q_incoming,
            "drop": self.drop,
            "affects_selection": False,
        }


@dataclass
class RotationGeneralisationObserver:
    """Accumulates boundary observations for a predeclared plan. Observe-only."""

    plan: RotationPlan
    _observations: list[BoundaryObservation] = field(default_factory=list, repr=False)

    @property
    def observations(self) -> tuple[BoundaryObservation, ...]:
        return tuple(self._observations)

    @property
    def is_complete(self) -> bool:
        return len(self._observations) >= self.plan.planned_k

    def record_boundary(
        self,
        *,
        outgoing_rotation: int,
        incoming_rotation: int,
        q_outgoing: Any,
        q_incoming: Any,
        incumbent_id: str = "",
    ) -> dict[str, Any]:
        """Record one boundary and return its journal row. Never mutates selection."""
        if self.is_complete:
            raise RotationObserverError(
                f"planned_k={self.plan.planned_k} already reached; K is fixed before reading"
            )
        for name, val in (("outgoing_rotation", outgoing_rotation), ("incoming_rotation", incoming_rotation)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise RotationObserverError(f"{name} must be a non-negative int")
        if incoming_rotation != outgoing_rotation + 1:
            raise RotationObserverError("incoming_rotation must equal outgoing_rotation + 1")
        if self._observations and outgoing_rotation <= self._observations[-1].outgoing_rotation:
            raise RotationObserverError("boundaries must be strictly increasing in rotation index")
        obs = BoundaryObservation(
            boundary_index=len(self._observations),
            outgoing_rotation=outgoing_rotation,
            incoming_rotation=incoming_rotation,
            q_outgoing=_finite_score("q_outgoing", q_outgoing),
            q_incoming=_finite_score("q_incoming", q_incoming),
            incumbent_id=str(incumbent_id or ""),
        )
        self._observations.append(obs)
        return obs.to_dict(self.plan.study_id)

    def summary(self) -> dict[str, Any]:
        """Mean drop +/- SE over exactly K boundaries; ``None`` statistics until complete."""
        k = self.plan.planned_k
        drops = [o.drop for o in self._observations]
        base: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "study_id": self.plan.study_id,
            "planned_k": k,
            "alpha": float(self.plan.alpha),
            "drop_definition": DROP_DEFINITION,
            "boundaries_observed": len(drops),
            "boundaries_missing": max(k - len(drops), 0),
            "affects_selection": False,
        }
        if len(drops) < k:
            base.update(
                status=STATUS_INCOMPLETE,
                mean_drop=None,
                se=None,
                t_stat=None,
                p_value_one_sided=None,
                significant_drop=False,
            )
            return base
        mean = fmean(drops)
        sd = stdev(drops)
        se = sd / math.sqrt(k)
        if se == 0.0:
            t_stat = math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0)
            p_value = 0.0 if mean > 0 else (1.0 if mean < 0 else 0.5)
        else:
            t_stat = mean / se
            p_value = t_sf(t_stat, k - 1)
        base.update(
            status=STATUS_COMPLETE,
            mean_drop=mean,
            se=se,
            t_stat=t_stat,
            p_value_one_sided=p_value,
            significant_drop=bool(mean > 0 and p_value < self.plan.alpha),
        )
        return base


def summarize_rows(plan: RotationPlan, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rebuild a summary from journalled boundary rows (replay). Rows for other studies are ignored."""
    obs = RotationGeneralisationObserver(plan)
    mine = sorted(
        (r for r in rows if r.get("study_id") == plan.study_id),
        key=lambda r: r["outgoing_rotation"] if isinstance(r.get("outgoing_rotation"), int) else -1,
    )
    for row in mine[: plan.planned_k]:
        obs.record_boundary(
            outgoing_rotation=row.get("outgoing_rotation"),
            incoming_rotation=row.get("incoming_rotation"),
            q_outgoing=row.get("q_outgoing"),
            q_incoming=row.get("q_incoming"),
            incumbent_id=row.get("incumbent_id", ""),
        )
    return obs.summary()
