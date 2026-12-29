"""SLA-UCB shadow scorer (default OFF, advisory only).

Shared V^-1 (Sherman-Morrison) ridge heads for quality, on-time, token cost and
reliability. LCB floors (maximised heads) / UCB ceiling (cost) certify candidates;
optimistic quality ranks certified ones. Hard guards (explicit role, vision,
long-context) are applied BEFORE scoring and are never bypassed. Never mutates
live routing: returns a decision record for shadow comparison only.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

SHADOW_ENV_FLAG = "ORCHESTRATOR_SLA_UCB_SHADOW"
HEADS = ("quality", "on_time", "token_cost", "reliability")
_MAXIMISED = ("quality", "on_time", "reliability")


def shadow_enabled(env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(SHADOW_ENV_FLAG, "0")).strip().lower() in {"1", "true", "on", "yes"}


@dataclass(frozen=True)
class Descriptor:
    """Per-request constraints in observed units."""

    quality_floor: float = 0.5
    on_time_floor: float = 0.8
    reliability_floor: float = 0.8
    token_cost_ceiling: float = float("inf")


@dataclass(frozen=True)
class RequestGuards:
    explicit_role: str | None = None
    needs_vision: bool = False
    needs_long_context: bool = False


@dataclass(frozen=True)
class Candidate:
    role: str
    features: np.ndarray
    vision: bool = False
    long_context: bool = False


@dataclass
class ShadowDecision:
    role: str | None
    status: str  # certified|abstain|safe_baseline|guard_explicit|guard_empty|disabled
    guard: str | None = None
    certified: list[str] = field(default_factory=list)


class SlaUcbShadow:
    def __init__(self, dim: int, lam: float = 1.0, beta: float = 1.0, enabled: bool | None = None):
        self.dim, self.beta = dim, float(beta)
        self.enabled = shadow_enabled() if enabled is None else bool(enabled)
        self.vinv = np.eye(dim) / lam
        self.b = np.zeros((dim, len(HEADS)))
        self.theta = np.zeros((dim, len(HEADS)))
        self.n = 0

    def update(self, x: np.ndarray, outcomes: Mapping[str, float]) -> None:
        """Full outcome vector required (no partial updates)."""
        if set(outcomes) != set(HEADS) or not all(math.isfinite(float(v)) for v in outcomes.values()):
            raise ValueError("update requires complete finite outcome vector")
        x = np.asarray(x, dtype=float)
        vx = self.vinv @ x
        self.vinv -= np.outer(vx, vx) / (1.0 + float(x @ vx))
        self.b += np.outer(x, [float(outcomes[h]) for h in HEADS])
        self.theta = self.vinv @ self.b
        self.n += 1

    def bounds(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean = X @ self.theta
        width = self.beta * np.sqrt(np.maximum(np.einsum("kp,kp->k", X @ self.vinv, X), 0.0))
        return mean - width[:, None], mean + width[:, None], mean

    def select(
        self,
        candidates: Sequence[Candidate],
        desc: Descriptor,
        guards: RequestGuards | None = None,
        safe_baseline: str | None = None,
    ) -> ShadowDecision:
        if not self.enabled:
            return ShadowDecision(None, "disabled")
        g = guards or RequestGuards()
        if g.explicit_role:  # hard guard: explicit role is never overridden
            return ShadowDecision(g.explicit_role, "guard_explicit", guard="explicit_role")
        pool = [
            c
            for c in candidates
            if (not g.needs_vision or c.vision) and (not g.needs_long_context or c.long_context)
        ]
        guard = "vision" if g.needs_vision else ("long_context" if g.needs_long_context else None)
        if not pool:
            return ShadowDecision(None, "guard_empty", guard=guard)
        X = np.stack([np.asarray(c.features, dtype=float) for c in pool])
        lcb, ucb, _ = self.bounds(X)
        qi, oi, ti, ri = (HEADS.index(h) for h in ("quality", "on_time", "token_cost", "reliability"))
        ok = (
            (lcb[:, qi] >= desc.quality_floor)
            & (lcb[:, oi] >= desc.on_time_floor)
            & (lcb[:, ri] >= desc.reliability_floor)
            & (ucb[:, ti] <= desc.token_cost_ceiling)
        )
        if ok.any():
            idx = np.flatnonzero(ok)
            best = idx[int(np.argmax(ucb[idx, qi]))]
            return ShadowDecision(pool[best].role, "certified", guard, [pool[i].role for i in idx])
        roles = {c.role for c in pool}
        if safe_baseline in roles:  # only guard-admissible baseline
            return ShadowDecision(safe_baseline, "safe_baseline", guard)
        return ShadowDecision(None, "abstain", guard)
