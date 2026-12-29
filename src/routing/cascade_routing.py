"""RTG-CASCADE-GAMMA-MIX-AND-LAMBDA-STOP-1: default-off Cascade Routing adapters.

After Dekoninck et al., arXiv:2410.10347 (Apache-2.0). Pure-CPU, offline; nothing here is
wired into live routing. Polarity: utility u_r = quality_r - lambda * cost_r (higher better,
lambda in R+ in quality-per-ms units).

(a) Theorem 1: gamma-mixing between the cheapest- and most-expensive-side tie-break policies
    at the critical lambda, hitting a mean-latency budget exactly, with exact marginal propensities.
(b) Theorem 2/3: lambda-aware expected-max stopping replay with split-fold calibration.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.routing.propensity_ope import PropensityLogger, PropensityRecord

__all__ = [
    "cascade_routing_enabled", "RoleOption", "GammaMixPolicy", "calibrate_gamma_mix",
    "emit_propensity", "StageSample", "StopCalibration", "calibrate_stop", "replay_stopping",
    "should_continue", "fold_split",
]


def cascade_routing_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_CASCADE_ROUTING", "0").lower() in ("1", "true", "on", "yes")


@dataclass(frozen=True)
class RoleOption:
    role: str
    quality: float
    latency_ms: float

    @classmethod
    def from_scores(cls, scores: Sequence[object]) -> list[RoleOption]:
        """Adapt decoupled_utility.UtilityScore (p_success, expected_latency_ms) rows."""
        return [cls(s.role, s.p_success, s.expected_latency_ms) for s in scores]  # type: ignore[attr-defined]


def _argmax(opts: Sequence[RoleOption], lam: float, tol: float, cheap: bool) -> RoleOption:
    util = [o.quality - lam * o.latency_ms for o in opts]
    top = max(util)
    tie = [o for o, u in zip(opts, util, strict=True) if u >= top - tol]
    key = (lambda o: (o.latency_ms, o.role)) if cheap else (lambda o: (-o.latency_ms, o.role))
    return min(tie, key=key)


def _mean_latency(queries: Sequence[Sequence[RoleOption]], lam: float, cheap: bool) -> float:
    return sum(_argmax(q, lam, 1e-12, cheap).latency_ms for q in queries) / len(queries)


@dataclass(frozen=True)
class GammaMixPolicy:
    lam_lo: float   # expensive-side endpoint (mean latency >= budget)
    lam_hi: float   # cheap-side endpoint (mean latency <= budget)
    gamma: float    # P(use cheap-side endpoint)
    achieved_ms: float
    budget_ms: float

    def marginals(self, opts: Sequence[RoleOption]) -> dict[str, float]:
        hi = _argmax(opts, self.lam_hi, 1e-12, True).role
        lo = _argmax(opts, self.lam_lo, 1e-12, False).role
        out: dict[str, float] = {}
        out[hi] = out.get(hi, 0.0) + self.gamma
        out[lo] = out.get(lo, 0.0) + (1.0 - self.gamma)
        return out

    def sample(self, opts: Sequence[RoleOption], rng: random.Random) -> tuple[str, float]:
        hi = _argmax(opts, self.lam_hi, 1e-12, True).role
        lo = _argmax(opts, self.lam_lo, 1e-12, False).role
        pick = hi if rng.random() < self.gamma else lo
        return pick, self.marginals(opts)[pick]


def calibrate_gamma_mix(queries: Sequence[Sequence[RoleOption]], budget_ms: float,
                        iters: int = 200) -> GammaMixPolicy:
    """Binary-search lambda for the critical tie point, then solve gamma for the budget."""
    if not queries:
        raise ValueError("queries must be non-empty")
    lat = _mean_latency
    lo, hi = 0.0, 1.0
    while lat(queries, hi, True) > budget_ms and hi < 1e12:
        hi *= 2.0
    if lat(queries, 0.0, False) <= budget_ms:  # budget not binding
        v = lat(queries, 0.0, False)
        return GammaMixPolicy(0.0, 0.0, 0.0, v, budget_ms)
    if lat(queries, hi, True) > budget_ms:  # infeasible: cheapest everywhere
        v = lat(queries, hi, True)
        return GammaMixPolicy(hi, hi, 1.0, v, budget_ms)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if lat(queries, mid, True) <= budget_ms:
            hi = mid
        else:
            lo = mid
    l_hi, l_lo = lat(queries, hi, True), lat(queries, lo, False)
    if l_lo - l_hi <= 1e-12:
        gamma = 1.0
    else:
        gamma = min(1.0, max(0.0, (l_lo - budget_ms) / (l_lo - l_hi)))
    achieved = gamma * l_hi + (1 - gamma) * l_lo
    return GammaMixPolicy(lo, hi, gamma, achieved, budget_ms)


def emit_propensity(logger: PropensityLogger, policy: GammaMixPolicy, opts: Sequence[RoleOption],
                    chosen_role: str, request_id: str = "", edge: str = "cascade_gamma_mix",
                    reward: float | None = None, ts: float = 0.0) -> bool:
    """Log exact marginal propensity of chosen_role (action 1 = cheap-side endpoint role)."""
    marg = policy.marginals(opts)
    if chosen_role not in marg:
        raise ValueError(f"role {chosen_role!r} has zero support under policy")
    cheap_role = _argmax(opts, policy.lam_hi, 1e-12, True).role
    greedy = _argmax(opts, policy.lam_lo if policy.gamma < 0.5 else policy.lam_hi, 1e-12,
                     policy.gamma >= 0.5).role
    rec = PropensityRecord(ts, request_id, edge, int(chosen_role == cheap_role),
                           int(greedy == cheap_role), marg[chosen_role], policy.gamma,
                           0.5, 0.0 < policy.gamma < 1.0, reward)
    return logger.log(rec)


# ---------------------------------------------------------------- (b) stopping replay

@dataclass(frozen=True)
class StageSample:
    edge: str            # "post_specialist" | "fast_worker_gate"
    p_pre: float         # ex-ante MOBIUS/DM-LoRA probability current answer is good
    verdict: str         # DeterministicVerifierCascade decision: ACCEPT/ESCALATE/NEURAL_FALLBACK
    good_now: int        # realised quality of current answer (0/1)
    next_quality: float  # realised quality if escalated (0/1)
    next_cost_ms: float  # cost of continuing


@dataclass(frozen=True)
class StopCalibration:
    verdict_rate: Mapping[str, float]   # P(good | verdict), fit on estimator fold only
    blend: float                        # weight on post-hoc verdict rate when verdict is decisive
    p_next: float                       # mean next-stage quality, estimator fold
    lam: float                          # fit on the lambda fold only


def fold_split(n: int, seed: int = 0) -> tuple[list[int], list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: n // 2]), sorted(idx[n // 2:])


def _q_now(cal_rate: Mapping[str, float], blend: float, s: StageSample) -> float:
    if s.verdict == "NEURAL_FALLBACK" or s.verdict not in cal_rate:
        return s.p_pre
    return blend * cal_rate[s.verdict] + (1 - blend) * s.p_pre


def should_continue(q_now: float, p_next: float, cost_ms: float, lam: float) -> bool:
    """Theorem-2/3 expected-max: continue iff E[max(q_now, Q_next)] - q_now > lam*cost.

    For Bernoulli quality: E[max] - q_now = p_next*(1-q_now). lam is quality per ms.
    """
    return p_next * (1.0 - q_now) > lam * cost_ms


def replay_stopping(samples: Sequence[StageSample], cal: StopCalibration) -> dict[str, float]:
    if not samples:
        return {"n": 0, "mean_quality": math.nan, "mean_cost_ms": math.nan, "continue_rate": math.nan}
    qual = cost = cont = 0.0
    for s in samples:
        qn = _q_now(cal.verdict_rate, cal.blend, s)
        if should_continue(qn, cal.p_next, s.next_cost_ms, cal.lam):
            cont += 1
            cost += s.next_cost_ms
            qual += max(s.good_now, s.next_quality)
        else:
            qual += s.good_now
    n = len(samples)
    return {"n": n, "mean_quality": qual / n, "mean_cost_ms": cost / n, "continue_rate": cont / n}


def calibrate_stop(samples: Sequence[StageSample], cost_budget_ms: float, blend: float = 0.5,
                   seed: int = 0, iters: int = 60) -> tuple[StopCalibration, list[int], list[int]]:
    """Estimator fold fits verdict rates/p_next; disjoint lambda fold bisects lambda to budget."""
    est_i, lam_i = fold_split(len(samples), seed)
    est = [samples[i] for i in est_i]
    lamf = [samples[i] for i in lam_i]
    rate: dict[str, float] = {}
    for v in {s.verdict for s in est}:
        g = [s.good_now for s in est if s.verdict == v]
        rate[v] = (sum(g) + 1) / (len(g) + 2)  # Laplace
    p_next = sum(s.next_quality for s in est) / max(1, len(est))
    lo, hi = 0.0, 1.0
    base = StopCalibration(rate, blend, p_next, 0.0)

    def cost_at(lam: float) -> float:
        return replay_stopping(lamf, StopCalibration(rate, blend, p_next, lam))["mean_cost_ms"]

    while cost_at(hi) > cost_budget_ms and hi < 1e12:
        hi *= 2.0
    if cost_at(0.0) <= cost_budget_ms:
        return base, est_i, lam_i
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if cost_at(mid) <= cost_budget_ms:
            hi = mid
        else:
            lo = mid
    return StopCalibration(rate, blend, p_next, hi), est_i, lam_i
