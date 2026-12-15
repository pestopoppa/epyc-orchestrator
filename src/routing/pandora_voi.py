"""Offline Gaussian VoI routing; no runtime hooks or heavyweight dependencies.

Reservation prices follow arXiv:2608.20316v2 Eq. 5. The sequential policy is
an explicitly myopic non-obligatory-inspection approximation, not Algorithm 1's
Monte Carlo holdout optimization. Independent, stationary residuals are assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class Case:
    id: str
    time: str
    f: Mapping[str, float]
    g: Mapping[str, float]
    reward: Mapping[str, float]

    def __post_init__(self):
        if not self.f or self.f.keys() != self.g.keys() or self.f.keys() != self.reward.keys():
            raise ValueError("aligned nonempty route vectors required")
        if not all(math.isfinite(x) for v in (self.f, self.g, self.reward) for x in v.values()):
            raise ValueError("finite scores required")


@dataclass(frozen=True)
class Residual:
    mu: float
    sigma: float
    n: int
    tail_3sigma_rate: float


def expected_improvement(mu: float, sigma: float, z: float) -> float:
    """E[(N(mu,sigma**2)-z)+], using erfc for stable Gaussian tails."""
    if sigma < 0 or not all(math.isfinite(v) for v in (mu, sigma, z)):
        raise ValueError("finite mean/threshold and nonnegative sigma required")
    if sigma == 0:
        return max(mu - z, 0.0)
    t = (mu - z) / sigma
    return max(
        0.0,
        (mu - z) * 0.5 * math.erfc(-t / math.sqrt(2))
        + sigma * math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi),
    )


def reservation_price(mu: float, sigma: float, cost: float) -> float:
    """Solve EI(z)=cost to <=1e-10 absolute price tolerance (bisection)."""
    if cost <= 0 or not math.isfinite(cost):
        raise ValueError("inspection cost must be finite and positive")
    expected_improvement(mu, sigma, mu)  # validate parameters, including sigma=0
    if sigma == 0:
        return mu - cost
    lo, hi = mu - cost - sigma, mu + sigma
    while expected_improvement(mu, sigma, hi) > cost:
        hi = mu + 2 * (hi - mu)
    for _ in range(256):
        mid = (lo + hi) / 2
        if hi - lo <= 1e-12 or mid in (lo, hi):
            break
        if expected_improvement(mu, sigma, mid) > cost:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def chronological_split(cases: Sequence[Case], fraction: float = 0.4):
    """Keep equal timestamps together and reject duplicate identities."""
    if not 0 < fraction < 1 or len({c.id for c in cases}) != len(cases):
        raise ValueError("unique identities and interior fraction required")
    ordered = sorted(cases, key=lambda c: (c.time, c.id))
    k = max(1, int(len(ordered) * fraction))
    while k < len(ordered) and ordered[k].time == ordered[k - 1].time:
        k += 1
    if k >= len(ordered):
        raise ValueError("need two disjoint chronological periods")
    return ordered[:k], ordered[k:]


def fit_residuals(calibration: Sequence[Case], test: Sequence[Case] = ()):
    """Only calibration scores enter estimates; test is an optional split guard."""
    if not calibration:
        raise ValueError("empty calibration")
    if len({c.id for c in calibration}) != len(calibration):
        raise ValueError("duplicate calibration identities")
    if test and (
        {c.id for c in calibration} & {c.id for c in test}
        or max(c.time for c in calibration) >= min(c.time for c in test)
    ):
        raise ValueError("calibration/test overlap or chronology violation")
    routes = calibration[0].f.keys()
    if any(c.f.keys() != routes for c in calibration):
        raise ValueError("calibration route coverage mismatch")
    result = {}
    for r in routes:
        values = [c.g[r] - c.f[r] for c in calibration]
        mu = mean(values)
        sigma = stdev(values) if len(values) > 1 else 0.0
        result[r] = Residual(mu, sigma, len(values), mean(abs(v - mu) > 3 * sigma for v in values))
    return result


@dataclass(frozen=True)
class Decision:
    route: str
    inspected: tuple[str, ...]
    score: float


def inspect_policy(
    f: Mapping[str, float],
    model: Mapping[str, Residual],
    cost: float,
    inspect: Callable[[str], float],
) -> Decision:
    """Lazy g access; sealed boxes remain selectable at their posterior means.

    Opening the current leader can reveal *downside*, so gain subtracts the
    sealed mean's existing advantage over the best other route. Comparing EI
    directly to the incumbent would incorrectly inspect a single isolated box.
    Reservation ordering is used among boxes with positive one-step net gain.
    """
    prices = {r: reservation_price(f[r] + model[r].mu, model[r].sigma, cost) for r in f}
    values = {r: f[r] + model[r].mu for r in f}
    opened = []
    for r in sorted(f, key=lambda r: prices[r], reverse=True):
        if len(f) == 1:
            break
        outside = max(v for s, v in values.items() if s != r)
        mu = f[r] + model[r].mu
        gain = expected_improvement(mu, model[r].sigma, outside) - max(mu - outside, 0)
        if gain > cost:
            value = float(inspect(r))
            if not math.isfinite(value):
                raise ValueError("nonfinite inspection")
            values[r] = value
            opened.append(r)
    route = max(values, key=values.get)
    return Decision(route, tuple(opened), values[route])


def ece(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """URE-1's ten equal-width bins; clip non-probability scores explicitly."""
    if len(scores) != len(labels):
        raise ValueError("score/label length mismatch")
    if not scores:
        return None
    bins = [[] for _ in range(10)]
    for p, y in zip(scores, labels):
        p = min(1.0, max(0.0, p))
        bins[min(9, int(p * 10))].append((p, y))
    return sum(abs(sum(p - y for p, y in b)) for b in bins) / len(scores)


def abstention_metrics(flags: Sequence[bool], failures: Sequence[bool]):
    if len(flags) != len(failures):
        raise ValueError("flag/label length mismatch")
    tp = sum(a and b for a, b in zip(flags, failures))
    return {
        "abstention_precision": tp / sum(flags) if sum(flags) else None,
        "abstention_recall": tp / sum(failures) if sum(failures) else None,
    }


def conformal_threshold(scores: Sequence[float], alpha: float = 0.1) -> float:
    """Same finite-sample quantile/strict > abstention contract as URE-1.

    Input is nonconformity (here 1 - cheap top-route confidence), not a claim
    of label-conditional coverage or a full URE multi-signal calibration fit.
    """
    if not scores or not 0 < alpha < 1:
        raise ValueError("nonempty calibration and 0<alpha<1 required")
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return sorted(scores)[k - 1] if k <= len(scores) else 1.0


def evaluate(calibration: Sequence[Case], test: Sequence[Case], costs: Sequence[float]):
    """Regret against provided reward oracle; each route inspection costs c_g.

    inspection_rate = inspections/request (may exceed 1); request inspection
    fraction is separately reported. g is a score, never silently a true label.
    """
    model = fit_residuals(calibration, test)
    threshold = conformal_threshold([1 - max(c.f.values()) for c in calibration])
    curves = []
    for cost in costs:
        for method in ("pandora_voi", "always_g", "never_g", "ure_threshold", "ure_conformal"):
            regrets, counts, flags, failures, scores, labels = [], [], [], [], [], []
            for c in test:
                cheap = max(c.f, key=c.f.get)
                failure = c.reward[cheap] < max(c.reward.values())
                if method == "pandora_voi":
                    d = inspect_policy(c.f, model, cost, c.g.__getitem__)
                else:
                    use = (
                        method == "always_g"
                        or (method == "ure_threshold" and c.f[cheap] < 0.6)
                        or (method == "ure_conformal" and 1 - c.f[cheap] > threshold)
                    )
                    values = c.g if use else c.f
                    route = max(values, key=values.get)
                    d = Decision(route, tuple(c.f) if use else (), values[route])
                regrets.append(max(c.reward.values()) - c.reward[d.route])
                counts.append(len(d.inspected))
                flags.append(bool(d.inspected))
                failures.append(failure)
                scores.append(d.score)
                labels.append(c.reward[d.route])
            curves.append(
                {
                    "cost": cost,
                    "method": method,
                    "n": len(test),
                    "regret": mean(regrets),
                    "inspection_rate": mean(counts),
                    "request_inspection_fraction": mean(flags),
                    "total_cost": mean(regrets) + cost * mean(counts),
                    "ece": ece(scores, labels),
                    **abstention_metrics(flags, failures),
                }
            )
    return {
        "calibration_n": len(calibration),
        "test_n": len(test),
        "calibration_end": max(c.time for c in calibration),
        "test_start": min(c.time for c in test),
        "conformal_threshold": threshold,
        "residuals": {r: vars(v) for r, v in model.items()},
        "curves": curves,
    }
