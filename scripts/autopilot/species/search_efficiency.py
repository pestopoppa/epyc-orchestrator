"""Default-off search-efficiency primitives (BOute transforms, Cognify AdaSeek, halving). Pure CPU."""

from __future__ import annotations

import bisect
import math
import os
from collections.abc import Callable, Sequence
from typing import Any

_EPS = 1e-6
ENV_FLAG = "AUTOPILOT_SEARCH_EFFICIENCY"


def enabled(flag: bool | None = None) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def load_fraction_cdf(scores: Sequence[float]) -> Callable[[float], float]:
    """Empirical CDF: fraction of scores <= x (load fraction at a threshold)."""
    srt = sorted(float(s) for s in scores)
    n = len(srt)
    return lambda x: (bisect.bisect_right(srt, x) / n) if n else 0.0


def threshold_from_load_fraction(scores: Sequence[float], fraction: float) -> float:
    """Inverse CDF: raw threshold that routes ``fraction`` of traffic below it."""
    srt = sorted(float(s) for s in scores)
    if not srt:
        raise ValueError("scores required")
    f = min(max(float(fraction), 0.0), 1.0)
    return srt[min(len(srt) - 1, max(0, math.ceil(f * len(srt)) - 1))]


def reparameterize_thresholds(
    fractions: dict[str, float], role_scores: dict[str, Sequence[float]]
) -> dict[str, float]:
    """Per-role load fractions -> raw thresholds via each role's score CDF."""
    return {r: threshold_from_load_fraction(role_scores[r], f) for r, f in fractions.items()}


def log_latency(x: float) -> float:
    return math.log(max(float(x), _EPS))


def logit_quality(q: float) -> float:
    q = min(max(float(q), _EPS), 1.0 - _EPS)
    return math.log(q / (1.0 - q))


def transform_outcome(quality: float, latency: float) -> tuple[float, float]:
    return logit_quality(quality), log_latency(latency)


def adaseek_prescreen(
    specs: Sequence[Any],
    evaluate: Callable[[dict[str, float]], float],
    incumbent: dict[str, float],
    *,
    keep_fraction: float = 0.5,
    min_keep: int = 1,
) -> dict[str, Any]:
    """Single-role sensitivity sweep: freeze others at incumbent, eval ParamSpec extremes.

    Returns ranked [(name, spread)] desc, kept and pruned names (bottom spread pruned).
    """
    spreads: dict[str, float] = {}
    for sp in specs:
        vals = []
        for v in (sp.low, sp.high):
            cfg = dict(incumbent)
            cfg[sp.name] = int(v) if sp.param_type == "int" else float(v)
            vals.append(float(evaluate(cfg)))
        spreads[sp.name] = max(vals) - min(vals)
    ranked = sorted(spreads.items(), key=lambda kv: (-kv[1], kv[0]))
    n_keep = min(len(ranked), max(min_keep, math.ceil(len(ranked) * keep_fraction)))
    return {
        "ranked": ranked,
        "kept": [n for n, _ in ranked[:n_keep]],
        "pruned": [n for n, _ in ranked[n_keep:]],
    }


def successive_halving(
    candidates: Sequence[Any],
    evaluate: Callable[[Any, int], float],
    *,
    eta: int = 2,
    min_budget: int = 1,
    patience: int | None = None,
    min_delta: float = 1e-6,
) -> dict[str, Any]:
    """Deterministic successive halving; evaluate(cand, budget) -> score (higher better).

    Budget multiplies by eta each rung; keeps top ceil(n/eta). Early-stops if the best
    score fails to improve by min_delta for ``patience`` rungs.
    """
    if eta not in (2, 3):
        raise ValueError("eta must be 2 or 3")
    pool = list(enumerate(candidates))
    budget, best, stale, evals, rungs = max(1, min_budget), None, 0, 0, []
    stopped = False
    while pool:
        scored = [(float(evaluate(c, budget)), i, c) for i, c in pool]
        evals += len(scored)
        scored.sort(key=lambda t: (-t[0], t[1]))
        top = scored[0][0]
        rungs.append({"budget": budget, "n": len(scored), "best": top})
        if best is None or top > best + min_delta:
            best, stale = top, 0
        else:
            stale += 1
        if len(scored) == 1:
            break
        if patience is not None and stale >= patience:
            stopped = True
            pool = [(scored[0][1], scored[0][2])]
            break
        pool = [(i, c) for _, i, c in scored[: max(1, math.ceil(len(scored) / eta))]]
        budget *= eta
    winner = pool[0][1] if pool else None
    return {"winner": winner, "best_score": best, "evals": evals,
            "rungs": rungs, "early_stopped": stopped}
