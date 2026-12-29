"""Offline paired replay: SLA-UCB (LCB-certified) vs Mean-gate on logged role routes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.routing.sla_ucb_shadow import HEADS, Candidate, Descriptor, SlaUcbShadow


@dataclass(frozen=True)
class ReplayResult:
    rounds: int
    sla_misses: int
    mean_gate_misses: int
    mean_diff: float  # mean_gate_miss - sla_miss per certified round (>0 = SLA better)
    ci_low: float
    ci_high: float
    abstained: int = 0


def make_synthetic_log(seed: int = 0, rounds: int = 600, k: int = 8, dim: int = 36):
    """Return (true_theta (dim,4), per-round feature panels (rounds,k,dim), rng-noise)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(dim, len(HEADS))) * 0.0
    panels = rng.normal(size=(rounds, k, dim)) / math.sqrt(dim)
    panels[..., 0] = 1.0 / math.sqrt(dim)
    w = rng.normal(size=(dim, len(HEADS))) * 0.6
    theta = base + w
    theta[0] = np.array([0.7, 0.85, 0.2, 0.9]) * math.sqrt(dim) * 0.0 + theta[0]
    return theta, panels


def _true(theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    z = x @ theta
    out = 1.0 / (1.0 + np.exp(-z * 3.0))
    return out


def replay(seed: int = 0, **kw) -> ReplayResult:
    return replay_pooled((seed,), **kw)


def replay_pooled(
    seeds: Sequence[int] = (0,),
    **kw,
) -> ReplayResult:
    """Pool paired per-round differences over seeds, then bootstrap a 95% CI."""
    diffs, abst = [], 0
    for sd in seeds:
        d, a = _paired_diffs(sd, **kw)
        diffs += d
        abst += a
    return _summarise(diffs, abst, np.random.default_rng(12345), kw.get("n_boot", 2000))


def _paired_diffs(
    seed: int = 0, rounds: int = 500, k: int = 8, dim: int = 36, beta: float = 1.0,
    noise: float = 0.3, on_time_floor: float = 0.75, n_boot: int = 2000,
) -> tuple[list[float], int]:
    theta, panels = make_synthetic_log(seed, rounds, k, dim)
    rng = np.random.default_rng(seed + 1)
    sla = SlaUcbShadow(dim, beta=beta, enabled=True)
    mg = SlaUcbShadow(dim, beta=0.0, enabled=True)  # Mean-gate: same estimator, no bound
    desc = Descriptor(quality_floor=0.0, on_time_floor=on_time_floor, reliability_floor=0.0)
    diffs: list[float] = []
    abstained = 0
    for t in range(rounds):
        X = panels[t]
        truth = _true(theta, X)
        cands = [Candidate(f"r{i}", X[i]) for i in range(k)]
        ds, dm = sla.select(cands, desc), mg.select(cands, desc)
        # paired over rounds where Mean-gate certifies; miss = true on-time below
        # floor for the routed role. SLA-UCB abstention routes to the safe baseline
        # (no shadow route => no miss); abstain count is tracked in `abstained`.
        if dm.status == "certified":
            mm = float(truth[int(dm.role[1:]), 1] < on_time_floor)
            ms = float(truth[int(ds.role[1:]), 1] < on_time_floor) if ds.status == "certified" else 0.0
            diffs.append(mm - ms)
            abstained += ds.status != "certified"
        j = int(rng.integers(k))  # logged (random) chosen action
        obs = {h: float(np.clip(truth[j, i] + rng.normal(0, noise), 0, 1)) for i, h in enumerate(HEADS)}
        sla.update(X[j], obs)
        mg.update(X[j], obs)
    return diffs, abstained


def _summarise(diffs: list[float], abstained: int, rng, n_boot: int) -> ReplayResult:
    d = np.asarray(diffs)
    if d.size == 0:
        return ReplayResult(0, 0, 0, 0.0, 0.0, 0.0)
    boots = rng.choice(d, size=(n_boot, d.size)).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return ReplayResult(
        d.size, int((d == -1).sum()), int((d == 1).sum()), float(d.mean()), float(lo), float(hi), abstained
    )


def p99_select_ms(k: int = 12, dim: int = 36, iters: int = 3000, seed: int = 0) -> float:
    import time

    rng = np.random.default_rng(seed)
    s = SlaUcbShadow(dim, enabled=True)
    for _ in range(50):
        s.update(rng.normal(size=dim) / 6, {h: 0.5 for h in HEADS})
    cands = [Candidate(f"r{i}", rng.normal(size=dim) / 6) for i in range(k)]
    desc = Descriptor(quality_floor=0.0, on_time_floor=0.0, reliability_floor=0.0)
    for _ in range(200):
        s.select(cands, desc)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        s.select(cands, desc)
        ts.append(time.perf_counter() - t0)
    return float(np.percentile(ts, 99) * 1e3)


def replay_sweep(seeds: Sequence[int] = tuple(range(5)), **kw) -> list[ReplayResult]:
    return [replay(seed=s, **kw) for s in seeds]
