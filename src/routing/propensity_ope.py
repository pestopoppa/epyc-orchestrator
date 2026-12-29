"""RTG-PROPENSITY-IPS-OPE-1: boundary-band propensity logging + off-policy evaluation.

Actions are binary ints: 1 = act (p >= tau), 0 = hold. Outside the band
|p - tau| <= delta routing is fully deterministic (propensity 1.0).
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class PropensityRecord:
    ts: float
    request_id: str
    edge: str
    chosen_action: int
    greedy_action: int
    propensity: float
    prob: float
    tau: float
    in_band: bool
    reward: float | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class BoundaryPropensitySampler:
    def __init__(self, tau: float, delta: float = 0.08, epsilon: float = 0.10,
                 min_propensity: float = 0.05, seed: int = 0, enabled: bool = True):
        self.tau, self.delta, self.epsilon = tau, delta, epsilon
        self.min_propensity, self.enabled = min_propensity, enabled
        self._rng = random.Random(seed)

    def decide(self, prob: float, request_id: str = "", edge: str = "",
               reward: float | None = None, ts: float | None = None) -> PropensityRecord:
        greedy = int(prob >= self.tau)
        in_band = abs(prob - self.tau) <= self.delta
        chosen, propensity = greedy, 1.0
        if self.enabled and in_band:
            p_alt = min(1.0, max(self.epsilon, self.min_propensity))
            if self._rng.random() < p_alt:
                chosen, propensity = 1 - greedy, p_alt
            else:
                propensity = 1.0 - p_alt
        return PropensityRecord(time.time() if ts is None else ts, request_id, edge,
                                chosen, greedy, propensity, prob, self.tau, in_band, reward)


class PropensityLogger:
    """Append-only JSONL writer; performs zero disk I/O when disabled."""

    def __init__(self, path: str | Path, enabled: bool = False):
        self.path, self.enabled = Path(path), enabled

    def log(self, rec: PropensityRecord) -> bool:
        if not self.enabled:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(rec.to_json() + "\n")
        return True


def load_records(path: str | Path) -> list[PropensityRecord]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(PropensityRecord(**json.loads(line)))
    return out


class OffPolicyEvaluator:
    def __init__(self, records: list[PropensityRecord], clip: float = 20.0,
                 n_boot: int = 500, seed: int = 0, n_bins: int = 10):
        self.recs = [r for r in records if r.reward is not None]
        self.clip, self.n_boot, self.seed, self.n_bins = clip, n_boot, seed, n_bins
        self.p = np.array([r.prob for r in self.recs], float)
        self.a = np.array([r.chosen_action for r in self.recs], int)
        self.r = np.array([r.reward for r in self.recs], float)
        self.mu = np.maximum(np.array([r.propensity for r in self.recs], float), 1e-12)

    def _qhat(self, idx: np.ndarray) -> np.ndarray:
        """Per-(prob-bin, action) mean reward fitted on idx; returns table [bins,2]."""
        bins = np.minimum((self.p[idx] * self.n_bins).astype(int), self.n_bins - 1)
        tab = np.full((self.n_bins, 2), np.nan)
        for b in range(self.n_bins):
            for act in (0, 1):
                m = (bins == b) & (self.a[idx] == act)
                if m.any():
                    tab[b, act] = self.r[idx][m].mean()
        overall = self.r[idx].mean() if len(idx) else 0.0
        for act in (0, 1):
            col = tab[:, act]
            col[np.isnan(col)] = np.nanmean(col) if not np.all(np.isnan(col)) else overall
        return tab

    def _estimates(self, idx: np.ndarray, tau: float) -> tuple[float, float, float, float]:
        p, a, r, mu = self.p[idx], self.a[idx], self.r[idx], self.mu[idx]
        pi = (p >= tau).astype(int)
        w = np.minimum((a == pi) / mu, self.clip)
        ips = float(np.mean(w * r))
        sn = float(np.sum(w * r) / np.sum(w)) if np.sum(w) > 0 else float("nan")
        ess = float(np.sum(w) ** 2 / np.sum(w**2)) if np.sum(w**2) > 0 else 0.0
        tab = self._qhat(idx)
        bins = np.minimum((p * self.n_bins).astype(int), self.n_bins - 1)
        q_pi = tab[bins, pi]
        q_a = tab[bins, a]
        dr = float(np.mean(q_pi + w * (r - q_a)))
        return ips, sn, dr, ess

    def evaluate(self, tau: float) -> dict:
        n = len(self.recs)
        if n == 0:
            return {"tau": tau, "n": 0}
        full = np.arange(n)
        ips, sn, dr, ess = self._estimates(full, tau)
        rng = np.random.default_rng(self.seed)
        boots = np.array([self._estimates(rng.integers(0, n, n), tau)[:3]
                          for _ in range(self.n_boot)], float)

        def ci(col: int) -> list[float]:
            v = boots[:, col]
            v = v[~np.isnan(v)]
            return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [math.nan] * 2

        return {"tau": tau, "n": n, "ess": ess,
                "ips": ips, "ips_ci95": ci(0),
                "snips": sn, "snips_ci95": ci(1),
                "dr": dr, "dr_ci95": ci(2)}
