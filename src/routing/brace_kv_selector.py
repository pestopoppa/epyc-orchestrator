"""BRACE-KV: offline risk-controlled per-request KV keep selector (KV-BRACE-CONFORMAL-KEEP-SELECTOR-1).

Pure-CPU replay. Never touches live GateSight ratios. Falls back to FullKV (keep=1.0)
whenever no per-keep release rule is jointly certified.
"""

from __future__ import annotations

import importlib.util
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KEEP_GRID: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.75, 1.0)
FULL_KEEP = 1.0
TAIL_LOSS_THRESHOLD = 10.0
FEATURE_NAMES: tuple[str, ...] = (
    "log_chars", "log_words", "log_lines", "digit_frac", "upper_frac", "punct_frac",
    "space_frac", "mean_word_len", "uniq_word_ratio", "question_marks", "digit_runs",
    "code_chars_frac", "max_line_len_log", "repeat_ngram_frac", "log_prefix_tokens",
)

_SG_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark" / "serving_gate.py"
_cp_upper_fn = None


def cp_upper(k: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper limit, delegated to serving_gate.cp_upper (read-only import)."""
    global _cp_upper_fn
    if _cp_upper_fn is None:
        spec = importlib.util.spec_from_file_location("_serving_gate_ro", _SG_PATH)
        mod = importlib.util.module_from_spec(spec)
        import sys
        root = str(_SG_PATH.parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        spec.loader.exec_module(mod)
        _cp_upper_fn = mod.cp_upper
    return float(_cp_upper_fn(int(k), int(n), float(alpha)))


def extract_features(prompt: str, prefix_tokens: int | None = None) -> np.ndarray:
    """15 cheap prompt-level features."""
    s = prompt or ""
    n = max(len(s), 1)
    words = s.split()
    nw = max(len(words), 1)
    lines = s.split("\n")
    grams = [tuple(words[i:i + 3]) for i in range(max(len(words) - 2, 0))]
    rep = 1.0 - len(set(grams)) / len(grams) if grams else 0.0
    toks = prefix_tokens if prefix_tokens is not None else max(n // 4, 1)
    f = [
        math.log1p(len(s)), math.log1p(len(words)), math.log1p(len(lines)),
        sum(c.isdigit() for c in s) / n, sum(c.isupper() for c in s) / n,
        sum((not c.isalnum()) and (not c.isspace()) for c in s) / n,
        sum(c.isspace() for c in s) / n,
        sum(len(w) for w in words) / nw, len({w.lower() for w in words}) / nw,
        float(s.count("?")), float(len(re.findall(r"\d+", s))),
        sum(c in "{}[]();=<>_" for c in s) / n,
        math.log1p(max((len(x) for x in lines), default=0)), rep, math.log1p(toks),
    ]
    return np.asarray(f, dtype=float)


def label_budget(scores: dict[float, float], keep_grid=KEEP_GRID) -> float:
    """Stable minimum budget B*: smallest keep k with every keep >= k within
    tolerance max(1, 2% of full score) of the FullKV score. Defaults to 1.0."""
    full = scores[FULL_KEEP]
    tol = max(1.0, 0.02 * abs(full))
    best = FULL_KEEP
    for k in sorted(keep_grid, reverse=True):
        if k in scores and full - scores[k] <= tol:
            best = k
        else:
            break
    return best


def tail_loss(scores: dict[float, float], k: float) -> float:
    return scores[FULL_KEEP] - scores[k]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 200):
    """Ridge logistic regression via IRLS; returns (w, b). Degenerate labels give a constant."""
    n, d = X.shape
    A = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.eye(d + 1) * l2
    reg[-1, -1] = 0.0
    if y.min() == y.max():
        w[-1] = 8.0 if y[0] > 0 else -8.0
        return w[:-1], w[-1]
    for _ in range(iters):
        p = _sigmoid(A @ w)
        g = A.T @ (p - y) + reg @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w[:-1], w[-1]


@dataclass
class KeepRule:
    keep: float
    w: np.ndarray
    b: float
    threshold: float | None  # None => not certified (never released)
    n_released: int = 0
    ua_upper: float | None = None
    tail_upper: float | None = None


@dataclass
class BraceKVSelector:
    alpha: float = 0.05
    beta: float = 0.10
    delta: float = 0.05
    n_thresholds: int = 8
    keep_grid: tuple[float, ...] = KEEP_GRID
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    rules: dict[float, KeepRule] = field(default_factory=dict)

    def _z(self, X):
        return (X - self.mu) / self.sd

    def fit(self, X: np.ndarray, scores: list[dict[float, float]]) -> "BraceKVSelector":
        """Fit release scores on a fit split, certify thresholds on a disjoint calibration split
        (callers pass the calibration split via `certify`)."""
        raise NotImplementedError("use fit_certify")

    def fit_certify(self, X_fit, scores_fit, X_cal, scores_cal) -> "BraceKVSelector":
        self.mu = X_fit.mean(0)
        self.sd = X_fit.std(0) + 1e-9
        Zf, Zc = self._z(X_fit), self._z(X_cal)
        bstar_f = np.array([label_budget(s, self.keep_grid) for s in scores_fit])
        cand_keeps = [k for k in self.keep_grid if k < FULL_KEEP]
        m = len(cand_keeps) * self.n_thresholds
        delta_each = self.delta / (2 * m)  # Bonferroni over (keep, threshold) x two constraints
        self.rules = {}
        for k in cand_keeps:
            y = (bstar_f <= k + 1e-12).astype(float)  # keep k is sufficient
            w, b = fit_logistic(Zf, y)
            s_fit = _sigmoid(Zf @ w + b)
            s_cal = _sigmoid(Zc @ w + b)
            ok = np.array([(sc[FULL_KEEP] - sc[k]) <= max(1.0, 0.02 * abs(sc[FULL_KEEP])) for sc in scores_cal])
            tail = np.array([tail_loss(sc, k) > TAIL_LOSS_THRESHOLD for sc in scores_cal])
            rule = KeepRule(k, w, b, None)
            qs = np.unique(np.quantile(s_fit, np.linspace(0.0, 0.98, self.n_thresholds))) if len(s_fit) else []
            for t in sorted(qs):  # ascending threshold = descending release volume
                rel = s_cal >= t
                n = int(rel.sum())
                if n == 0:
                    continue
                ua_up = cp_upper(int((~ok[rel]).sum()), n, delta_each)
                tl_up = cp_upper(int(tail[rel].sum()), n, delta_each)
                if ua_up <= self.alpha and tl_up <= self.beta:
                    rule.threshold, rule.n_released, rule.ua_upper, rule.tail_upper = float(t), n, ua_up, tl_up
                    break
            self.rules[k] = rule
        return self

    def select(self, x: np.ndarray) -> float:
        """Smallest certified keep whose release score clears its threshold; else FullKV."""
        if self.mu is None or self.sd is None:
            raise RuntimeError("BraceKVSelector must be calibrated via fit_certify() before select()")
        z = self._z(np.asarray(x, dtype=float).reshape(1, -1))[0]
        for k in sorted(self.rules):  # ties resolved toward the smaller keep (more savings)
            r = self.rules[k]
            if r.threshold is not None and _sigmoid(z @ r.w + r.b) >= r.threshold:
                return k
        return FULL_KEEP

    @property
    def feasible(self) -> bool:
        return any(r.threshold is not None for r in self.rules.values())


def evaluate(selector: BraceKVSelector, X: np.ndarray, scores: list[dict[float, float]]) -> dict:
    keeps = np.array([selector.select(x) for x in X]) if len(X) else np.array([])
    n = len(keeps)
    if n == 0:
        return {"n": 0}
    L = np.array([tail_loss(s, k) for s, k in zip(scores, keeps)])
    ua = np.array([L[i] > max(1.0, 0.02 * abs(scores[i][FULL_KEEP])) for i in range(n)])
    return {
        "n": n,
        "mean_keep": float(keeps.mean()),
        "kv_savings": float(1.0 - keeps.mean()),
        "ua_rate": float(ua.mean()),
        "tail_rate_gt10": float((L > TAIL_LOSS_THRESHOLD).mean()),
        "fullkv_fallback_rate": float((keeps >= FULL_KEEP).mean()),
        "feasible": selector.feasible,
    }
