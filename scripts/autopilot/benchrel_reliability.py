"""benchrel-style reliability decomposition + lambda*_6 / signed item-rest selector.

Offline, read-only analysis helpers (EV-BENCHREL-RELIABILITY-AND-LAMBDA-GATE-1).
Python reconstruction of the closed forms described in the benchrel intake
(k0/k1/k2, 2026-12-29); NOT bit-verified against the upstream R reference.
The lambda*_6 score is the documented interpretation (see ``lambda6_scores``).

Scores are a models x items matrix; ``nan`` marks a missing cell. Every result
carries an explicit ``status``; degenerate designs yield NaN components, never
fabricated finite values.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np

NAN = float("nan")
_INT_LIMIT = 2**26  # sums of squares stay exactly representable in Fraction anyway


class SplitGuardError(ValueError):
    """Selection / holdout population separation violated (fail closed)."""


def _result(status: str, **kw: Any) -> dict[str, Any]:
    out = {"status": status, "sigma2_model": NAN, "sigma2_item": NAN, "sigma2_resid": NAN,
           "relative": NAN, "absolute": NAN, "n_models": 0, "n_items": 0, "n_eff_items": NAN,
           "pooled": []}
    out.update(kw)
    return out


def _is_int_matrix(y: np.ndarray) -> bool:
    return bool(np.all(y == np.round(y)) and np.max(np.abs(y)) < _INT_LIMIT)


def _balanced_ss(y: np.ndarray) -> tuple[float, float, float]:
    """(SS_model, SS_item, SS_resid); exact (Fraction) for integer input."""
    m, n = y.shape
    if _is_int_matrix(y):
        yi = y.astype(np.int64)
        t = int(yi.sum())
        rows = [int(v) for v in yi.sum(axis=1)]
        cols = [int(v) for v in yi.sum(axis=0)]
        tot = int((yi.astype(object) ** 2).sum())
        cf = Fraction(t * t, m * n)
        ss_m = Fraction(sum(r * r for r in rows), n) - cf
        ss_i = Fraction(sum(c * c for c in cols), m) - cf
        ss_r = (Fraction(tot) - cf) - ss_m - ss_i
        return float(ss_m), float(ss_i), float(ss_r)
    gm = y.mean()
    ss_m = n * float(((y.mean(axis=1) - gm) ** 2).sum())
    ss_i = m * float(((y.mean(axis=0) - gm) ** 2).sum())
    ss_r = float(((y - y.mean(axis=1, keepdims=True) - y.mean(axis=0, keepdims=True) + gm) ** 2).sum())
    return ss_m, ss_i, max(ss_r, 0.0)


def reml_balanced(y: np.ndarray) -> dict[str, Any]:
    """Closed-form crossed REML for a complete models x items matrix."""
    y = np.asarray(y, dtype=float)
    m, n = y.shape
    if m < 2 or n < 2:
        return _result("too_small", n_models=m, n_items=n)
    if not np.all(np.isfinite(y)):
        return _result("invalid", n_models=m, n_items=n)
    if np.ptp(y) == 0:
        return _result("constant", n_models=m, n_items=n)
    ss_m, ss_i, ss_r = _balanced_ss(y)
    df_m, df_i, df_r = m - 1, n - 1, (m - 1) * (n - 1)
    ms_m, ms_i = ss_m / df_m, ss_i / df_i
    ms_r = ss_r / df_r
    if ms_r <= 0.0:
        sm = max((ms_m) / n, 0.0)
        si = max((ms_i) / m, 0.0)
        if sm <= 0.0:
            return _result("degenerate", n_models=m, n_items=n, n_eff_items=float(n),
                           sigma2_resid=0.0, sigma2_model=0.0, sigma2_item=si)
        return _result("zero_residual", n_models=m, n_items=n, n_eff_items=float(n),
                       sigma2_resid=0.0, sigma2_model=sm, sigma2_item=si,
                       relative=1.0, absolute=sm / (sm + si / n))
    s2m, s2i = (ms_m - ms_r) / n, (ms_i - ms_r) / m
    pooled: list[str] = []
    ssr, dfr = ss_r, df_r
    # (name, MS, SS, df, divisor) ; negative components pooled smaller-MS first
    comps = {"model": [ms_m, ss_m, df_m, n, s2m], "item": [ms_i, ss_i, df_i, m, s2i]}
    for name in sorted((k for k, v in comps.items() if v[4] < 0), key=lambda k: comps[k][0]):
        # recompute against the current pooled residual; pool only if still <= 0
        if (comps[name][0] - ssr / dfr) / comps[name][3] <= 0:
            ssr += comps[name][1]
            dfr += comps[name][2]
            pooled.append(name)
            comps[name][4] = 0.0
    r = ssr / dfr
    out_c: dict[str, float] = {}
    for name, v in comps.items():
        out_c[name] = 0.0 if name in pooled else max((v[0] - r) / v[3], 0.0)
    sm, si = out_c["model"], out_c["item"]
    status = "pooled" if pooled else "ok"
    if sm <= 0.0:
        return _result("degenerate", n_models=m, n_items=n, n_eff_items=float(n), sigma2_model=0.0,
                       sigma2_item=si, sigma2_resid=r, pooled=pooled, relative=0.0, absolute=0.0)
    return _result(status, n_models=m, n_items=n, n_eff_items=float(n), sigma2_model=sm,
                   sigma2_item=si, sigma2_resid=r, pooled=pooled,
                   relative=sm / (sm + r / n), absolute=sm / (sm + (si + r) / n))


def _connected(mask: np.ndarray) -> bool:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m, n = mask.shape
    r, c = np.nonzero(mask)
    g = coo_matrix((np.ones(len(r)), (r, c + m)), shape=(m + n, m + n))
    k, _ = connected_components(g, directed=False)
    return k == 1


def reml_incomplete(y: np.ndarray) -> dict[str, Any]:
    """Numerical REML over observed cells (crossed random model + item effects)."""
    from scipy.optimize import minimize
    y = np.asarray(y, dtype=float)
    m, n = y.shape
    mask = np.isfinite(y)
    if np.any(np.isinf(y)):
        return _result("invalid", n_models=m, n_items=n)
    if m < 2 or n < 2 or mask.sum() < 4:
        return _result("too_small", n_models=m, n_items=n)
    if (mask.sum(axis=1) == 0).any() or (mask.sum(axis=0) == 0).any() or not _connected(mask):
        return _result("disconnected", n_models=m, n_items=n)
    ri, ci = np.nonzero(mask)
    obs = y[ri, ci]
    if np.ptp(obs) == 0:
        return _result("constant", n_models=m, n_items=n)
    nobs = len(obs)
    zm = np.zeros((nobs, m))
    zm[np.arange(nobs), ri] = 1.0
    zi = np.zeros((nobs, n))
    zi[np.arange(nobs), ci] = 1.0
    kmm, kii = zm @ zm.T, zi @ zi.T
    scale = float(np.var(obs)) or 1.0

    def nll(th: np.ndarray) -> float:
        a, b, c = np.maximum(th, 0.0) * scale
        v = a * kmm + b * kii + (c + 1e-9 * scale) * np.eye(nobs)
        try:
            lv = np.linalg.cholesky(v)
        except np.linalg.LinAlgError:
            return 1e300
        vi1 = np.linalg.solve(lv.T, np.linalg.solve(lv, np.ones(nobs)))
        s = float(np.ones(nobs) @ vi1)
        mu = float(vi1 @ obs) / s
        r = obs - mu
        q = float(r @ np.linalg.solve(lv.T, np.linalg.solve(lv, r)))
        return 0.5 * (2 * np.log(np.diag(lv)).sum() + math.log(s) + q)

    best = None
    for start in ([0.3, 0.3, 0.3], [0.05, 0.05, 0.6], [0.6, 0.05, 0.1]):
        res = minimize(nll, np.array(start), method="L-BFGS-B", bounds=[(0, 10)] * 3)
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    if not best.success and not np.isfinite(best.fun):
        return _result("no_convergence", n_models=m, n_items=n)
    sm, si, sr = (np.maximum(best.x, 0.0) * scale).tolist()
    n_eff = float(mask.sum(axis=1).mean())
    if sm <= 1e-12 * scale:
        return _result("degenerate", n_models=m, n_items=n, n_eff_items=n_eff, sigma2_model=0.0,
                       sigma2_item=si, sigma2_resid=sr, relative=0.0, absolute=0.0)
    return _result("ok_incomplete", n_models=m, n_items=n, n_eff_items=n_eff, sigma2_model=sm,
                   sigma2_item=si, sigma2_resid=sr, relative=sm / (sm + sr / n_eff),
                   absolute=sm / (sm + (si + sr) / n_eff))


def reliability(y: np.ndarray) -> dict[str, Any]:
    """Dispatch: balanced closed form for complete matrices, REML otherwise."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        return _result("invalid")
    if np.isnan(y).any():
        return reml_incomplete(y)
    return reml_balanced(y)


def prefix_reliability_curve(y: np.ndarray, order: Sequence[int], *,
                             cohorts: Mapping[str, Sequence[int]] | None = None,
                             min_items: int = 2) -> dict[str, list[dict[str, Any]]]:
    """Reliability at every item prefix, per cohort (row index subsets)."""
    y = np.asarray(y, dtype=float)
    cohorts = cohorts or {"all": list(range(y.shape[0]))}
    curves: dict[str, list[dict[str, Any]]] = {}
    for name, rows in cohorts.items():
        sub = y[list(rows)]
        curve = []
        for k in range(min_items, len(order) + 1):
            r = reliability(sub[:, list(order[:k])])
            r["k"] = k
            curve.append(r)
        curves[name] = curve
    return curves


# ----------------------------------------------------------------- selectors
def _require_binary_complete(y: np.ndarray) -> None:
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("lambda*_6 closed form requires complete binary (0/1) responses")


def lambda6_scores(y: np.ndarray) -> np.ndarray:
    """Binary slope-activated lambda*_6 item score (documented reconstruction).

    For target j and other item k: models that passed k are 'active' and fitted
    exactly; models that failed k share one intercept, estimated with weights
    w_i = failures of model i on the remaining items. score_j = mean_k R^2_jk,
    R^2_jk = 1 - RSS_jk / TSS_j (weighted). NaN when TSS_j == 0 (constant item).
    """
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        raise ValueError("lambda*_6 requires complete responses")
    _require_binary_complete(y)
    m, n = y.shape
    fail = 1.0 - y
    total_fail = fail.sum(axis=1)
    scores = np.full(n, NAN)
    for j in range(n):
        r2 = []
        for k in range(n):
            if k == j:
                continue
            w = total_fail - fail[:, j] - fail[:, k]
            tw = w.sum()
            if tw <= 0:
                continue
            ybar = (w * y[:, j]).sum() / tw
            tss = (w * (y[:, j] - ybar) ** 2).sum()
            if tss <= 1e-12:
                continue
            ina = fail[:, k] == 1.0
            wi = w[ina]
            rss = 0.0
            if wi.sum() > 0:
                yb = (wi * y[ina, j]).sum() / wi.sum()
                rss = float((wi * (y[ina, j] - yb) ** 2).sum())
            r2.append(1.0 - rss / tss)
        if r2:
            scores[j] = float(np.mean(r2))
    return scores


def signed_item_rest(y: np.ndarray) -> np.ndarray:
    """Signed Pearson correlation of each item with its rest score (NaN if undefined)."""
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        raise ValueError("item-rest requires complete responses")
    n = y.shape[1]
    out = np.full(n, NAN)
    tot = y.sum(axis=1)
    for j in range(n):
        rest = tot - y[:, j]
        if np.std(y[:, j]) > 0 and np.std(rest) > 0:
            out[j] = float(np.corrcoef(y[:, j], rest)[0, 1])
    return out


def assert_split_separation(*, selection_model_ids: Sequence[str], holdout_model_ids: Sequence[str],
                            selection_item_ids: Sequence[str] = (),
                            holdout_item_ids: Sequence[str] = (),
                            sealed_holdout_locks: Any = None) -> None:
    """Fail closed on population/data-split overlap or any sealed-lock use."""
    if sealed_holdout_locks:
        raise SplitGuardError("sealed holdout locks must never be passed for selection")
    pop = set(selection_model_ids) & set(holdout_model_ids)
    if pop:
        raise SplitGuardError(f"selection/holdout model populations overlap: {sorted(pop)[:5]}")
    items = set(selection_item_ids) & set(holdout_item_ids)
    if items:
        raise SplitGuardError(f"selection/holdout item ids overlap: {sorted(items)[:5]}")
    if not holdout_model_ids and not holdout_item_ids:
        raise SplitGuardError("no holdout declared; refusing unguarded selection")


def select_items(y: np.ndarray, item_ids: Sequence[str], k: int, *, method: str = "lambda6",
                 selection_model_ids: Sequence[str], holdout_model_ids: Sequence[str] = (),
                 holdout_item_ids: Sequence[str] = (), sealed_holdout_locks: Any = None,
                 strata: Mapping[str, str] | None = None, min_per_stratum: int = 0,
                 mandatory: Sequence[str] = ()) -> list[str]:
    """Coverage-constrained selection of ``k`` item ids from the SELECTION matrix only.

    Order: mandatory sentinels, then per-stratum minimum quota (best score first),
    then global best score. Items with undefined score rank last (stable id order).
    """
    assert_split_separation(selection_model_ids=selection_model_ids,
                            holdout_model_ids=holdout_model_ids,
                            selection_item_ids=item_ids if holdout_item_ids else (),
                            holdout_item_ids=holdout_item_ids,
                            sealed_holdout_locks=sealed_holdout_locks)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(selection_model_ids), len(item_ids)):
        raise ValueError("matrix shape does not match ids")
    if method == "lambda6":
        sc = lambda6_scores(y)
    elif method == "item_rest":
        sc = signed_item_rest(y)
    else:
        raise ValueError(f"unknown method {method!r}")
    ids = list(item_ids)
    rank = sorted(range(len(ids)), key=lambda i: (math.isnan(sc[i]), -(sc[i] if not math.isnan(sc[i]) else 0), ids[i]))
    chosen: list[str] = [i for i in mandatory if i in set(ids)]
    if len(chosen) > k:
        raise ValueError("mandatory items exceed budget")
    if strata and min_per_stratum > 0:
        need: dict[str, int] = {}
        for s in set(strata.get(i, "") for i in ids):
            have = sum(1 for c in chosen if strata.get(c, "") == s)
            avail = sum(1 for i in ids if strata.get(i, "") == s)
            need[s] = max(0, min(min_per_stratum, avail) - have)
        if len(chosen) + sum(need.values()) > k:
            raise ValueError("coverage constraint infeasible within budget")
        for i in rank:
            s = strata.get(ids[i], "")
            if need.get(s, 0) > 0 and ids[i] not in chosen:
                chosen.append(ids[i])
                need[s] -= 1
    for i in rank:
        if len(chosen) >= k:
            break
        if ids[i] not in chosen:
            chosen.append(ids[i])
    return chosen[:k]


# -------------------------------------------------------------------- replay
def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN
    return float(kendalltau(a, b).statistic)


def equal_budget_replay(y: np.ndarray, model_ids: Sequence[str], item_ids: Sequence[str], *,
                        budget_frac: float = 0.1, n_random: int = 200, seed: int = 0,
                        ref_frac: float = 0.5) -> dict[str, Any]:
    """Reference cohort (first ref_frac of models) picks items; disjoint later cohort measures.

    Metric: Kendall tau between the measured cohort's k-item score and its full-benchmark
    score; lambda*_6 / item-rest vs mean over ``n_random`` seeded random k-subsets.
    """
    y = np.asarray(y, dtype=float)
    m, n = y.shape
    cut = int(m * ref_frac)
    ref, meas = list(range(cut)), list(range(cut, m))
    k = max(2, int(round(n * budget_frac)))
    out: dict[str, Any] = {"n_models": m, "n_items": n, "k": k, "ref_models": len(ref),
                           "meas_models": len(meas), "n_random": n_random}
    full = y[meas].sum(axis=1)
    for method in ("lambda6", "item_rest"):
        sel = select_items(y[ref], item_ids, k, method=method,
                           selection_model_ids=[model_ids[i] for i in ref],
                           holdout_model_ids=[model_ids[i] for i in meas])
        cols = [list(item_ids).index(s) for s in sel]
        sub = y[meas][:, cols]
        out[method] = {"tau": _kendall(sub.sum(axis=1), full),
                       "G": reliability(sub)["relative"]}
    rng = np.random.default_rng(seed)
    taus, gs = [], []
    for _ in range(n_random):
        cols = rng.choice(n, size=k, replace=False)
        sub = y[meas][:, cols]
        taus.append(_kendall(sub.sum(axis=1), full))
        gs.append(reliability(sub)["relative"])
    out["random"] = {"tau": float(np.nanmean(taus)), "G": float(np.nanmean(gs))}
    return out
