import numpy as np

from scripts.analysis.brace_kv_offline_calibration import synthetic_grid
from src.routing.brace_kv_selector import (
    FULL_KEEP, KEEP_GRID, BraceKVSelector, cp_upper, evaluate, extract_features, label_budget,
)


def test_features_15():
    assert extract_features("hello 123 world?").shape == (15,)


def test_label_budget_tolerance_and_stability():
    s = {k: 100.0 for k in KEEP_GRID}
    s[0.3], s[0.4] = 99.5, 99.5  # within tol 2
    assert label_budget(s) == 0.3
    s[0.6] = 90.0  # instability above 0.5 blocks lower keeps
    assert label_budget(s) == 0.75


def test_label_full_when_all_fail():
    s = {k: 50.0 for k in KEEP_GRID}
    s[FULL_KEEP] = 100.0
    assert label_budget(s) == FULL_KEEP


def test_cp_upper_helper():
    assert 0.0 < cp_upper(0, 50, 0.01) < 0.15
    assert cp_upper(5, 5, 0.01) == 1.0


def _split(seed=0):
    prompts, scores = synthetic_grid(4000, seed)
    X = np.stack([extract_features(t, n) for t, n in prompts])
    return X, scores


def test_certified_savings_and_heldout():
    X, sc = _split()
    sel = BraceKVSelector().fit_certify(X[:2000], sc[:2000], X[2000:3000], sc[2000:3000])
    ev = evaluate(sel, X[3000:], sc[3000:])
    assert ev["n"] == 1000 and sel.feasible and ev["kv_savings"] > 0.0 and ev["tail_rate_gt10"] <= 0.10


def test_infeasible_falls_back_to_full():
    X, sc = _split()
    bad = [{**s, **{k: 0.0 for k in KEEP_GRID if k < 1.0}} for s in sc]
    sel = BraceKVSelector().fit_certify(X[:2000], bad[:2000], X[2000:3000], bad[2000:3000])
    assert not sel.feasible
    assert all(sel.select(x) == FULL_KEEP for x in X[3000:])


def test_tie_prefers_smaller_keep():
    X, sc = _split()
    sel = BraceKVSelector().fit_certify(X[:2000], sc[:2000], X[2000:3000], sc[2000:3000])
    for r in sel.rules.values():
        r.threshold = 0.0  # every keep releases -> smallest wins
        r.w = np.zeros_like(r.w)
    assert sel.select(X[0]) == min(sel.rules)
