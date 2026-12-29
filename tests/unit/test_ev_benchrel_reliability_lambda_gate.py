"""EV-BENCHREL-RELIABILITY-AND-LAMBDA-GATE-1 tests (hermetic; archive replay optional)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
import benchrel_reliability as br  # noqa: E402

JOURNAL = Path("/mnt/raid0/llm/tmp/autopilot-e23-runtime/orchestration/autopilot_journal_1.jsonl")


def _fixture(m=30, n=40, seed=3):
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=(m, 1))
    diff = rng.normal(size=(1, n))
    disc = rng.uniform(0.3, 2.0, size=(1, n))
    p = 1 / (1 + np.exp(-(disc * (ability - diff))))
    return (rng.uniform(size=(m, n)) < p).astype(float)


def _anova_golden(y):
    m, n = y.shape
    gm = y.mean()
    ms_m = n * ((y.mean(1) - gm) ** 2).sum() / (m - 1)
    ms_i = m * ((y.mean(0) - gm) ** 2).sum() / (n - 1)
    res = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + gm
    ms_r = (res**2).sum() / ((m - 1) * (n - 1))
    return ms_m, ms_i, ms_r


def test_balanced_interior_matches_anova_golden():
    y = _fixture()
    ms_m, ms_i, ms_r = _anova_golden(y)
    r = br.reliability(y)
    assert r["status"] == "ok" and r["pooled"] == []
    n, m = y.shape[1], y.shape[0]
    assert r["sigma2_resid"] == pytest.approx(ms_r, rel=1e-12)
    assert r["sigma2_model"] == pytest.approx((ms_m - ms_r) / n, rel=1e-10)
    assert r["sigma2_item"] == pytest.approx((ms_i - ms_r) / m, rel=1e-10)
    # relative G == Cronbach alpha (interior identity)
    k = y.shape[1]
    alpha = k / (k - 1) * (1 - y.var(axis=0, ddof=1).sum() / y.sum(axis=1).var(ddof=1))
    assert r["relative"] == pytest.approx(alpha, rel=1e-9)
    assert r["absolute"] < r["relative"]


def test_hand_computed_golden_2x3():
    y = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0]], float)
    ms_m, ms_i, ms_r = _anova_golden(y)
    r = br.reliability(y)
    assert r["relative"] == pytest.approx(((ms_m - ms_r) / 3) / ((ms_m - ms_r) / 3 + ms_r / 3), rel=1e-12)


def test_negative_item_component_pools_into_residual():
    # item means identical -> MS_item = 0 < MS_resid -> pooled, model component survives
    y = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 1]], float)
    r = br.reliability(y)
    ms_m, ms_i, ms_r = _anova_golden(y)
    if ms_i < ms_r:
        assert "item" in r["pooled"] and r["status"] == "pooled"
        assert r["sigma2_item"] == 0.0
        m, n = y.shape
        ss_r = ms_r * (m - 1) * (n - 1) + ms_i * (n - 1)
        assert r["sigma2_resid"] == pytest.approx(ss_r / ((m - 1) * (n - 1) + n - 1), rel=1e-12)


def test_double_negative_pools_smaller_ms_first_and_reevaluates():
    # Construct: both components negative initially; after pooling smaller MS, other may survive.
    rng = np.random.default_rng(11)
    found = 0
    for _ in range(400):
        y = (rng.uniform(size=(6, 6)) < 0.5).astype(float)
        if np.ptp(y) == 0:
            continue
        ms_m, ms_i, ms_r = _anova_golden(y)
        if ms_m < ms_r and ms_i < ms_r:
            r = br.reliability(y)
            assert set(r["pooled"]) <= {"model", "item"} and r["pooled"]
            assert r["sigma2_resid"] > 0
            assert all(r[k] >= 0 for k in ("sigma2_model", "sigma2_item"))
            assert not math.isnan(r["sigma2_resid"])
            found += 1
    assert found > 0


def test_zero_residual_exact_and_status_preserved():
    # additive matrix: rows + cols, integer -> exact zero residual
    y = np.add.outer(np.array([0, 1, 2, 3]), np.array([0, 1, 0, 2])).astype(float)
    r = br.reliability(y)
    assert r["status"] == "zero_residual"
    assert r["sigma2_resid"] == 0.0 and r["relative"] == 1.0
    assert r["sigma2_model"] > 0


def test_zero_residual_without_model_signal_is_degenerate():
    y = np.tile(np.array([[0.0, 1.0, 0.0, 1.0]]), (5, 1))
    r = br.reliability(y)
    assert r["status"] == "degenerate"
    assert r["sigma2_model"] == 0.0 and r["sigma2_resid"] == 0.0


@pytest.mark.parametrize("y,status", [
    (np.ones((4, 5)), "constant"),
    (np.zeros((3, 3)), "constant"),
    (np.ones((1, 5)), "too_small"),
    (np.ones((5, 1)), "too_small"),
    (np.array([[1.0, np.inf], [0.0, 1.0]]), "invalid"),
])
def test_degenerate_cases_never_fabricate_finite(y, status):
    r = br.reliability(y)
    assert r["status"] == status
    assert math.isnan(r["relative"]) and math.isnan(r["absolute"])
    assert math.isnan(r["sigma2_model"])


def test_incomplete_dispatch_and_balanced_agreement():
    y = _fixture(m=20, n=25, seed=5)
    full = br.reliability(y)
    rng = np.random.default_rng(1)
    yi = y.copy()
    yi[rng.uniform(size=y.shape) < 0.15] = np.nan
    r = br.reliability(yi)
    assert r["status"] == "ok_incomplete"
    assert 0 < r["relative"] < 1
    assert abs(r["relative"] - full["relative"]) < 0.15
    # a complete matrix through the REML path matches the closed form
    c = br.reml_incomplete(y)
    assert c["relative"] == pytest.approx(full["relative"], abs=0.02)
    assert c["sigma2_model"] == pytest.approx(full["sigma2_model"], abs=0.01)


def test_incomplete_degenerate_statuses():
    nan = np.nan
    y = np.array([[1.0, 0.0, nan, nan], [0.0, 1.0, nan, nan], [nan, nan, 1.0, 0.0], [nan, nan, 0.0, 1.0]])
    assert br.reliability(y)["status"] == "disconnected"
    assert br.reliability(np.array([[1.0, np.nan], [1.0, 1.0], [np.nan, 1.0]]))["status"] == "constant"
    assert math.isnan(br.reliability(y)["relative"])


def test_prefix_curve_cohort_specific_with_status():
    y = _fixture()
    order = list(range(y.shape[1]))
    cohorts = {"lo": list(range(15)), "hi": list(range(15, 30))}
    curves = br.prefix_reliability_curve(y, order, cohorts=cohorts)
    assert set(curves) == {"lo", "hi"} and len(curves["lo"]) == y.shape[1] - 1
    assert curves["lo"][-1]["relative"] != curves["hi"][-1]["relative"]
    assert all("status" in c for c in curves["lo"])
    assert curves["all" if "all" in curves else "hi"][-1]["relative"] == pytest.approx(
        br.reliability(y[15:])["relative"], rel=1e-12)


def test_lambda6_binary_precondition_and_constant_item():
    with pytest.raises(ValueError):
        br.lambda6_scores(np.array([[0.5, 1.0], [0.0, 1.0]]))
    y = _fixture(10, 8)
    y[:, 0] = 1.0
    s = br.lambda6_scores(y)
    assert math.isnan(s[0]) and not np.isnan(s[1:]).all()
    assert br.signed_item_rest(y)[0] != br.signed_item_rest(y)[0]  # NaN


def test_signed_item_rest_keeps_direction():
    y = _fixture(40, 10, seed=9)
    y[:, 0] = 1 - y[:, 1]  # anti-aligned with item 1
    assert br.signed_item_rest(y)[0] < br.signed_item_rest(y)[1]


def _ids(y):
    return [f"m{i}" for i in range(y.shape[0])], [f"q{j}" for j in range(y.shape[1])]


def test_guard_population_overlap_fails_closed():
    y = _fixture(10, 12)
    mids, qids = _ids(y)
    with pytest.raises(br.SplitGuardError):
        br.select_items(y, qids, 4, selection_model_ids=mids, holdout_model_ids=["m3", "zzz"])


def test_guard_item_overlap_and_sealed_locks_and_missing_holdout():
    y = _fixture(10, 12)
    mids, qids = _ids(y)
    with pytest.raises(br.SplitGuardError):
        br.select_items(y, qids, 4, selection_model_ids=mids, holdout_model_ids=["h1"],
                        holdout_item_ids=["q2"])
    with pytest.raises(br.SplitGuardError):
        br.select_items(y, qids, 4, selection_model_ids=mids, holdout_model_ids=["h1"],
                        sealed_holdout_locks={"lock": "abc"})
    with pytest.raises(br.SplitGuardError):
        br.select_items(y, qids, 4, selection_model_ids=mids)


def test_selector_coverage_mandatory_and_determinism():
    y = _fixture(30, 20, seed=2)
    mids, qids = _ids(y)
    strata = {q: ("a" if j < 10 else "b") for j, q in enumerate(qids)}
    kw = dict(selection_model_ids=mids, holdout_model_ids=["h"], strata=strata, min_per_stratum=2,
              mandatory=["q19"])
    a = br.select_items(y, qids, 6, **kw)
    assert a == br.select_items(y, qids, 6, **kw)
    assert "q19" in a and a[0] == "q19" and len(set(a)) == 6
    assert sum(strata[q] == "a" for q in a) >= 2 and sum(strata[q] == "b" for q in a) >= 2
    with pytest.raises(ValueError):
        br.select_items(y, qids, 3, **kw)  # 1 mandatory + 2 + 2 quota > 3


def _archive_matrix():
    """Largest complete trials x qid block from the archived AutoPilot journal (or None)."""
    if not JOURNAL.exists():
        return None
    from collections import defaultdict
    rows = []
    for line in JOURNAL.open():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        q = (d.get("eval_details") or {}).get("question_results") or []
        if len(q) >= 50:
            rows.append((d["trial_id"], {r["qid"]: float(bool(r["correct"])) for r in q if "qid" in r}))
    if not rows:
        return None
    groups = defaultdict(list)
    for tid, rec in rows:
        groups[frozenset(rec)].append((tid, rec))
    key = max(groups, key=lambda k: len(groups[k]))
    items = sorted(key)
    grp = sorted(groups[key], key=lambda t: t[0])
    y = np.array([[rec[i] for i in items] for _, rec in grp])
    return y, [f"t{t}" for t, _ in grp], items


def _replay_inputs():
    arch = _archive_matrix()
    if arch is not None and arch[0].shape[0] >= 20:
        return "archive", *arch
    y = _fixture(60, 100, seed=7)
    return "fixture", y, [f"m{i}" for i in range(60)], [f"q{j}" for j in range(100)]


def test_equal_cost_prefix_replay_lambda6_vs_random(capsys):
    src, y, mids, qids = _replay_inputs()
    r = br.equal_budget_replay(y, mids, qids, budget_frac=0.1, n_random=100, seed=0)
    r2 = br.equal_budget_replay(y, mids, qids, budget_frac=0.1, n_random=100, seed=0)
    assert json.dumps(r, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r["k"] == max(2, round(y.shape[1] * 0.1))
    assert r["ref_models"] + r["meas_models"] == y.shape[0]
    for key in ("lambda6", "item_rest", "random"):
        assert key in r
    print(f"REPLAY[{src}] n={y.shape} {r}")
    if src == "fixture":
        # synthetic IRT fixture: informative selection must not lose to random on G
        assert r["lambda6"]["G"] >= r["random"]["G"] - 0.05


def test_replay_rejects_overlapping_cohorts():
    y = _fixture(10, 12)
    mids, qids = _ids(y)
    with pytest.raises(br.SplitGuardError):
        br.select_items(y[:5], qids, 3, selection_model_ids=mids[:5], holdout_model_ids=mids[4:])
