"""AP-LEARNABILITY-EFFICIENCY-GATE-1: per-model learnability, efficiency reward, generous-budget guard."""

from __future__ import annotations

import pytest

from src.autopilot_core.measurement_guards import (
    EfficiencyRewardConfig,
    compute_efficiency_shaped_reward,
    evaluate_generous_budget_non_regression,
)
from src.autopilot_core.rlvr_tiers import (
    filter_learnable_tasks_for_model,
    screen_model_learnability,
    wilson_interval,
)

TARGET = "Qwen3.8-27B"
SIBLING = "Qwen3.6-35B-A3B"


def _rows(model, task, outcomes):
    return [{"model": model, "task_id": task, "passed": o} for o in outcomes]


def test_wilson_interval_basic():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(2, 4)
    assert 0.0 <= low < 0.5 < high <= 1.0
    assert low == pytest.approx(0.15, abs=0.01)
    assert high == pytest.approx(0.85, abs=0.01)
    assert wilson_interval(4, 4)[1] == pytest.approx(1.0)


def test_learnability_is_per_model():
    records = (
        _rows(SIBLING, "t_sib_mixed", [True, False, True, False])
        + _rows(TARGET, "t_sib_mixed", [True, True, True, True])
        + _rows(TARGET, "t_mixed", [True, False, False, True, True])
        + _rows(TARGET, "t_allfail", [False] * 4)
        + _rows(TARGET, "t_few", [True, False])
    )
    res = screen_model_learnability(records, f" {TARGET.upper()} ")
    assert res["t_sib_mixed"].admitted is False
    assert res["t_sib_mixed"].reason == "all_pass"
    assert res["t_allfail"].reason == "all_fail"
    assert res["t_few"].reason == "insufficient_attempts"
    m = res["t_mixed"]
    assert m.admitted and m.reason == "admitted"
    assert (m.attempts, m.passes) == (5, 3)
    assert 0.0 <= m.wilson_low < m.pass_rate < m.wilson_high <= 1.0
    assert filter_learnable_tasks_for_model(records, TARGET) == ["t_mixed"]
    assert filter_learnable_tasks_for_model(records, SIBLING) == ["t_sib_mixed"]


def test_efficiency_reward_disabled_is_binary():
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=0, tokens=0) == 1.0
    cfg = EfficiencyRewardConfig()
    assert cfg.enabled is False
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=99, tokens=10**6, config=cfg) == 1.0
    assert compute_efficiency_shaped_reward(solved=False, tool_calls=0, tokens=0, config=cfg) == 0.0


def test_efficiency_reward_enabled():
    cfg = EfficiencyRewardConfig(enabled=True)
    assert compute_efficiency_shaped_reward(solved=False, tool_calls=0, tokens=70000, config=cfg) == 0.0
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=0, tokens=0, config=cfg) == pytest.approx(1.1)
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=30, tokens=0, config=cfg) == pytest.approx(1.0)
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=50, tokens=0, config=cfg) == pytest.approx(1.0)
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=30, tokens=65536, config=cfg) == pytest.approx(1.2)
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=30, tokens=10**6, config=cfg) == pytest.approx(1.2)
    assert compute_efficiency_shaped_reward(solved=True, tool_calls=0, tokens=65536, config=cfg) == pytest.approx(1.3)


@pytest.mark.parametrize("gen_delta", [-0.010, -0.015])
def test_generous_regression_fails_closed_despite_short_gain(gen_delta):
    r = evaluate_generous_budget_non_regression(
        baseline_short_acc=0.50,
        candidate_short_acc=0.53,
        baseline_generous_acc=0.70,
        candidate_generous_acc=0.70 + gen_delta,
    )
    assert r["ok"] is False and r["admitted"] is False
    assert r["reason"] == "generous_budget_regression"
    assert r["short_delta_pp"] == pytest.approx(3.0)


def test_generous_missing_or_undersized_fails_closed():
    base = dict(baseline_short_acc=0.5, candidate_short_acc=0.53)
    for kw in (
        dict(baseline_generous_acc=None, candidate_generous_acc=0.7),
        dict(baseline_generous_acc=0.7, candidate_generous_acc=None),
        dict(baseline_generous_acc=0.7, candidate_generous_acc=0.8, generous_budget_tokens=131072),
        dict(baseline_generous_acc=0.7, candidate_generous_acc=0.8, generous_budget_hours=1.0),
    ):
        r = evaluate_generous_budget_non_regression(**base, **kw)
        assert r["ok"] is False and r["admitted"] is False and r["reason"]


@pytest.mark.parametrize("gen_delta", [-0.004, 0.005])
def test_generous_non_regressing_passes(gen_delta):
    r = evaluate_generous_budget_non_regression(
        baseline_short_acc=0.50,
        candidate_short_acc=0.53,
        baseline_generous_acc=0.70,
        candidate_generous_acc=0.70 + gen_delta,
    )
    assert r["ok"] is True and r["admitted"] is True and r["reason"] == "ok"
