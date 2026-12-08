"""Composite request wall-clock and second-device cost regression tests."""

import pytest

from orchestration.repl_memory.q_reward import compute_reward
from orchestration.repl_memory.q_scorer import ScoringConfig
from scripts.autopilot.eval_tower import _response_cost_tier
from src.api.routes.chat_pipeline.scaffold_composite import execute_scaffold_then_nothink
from src.autopilot_core.scaffold_nothink_composite import BlendedCost, blended_cost_ratio


class _Success:
    outcome = "success"


def _reward(metrics):
    return compute_reward(
        _Success(),
        [],
        [],
        None,
        {"role": "architect_general", **metrics},
        config=ScoringConfig(),
    )


@pytest.mark.parametrize(
    "metrics",
    [
        {"tokens_generated": 100, "generation_ms": 20000},
        {"tokens_generated": 100, "elapsed_seconds": 20.0},
    ],
)
def test_zero_gpu_preserves_exact_reward(metrics):
    assert _reward(metrics).hex() == _reward({**metrics, "gpu_generation_ms": 0}).hex()


@pytest.mark.parametrize(
    "own_ms,scaffold_ms,gpu_ms,cheaper",
    [
        (40000, 18000, 3000, True),
        (12000, 15000, 3000, False),
    ],
)
def test_blended_trial_ordering(own_ms, scaffold_ms, gpu_ms, cheaper):
    own = BlendedCost(wall_clock_ms=own_ms, beneficiary_tokens=100)
    scaffold = BlendedCost(
        wall_clock_ms=scaffold_ms, gpu_generation_ms=gpu_ms, beneficiary_tokens=100
    )
    assert (blended_cost_ratio(scaffold, 10000) < blended_cost_ratio(own, 10000)) == cheaper
    assert (scaffold.speed() > own.speed()) == cheaper
    assert (_reward(scaffold.to_cost_metrics()) > _reward(own.to_cost_metrics())) == cheaper


def test_gpu_weight_and_generation_precedence():
    metrics = {"tokens_generated": 100, "generation_ms": 20000, "elapsed_seconds": 100}
    assert _reward({**metrics, "gpu_generation_ms": 2000, "gpu_cost_weight": 2}) == pytest.approx(
        _reward({**metrics, "generation_ms": 24000})
    )


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "bad"])
def test_invalid_gpu_time_rejected(value):
    with pytest.raises(ValueError, match="gpu_generation_ms"):
        _reward({"tokens_generated": 100, "elapsed_seconds": 20, "gpu_generation_ms": value})


def test_composite_tier_and_passthrough():
    for tier in range(4):
        assert (
            _response_cost_tier({"cost_tier": tier, "composite_stage": "scaffold_then_nothink"})
            > tier
        )
    assert (
        _response_cost_tier(
            {"cost_tier": 4, "trace_metadata": {"composite_stage": "scaffold_then_nothink"}}
        )
        == 4
    )
    assert (
        _response_cost_tier(
            {"cost_tier": 0, "composite_stage": "scaffold_then_nothink_passthrough"}
        )
        == 0
    )


def test_composite_emits_full_window_and_gpu_cost():
    result = execute_scaffold_then_nothink(
        "question",
        scaffold_fn=lambda *a, **k: {"text": "reason", "generation_ms": 123},
        beneficiary_fn=lambda *a, **k: {"text": "answer", "tokens_generated": 100},
        enabled=True,
    )
    metrics = result.trace_metadata["cost_metrics"]
    assert metrics["elapsed_seconds"] == result.total_elapsed_s
    assert result.total_elapsed_s >= result.scaffold_elapsed_s + result.beneficiary_elapsed_s
    assert metrics["gpu_generation_ms"] == 123
