"""Verify the promoted LB-4 path without contacting inference servers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config.models import DelegationConfig
from src.proactive_delegation.delegator import ProactiveDelegator
from src.proactive_delegation.review_service import ArchitectReviewService
from src.solo_isolation import get_strict_solo_role, strict_solo_scope


@pytest.fixture
def delegator(monkeypatch):
    for name in (
        "SINGLE_A1_REVIEW_ENABLED",
        "REVIEW_SAMPLE_RATE",
        "REVIEW_SAMPLING_SEED",
        "REVIEW_TRIGGER_COMPLEXITY_THRESHOLD",
    ):
        monkeypatch.delenv(f"ORCHESTRATOR_DELEGATION_{name}", raising=False)
    monkeypatch.setattr(
        "src.config.get_config", lambda: SimpleNamespace(delegation=DelegationConfig())
    )
    return ProactiveDelegator(Mock(roles={}), Mock())


def test_production_sampling_is_deterministic_at_25_percent(delegator):
    step = {"id": "S0", "action": "fix typo"}
    hits = 0
    for i in range(1000):
        task = {"session_id": "lb4", "task_id": f"task-{i}"}
        decision = delegator.evaluate_step_review_policy(task, step)
        assert decision == delegator.evaluate_step_review_policy(task, step)
        assert decision.sample_rate == 0.25
        assert decision.should_review == (decision.sample_draw < 0.25)
        hits += decision.should_review
    assert 220 <= hits <= 280


@pytest.mark.parametrize(
    "protected",
    [
        {"critical": True},
        {"escalated": True},
        {"objective": "/think about the fix"},
        {"action_context": {"paths": ["MEASUREMENT.md"]}},
    ],
)
def test_protected_work_bypasses_sampling(delegator, protected):
    step = {"id": "S0", "action": "fix typo"}
    task = next(
        task
        for i in range(100)
        if not delegator.evaluate_step_review_policy(
            task := {"task_id": f"task-{i}"}, step
        ).should_review
    )
    decision = delegator.evaluate_step_review_policy(task | protected, step)
    assert decision.sample_draw >= 0.25
    assert decision.should_review
    assert decision.reason == "critical_or_escalated_override"
    assert not decision.quick_mode


@pytest.mark.parametrize("parallel", [False, True])
def test_sampled_out_work_does_not_trigger_aggregate_review(delegator, features_override, parallel):
    features_override(parallel_execution=parallel, personas=False)
    delegator.primitives.llm_call.return_value = "specialist output"
    delegator.review_service = Mock()
    steps = [{"id": f"S{i}", "action": "fix typo", "actor": "worker"} for i in range(2)]
    for i in range(100):
        task = {"task_id": f"task-{i}", "objective": "fix typo", "plan": {"steps": steps}}
        if not delegator.evaluate_step_review_policy(task, steps[0]).should_review:
            break
    result = asyncio.run(delegator.delegate(task))
    assert result.all_approved
    assert len(result.sampling_decisions) == len(steps)
    assert {decision["reason"] for decision in result.sampling_decisions} == {"sampled_out"}
    delegator.review_service.review.assert_not_called()


@pytest.mark.parametrize("response", ['{"d":"approve","s":0.5,"f":"ok"}', "invalid"])
def test_single_a1_blocks_extra_passes_and_gemma(delegator, monkeypatch, response):
    monkeypatch.setenv("ORCHESTRATOR_REVIEWER_ROLE", "architect_critic")
    primitives = Mock()
    roles = []

    def respond(prompt, *, role, **kwargs):
        roles.append((role, get_strict_solo_role()))
        return response

    primitives.llm_call.side_effect = respond
    review = ArchitectReviewService(
        primitives,
        architect_role="worker_fast",
        single_a1=delegator.review_service.single_a1,
        trace_sink=lambda _: None,
    )
    review.review_majority_k = 3
    review.review_token_multiplier = 3.0
    with strict_solo_scope("worker_fast"):
        review.review({"objective": "fix typo"}, {"id": "S0", "action": "fix typo"}, "output")
        assert get_strict_solo_role() == "worker_fast"
    assert roles == [("frontdoor", "frontdoor")]
