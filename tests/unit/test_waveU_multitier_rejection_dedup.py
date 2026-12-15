"""Wave U: reproduce T1614 → failed binding T2 → rollback → duplicate proposal."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from tests.unit.autopilot_loop_harness import autopilot
import multitier_rejection_guard as guard
import planner_coordinator as planner
from multitier_state import MultitierState

ACTION = {"type": "structural_experiment", "flags": {"step_feedback_in_prompt": True}}


@pytest.fixture
def epoch(monkeypatch):
    value = ["head-A/lineup-A"]
    monkeypatch.setattr(guard, "current_code_epoch", lambda: value[0])
    monkeypatch.setattr(autopilot, "MULTITIER_PROMOTION_ENABLED", True)
    return value


def stage(state, trial=1614, action=None):
    return autopilot._start_multitier_validation(
        state,
        action=copy.deepcopy(action or ACTION),
        eval_result=SimpleNamespace(
            quality=1.8, details={"flag_prior_values": {"step_feedback_in_prompt": False}}
        ),
        verdict=True,
        trial_counter=trial,
    )


def reject(state, pending, monkeypatch, tier=2):
    pending["next_tier"] = tier
    monkeypatch.setattr(autopilot, "build_tier_candidate_evidence", lambda result: {})
    monkeypatch.setattr(
        autopilot,
        "evaluate_tier_validation",
        lambda *a, **k: SimpleNamespace(to_dict=lambda: {"status": "pass"}),
    )

    class FailedGate:
        violations = ["per_suite_regression"]

        def __bool__(self):
            return False

    result = autopilot._record_multitier_validation_result(
        state,
        context={"stage": f"tier_{tier}", "tier": tier, "candidate": pending["candidate"]},
        eval_result=SimpleNamespace(tier=tier, quality=1.0, details={}),
        verdict=FailedGate(),
        trial_counter=1615,
    )
    assert result["status"] == "regression"


@pytest.mark.parametrize("tier", [2, 3])
def test_wave16_rejection_survives_real_rollback_transition(monkeypatch, epoch, tier):
    state = {}
    pending = stage(state)
    assert pending["candidate"] == autopilot._config_fingerprint(ACTION)
    reject(state, pending, monkeypatch, tier)
    forced, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=1616
    )
    assert forced == {"type": "rollback", "to_checkpoint": "production_best"}
    MultitierState(state).clear_after_rollback(restore_result={}, runtime_restore={})
    state = json.loads(json.dumps(state))  # durable state survives process restart
    assert autopilot.MULTITIER_PENDING_STATE_KEY not in state
    reason = planner._planner_action_hard_block_reason(ACTION, action_feedback_state=state)
    assert "per_suite_regression" in reason
    assert planner._is_deterministic_action_block_reason(reason)
    assert guard.is_multitier_rejected_candidate(state, pending["candidate"], code_epoch=epoch[0])[
        0
    ]
    eligible, reason = autopilot._multitier_candidate_is_eligible(
        state=state,
        gate=None,
        action=ACTION,
        eval_result=None,
        verdict=True,
        pareto_status="frontier",
    )
    assert not eligible and "per_suite_regression" in reason
    # Defense in depth: even a stale/reconstructed pending entry cannot dispatch T2.
    state[autopilot.MULTITIER_PENDING_STATE_KEY] = {**pending, "status": "pending"}
    forced, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=1617
    )
    assert forced["type"] == "rollback"
    assert state["multitier_rollback_pending"]


@pytest.mark.parametrize("new_epoch", ["head-B/lineup-A", "head-A/lineup-B"])
def test_epoch_upgrade_unlocks_once(monkeypatch, epoch, new_epoch):
    state = {}
    pending = stage(state)
    reject(state, pending, monkeypatch)
    MultitierState(state).clear_after_rollback(restore_result={}, runtime_restore={})
    epoch[0] = new_epoch
    assert planner._planner_action_hard_block_reason(ACTION, action_feedback_state=state) is None
    assert guard.is_multitier_rejected_candidate(
        state, pending["candidate"], code_epoch=new_epoch
    ) == (False, None)
    pending = stage(state, trial=1617)
    forced, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=1618
    )
    assert forced == {"type": "deep_eval", "tier": 2}
    reject(state, pending, monkeypatch)
    assert planner._planner_action_hard_block_reason(ACTION, action_feedback_state=state)


def test_different_mutations_and_narrative_identity(epoch):
    state = {}
    pending = stage(state)
    guard.record_multitier_rejection(
        state, pending, trial_id=1615, failed_tier=2, reason="regression", code_epoch=epoch[0]
    )
    changed_narrative = {
        **ACTION,
        "description": "try again",
        "hypothesis": "new words",
        "_multitier_restore_flags": {"step_feedback_in_prompt": False},
    }
    assert guard.is_multitier_rejected_action(state, changed_narrative, code_epoch=epoch[0])[0]
    for different in [
        {"type": "structural_experiment", "flags": {"step_feedback_in_prompt": False}},
        {"type": "structural_experiment", "flags": {"other_flag": True}},
        {"type": "prompt_mutation", "file": "x", "mutation": "targeted_fix"},
        {"type": "numeric_trial", "params": {"x": 1}},
        {"type": "rollback"},
    ]:
        assert guard.is_multitier_rejected_action(state, different, code_epoch=epoch[0]) == (
            False,
            None,
        )


@pytest.mark.parametrize(
    "action",
    [
        {"type": "numeric_trial", "surface": "test", "params": {"b": 2, "a": 1}},
        {"type": "prompt_mutation", "file": "x", "mutation": "targeted_fix"},
        {"type": "code_mutation", "file": "x", "mutation": "fix"},
    ],
)
def test_canonical_mutating_action_identity(action, epoch):
    state = {}
    guard.record_multitier_rejection(
        state,
        {"candidate_action": action},
        trial_id=1,
        failed_tier=3,
        reason="bad",
        code_epoch=epoch[0],
    )
    assert guard.is_multitier_rejected_action(
        state, {**action, "description": "new"}, code_epoch=epoch[0]
    )[0]
    assert not guard.is_multitier_rejected_action(
        state, {**action, "file": "different"}, code_epoch=epoch[0]
    )[0]


def test_bounded_records_and_compact_planner_block(epoch):
    state = {}
    for i in range(70):
        guard.record_multitier_rejection(
            state,
            {
                "candidate": str(i),
                "candidate_action": {"type": "structural_experiment", "flags": {f"flag{i}": True}},
            },
            trial_id=i,
            failed_tier=2,
            reason="regression\n" * 100,
            code_epoch=epoch[0],
        )
    assert len(state[guard.REJECTIONS_KEY]) == 64
    assert not guard.is_multitier_rejected_candidate(state, "0", code_epoch=epoch[0])[0]
    block = guard.format_multitier_rejections_for_planner(state, code_epoch=epoch[0])
    assert len(block.splitlines()) == 6 and len(block) <= 1600
    assert "flag69" in block
    assert not guard.format_multitier_rejections_for_planner(state, code_epoch="next")
    latest = state[guard.REJECTIONS_KEY][-1]
    guard.record_multitier_rejection(
        state, {"candidate": "69"}, trial_id=100, failed_tier=3, reason="again", code_epoch=epoch[0]
    )
    assert len(state[guard.REJECTIONS_KEY]) == 64
    assert state[guard.REJECTIONS_KEY][-1]["trial_id"] == 100
    assert latest["trial_id"] == 69


def test_epoch_ignores_dirty_candidate_and_volatile_observations(monkeypatch):
    from src.autopilot_core import infra_fingerprint

    fingerprint = {
        "components": {"orchestrator": {"commit": "A", "dirty_digest": "candidate"}},
        "component_digests": {"orchestrator": "dirty", "models": "M", "recipe": "R"},
        "observed": {"pid": 1},
    }
    monkeypatch.setattr(infra_fingerprint, "collect_infra_fingerprint", lambda: fingerprint)
    first = guard.current_code_epoch()
    fingerprint["observed"]["pid"] = 2
    fingerprint["components"]["orchestrator"]["dirty_digest"] = "restored"
    fingerprint["component_digests"]["orchestrator"] = "restored"
    assert guard.current_code_epoch() == first
    fingerprint["components"]["orchestrator"]["commit"] = "B"
    assert guard.current_code_epoch() != first
    second = guard.current_code_epoch()
    fingerprint["component_digests"]["models"] = "N"
    assert guard.current_code_epoch() != second


def test_rejection_attributed_to_staging_epoch(monkeypatch, epoch):
    state = {}
    pending = stage(state)
    epoch[0] = "upgraded-during-eval"
    reject(state, pending, monkeypatch)
    assert state[guard.REJECTIONS_KEY][-1]["code_epoch"] == "head-A/lineup-A"
    assert not guard.rejection_reason(state, ACTION)


def test_candidate_only_rejection_cannot_requeue(monkeypatch, epoch):
    state = {}
    pending = stage(state)
    guard.record_multitier_rejection(
        state,
        {"candidate": pending["candidate"]},
        trial_id=1615,
        failed_tier=2,
        reason="per_suite_regression",
        code_epoch=epoch[0],
    )
    assert not guard.is_multitier_rejected_action(state, ACTION, code_epoch=epoch[0])[0]
    forced, _, _ = autopilot._maybe_force_multitier_due_action(
        state=state, blacklist=[], trial_counter=1618
    )
    assert forced["type"] == "rollback"


def test_planner_and_critic_receive_rejection_block(monkeypatch, epoch):
    from tests.unit.test_autopilot_planner_coordinator import (
        FakeProvider,
        PlannerProviderResult,
        PlannerSettings,
        READY_BELIEFS,
    )

    state = {}
    pending = stage(state)
    guard.record_multitier_rejection(
        state,
        pending,
        trial_id=1615,
        failed_tier=2,
        reason="per_suite_regression",
        code_epoch=epoch[0],
    )
    monkeypatch.setenv("AUTOPILOT_PLANNER_SPEND_BREAKER", "0")
    monkeypatch.setenv("AUTOPILOT_PLANNER_TOURNAMENT_N", "1")
    monkeypatch.setattr(planner, "_append_planner_archive", lambda row: None)
    provider = FakeProvider(
        "claude",
        [
            PlannerProviderResult(
                provider="claude",
                role="draft",
                text=json.dumps(
                    {
                        "action": {"type": "deep_eval", "tier": 3},
                        "autopilot_rationale": {},
                    }
                ),
            )
        ],
    )
    planner.plan_with_providers(
        "Plan the next experiment",
        session_id=None,
        settings=PlannerSettings(mode="single"),
        provider_factory=lambda name: provider,
        action_feedback_state=state,
        belief_context=READY_BELIEFS,
    )
    prompt = provider.calls[0]["prompt"]
    assert "step_feedback_in_prompt" in prompt and "per_suite_regression" in prompt
    critic_context = planner._selected_critique_context(prompt)
    assert "per_suite_regression" in critic_context
