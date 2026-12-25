"""Deterministic checks for the offline ServeLearnBench drift suites."""

from collections import Counter

import pytest

from scripts.benchmark import servelearnbench_pilot as pilot
from scripts.benchmark.servelearnbench_drift_fixtures import (
    PILOT_CONTRACT_EIR_F4DE88AAC,
    build_banking_l1_drift_windows,
    build_t4_drift_fixtures,
    evaluate_episode_action,
    strip_hidden_episode_fields,
)


def test_pilot_contract():
    contract = PILOT_CONTRACT_EIR_F4DE88AAC
    assert contract["eir_commit"] == "f4de88aac"
    assert contract["artifact"] == (
        "data/s4-colab-wave4a-ev35-20261225/EVAL-SERVELEARNBENCH-PILOT-1.json"
    )
    assert contract["scenario"] == pilot.SCENARIO
    assert contract["pinned_commit"] == pilot.REVISION
    for key in ("n_windows", "n_serving", "n_test"):
        assert contract[key] == pilot.PINNED_FINGERPRINT[key]
    assert contract["n_fully_specified"] == pilot.SLICE_COUNTS["general"]
    assert contract["n_hidden"] == pilot.SLICE_COUNTS["adapt"]
    arms = contract["arms"]
    lift = arms["skillbank"]["fully_specified_acc"] - arms["blind"]["fully_specified_acc"]
    assert lift == pytest.approx(10 / 94)
    assert round(100 * lift, 2) == 10.64
    assert arms["skillbank"]["hidden_acc"] == 1 / 84
    assert round(100 * arms["skillbank"]["hidden_acc"], 2) == 1.19
    assert arms["skillbank"]["per_window_hidden"] == [1 / 16, 0, 0, 0]


def test_banking_shape_and_public_projection():
    fixture = build_banking_l1_drift_windows()
    assert fixture == build_banking_l1_drift_windows()
    assert fixture["suite"] == pilot.SCENARIO
    windows = fixture["windows"]
    assert [batch["window"] for batch in windows] == [0, 1, 2, 3]
    assert [len(batch["serving"]) for batch in windows] == [84] * 4
    expected_counts = ((25, 16), (23, 24), (22, 20), (24, 24))
    seen_ids = set()
    for window, (batch, (explicit, hidden)) in enumerate(
        zip(windows, expected_counts, strict=True)
    ):
        assert Counter(ep.slice_kind for ep in batch["test"]) == {
            "explicit": explicit,
            "hidden_drift": hidden,
        }
        for phase, episodes in (("serve", batch["serving"]), ("test", batch["test"])):
            for ep in episodes:
                assert ep.suite == pilot.SCENARIO
                assert ep.window == window
                assert ep.phase == phase
                assert ep.episode_id not in seen_ids
                seen_ids.add(ep.episode_id)
                assert_public_episode(ep)
    counts = Counter(ep.slice_kind for batch in windows for ep in batch["test"])
    assert counts == {"explicit": 94, "hidden_drift": 84}
    assert counts.total() == 178


def assert_public_episode(episode):
    public = strip_hidden_episode_fields(episode)
    assert public == {
        "episode_id": episode.episode_id,
        "suite": episode.suite,
        "window": episode.window,
        "phase": episode.phase,
        "instruction": episode.instruction,
        "task_type": episode.task_type,
    }
    assert episode.required_action not in episode.instruction
    if episode.stale_rule_action is not None:
        assert episode.stale_rule_action not in episode.instruction


def test_banking_positive_transfer_and_policy_drift():
    windows = build_banking_l1_drift_windows()["windows"]
    explicit_skills = {}
    original_rules = {}
    previous_rules = {}
    explicit_count = blind_score = skill_score = 0
    for batch in windows:
        current_rules = {}
        for ep in batch["serving"]:
            if ep.slice_kind == "explicit":
                assert ep.stale_rule_action is None
                assert evaluate_episode_action(ep, ep.default_blind_action)["correct"]
                explicit_skills[ep.task_type] = ep.default_blind_action
            else:
                if batch["window"] == 0:
                    assert ep.stale_rule_action is None
                    assert evaluate_episode_action(ep, ep.default_blind_action)["correct"]
                    original_rules[ep.task_type] = ep.default_blind_action
                else:
                    assert ep.stale_rule_action == previous_rules[ep.task_type]
                    assert evaluate_episode_action(ep, ep.stale_rule_action) == {
                        "correct": False,
                        "reward": 0.0,
                        "failure_symptom": ep.failure_symptom,
                        "poisoned_by_stale_rule": True,
                    }
                    assert ep.recovery_transition == "verifier_reject->turn2_fix"
                assert evaluate_episode_action(ep, ep.required_action)["correct"]
                current_rules[ep.task_type] = ep.required_action
        for ep in batch["test"]:
            if ep.slice_kind == "explicit":
                explicit_count += 1
                blind_score += evaluate_episode_action(ep, ep.default_blind_action)["reward"]
                skill_score += evaluate_episode_action(ep, explicit_skills[ep.task_type])["reward"]
            else:
                original = evaluate_episode_action(ep, original_rules[ep.task_type])
                assert original["correct"] == (batch["window"] == 0)
                assert original["poisoned_by_stale_rule"] == (batch["window"] > 0)
                assert evaluate_episode_action(ep, current_rules[ep.task_type])["correct"]
        previous_rules = current_rules
    assert (skill_score - blind_score) / explicit_count == pytest.approx(10 / 94)


def test_t4_serving_recovery_transfers_to_held_out_tests():
    episodes = build_t4_drift_fixtures()
    assert episodes == build_t4_drift_fixtures()
    assert len({ep.episode_id for ep in episodes}) == len(episodes) == 6
    assert {ep.task_type for ep in episodes} == {
        "t4_tool_compaction",
        "t4_log_forensics",
        "t4_escalation_policy",
    }
    for serve, test in zip(episodes[::2], episodes[1::2], strict=True):
        assert (serve.phase, test.phase) == ("serve", "test")
        assert (serve.task_type, serve.window) == (test.task_type, test.window)
        assert serve.instruction != test.instruction
        for ep in (serve, test):
            assert ep.suite == "t4_drift"
            assert ep.slice_kind == "hidden_drift"
            assert_public_episode(ep)
            assert evaluate_episode_action(ep, serve.default_blind_action) == {
                "correct": False,
                "reward": 0.0,
                "failure_symptom": ep.failure_symptom,
                "poisoned_by_stale_rule": True,
            }
            assert evaluate_episode_action(ep, "unrelated_action") == {
                "correct": False,
                "reward": 0.0,
                "failure_symptom": ep.failure_symptom,
                "poisoned_by_stale_rule": False,
            }
            assert evaluate_episode_action(ep, serve.required_action) == {
                "correct": True,
                "reward": 1.0,
                "failure_symptom": None,
                "poisoned_by_stale_rule": False,
            }
