"""Regression coverage for the synthetic drift gate and serving adapter."""

import json

import pytest

from orchestration.repl_memory.serve_learn_adapter import (
    FORBIDDEN_KEYS,
    SkillBankMethod,
    _EpisodeSkillStore,
)
from scripts.benchmark import servelearnbench_drift_gate as gate

CONTRASTIVE = "skillbank_failure_contrastive"
LEGACY = "skillbank_legacy"


@pytest.fixture(scope="module")
def receipt():
    return gate.run_servelearnbench_drift_gate()


def test_standing_gate_and_cli(receipt, tmp_path, capsys):
    assert receipt["verdict"] == "PASS"
    assert all(receipt["checks"].values())
    arms = receipt["arms"]
    assert arms[LEGACY]["explicit_acc"] - arms["blind"]["explicit_acc"] >= 0.10
    assert arms[LEGACY]["hidden_acc"] <= 0.20
    assert arms[LEGACY]["hidden_stale_skill_errors"] == 68
    path = tmp_path / "receipt.json"
    assert gate.main(["--json-out", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(path.read_text()) == receipt


@pytest.mark.parametrize(
    ("option", "check"),
    [
        ("enable_decay", "stale_skills_quarantined_gt_0"),
        ("enable_delta_distillation", "delta_skills_distilled_gt_0"),
    ],
)
def test_gate_fails_closed_without_either_mechanism(option, check):
    receipt = gate.run_servelearnbench_drift_gate(**{option: False})
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"][check] is False


@pytest.mark.parametrize(
    "task_type", ["t4_tool_compaction", "t4_log_forensics", "t4_escalation_policy"]
)
def test_each_t4_archetype_recovers(receipt, task_type):
    assert receipt["arms"][CONTRASTIVE]["t4_by_archetype"][task_type] is True
    assert receipt["arms"][LEGACY]["t4_by_archetype"][task_type] is False


def test_retrieval_rejects_leaked_projection(monkeypatch):
    strip_episode = gate.strip_hidden_episode_fields

    def leaked_projection(episode):
        return {**strip_episode(episode), "required_action": episode.required_action}

    def reject_call(*args, **kwargs):
        pytest.fail("A leaked projection reached retrieval")

    monkeypatch.setattr(gate, "strip_hidden_episode_fields", leaked_projection)
    monkeypatch.setattr(_EpisodeSkillStore, "retrieve", reject_call)
    receipt = gate.run_servelearnbench_drift_gate()
    assert receipt["verdict"] == "FAIL"
    assert receipt["checks"]["zero_hidden_leakage"] is False


def test_skillbank_adapter_default_off_and_flag_on(monkeypatch):
    flag = "ORCHESTRATOR_SKILLBANK_FAILURE_CONTRASTIVE"
    monkeypatch.delenv(flag, raising=False)
    hidden = dict.fromkeys(FORBIDDEN_KEYS, "hidden answer")
    task = {"instruction": "Route the outbound wire.", **hidden}
    success = {**task, "reward": 1, "action": "old_wire_route"}
    failure = {
        **task,
        "reward": 0,
        "action": "old_wire_route",
        "failure_symptom": "Wire route rejected",
        "violated_assumption": "Old wire route still accepted",
        "recovered_action": "new_wire_route",
        "transition_edge": "reject->retry",
    }

    legacy = SkillBankMethod()
    assert legacy.context(task) == ""
    assert legacy.update([success, failure]) == 2
    expected = b"Learned lessons:\n- succeeded on: Route the outbound wire.\n- failed on: Route the outbound wire."
    assert legacy.context(task).encode() == expected
    assert legacy.contrastive_stats() == dict.fromkeys(
        ("active_skills", "quarantined_skills", "delta_skills"), 0
    )

    monkeypatch.setenv(flag, "1")
    explicit_off = SkillBankMethod(failure_contrastive=False)
    explicit_off.update([success, failure])
    assert explicit_off.context(task).encode() == expected

    method = SkillBankMethod()
    method.update([success])
    for episode_id in ("failure-1", "failure-2"):
        assert "old_wire_route" in method.context({**task, "episode_id": episode_id})
    method.update([{**failure, "episode_id": key} for key in ("failure-1", "failure-2")])
    prompt = method.context(task, phase="test")
    assert "new_wire_route" in prompt
    assert "Wire route rejected" in prompt
    assert "reject->retry" in prompt
    assert "old_wire_route" not in prompt
    assert "hidden answer" not in prompt
    assert method.contrastive_stats() == {
        "active_skills": 1,
        "quarantined_skills": 1,
        "delta_skills": 1,
    }
