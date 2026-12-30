"""Replay the workspace handoff and exercise replacement through evolution."""

import json
from dataclasses import replace

import pytest

from orchestration.repl_memory.skill_bank import Skill
from orchestration.repl_memory.skill_evolution import (
    CandidateEval,
    EvaluatedReplacement,
    EvolutionMonitor,
    validate_promotion,
)
from src.graph.state import TaskState
from src.graph.workspace import _workspace_prompt_block, append_obs2act_record
from src.routing.delegation_handoff_fidelity import (
    Obs2ActRecord,
    handoff_token_cut,
    render_obs2act_handoff,
)
from tests.support.skill_bank import make_skill_bank


def test_workspace_handoff_replay(monkeypatch):
    state = TaskState(prompt="Check the quarterly inventory total")
    record = Obs2ActRecord(
        goal="Check the quarterly inventory total",
        key_observations=("One warehouse export appears twice",),
        decision="Count each warehouse export once",
        actions=("Deduplicated exports and recalculated the total",),
        verification_outcome="Total reconciles to 412 units",
    )
    raw_transcript = "\n".join(
        [
            "I opened the quarterly inventory workbook and navigated to the summary tab.",
            "The warehouse export list has two entries with the same warehouse and date.",
            "I compared the export IDs and confirmed that these entries reference one file.",
            "I decided to count each warehouse export once before recomputing the total.",
            "I removed the duplicate entry from the calculation and summed the remaining rows.",
            "I compared the result with the warehouse ledger and confirmed that both show 412 units.",
        ]
    )
    monkeypatch.delenv("ORCH_OBS2ACT_HANDOFF", raising=False)
    baseline = b"[Workspace State]\n- objective: Check the quarterly inventory total"
    append_obs2act_record(state, record)
    assert "obs2act_records" not in state.workspace_state
    assert _workspace_prompt_block(state).encode() == baseline

    monkeypatch.setenv("ORCH_OBS2ACT_HANDOFF", "1")
    append_obs2act_record(state, record)
    state.workspace_state = json.loads(json.dumps(state.workspace_state))
    block = _workspace_prompt_block(state)
    summary = block.split("\n[Subtask Handoffs]\n", 1)[1]
    assert summary == render_obs2act_handoff([record])
    assert "VERIFY: Total reconciles to 412 units" in summary
    assert 1 - len(summary.split()) / len(raw_transcript.split()) >= 0.60
    assert handoff_token_cut(raw_transcript, [record]) >= 0.60

    monkeypatch.setenv("ORCH_OBS2ACT_HANDOFF", "0")
    assert _workspace_prompt_block(state).encode() == baseline


def test_handoff_render_is_bounded():
    record = Obs2ActRecord("g" * 500, ("o" * 500,) * 20)
    assert len(render_obs2act_handoff([record] * 30)) == 2000


@pytest.mark.parametrize(
    ("candidate_eval", "accepted"),
    [
        pytest.param(CandidateEval(True, True, 0.8, 10, 1000), True, id="clean-fix"),
        pytest.param(CandidateEval(True, False, 0.8, 9, 1000), True, id="fewer-turns"),
        pytest.param(CandidateEval(True, False, 0.8, 10, 900), True, id="fewer-tokens"),
        pytest.param(CandidateEval(False, True, 1, 1, 1), False, id="unclean-sandbox"),
        pytest.param(CandidateEval(True, True, 0.7, 1, 1), False, id="inferior-fix"),
        pytest.param(CandidateEval(True, False, 0.7, 1, 1), False, id="inferior-efficiency"),
        pytest.param(CandidateEval(True, True, float("nan")), False, id="nan-success"),
        pytest.param(CandidateEval(True, True, 0.8, tokens=float("inf")), False, id="inf-tokens"),
        pytest.param(CandidateEval(True, False, 0.8, 10, 1000), False, id="no-improvement"),
    ],
)
def test_evolution_replaces_only_validated_revision(tmp_path, candidate_eval, accepted):
    bank = make_skill_bank(tmp_path)
    parent = Skill("routing-test", "Inventory", "routing", "Count exports", "Inventory tasks")
    bank.store(parent)
    original = bank.get_by_id(parent.id)
    candidate = replace(parent, revision=2, principle="Deduplicate and count exports")
    evaluation = EvaluatedReplacement(candidate, CandidateEval(True, False, 0.8, 10, 1000), candidate_eval)
    monitor = EvolutionMonitor(bank)

    report = monitor.run_evolution_cycle(evaluated_replacements={parent.id: evaluation})
    assert report.skills_promoted == int(accepted)
    current = bank.get_by_id(parent.id)
    if accepted:
        assert current.revision == candidate.revision
        assert current.principle == candidate.principle
        assert monitor.run_evolution_cycle(
            evaluated_replacements={parent.id: evaluation}
        ).skills_promoted == 0
    else:
        assert current == original


def test_failure_fix_with_unspecified_parent_success():
    assert validate_promotion(CandidateEval(True), CandidateEval(True, True)).promote


def test_non_finite_parent_metrics_are_rejected():
    parent = CandidateEval(True, success_rate=0.8, turns=float("inf"))
    decision = validate_promotion(parent, CandidateEval(True, True, 0.8))
    assert decision.reason == "non_finite_metrics"
    assert decision.retained == "parent"
