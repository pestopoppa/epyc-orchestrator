"""URE-2-DISAGREEMENT-CAUSE-1: closed disagreement_cause vocabulary in outcome_history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.trace.escalation_state import (
    DISAGREEMENT_CAUSES,
    DownstreamOutcome,
    EscalationApprovalRecord,
    EscalationApprovalValidationError,
    EscalationTraceStore,
    filter_model_error_retraining_candidates,
    is_retraining_eligible_disagreement,
)

CAUSES = ["missing_context", "policy_ambiguity", "model_error", "infra_failure"]


def _rec(rid: str) -> EscalationApprovalRecord:
    return EscalationApprovalRecord(
        request_id=rid,
        task_signature="sig",
        selected_role="architect_critic",
        selected_model="m",
        alternatives_considered=("frontdoor",),
        quality_score=0.8,
        uncertainty_score=0.7,
        uncertainty_components={"flat_q": 0.5},
        trigger_reason="verifier_disagreement",
        approval_boundary="one re-answer",
        actor="system:router",
        downstream_outcome=DownstreamOutcome.PENDING,
        behavior_signature="bsig",
    )


def test_vocabulary_closed() -> None:
    assert DISAGREEMENT_CAUSES == frozenset(CAUSES)


@pytest.mark.parametrize("bad", ["", "  ", "unknown", "MODEL_ERROR", " model_error", "model_error\n", 5])
def test_invalid_causes_raise(tmp_path: Path, bad: object) -> None:
    with EscalationTraceStore(tmp_path / "e.sqlite") as store:
        store.record(_rec("r"))
        with pytest.raises(EscalationApprovalValidationError):
            store.update_downstream_outcome(
                "r", DownstreamOutcome.COMPLETED, disagreement_cause=bad  # type: ignore[arg-type]
            )
        # nothing persisted on failure
        assert store.conn.execute(
            "SELECT downstream_outcome FROM approval_record"
        ).fetchone()[0] == DownstreamOutcome.PENDING


@pytest.mark.parametrize("cause", CAUSES)
def test_valid_cause_persists_with_triggers_active(tmp_path: Path, cause: str) -> None:
    with EscalationTraceStore(tmp_path / "e.sqlite") as store:
        saved = store.record(_rec("r"))
        out = store.update_downstream_outcome(
            "r", DownstreamOutcome.COMPLETED, actor="op", disagreement_cause=cause
        )
        raw = store.conn.execute("SELECT outcome_history FROM approval_record").fetchone()[0]
        assert json.loads(raw)[-1]["disagreement_cause"] == cause
        assert out.outcome_history[-1]["disagreement_cause"] == cause
        assert is_retraining_eligible_disagreement(out) is (cause == "model_error")
        # triggers still block audit-field mutation
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.conn.execute(
                "UPDATE approval_record SET trigger_reason = 'x' WHERE id = ?",
                (saved.record_id,),
            )


def test_backward_compat_none(tmp_path: Path) -> None:
    with EscalationTraceStore(tmp_path / "e.sqlite") as store:
        store.record(_rec("r"))
        out = store.update_downstream_outcome("r", DownstreamOutcome.APPROVED)
        assert "disagreement_cause" not in out.outcome_history[-1]
        assert not is_retraining_eligible_disagreement(out)


def test_filter_fail_closed() -> None:
    def row(cause: object) -> dict:
        entry: dict = {"from": "pending", "to": "completed"}
        if cause is not ...:
            entry["disagreement_cause"] = cause
        return {"outcome_history": [entry]}

    good = row("model_error")
    rows = [
        row(...), row(None), row(""), row("unknown"), row("missing_context"),
        row("policy_ambiguity"), row("infra_failure"), row("MODEL_ERROR"),
        {"outcome_history": None}, {"outcome_history": "garbage"}, {}, None, good,
    ]
    assert filter_model_error_retraining_candidates(rows) == [good]
    assert filter_model_error_retraining_candidates(None) == []
