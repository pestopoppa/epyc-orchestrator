"""B2-M1: decision-partition filtering across per-question consumers."""

from __future__ import annotations

from scripts.autopilot import autopilot, paired_stats
from src.autopilot_core import sequential_verdict
from src.autopilot_core.measurement_guards import (
    DEFAULT_EXCLUDED_DECISION_PARTITIONS,
    decision_question_outcomes,
)

ROWS = [
    {"qid": "ok", "suite": "s", "correct": True},
    {"qid": "infra", "suite": "s", "correct": False, "disposition": "infra_failed"},
    {"qid": "tool", "suite": "s", "correct": True, "partition": "tool_sentinel"},
    {"qid": "aud", "suite": "s", "correct": True, "eval_partition": "audit"},
]


def test_default_set():
    assert DEFAULT_EXCLUDED_DECISION_PARTITIONS == {"tool_sentinel", "audit"}


def test_decision_question_outcomes_drops_rows():
    kept, counts = decision_question_outcomes(ROWS)
    assert [r["qid"] for r in kept] == ["ok"]
    assert counts == {
        "disposition:infra_failed": 1,
        "partition:tool_sentinel": 1,
        "partition:audit": 1,
    }


def test_all_consumers_keep_only_normal_row():
    row = {"trial_id": 1, "eval_details": {"question_results": ROWS}}
    assert [o.qid for o in paired_stats.extract_question_outcomes(row)] == ["ok"]
    assert sequential_verdict._coerce_question_results(ROWS) == {"ok": True}
    assert autopilot._question_outcome_map(ROWS) == {"ok": True}


def test_row_details_override():
    details = {"decision_excluded_partitions": ["audit"]}
    kept, _ = decision_question_outcomes(ROWS, row_details=details)
    assert [r["qid"] for r in kept] == ["ok", "tool"]
    assert autopilot._question_outcome_map(ROWS, row_details=details) == {
        "ok": True,
        "tool": True,
    }
    row = {"trial_id": 1, "eval_details": {"question_results": ROWS, **details}}
    assert [o.qid for o in paired_stats.extract_question_outcomes(row)] == ["ok", "tool"]
