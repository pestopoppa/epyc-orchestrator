"""B5-05: pure sequential-input folds live in src/autopilot_core.

Includes a drift guard against the still-inline copies in
scripts/autopilot/autopilot.py, extracted by AST (importing autopilot.py runs its
module-level environment reads), so the two cannot silently diverge before the
autopilot.py call sites are switched to delegate.
"""

from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.autopilot_core import sequential_replay
from src.autopilot_core.measurement_guards import is_quality_admissible
from src.autopilot_core.sequential_inputs import (
    entry_field,
    parse_journal_timestamp,
    question_outcome_excluded,
    question_outcome_map,
    seq_trial_is_incumbent_representative,
)

REPO = Path(__file__).resolve().parents[2]
AUTOPILOT = REPO / "scripts" / "autopilot" / "autopilot.py"

QUESTION_RESULTS: list[Any] = [
    {"qid": "q1", "correct": True},
    {"question_id": "q2", "correct": 0},
    {"qid": "q3", "correct": True, "disposition": "infra_failed"},
    {"qid": "q4", "correct": False, "disposition": "scoring_failed"},
    {"qid": "  ", "correct": True},
    "not-a-dict",
    {"qid": "q5", "correct": 1, "disposition": "scored"},
]
TIMESTAMPS: list[Any] = [
    None, "", 0, 1.5, "2026-10-01T00:00:00Z", "2026-10-01T00:00:00+00:00", "garbage",
    "2026-10-01",
]
ENTRIES: list[dict[str, Any]] = [
    {"pareto_status": "frontier"},
    {"keep_revert_decision": "keep"},
    {"pareto_status": "dominated", "keep_revert_decision": "revert"},
    {},
    {"pareto_status": None, "keep_revert_decision": None},
]


def test_question_outcome_map_cj8_filter() -> None:
    assert question_outcome_map(QUESTION_RESULTS) == {"q1": True, "q2": False, "q5": True}
    assert question_outcome_map(None) == {}
    assert question_outcome_excluded(QUESTION_RESULTS) == sum(
        1
        for item in QUESTION_RESULTS
        if isinstance(item, dict) and not is_quality_admissible(item.get("disposition"))
    )
    assert question_outcome_excluded("x") == 0


def test_parse_journal_timestamp_is_iso_only() -> None:
    assert parse_journal_timestamp("2026-10-01T00:00:00Z") == datetime.fromisoformat(
        "2026-10-01T00:00:00+00:00"
    ).timestamp()
    assert parse_journal_timestamp(1.5) is None
    assert parse_journal_timestamp("garbage") is None
    assert parse_journal_timestamp(None) is None


@pytest.mark.parametrize("fields", ENTRIES)
def test_incumbent_predicate_row_and_object_agree(fields: dict[str, Any]) -> None:
    as_obj = SimpleNamespace(**fields)
    assert seq_trial_is_incumbent_representative(fields) == seq_trial_is_incumbent_representative(
        as_obj
    )
    assert sequential_replay.incumbent_representative(fields) == (
        seq_trial_is_incumbent_representative(fields)
    )


def test_entry_field_duck_typing() -> None:
    assert entry_field({"a": 1}, "a") == 1
    assert entry_field(SimpleNamespace(a=2), "a") == 2
    assert entry_field(SimpleNamespace(), "a", "d") == "d"


def test_sequential_replay_outcome_map_delegates() -> None:
    assert sequential_replay.outcome_map(QUESTION_RESULTS) == question_outcome_map(
        QUESTION_RESULTS
    )


def _autopilot_functions(*names: str) -> dict[str, Any]:
    tree = ast.parse(AUTOPILOT.read_text(encoding="utf-8"))
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in wanted} == set(names)
    module = ast.Module(body=wanted, type_ignores=[])
    namespace: dict[str, Any] = {
        "Any": Any,
        "datetime": datetime,
        "_is_quality_admissible": is_quality_admissible,
    }
    exec(compile(module, str(AUTOPILOT), "exec"), namespace)  # noqa: S102 - test-only drift guard
    return namespace


def test_no_drift_from_autopilot_inline_copies() -> None:
    ns = _autopilot_functions(
        "_question_outcome_map",
        "_question_outcome_excluded",
        "_parse_journal_timestamp",
        "_seq_trial_is_incumbent_representative",
    )
    assert ns["_question_outcome_map"](QUESTION_RESULTS) == question_outcome_map(QUESTION_RESULTS)
    assert ns["_question_outcome_excluded"](QUESTION_RESULTS) == question_outcome_excluded(
        QUESTION_RESULTS
    )
    for ts in TIMESTAMPS:
        assert ns["_parse_journal_timestamp"](ts) == parse_journal_timestamp(ts), ts
    for fields in ENTRIES:
        entry = SimpleNamespace(**fields)
        assert ns["_seq_trial_is_incumbent_representative"](entry) == (
            seq_trial_is_incumbent_representative(entry)
        )
