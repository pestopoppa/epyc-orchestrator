"""B5-11: reconstruct split into _shape_journal_row + one fold; single-copy snapshot folds.

Byte-identity of the full replay is pinned by test_hypervolume_golden.py (5 policy
digests on the 1,372-row fixture); these tests pin the extracted pieces.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.autopilot_core import journal_snapshot_replay as jsr
from src.autopilot_core.journal_reconstruction import (
    _shape_journal_row,
    reconstruct_archive_from_journal_rows,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "gate_frontier_replay.json"

KW = dict(
    session_start_ts=None,
    max_trial_id=None,
    deinflate_before_ts=None,
    deinflate_factor=1.0,
    exclude_before_ts=None,
    objective_policy="legacy_4d_v1",
)


def _rows() -> list[dict]:
    data = json.loads(FIXTURE.read_text())
    return data["rows"] if isinstance(data, dict) else data


def test_shape_row_counted_and_uncounted_exclusions() -> None:
    assert _shape_journal_row({"trial_id": 7, "bug_corrupted_by": "x"}, **KW) == (
        "bug_corrupted", 7, None,
    )
    assert _shape_journal_row({"trial_id": "nope"}, **KW) == (None, None, None)
    assert _shape_journal_row({"trial_id": 3, "timestamp": None}, **{
        **KW, "exclude_before_ts": 1.0,
    }) == ("before_ts", 3, None)
    assert _shape_journal_row({"trial_id": 9}, **{**KW, "max_trial_id": 5}) == (
        "truncated_above_cap", 9, None,
    )
    assert _shape_journal_row({"trial_id": 4}, **{**KW, "session_start_ts": 1.0}) == (
        None, None, None,
    )
    exclusion, tid, shaped = _shape_journal_row({"trial_id": 2}, **KW)
    assert (exclusion, tid, shaped) == ("unmeasured_objectives", 2, None)


@pytest.fixture(scope="module")
def snapshot_archive() -> dict:
    rows = _rows()
    archive = reconstruct_archive_from_journal_rows(rows[: len(rows) // 2], None)
    assert archive is not None
    return archive


def test_fold_tail_does_not_mutate_or_alias_snapshot(snapshot_archive: dict) -> None:
    rows = _rows()
    half = len(rows) // 2
    tail = reconstruct_archive_from_journal_rows(rows[half:half + 40], None)
    assert tail is not None
    before = copy.deepcopy(snapshot_archive)
    merged = jsr._fold_tail_archive_into_snapshot(snapshot_archive, tail)
    assert merged is not None
    assert snapshot_archive == before
    assert list(merged) [: len(before)] == list(before)  # key order preserved
    assert merged["all_entries"] is not snapshot_archive["all_entries"]
    assert merged["frontiers_by_tier"] is not snapshot_archive["frontiers_by_tier"]
    assert len(merged["all_entries"]) == len(before["all_entries"]) + len(tail["all_entries"])
    merged["all_entries"][0]["mutated"] = True
    assert "mutated" not in snapshot_archive["all_entries"][0]


def test_rebuild_does_not_mutate_snapshot_and_matches_full_fold(snapshot_archive: dict) -> None:
    before = copy.deepcopy(snapshot_archive)
    rebuilt = jsr._rebuild_archive_from_entries(
        snapshot_archive, snapshot_archive["all_entries"], snapshot_archive["t0_audit"]
    )
    assert snapshot_archive == before
    assert list(rebuilt) == list(before)
    assert rebuilt == before
    assert rebuilt["t0_audit"] is not snapshot_archive["t0_audit"]
