"""Wave CK.4A — journal replay keeps eval_details.core_rotation_index (no trial_id//20 pin)."""

from __future__ import annotations

from frontier_hygiene import prune_stale_frontier_entries
from pareto_archive import ParetoArchive, ParetoEntry, pareto_archive_from_journal_rows

from src.autopilot_core.journal_snapshot_replay import (
    heal_archive_cohort_from_rows,
)


def _row(tid: int, rot: int, q: float = 2.0) -> dict:
    return {
        "trial_id": tid,
        "tier": 1,
        "timestamp": "2026-12-20T22:00:00+00:00",
        "quality": q,
        "speed": 48.0,
        "cost": -0.5,
        "reliability": 0.99,
        "config_snapshot": {"type": "numeric_trial"},
        "eval_details": {"core_rotation_index": rot, "task_rate_qph": 300.0},
        "objectives": [q, 48.0, -0.5, 0.99],
    }


def test_shaped_row_carries_rotation_from_eval_details() -> None:
    from src.autopilot_core.journal_snapshot_replay import _extract_row_rotation_index

    assert _extract_row_rotation_index(_row(1832, 87)) == 87
    assert _extract_row_rotation_index({"core_rotation_index": "88"}) == 88
    assert _extract_row_rotation_index({"eval_details": {"core_rotation_index": "x"}}) is None


def test_replay_heals_then_live_trial_advances_cohort(tmp_path) -> None:
    payload = {"all_entries": [{
        "trial_id": 1832, "objectives": [2.0, 480.0, -0.5, 0.9], "eval_tier": 1,
        "core_rotation_index": 91,  # stale wrong stamp
        "config_snapshot": {"type": "numeric_trial"},
    }]}
    heal_archive_cohort_from_rows(payload, [_row(1832, 87)])
    assert payload["all_entries"][0]["core_rotation_index"] == 87

    archive = ParetoArchive.from_archive_payload(
        payload, state_path=tmp_path / "s.json", read_only=False
    )
    prune_stale_frontier_entries(archive, trial_counter=1760, current_rotation=87)
    assert archive._all_entries[0].core_rotation_index == 87
    assert archive._active_cohort[1][0] == 87

    live = ParetoEntry(
        trial_id=1834, objectives=(2.25, 480.0, -0.5, 0.9), eval_tier=1,
        config_snapshot={"type": "numeric_trial"}, core_rotation_index=88,
    )
    assert archive.update(live) == "frontier"
    assert archive._active_cohort[1][0] == 88


def test_journal_rows_archive_preserves_rotation() -> None:
    archive = pareto_archive_from_journal_rows([_row(1832, 87)])
    assert archive is not None
    assert len(archive._all_entries) == 1
    assert archive._all_entries[0].core_rotation_index == 87


def test_reconstruct_preserves_rotation_both_hygiene_modes(tmp_path) -> None:
    """Startup replay (apply_frontier_hygiene=False) and hygiene replay both keep rot 88."""
    from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows

    rows = [_row(1832, 87, q=2.04), _row(1833, 88, q=2.15), _row(1834, 88, q=2.25)]
    # 1. Startup fallback path (apply_frontier_hygiene=False) -> from_archive_payload -> prune
    payload = reconstruct_archive_from_journal_rows(rows, None, current_run_only=False)
    by_tid = {e["trial_id"]: e for e in payload["all_entries"]}
    assert by_tid[1832]["core_rotation_index"] == 87
    assert by_tid[1834]["core_rotation_index"] == 88
    arch = ParetoArchive.from_archive_payload(payload, state_path=tmp_path / "s2.json", read_only=False)
    prune_stale_frontier_entries(arch, trial_counter=1762)  # 1762 // 20 == 88 (not 1834 // 20 == 91)
    assert arch._active_cohort[1][0] == 88
    assert [e.trial_id for e in arch.frontier(tier=1)] == [1834]

    # 2. Hygiene-enabled replay without explicit current_rotation_floor uses journal_max_rotation=88
    hyg = reconstruct_archive_from_journal_rows(
        rows, None, current_run_only=False, apply_frontier_hygiene=True,
    )
    assert hyg["frontier_hygiene"]["current_rotation"] == 88
    assert [e["trial_id"] for e in hyg["frontiers_by_tier"]["1"]] == [1834]
