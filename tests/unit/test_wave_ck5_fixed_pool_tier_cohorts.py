"""Wave CK.5 — only T1 rotates; T2/T3 fixed pools keep one cohort across rotations."""

from __future__ import annotations

from frontier_hygiene import cohort_key, is_rotating_tier, prune_stale_frontier_entries
from pareto_archive import ParetoArchive, ParetoEntry

from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows

SNAP = {"type": "numeric_trial"}


def _entry(tid, tier, rot, q, am=True, snap=SNAP, speed=48.0):
    return ParetoEntry(
        trial_id=tid, objectives=(q, speed, -0.5, 0.99), eval_tier=tier,
        config_snapshot=snap, core_rotation_index=rot, eval_anti_memorization=am,
    )


def _archive(tmp_path, entries):
    payload = {"all_entries": [
        {"trial_id": e.trial_id, "objectives": list(e.objectives), "eval_tier": e.eval_tier,
         "config_snapshot": e.config_snapshot, "core_rotation_index": e.core_rotation_index,
         "eval_anti_memorization": e.eval_anti_memorization}
        for e in entries
    ]}
    return ParetoArchive.from_archive_payload(payload, state_path=tmp_path / "s.json", read_only=False)


def _row(tid, tier, rot, q, am_ts="2026-12-20T22:00:00+00:00", snap=SNAP):
    return {
        "trial_id": tid, "tier": tier, "timestamp": am_ts, "quality": q, "speed": 48.0,
        "cost": -0.5, "reliability": 0.99, "config_snapshot": snap,
        "eval_details": {"core_rotation_index": rot},
        "objectives": [q, 48.0, -0.5, 0.99],
    }


def test_is_rotating_tier():
    assert is_rotating_tier(1) and is_rotating_tier(None) and is_rotating_tier("bad")
    assert not is_rotating_tier(2) and not is_rotating_tier("3")


def test_cohort_key_fixed_pool_shares_cohort():
    assert cohort_key(_entry(1, 2, 86, 1.0)) == cohort_key(_entry(2, 2, 88, 1.0)) == (None, True)
    assert cohort_key(_entry(3, 1, 86, 1.0)) == (86, True)
    assert cohort_key(_entry(4, 2, 86, 1.0, am=False)) == (None, False)


def test_t1_demoted_t2_survives_prune(tmp_path):
    a = _archive(tmp_path, [
        _entry(1700, 1, 86, 2.0), _entry(1720, 1, 87, 2.1), _entry(1782, 2, 86, 2.0),
        _entry(1801, 2, 86, 1.9, speed=90.0),
    ])
    prune_stale_frontier_entries(a, current_rotation=88)
    assert a.frontier(tier=1) == []
    assert {e.trial_id for e in a.frontier(tier=2)} == {1782, 1801}
    new = _entry(1810, 1, 88, 1.5)
    assert a.update(new) == "frontier"
    t2 = _entry(1811, 2, 88, 2.5)
    assert a.update(t2) == "frontier"
    assert {e.trial_id for e in a.frontier(tier=2)} == {1801, 1811}  # 1782 dominated head-to-head by Rot-88 1811
    assert {e.trial_id for e in a.frontier(tier=1)} == {1810}


def test_t2_anti_mem_split_and_observational(tmp_path):
    a = _archive(tmp_path, [
        _entry(1, 2, 86, 3.0, am=False),
        _entry(2, 2, 86, 2.0, am=True),
        _entry(3, 3, 86, 9.0, snap={"type": "deep_eval"}),
    ])
    prune_stale_frontier_entries(a, current_rotation=88)
    assert {e.trial_id for e in a.frontier(tier=2)} == {2}
    assert 3 not in {e.trial_id for t in a.tiers() for e in a.frontier(t)}


def test_reconstruct_keeps_t2_demotes_t1():
    rows = [
        _row(1700, 1, 86, 2.0), _row(1782, 2, 86, 2.0), _row(1790, 1, 88, 1.8),
        _row(1791, 2, 86, 1.0, snap={"type": "deep_eval"}),
    ]
    out = reconstruct_archive_from_journal_rows(
        rows, None, current_run_only=False, apply_frontier_hygiene=True, current_rotation_floor=88,
    )
    assert [e["trial_id"] for e in out["frontiers_by_tier"]["1"]] == [1790]
    assert [e["trial_id"] for e in out["frontiers_by_tier"]["2"]] == [1782]
    st = {e["trial_id"]: e.get("pareto_status") for e in out["all_entries"]}
    assert st[1700] == "prior_cohort"
