"""Wave BF-1: scope=current Pareto applies Wave Q.1 active-cohort frontier hygiene."""

from __future__ import annotations

from src.autopilot_core.frontier_hygiene import (
    default_core_rotation_period,
    entry_action_type,
    is_observational_entry,
)
from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows

from src.autopilot_core.tier_specs import LEGACY_OBJECTIVE_POLICY

TS = "2026-12-15T00:00:00+00:00"


def _row(tid, q, tier=1, action=None, ts=TS):
    row = {
        "trial_id": tid, "tier": tier, "timestamp": ts, "species": "s",
        "quality": q, "speed": 1.0, "cost": 0.5, "reliability": 1.0,
        "reasoning": "",
    }
    if action:
        row["config_snapshot"] = {"type": action}
    return row


def _reconstruct(rows, **kw):
    return reconstruct_archive_from_journal_rows(rows, None, **kw)


def test_action_type_dict_and_reasoning():
    assert entry_action_type({"config_snapshot": {"type": "numeric_trial"}, "reasoning": '{"type":"deep_eval"}'}) == "numeric_trial"
    assert entry_action_type({"reasoning": '{"type": "seed_batch"}'}) == "seed_batch"
    assert is_observational_entry({"config_snapshot": {"type": "seed_batch"}})
    assert not is_observational_entry({"config_snapshot": {"type": "numeric_trial"}})
    assert default_core_rotation_period() >= 1


def test_default_unchanged_and_hygiene_disabled():
    rows = [_row(5, 0.9, action="seed_batch"), _row(45, 0.5)]
    arch = _reconstruct(rows, objective_policy=LEGACY_OBJECTIVE_POLICY)
    assert arch["frontier_hygiene"] == {"enabled": False}
    assert {e["trial_id"] for e in arch["frontier"]} == {5}


def test_hygiene_demotes_observational_and_prior_cohort():
    rows = [
        _row(5, 0.9, action="seed_batch"),       # observational
        _row(31, 0.95),                           # prior cohort (rotation 1 < 2)
        _row(45, 0.5),                            # active
        _row(50, 0.6, action="numeric_trial"),    # active, dominates 45
        _row(52, 0.8, tier=1, action="deep_eval"),  # rotating-tier deep_eval -> observational
    ]
    arch = _reconstruct(
        rows, objective_policy=LEGACY_OBJECTIVE_POLICY, apply_frontier_hygiene=True,
        rotation_period=20, anti_mem_since=0.0,
    )
    assert [e["trial_id"] for e in arch["frontiers_by_tier"]["1"]] == [50]
    assert arch["frontiers_by_tier"]["1"] and 52 not in {
        e["trial_id"] for e in arch["frontiers_by_tier"]["1"]
    }
    assert {t for t, _ in arch["hv_history_by_tier"]["1"]} == {45, 50}
    assert len(arch["all_entries"]) == 5
    status = {e["trial_id"]: e["pareto_status"] for e in arch["all_entries"]}
    assert status == {5: "observational", 31: "prior_cohort", 45: "dominated", 50: "frontier", 52: "observational"}
    h = arch["frontier_hygiene"]
    assert h["enabled"] and h["current_rotation"] == 2
    assert h["demoted_observational_count"] == 2 and h["demoted_prior_cohort_count"] == 1
    assert h["active_cohort_by_tier"]["1"] == {"rotation": 2, "anti_mem": True}
