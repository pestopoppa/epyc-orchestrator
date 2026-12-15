"""Wave Q.1 — passive actions never hold the frontier; dominance is rotation-cohort scoped."""

from __future__ import annotations

import json
from pathlib import Path

from frontier_hygiene import (
    NON_FRONTIER_ACTIONS,
    PARETO_STATUS_OBSERVATIONAL,
    PARETO_STATUS_PRIOR_COHORT,
    entry_action_type,
    prune_stale_frontier_entries,
)
from pareto_archive import ParetoArchive, ParetoEntry

PRE_WAVE_N_TS = "2026-12-14T03:41:48+00:00"
POST_WAVE_N_TS = "2026-12-15T04:20:48+00:00"
WAVE_N_TS = 1_797_278_936.0  # 2026-12-14T20:08:56Z


def _entry(
    trial_id: int,
    q: float,
    speed: float = 480.0,
    *,
    action: str = "numeric_trial",
    rot: int | None = None,
    anti_mem: bool | None = None,
    tier: int = 1,
    timestamp: str = "",
    via_reasoning: bool = False,
) -> ParetoEntry:
    act = {"type": action}
    return ParetoEntry(
        trial_id=trial_id,
        objectives=(q, speed, -0.5, 0.9),
        eval_tier=tier,
        config_snapshot={} if via_reasoning else act,
        reasoning=json.dumps(act),
        timestamp=timestamp,
        core_rotation_index=rot,
        eval_anti_memorization=anti_mem,
    )


def _archive(tmp_path: Path) -> ParetoArchive:
    return ParetoArchive(state_path=tmp_path / "state.json")


def _ids(archive: ParetoArchive, tier: int = 1) -> list[int]:
    return [e.trial_id for e in archive.frontier(tier)]


def test_non_frontier_action_set_matches_mission() -> None:
    assert NON_FRONTIER_ACTIONS == frozenset({
        "seed_batch", "deep_eval", "distill_knowledge", "distill_skillbank",
        "train_routing_models", "reset_memories", "rollback",
    })


def test_action_type_resolves_from_journal_reasoning() -> None:
    assert entry_action_type(_entry(1, 1.0, action="seed_batch", via_reasoning=True)) == "seed_batch"
    assert entry_action_type(ParetoEntry(trial_id=1, objectives=(1, 1, 1, 1), reasoning="free text")) == ""


def test_seed_batch_cannot_enter_frontier(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    for i, action in enumerate(sorted(NON_FRONTIER_ACTIONS)):
        assert archive.update(_entry(10 + i, 2.5, action=action)) == PARETO_STATUS_OBSERVATIONAL
    assert archive.frontier() == []
    assert len(archive._all_entries) == len(NON_FRONTIER_ACTIONS)  # history kept


def test_seed_batch_cannot_dominate_frontier(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.update(_entry(1, 1.5, 400.0)) == "frontier"
    assert archive.update(_entry(2, 1.9, 500.0, action="seed_batch")) == PARETO_STATUS_OBSERVATIONAL
    assert _ids(archive) == [1]
    assert archive.update(_entry(3, 1.6, 410.0)) == "frontier"
    assert _ids(archive) == [3]


def test_seed_batch_excluded_on_rebuild_and_representative(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    archive._all_entries = [
        _entry(1540, 1.8, 500.0, action="seed_batch", via_reasoning=True),
        _entry(1541, 1.4, 400.0),
    ]
    archive._rebuild_frontier()
    assert _ids(archive) == [1541]
    status, _ = archive.upsert_representative(
        "fp-seed", 1, (2.0, 600.0, -0.1, 1.0), trial_id=1542,
        config_snapshot={"type": "seed_batch"},
    )
    assert status == PARETO_STATUS_OBSERVATIONAL
    assert _ids(archive) == [1541]


def test_easy_rotation_does_not_block_harder_rotation_win(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.update(_entry(1530, 1.8, 500.0, rot=77)) == "frontier"
    # Would be dominated on (q, speed) under global dominance.
    assert archive.update(_entry(1605, 1.714, 482.7, rot=78)) == "frontier"
    assert archive.update(_entry(1607, 1.680, 482.7, rot=78)) == "dominated"
    assert _ids(archive) == [1605]
    assert archive.entry_pareto_role(archive._all_entries[0]) == PARETO_STATUS_PRIOR_COHORT
    # A late older-rotation row cannot re-enter or block.
    assert archive.update(_entry(1531, 2.5, 900.0, rot=77)) == PARETO_STATUS_PRIOR_COHORT
    assert _ids(archive) == [1605]


def test_anti_memorization_regime_is_part_of_cohort(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.update(_entry(1, 1.8, 500.0, rot=78, anti_mem=False)) == "frontier"
    assert archive.update(_entry(2, 1.6, 450.0, rot=78, anti_mem=True)) == "frontier"
    assert _ids(archive) == [2]


def test_same_rotation_dominance_is_strict(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.update(_entry(1, 1.8, 500.0, rot=78, anti_mem=True)) == "frontier"
    assert archive.update(_entry(2, 1.7, 480.0, rot=78, anti_mem=True)) == "dominated"
    # Exact tie: strict Pareto dominance (>= all, > one) leaves identical points mutually non-dominating.
    assert archive.update(_entry(3, 1.8, 500.0, rot=78, anti_mem=True)) == "frontier"
    assert archive.update(_entry(4, 1.9, 400.0, rot=78, anti_mem=True)) == "frontier"
    assert archive.update(_entry(5, 1.9, 510.0, rot=78, anti_mem=True)) == "frontier"
    assert _ids(archive) == [5]


def test_unset_cohort_keeps_legacy_global_dominance(tmp_path: Path) -> None:
    archive = _archive(tmp_path)
    assert archive.update(_entry(1, 1.8, 500.0)) == "frontier"
    assert archive.update(_entry(1605, 1.714, 482.7)) == "dominated"
    assert _ids(archive) == [1]


def test_cohort_fields_round_trip(tmp_path: Path) -> None:
    entry = _entry(9, 1.0, rot=80, anti_mem=True)
    back = ParetoEntry.from_dict(json.loads(json.dumps(entry.to_dict())))
    assert (back.core_rotation_index, back.eval_anti_memorization) == (80, True)
    legacy = entry.to_dict()
    del legacy["core_rotation_index"], legacy["eval_anti_memorization"]
    assert ParetoEntry.from_dict(legacy).core_rotation_index is None


def _t1540_payload() -> dict:
    """Journal-shaped (no cohort fields, action only in reasoning) like the live fold."""
    rows = [
        _entry(1540, 1.80, 500.0, action="seed_batch", via_reasoning=True, timestamp=PRE_WAVE_N_TS),
        _entry(1545, 1.75, 495.0, via_reasoning=True, timestamp=PRE_WAVE_N_TS),  # rot 77
        _entry(1605, 1.714, 482.7, via_reasoning=True, timestamp=POST_WAVE_N_TS),  # rot 80
        _entry(1607, 1.680, 482.7, via_reasoning=True, timestamp=POST_WAVE_N_TS),
    ]
    payload = {"all_entries": [r.to_dict() for r in rows]}
    for d in payload["all_entries"]:
        d.pop("core_rotation_index"), d.pop("eval_anti_memorization")
    return payload


def test_prune_demotes_t1540_and_old_rotation(tmp_path: Path) -> None:
    archive = ParetoArchive.from_archive_payload(_t1540_payload(), read_only=False)
    assert _ids(archive) == [1545]  # legacy behaviour: the easy-rotation entry blocks 1605/1607
    report = prune_stale_frontier_entries(
        archive, trial_counter=1611, rotation_period=20, anti_mem_since=WAVE_N_TS
    )
    assert report["current_rotation"] == 80
    assert report["observational"] == [1540]
    assert report["prior_cohort"] == [1545]
    assert _ids(archive) == [1605]
    assert [e.trial_id for e in archive._all_entries] == [1540, 1545, 1605, 1607]
    rot = {e.trial_id: (e.core_rotation_index, e.eval_anti_memorization) for e in archive._all_entries}
    assert rot[1545] == (77, False) and rot[1605] == (80, True)
    # Idempotent.
    again = prune_stale_frontier_entries(
        archive, trial_counter=1611, rotation_period=20, anti_mem_since=WAVE_N_TS
    )
    assert again == report
    assert len(archive._all_entries) == 4


def test_prune_policy_applies_to_later_live_updates(tmp_path: Path) -> None:
    archive = ParetoArchive.from_archive_payload(_t1540_payload(), read_only=False)
    prune_stale_frontier_entries(archive, trial_counter=1611, rotation_period=20, anti_mem_since=WAVE_N_TS)
    # Live trial without explicit cohort fields is stamped from trial_id/timestamp.
    assert archive.update(_entry(1612, 1.72, 490.0, timestamp=POST_WAVE_N_TS)) == "frontier"
    assert archive._all_entries[-1].core_rotation_index == 80
    # First trial of the next rotation starts a fresh cohort.
    assert archive.update(_entry(1620, 1.2, 300.0, timestamp=POST_WAVE_N_TS)) == "frontier"
    assert _ids(archive) == [1620]
    # Reload via the journal-authority path keeps the policy on the instance.
    archive._replace_from_archive_payload(_t1540_payload())
    assert _ids(archive) == [1605]


def test_prune_with_floor_above_all_entries_empties_frontier(tmp_path: Path) -> None:
    archive = ParetoArchive.from_archive_payload(_t1540_payload(), read_only=False)
    report = prune_stale_frontier_entries(
        archive, current_rotation=81, rotation_period=20, anti_mem_since=WAVE_N_TS
    )
    assert archive.frontier(1) == [] and sorted(report["prior_cohort"]) == [1545, 1605, 1607]
    assert len(archive._all_entries) == 4
