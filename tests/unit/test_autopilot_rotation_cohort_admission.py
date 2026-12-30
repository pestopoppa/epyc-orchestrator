"""Live representative admission must use the active core rotation, not trial_id // 20."""
from types import SimpleNamespace

from scripts.autopilot.autopilot import _active_core_rotation_index, _admit_representative
from scripts.autopilot.pareto_archive import ParetoArchive, ParetoEntry


def _admit(a, tid, objs, rot):
    return _admit_representative(
        a,
        fingerprint=f"fp{tid}",
        eval_result=SimpleNamespace(tier=1),
        trial_counter=tid,
        effective_action={},
        species_name="s",
        timestamp="2026-12-30T00:00:00Z",
        memory_count=0,
        core_rotation_index=rot,
    )


def test_dominated_t1_not_evicting_rot90_frontier(tmp_path, monkeypatch):
    import scripts.autopilot.autopilot as ap

    monkeypatch.setattr(ap, "objectives_from", lambda r: (1.0, 1.0, -1.0, 1.0))
    a = ParetoArchive(state_path=tmp_path / "s.json")
    a.update(
        ParetoEntry(trial_id=1980, objectives=(2.0, 2.0, -0.5, 1.0), eval_tier=1,
                    core_rotation_index=90)
    )
    state = {"active_mutation_counter": 1800}
    rot = _active_core_rotation_index(state, 1992)
    assert rot == 90 and 1992 // 20 == 99
    status, _ = _admit(a, 1992, None, rot)
    assert status == "dominated"
    assert a.frontier_size(1) == 1


def test_omitting_rotation_would_have_evicted_rot90_frontier(tmp_path, monkeypatch):
    import scripts.autopilot.autopilot as ap
    from scripts.autopilot.frontier_hygiene import prune_stale_frontier_entries

    monkeypatch.setattr(ap, "objectives_from", lambda r: (1.0, 1.0, -1.0, 1.0))
    a = ParetoArchive(state_path=tmp_path / "s2.json")
    a.update(
        ParetoEntry(
            trial_id=1965,
            objectives=(1.68, 312.9, -0.5, 1.0),
            eval_tier=1,
            core_rotation_index=90,
            timestamp="2026-12-30T02:13:05Z",
        )
    )
    prune_stale_frontier_entries(a, trial_counter=1800)
    assert [e.trial_id for e in a.frontier(1)] == [1965]
    # Passing explicit active rotation=90 keeps 1965 and marks 1992 dominated:
    status_fixed, _ = _admit(a, 1992, None, 90)
    assert status_fixed == "dominated"
    assert [e.trial_id for e in a.frontier(1)] == [1965]
    # Passing None falls back to 1992 // 20 == 99 > 90 and would falsely admit as frontier:
    status_bug, _ = _admit(a, 1992, None, None)
    assert status_bug == "frontier"
    assert [e.trial_id for e in a.frontier(1)] == [1992]
