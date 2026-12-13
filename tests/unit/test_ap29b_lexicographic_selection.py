from dataclasses import replace

import pytest

from scripts.autopilot.lexicographic_selection import (
    LexicographicCandidate,
    compare_lexicographic,
    replay_trials_lexicographic,
    selection_mode,
)
from scripts.autopilot.pareto_archive import ParetoArchive, ParetoEntry


@pytest.fixture
def base():
    return LexicographicCandidate(1, 0.9, 10, 10, 0.99)


def test_quality_precedes_efficiency(base):
    d = compare_lexicographic(replace(base, quality=0.89, speed=100, cost=1), base)
    assert not d.accepted and d.tier_decided == "quality"
    assert compare_lexicographic(replace(base, quality=0.91), base).accepted


@pytest.mark.parametrize(
    "changes",
    [
        {"safety_passed": False},
        {"breaker_trips": 1},
        {"error_rate": 0.03},
        {"reliability": 0.94},
    ],
)
def test_safety_gate(base, changes):
    d = compare_lexicographic(replace(base, quality=1.0, **changes), base)
    assert not d.accepted and d.tier_decided == "reliability"
    assert compare_lexicographic(base, replace(base, **changes)).accepted


@pytest.mark.parametrize(
    "changes",
    [
        {"quality_rescue_per_8074_s": 2},
        {"speed": 11},
        {"tokens_per_solved_task": 9},
        {"cost": 9},
    ],
)
def test_efficiency_tiebreak(base, changes):
    base = replace(base, quality_rescue_per_8074_s=1, tokens_per_solved_task=10)
    d = compare_lexicographic(replace(base, quality=0.899, **changes), base)
    assert d.accepted and d.tier_decided == "efficiency_tiebreak"
    assert compare_lexicographic(base, base).tier_decided == "equal"


def test_replay(base):
    from dataclasses import asdict

    trials = [asdict(base), asdict(replace(base, trial_id=2, quality=0.8, speed=100))]
    result = replay_trials_lexicographic(trials)
    assert result == replay_trials_lexicographic(trials)
    assert result["quality_regressions_blocked"] == 1
    assert result["flipped_trial_ids"] == [2]
    assert result["final_incumbent_id"] == 1


def test_archive_opt_in(tmp_path, monkeypatch, base):
    monkeypatch.delenv("AUTOPILOT_SELECTION_MODE", raising=False)
    archive = ParetoArchive(tmp_path / "state.json")
    entry = ParetoEntry(1, (0.9, 10, -10, 0.99), eval_tier=1)
    archive.update(entry)
    before = archive.frontier()
    assert selection_mode() == "pareto"
    assert archive.select_best_lexicographic([base]) is None
    assert archive.frontier() == before
    monkeypatch.setenv("AUTOPILOT_SELECTION_MODE", "lexicographic")
    assert (
        archive.select_best_lexicographic([base, replace(base, trial_id=2, quality=0.91)]).trial_id
        == 2
    )
    assert archive.frontier() == before
