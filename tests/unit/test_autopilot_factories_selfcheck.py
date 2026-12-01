"""Smoke tests for tests/unit/autopilot_factories.py (B5-18)."""

import pytest

from tests.unit.autopilot_factories import (
    FakeJournal,
    FakeTower,
    make_eval_result,
    make_journal_entry,
)


def test_make_eval_result_overrides():
    assert make_eval_result(quality=2.0).quality == 2.0
    assert make_eval_result().tier == 1


def test_make_journal_entry_overrides():
    assert make_journal_entry(trial_id=7).trial_id == 7


def test_fake_tower_forbid_raises():
    with pytest.raises(AssertionError):
        FakeTower(forbid=True).eval_tier(1)


def test_fake_tower_returns_result_and_records():
    tower = FakeTower()
    assert tower.eval_tier(1).quality == 0.5
    assert len(tower.calls) == 1


def test_fake_journal_roundtrip():
    j = FakeJournal()
    entry = make_journal_entry()
    j.append(entry)
    assert j.entries_with_supersessions() == [entry]
