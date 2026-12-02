"""Unit tests for canonical journal field helpers."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from src.autopilot_core.journal_fields import as_float, parse_ts, trial_id_of

EPOCH_2026 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-02T03:04:05Z",
        "2026-01-02T03:04:05z",
        "2026-01-02T03:04:05+00:00",
        "2026-01-02T03:04:05",
        "  2026-01-02T03:04:05Z  ",
        "2026-01-02T04:04:05+01:00",
    ],
)
def test_parse_ts_iso_variants(value):
    assert parse_ts(value) == EPOCH_2026


def test_parse_ts_date_only():
    expected = datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp()
    assert parse_ts("2026-01-02") == expected
    assert parse_ts(date(2026, 1, 2)) == expected


def test_parse_ts_numbers():
    assert parse_ts(1700000000) == 1700000000.0
    assert parse_ts(1.5) == 1.5


def test_parse_ts_datetime_aware_and_naive():
    naive = datetime(2026, 1, 2, 3, 4, 5)
    aware = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert parse_ts(naive) == EPOCH_2026
    assert parse_ts(aware) == EPOCH_2026
    tz = timezone(timedelta(hours=1))
    assert parse_ts(datetime(2026, 1, 2, 4, 4, 5, tzinfo=tz)) == EPOCH_2026


@pytest.mark.parametrize(
    "value",
    [None, True, False, float("nan"), float("inf"), float("-inf"), "", "   ", "garbage",
     "2026-13-45", [], {}],
)
def test_parse_ts_invalid(value):
    assert parse_ts(value) is None


def test_trial_id_of():
    assert trial_id_of({"trial_id": 5}) == 5
    assert trial_id_of({"trial_id": "7"}) == 7
    assert trial_id_of({"trial_id": 3.0}) == 3
    assert trial_id_of({}) is None
    assert trial_id_of({"trial_id": None}) is None
    assert trial_id_of({"trial_id": True}) is None
    assert trial_id_of({"trial_id": "abc"}) is None
    assert trial_id_of({"trial_id": float("nan")}) is None
    assert trial_id_of({"trial_id": float("inf")}) is None


def test_as_float():
    assert as_float(1) == 1.0
    assert as_float("2.5") == 2.5
    assert as_float(None) == 0.0
    assert as_float("x", default=-1.0) == -1.0
    assert as_float(True, default=9.0) == 9.0
    assert as_float(float("nan"), default=4.0) == 4.0
    assert as_float(float("inf")) == 0.0
    assert as_float(float("-inf"), default=2.0) == 2.0
