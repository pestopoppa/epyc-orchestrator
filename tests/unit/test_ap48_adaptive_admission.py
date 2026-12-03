"""AP-48 adaptive full/split admission controller tests."""

from __future__ import annotations

import math

import pytest

from src.autopilot_core.adaptive_admission import (
    ADAPTIVE_ERA,
    E13_ERA,
    MODE_FULL,
    MODE_SPLIT,
    AdaptiveAdmissionController,
    AdmissionConfig,
    AdmissionSignals,
    ArrivalRegime,
    EraMixingError,
    assert_era_not_mixed,
)

DIRECT = ArrivalRegime.DIRECT_ONLY


def sig(rate=0.0, fd=0, wk=0, p=0.9, regime=DIRECT, active=0):
    return AdmissionSignals(
        arrival_rate=rate,
        frontdoor_queue_depth=fd,
        worker_queue_depth=wk,
        p_frontdoor_terminal=p,
        regime=regime,
        active_full_requests=active,
    )


def ctl(**kw):
    return AdaptiveAdmissionController(AdmissionConfig(**kw))


def test_default_starts_split_conservative_anchor():
    c = AdaptiveAdmissionController()
    assert c.mode == MODE_SPLIT
    assert c.config.era == ADAPTIVE_ERA


def test_calm_dwell_before_full():
    c = ctl(calm_dwell_decisions=3)
    modes = [c.decide(sig()).mode for _ in range(4)]
    assert modes == [MODE_SPLIT, MODE_SPLIT, MODE_FULL, MODE_FULL]


def test_dwell_one_goes_full_immediately():
    c = ctl(calm_dwell_decisions=1)
    d = c.decide(sig())
    assert d.mode == MODE_FULL and d.switched and "no_downstream_pressure" in d.reasons


def test_start_mode_full_allowed():
    c = ctl(start_mode=MODE_FULL)
    assert c.decide(sig()).mode == MODE_FULL


@pytest.mark.parametrize(
    "kw,reason",
    [
        ({"rate": 0.5}, "arrival_rate_enter"),
        ({"fd": 2}, "frontdoor_queue_enter"),
        ({"wk": 1}, "worker_queue_enter"),
    ],
)
def test_each_pressure_signal_forces_split(kw, reason):
    c = ctl(start_mode=MODE_FULL)
    d = c.decide(sig(**kw))
    assert d.mode == MODE_SPLIT and d.pressure and reason in d.reasons and d.switched


def test_hysteresis_holds_pressure_between_exit_and_enter():
    c = ctl(start_mode=MODE_FULL, calm_dwell_decisions=1)
    assert c.decide(sig(rate=0.6)).pressure
    # 0.3 is below enter (0.5) but above exit (0.25): pressure is held.
    d = c.decide(sig(rate=0.3))
    assert d.pressure and d.mode == MODE_SPLIT and "arrival_rate_above_exit" in d.reasons
    d = c.decide(sig(rate=0.25))
    assert not d.pressure and "pressure_cleared" in d.reasons and d.mode == MODE_FULL


def test_below_enter_from_calm_does_not_trip():
    c = ctl(start_mode=MODE_FULL)
    d = c.decide(sig(rate=0.3, fd=1))
    assert not d.pressure and d.mode == MODE_FULL


def test_worker_queue_hysteresis():
    c = ctl(start_mode=MODE_FULL, worker_queue_enter=3, worker_queue_exit=1, calm_dwell_decisions=1)
    assert not c.decide(sig(wk=2)).pressure
    assert c.decide(sig(wk=3)).pressure
    assert c.decide(sig(wk=2)).pressure
    assert not c.decide(sig(wk=1)).pressure


def test_pressure_resets_calm_streak():
    c = ctl(calm_dwell_decisions=2)
    c.decide(sig())
    c.decide(sig(wk=1))
    assert c.decide(sig()).mode == MODE_SPLIT
    assert c.decide(sig()).mode == MODE_FULL


def test_no_flapping_under_oscillating_load():
    c = ctl(start_mode=MODE_FULL, calm_dwell_decisions=3)
    seq = [0.6, 0.3, 0.6, 0.3, 0.6, 0.3]
    decisions = [c.decide(sig(rate=r)) for r in seq]
    assert sum(d.switched for d in decisions) == 1
    assert all(d.mode == MODE_SPLIT for d in decisions)


@pytest.mark.parametrize("p,reason", [(0.59, "p_terminal_below_min"), (None, "p_terminal_unknown")])
def test_low_or_unknown_p_terminal_blocks_full(p, reason):
    c = ctl(start_mode=MODE_FULL)
    d = c.decide(sig(p=p))
    assert d.mode == MODE_SPLIT and not d.pressure and reason in d.reasons
    assert c.telemetry.bucket(DIRECT).low_p_terminal_blocks == 1


def test_p_terminal_at_threshold_allows_full():
    c = ctl(start_mode=MODE_FULL, min_p_frontdoor_terminal=0.6)
    assert c.decide(sig(p=0.6)).mode == MODE_FULL


def test_pressure_with_active_full_drains_not_preempts():
    c = ctl(start_mode=MODE_FULL)
    d = c.decide(sig(wk=1, active=1))
    assert d.mode == MODE_SPLIT
    assert d.drain_active_full and d.defer_until_drained
    assert d.preempt_active is False
    assert "drain_active_full_no_preempt" in d.reasons
    t = c.telemetry.bucket(DIRECT)
    assert t.drains == 1 and t.deferred == 1


def test_subsequent_admissions_split_after_drain():
    c = ctl(start_mode=MODE_FULL)
    c.decide(sig(wk=1, active=1))
    d = c.decide(sig(wk=1, active=0))
    assert d.mode == MODE_SPLIT and not d.drain_active_full and not d.switched


def test_full_admission_with_active_full_no_drain():
    c = ctl(start_mode=MODE_FULL)
    d = c.decide(sig(active=1))
    assert d.mode == MODE_FULL and not d.drain_active_full


def test_preempt_never_true():
    c = ctl(start_mode=MODE_FULL, calm_dwell_decisions=1)
    for s in [sig(), sig(wk=5, active=2), sig(rate=9, active=1), sig(p=None, active=1), sig()]:
        assert c.decide(s).preempt_active is False


def test_telemetry_per_regime_separated():
    c = ctl(calm_dwell_decisions=1)
    c.decide(sig(regime=ArrivalRegime.DIRECT_ONLY))
    c.decide(sig(wk=1, regime=ArrivalRegime.MIXED_PIPELINE))
    c.decide(sig(rate=1.0, regime=ArrivalRegime.RANDOM_PACED))
    out = c.telemetry.to_dict()
    assert out["era"] == ADAPTIVE_ERA
    pr = out["per_regime"]
    assert set(pr) == {"direct_only", "mixed_pipeline", "random_paced"}
    assert pr["direct_only"]["full_admissions"] == 1
    assert pr["direct_only"]["switches_to_full"] == 1
    assert pr["mixed_pipeline"]["split_admissions"] == 1
    assert pr["mixed_pipeline"]["switches_to_split"] == 1
    assert pr["mixed_pipeline"]["pressure_decisions"] == 1
    assert pr["random_paced"]["pressure_decisions"] == 1
    assert sum(v["decisions"] for v in pr.values()) == 3


def test_decision_to_dict_roundtrip():
    c = AdaptiveAdmissionController()
    d = c.decide(sig(regime=ArrivalRegime.RANDOM_PACED)).to_dict()
    assert d["regime"] == "random_paced" and d["era"] == ADAPTIVE_ERA
    assert d["mode"] in {MODE_FULL, MODE_SPLIT}
    assert isinstance(d["reasons"], list)


@pytest.mark.parametrize(
    "kw",
    [
        {"arrival_rate_enter": 0.2, "arrival_rate_exit": 0.2},
        {"frontdoor_queue_enter": 1, "frontdoor_queue_exit": 2},
        {"worker_queue_enter": 0, "worker_queue_exit": 0},
        {"arrival_rate_enter": math.nan},
        {"arrival_rate_exit": -1.0},
        {"worker_queue_enter": 1.5},
        {"frontdoor_queue_enter": True},
        {"min_p_frontdoor_terminal": 1.1},
        {"min_p_frontdoor_terminal": math.inf},
        {"calm_dwell_decisions": 0},
        {"start_mode": "bogus"},
        {"era": E13_ERA},
        {"era": ""},
    ],
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        AdmissionConfig(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"rate": -0.1},
        {"rate": math.inf},
        {"fd": -1},
        {"wk": 1.0},
        {"active": True},
        {"p": 1.5},
        {"p": math.nan},
        {"regime": "direct_only"},
    ],
)
def test_signal_validation(kw):
    with pytest.raises(ValueError):
        sig(**kw)


def test_era_guard_single_era_ok():
    assert assert_era_not_mixed([{"era": ADAPTIVE_ERA}, {"era": ADAPTIVE_ERA}]) == ADAPTIVE_ERA


def test_era_guard_refuses_mixing_e13():
    with pytest.raises(EraMixingError, match="refusing to pool"):
        assert_era_not_mixed([{"era": E13_ERA}, {"era": ADAPTIVE_ERA}])


def test_era_guard_refuses_missing_and_empty():
    with pytest.raises(EraMixingError, match="no 'era'"):
        assert_era_not_mixed([{"era": ADAPTIVE_ERA}, {}])
    with pytest.raises(EraMixingError, match="no rows"):
        assert_era_not_mixed([])


def test_era_guard_custom_key():
    assert assert_era_not_mixed([{"speed_era": "x"}], era_key="speed_era") == "x"
