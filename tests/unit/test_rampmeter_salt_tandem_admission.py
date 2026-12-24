"""Standalone tests: RampMeter / SALT / Tandem session-admission comparator."""

from __future__ import annotations

import pytest

from src.scheduling import session_admission_gate as sag
from src.scheduling.session_admission_gate import (
    POLICIES,
    SessionAdmissionGate,
    Turn,
    TraceSession,
    compare_policies,
    replay,
    synthetic_burst_trace,
)

POOL = 60_000


@pytest.fixture(scope="module")
def results():
    return compare_policies(synthetic_burst_trace(1), POOL)


def test_default_off(monkeypatch):
    monkeypatch.delenv(sag.ENV_FLAG, raising=False)
    assert sag.gate_enabled() is False
    monkeypatch.setenv(sag.ENV_FLAG, "1")
    assert sag.gate_enabled() is True


def test_production_routing_unchanged():
    import inspect

    from src.scheduling import kv_pool_admission as kv

    assert "session_admission_gate" not in inspect.getsource(kv)


def test_deterministic():
    tr = synthetic_burst_trace(3)
    assert compare_policies(tr, POOL) == compare_policies(synthetic_burst_trace(3), POOL)


def test_all_policies_reported(results):
    assert set(results) == set(POLICIES)
    for r in results.values():
        for key in ("first_call_delay_mean_s", "first_call_delay_max_s", "collapse_fraction",
                    "starvation_bound_holds", "livelock_free", "rejected_share"):
            assert key in r


def test_zero_livelock_and_bounded_wait(results):
    for p, r in results.items():
        assert r["livelock_free"], p
        assert r["starvation_bound_holds"], p
        assert r["completed"] + r["rejected"] == r["sessions"], p


def test_none_policy_overcommits_and_has_zero_delay(results):
    assert results["none"]["first_call_delay_max_s"] == 0.0
    assert results["none"]["peak_occupancy_ratio"] > 1.0


def test_gating_policies_reduce_overcommit(results):
    base = results["none"]["collapse_fraction"]
    assert base > 0
    assert results["tandem"]["collapse_fraction"] < base
    assert results["rampmeter"]["collapse_fraction"] <= base


def test_salt_fails_fast_with_429_retry_after():
    g = SessionAdmissionGate(10_000, "salt", prior_footprint=6000, retry_after_s=7.0)
    assert g.submit("a", 0.0, 6000).verdict == sag.ADMIT
    d = g.submit("b", 0.0, 6000)
    assert (d.verdict, d.http_status, d.retry_after_s) == (sag.REJECT, 429, 7.0)
    assert not g.waiting  # never parked


def test_salt_life_table_window_shrinks_with_margin():
    g = SessionAdmissionGate(100_000, "salt", z=0.0)
    for i in range(6):
        g._ended_profiles.append([4000, 6000, 8000])
    w0 = g.salt_window()
    g.z = 1.28
    g._ended_profiles.append([1000])
    assert g.salt_window() <= w0
    assert g.life_table() is not None


def test_tandem_wspt_order_and_aging():
    g = SessionAdmissionGate(1000, "tandem", aging_cap_s=30.0)
    g.live["x"] = sag.LiveSession("x", ctx=1000)
    g.submit("big", 0.0, 900, role="batch")
    g.submit("small", 1.0, 100, role="batch")
    assert g._order(2.0)[0].sid == "small"  # WSPT: fewer uncached tokens first
    assert g._order(40.0)[0].sid == "big"  # aged head forced FIFO


def test_tandem_charges_paused_full_context():
    g = SessionAdmissionGate(1000, "tandem")
    g.live["p"] = sag.LiveSession("p", ctx=800, busy=False, tool="shell")
    assert g.tandem_demand() == 800.0
    assert g.submit("n", 0.0, 300).verdict == sag.QUEUED
    assert g.submit("m", 0.0, 100).verdict in (sag.ADMIT, sag.QUEUED)


def test_rampmeter_discounts_idle_sessions():
    g = SessionAdmissionGate(100_000, "rampmeter", expected_turns=1.0)
    g.live["b"] = sag.LiveSession("b", ctx=1000, busy=True)
    g.live["i"] = sag.LiveSession("i", ctx=1000, busy=False, tool="shell", idle_since=0.0)
    d = g.rampmeter_demand(1.0)
    assert 1000.0 < d < 2000.0


def test_oversize_session_admitted_when_empty():
    tr = [TraceSession("big", 0.0, [Turn(10 * POOL, 1.0)])]
    for p in POLICIES:
        r = replay(tr, p, POOL)
        assert r["completed"] == 1 and r["livelock_free"], p
