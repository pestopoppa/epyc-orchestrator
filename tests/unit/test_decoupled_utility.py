from __future__ import annotations

import json

import pytest

from src.routing import decoupled_utility as du
from src.routing.cache_affinity import SlotPrefixSnapshot
from src.routing.decoupled_utility import (
    CapabilityEstimate, HardwareCostModel, LoadRegime, LoadRegimeClassifier,
    RoleSpeedProfile, classify_load_regime, compute_expected_utility, get_regime_profile,
    rank_roles_by_utility,
)


def snap(port, busy, warm=0, i=0):
    return SlotPrefixSnapshot(f"http://127.0.0.1:{port}", i, busy, "h", warm, 8192, (), 0, 0.0)


def fleet(g0, g1, cpu):
    out = []
    for port, u in ((8070, g0), (8083, g1), (8074, cpu)):
        out += [snap(port, k < round(u * 10), i=k) for k in range(10)]
    return out


def model():
    return HardwareCostModel({
        "a": RoleSpeedProfile("a", 1000, 100, 0, 12.77, 2, "gpu0"),
        "b": RoleSpeedProfile("b", 1000, 120, 0, 12.77, 2, "gpu1"),
    })


def test_default_off(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_FEATURE_DECOUPLED_COST_UTILITY", "0")
    assert du.decoupled_cost_utility_enabled() is False
    caps = {"a": CapabilityEstimate(0.7, 500), "b": CapabilityEstimate(0.9, 5000)}
    r = rank_roles_by_utility(caps, prompt_tokens=100, cost_model=model())
    assert [s.role for s in r] == ["b", "a"]
    assert all(s.latency_cost == 0.0 and s.breakdown is None for s in r)


def test_kernel_speedup_flips_winner_without_capability_change():
    caps = {"a": CapabilityEstimate(0.80, 2000), "b": CapabilityEstimate(0.80, 2000)}
    m = HardwareCostModel({
        "a": RoleSpeedProfile("a", 1000, 100, 0, 12.77, 2, "gpu0"),
        "b": RoleSpeedProfile("b", 1000, 120, 0, 12.77, 2, "gpu1"),
    })
    kw = dict(prompt_tokens=100, enabled=True, lambda_ms=1e-4)
    assert rank_roles_by_utility(caps, cost_model=m, **kw)[0].role == "b"
    m2 = m.with_role("a", decode_tps=194.6)
    assert rank_roles_by_utility(caps, cost_model=m2, **kw)[0].role == "a"


def test_warm_prefix_discount_and_queue_wait():
    m = model()
    cold = m.expected_latency_ms("a", 1000, 0)
    warm = m.expected_latency_ms("a", 1000, 0, slot_snapshot=snap(8070, False, warm=1000))
    assert cold.prefill_ms == pytest.approx(1000.0)
    assert warm.prefill_ms == pytest.approx(1000.0 / 12.77)
    busy = m.expected_latency_ms("a", 1000, 100, slot_snapshots=[snap(8070, True, i=0), snap(8070, True, i=1)])
    idle = m.expected_latency_ms("a", 1000, 100)
    assert busy.busy_slots == 2 and busy.queue_wait_ms > 0 and idle.queue_wait_ms == 0
    assert m.estimate_latency_ms("a", 1000, 100) == idle.total_latency_ms


def test_from_live_lineup_and_fallback(tmp_path):
    p = tmp_path / "ll.json"
    p.write_text(json.dumps({"roles": {"worker_fast": {"live_decode_tps": 194.6}, "frontdoor": {"live_decode_tps": None}}}))
    m = HardwareCostModel.from_live_lineup(p)
    assert m.profiles["worker_fast"].decode_tps == 194.6
    assert m.profiles["frontdoor"].decode_tps == du.DEFAULT_ROLE_SPEED_PROFILES["frontdoor"].decode_tps
    missing = HardwareCostModel.from_live_lineup(tmp_path / "nope.json")
    assert missing.profiles == dict(du.DEFAULT_ROLE_SPEED_PROFILES)
    assert set(du.DEFAULT_ROLE_SPEED_PROFILES) >= {"worker_fast", "frontdoor", "coder_escalation", "architect_critic", "architect_general"}


def test_slo_cap_prefers_compliant():
    m = HardwareCostModel({
        "slow": RoleSpeedProfile("slow", 1000, 10, 0, 12.77, 1, "cpu"),
        "fast": RoleSpeedProfile("fast", 1000, 200, 0, 12.77, 1, "gpu0"),
    })
    caps = {"slow": CapabilityEstimate(0.99, 500), "fast": CapabilityEstimate(0.5, 500)}
    r = rank_roles_by_utility(caps, prompt_tokens=100, cost_model=m, enabled=True, lambda_ms=1e-6, max_latency_ms=5000)
    assert [s.role for s in r] == ["fast", "slow"] and r[1].slo_violated and not r[0].slo_violated


def test_utility_formula_and_regime_lambda():
    m = model()
    c = CapabilityEstimate(0.9, 100, p_escalation=0.5)
    u = compute_expected_utility("a", c, prompt_tokens=0, cost_model=m, lambda_ms=1e-3)
    assert u.utility == pytest.approx(0.9 - 1e-3 * u.expected_latency_ms - 0.5 * 3000 * 1e-3)
    prof = get_regime_profile(LoadRegime.GPU0_HOT)
    u2 = compute_expected_utility("a", c, prompt_tokens=0, cost_model=m, lambda_ms=1e-3, regime_profile=prof)
    assert u2.utility < u.utility and u2.regime is LoadRegime.GPU0_HOT


@pytest.mark.parametrize("loads,expected", [
    ((0.5, 0.5, 0.5), LoadRegime.BALANCED),
    ((0.9, 0.5, 0.5), LoadRegime.GPU0_HOT),
    ((0.5, 0.9, 0.5), LoadRegime.GPU1_HOT),
    ((0.9, 0.9, 0.5), LoadRegime.BOTH_GPUS_HOT),
    ((0.5, 0.5, 0.0), LoadRegime.CPU_IDLE),
    ((0.5, 0.5, 0.9), LoadRegime.CPU_SATURATED),
])
def test_all_regimes(loads, expected):
    assert classify_load_regime(fleet(*loads)) is expected


def test_tier_loads_and_fail_open():
    assert classify_load_regime(tier_loads={"gpu0": {"busy": 4, "total": 4}, "cpu": {"busy": 1, "total": 2}}) is LoadRegime.GPU0_HOT
    assert classify_load_regime([]) is LoadRegime.BALANCED
    assert classify_load_regime(None) is LoadRegime.BALANCED


def test_hysteresis_no_oscillation():
    c = LoadRegimeClassifier()
    seq = []
    for u in (0.5, 0.8, 0.7, 0.6, 0.7, 0.6, 0.5):
        seq.append(c.classify(tier_loads={"gpu0": (u * 100, 100), "gpu1": (50, 100), "cpu": (50, 100)}))
    assert seq == [LoadRegime.BALANCED] + [LoadRegime.GPU0_HOT] * 5 + [LoadRegime.BALANCED]


def test_profile_overrides_bounded():
    p = get_regime_profile(LoadRegime.BALANCED, {"lambda_ms_scale": 1e9, "architect_threshold_delta": -9, "bogus": 1})
    assert p.lambda_ms_scale == 4.0 and p.architect_threshold_delta == -0.5
    assert get_regime_profile(LoadRegime.BALANCED, {"lambda_ms_scale": float("nan")}).lambda_ms_scale == 1.0


def test_calibrated_priors_and_port_isolation_gpu0():
    profs = du.DEFAULT_ROLE_SPEED_PROFILES
    assert profs["worker_fast"].decode_tps == 436.0 and profs["worker_fast"].hardware_tier == "gpu0"
    assert profs["frontdoor"].decode_tps == 280.0 and profs["frontdoor"].hardware_tier == "gpu0"
    assert profs["coder_escalation"].decode_tps == 194.6 and profs["coder_escalation"].hardware_tier == "gpu1"
    assert profs["architect_critic"].decode_tps == 194.6 and profs["architect_critic"].hardware_tier == "gpu1"
    assert profs["architect_general"].decode_tps == 15.4 and profs["architect_general"].kvpcspl2_reload_speedup == 4.57
    m = HardwareCostModel()
    busy_8070 = [snap(8070, True, i=k) for k in range(4)]
    wf = m.expected_latency_ms("worker_fast", 500, 100, slot_snapshots=busy_8070)
    fd = m.expected_latency_ms("frontdoor", 500, 100, slot_snapshots=busy_8070)
    assert wf.busy_slots == 0 and wf.queue_wait_ms == 0.0
    assert fd.busy_slots == 4 and fd.queue_wait_ms > 0.0
