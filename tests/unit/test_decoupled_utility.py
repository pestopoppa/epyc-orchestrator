from __future__ import annotations

import json
import socket
from unittest.mock import Mock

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


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("gpu0", LoadRegime.GPU0_HOT),
        (8070, LoadRegime.GPU0_HOT),
        ("8102", LoadRegime.GPU0_HOT),
        ("http://localhost:8083/metrics", LoadRegime.GPU1_HOT),
        (8074, LoadRegime.CPU_SATURATED),
    ],
)
def test_kv_cell_pressure_with_idle_slots(key, expected):
    metrics = "# Native gauges\nllamacpp:kv_cells_size 100\nllamacpp:kv_cells_used 90\n"
    assert du.kv_occupancy_ratio(metrics) == 0.9
    assert classify_load_regime(fleet(0, 0, 0), kv_metrics_by_tier={key: metrics}) is expected


def test_kv_pressure_uses_max_of_slots_and_server_pools(monkeypatch):
    monkeypatch.setattr(du, "decoupled_cost_utility_enabled", lambda: False)
    assert classify_load_regime(
        tier_loads={"gpu0": (9, 10), "gpu1": (0, 10)},
        kv_metrics_by_tier={8070: 0.2, 8083: {"used": 9, "size": 10}},
    ) is LoadRegime.BOTH_GPUS_HOT
    assert classify_load_regime(
        fleet(0, 0, 0), kv_metrics_by_tier={8070: 0.9, 8102: 0.1, 8083: 0.8},
    ) is LoadRegime.BOTH_GPUS_HOT
    assert du.kv_occupancy_ratio({"used": 0, "size": 25}) == 0.0
    assert du.kv_occupancy_ratio(1) == 1.0


@pytest.mark.parametrize(
    "raw",
    [
        None, "", "llamacpp:kv_cells_used 90\n", {"used": 100, "size": 10},
        {"used": 0, "size": 0}, {"used": 1.0, "size": 2}, {"used": -1, "size": 2},
        float("nan"), float("inf"), -0.1, 1.1, True,
    ],
)
def test_invalid_kv_metrics_do_not_fabricate_occupancy(raw):
    assert du.kv_occupancy_ratio(raw) is None
    assert classify_load_regime(kv_metrics_by_tier={8074: raw}) is LoadRegime.BALANCED


def test_deadline_budget_and_pressure():
    pressure = du.remaining_deadline_budget_pressure
    assert pressure(deadline_s=400, now_s=100) == (1.0, 1.0)
    assert pressure(deadline_s=110, now_s=100, reference_s=100) == (0.5, 2.0)
    assert pressure(deadline_s=101, now_s=100) == (0.0, 4.0)
    assert pressure(deadline_s=90, now_s=100) == (0.0, 4.0)
    assert pressure(deadline_s=float("inf"), now_s=100) == (None, 1.0)


def test_tight_deadline_reorders_roles():
    primitives = Mock()
    primitives.get_request_deadline_s.return_value = 101
    cost_model = model()
    caps = {"a": CapabilityEstimate(0.9, 100), "b": CapabilityEstimate(0.86, 100)}
    kwargs = dict(prompt_tokens=0, cost_model=cost_model, enabled=True, now_s=100)
    assert rank_roles_by_utility(caps, deadline_s=400, **kwargs)[0].role == "a"
    tight = rank_roles_by_utility(caps, deadline_s=101, **kwargs)
    assert tight[0].role == "b"
    resolved = rank_roles_by_utility(caps, primitives=primitives, **kwargs)
    primitives.get_request_deadline_s.assert_called_once_with()
    assert resolved == tight
    assert resolved[0].budget_b_k == 0.0
    assert resolved[0].effective_lambda_ms == pytest.approx(0.0004)
    explicit = compute_expected_utility(
        "b", caps["b"], prompt_tokens=0, cost_model=cost_model,
        primitives=primitives, deadline_s=400, now_s=100,
    )
    assert explicit.budget_b_k == 1.0
    primitives.get_request_deadline_s.assert_called_once_with()
    primitives.get_request_deadline_s.side_effect = RuntimeError("unavailable")
    assert du.remaining_deadline_budget_pressure(primitives=primitives) == (None, 1.0)


def test_dual_ascent_clipping_and_wal_batches():
    dual = du.DualLambdaController(lambda_0=0.2, eta=0.1, lambda_max=0.5)
    assert dual.update(2.0) == pytest.approx(0.3)
    assert dual.update(1.0, target_cost=2.0) == pytest.approx(0.25)
    assert dual.update(100.0) == 0.5
    for _ in range(6):
        dual.update(0)
    assert dual.value == 0
    assert dual.update_from_wal_records(iter([{"latency_ms": 3000}, {"latency_ms": 9000}])) == pytest.approx(0.1)
    assert dual.update_from_wal_records([{"time": 1500}], cost_key="time", budget_ms=3000) == pytest.approx(0.05)
    before = dual.value
    assert dual.update(float("nan")) == before
    assert dual.update(-1) == before
    assert dual.update(1, target_cost=0) == before
    assert dual.update(1, target_cost=float("nan")) == before
    assert dual.update_from_wal_records([]) == before
    assert dual.update_from_wal_records([{"latency_ms": 6000}, {}]) == before
    assert dual.update_from_wal_records([{"latency_ms": float("nan")}]) == before
    assert dual.update_from_wal_records([{"latency_ms": 6000}], budget_ms=0) == before


def test_dual_and_deadline_multiply_regime_latency_price():
    dual = du.DualLambdaController(lambda_0=0.2, eta=0.1)
    kwargs = dict(
        prompt_tokens=0, cost_model=model(), enabled=True, lambda_ms=0.001,
        deadline_s=101, now_s=100, dual_controller=dual,
        regime_profile=get_regime_profile(LoadRegime.GPU0_HOT),
    )
    caps = {"a": CapabilityEstimate(0.9, 100)}
    first = rank_roles_by_utility(caps, **kwargs)[0]
    assert first.effective_lambda_ms == pytest.approx(0.001 * 1.25 * 4 * 1.2)
    dual.update(2)
    second = rank_roles_by_utility(caps, **kwargs)[0]
    assert second.latency_cost > first.latency_cost


def test_regime_dwell_only_resets_on_accepted_switch():
    ticks = iter([100, 103, 105])
    classifier = LoadRegimeClassifier(min_dwell_s=5, clock=lambda: next(ticks))
    switched = classifier.classify_with_guard(fleet(0.9, 0.5, 0.5))
    assert switched == du.RegimeSwitchDecision(
        LoadRegime.GPU0_HOT, LoadRegime.BALANCED, LoadRegime.GPU0_HOT,
        True, None, "coder_escalation", pytest.approx(0.02),
    )
    blocked = classifier.classify_with_guard(fleet(0.5, 0.9, 0.5))
    assert blocked.blocked_reason == "min_dwell_time"
    assert blocked.regime is blocked.previous_regime is LoadRegime.GPU0_HOT
    assert blocked.candidate_regime is LoadRegime.GPU1_HOT
    assert not blocked.switched
    assert classifier.classify(fleet(0.5, 0.9, 0.5)) is LoadRegime.GPU1_HOT


def test_regime_quality_guard_and_per_call_override():
    classifier = LoadRegimeClassifier(max_quality_drop=0.02)
    blocked = classifier.classify_with_guard(fleet(0.5, 0.9, 0.5))
    assert blocked.regime is LoadRegime.BALANCED
    assert blocked.blocked_reason == "quality_drop_exceeded"
    assert blocked.estimated_quality_drop == pytest.approx(0.05)
    accepted = classifier.classify_with_guard(fleet(0.5, 0.9, 0.5), max_quality_drop=0.05)
    assert accepted.switched
    assert accepted.regime is LoadRegime.GPU1_HOT
    assert accepted.dominant_model == "frontdoor"


def test_regime_dominant_model_congestion_from_kv():
    # When both GPUs are hot but CPU is cool, BOTH_GPUS_HOT (dominant_model=architect_general on CPU) is reachable.
    ok_cls = LoadRegimeClassifier()
    ok = ok_cls.classify_with_guard(kv_metrics_by_tier={"gpu0": 0.9, "gpu1": 0.9, "cpu": 0.3})
    assert ok.switched and ok.regime is LoadRegime.BOTH_GPUS_HOT
    assert ok.dominant_model == "architect_general"

    # When CPU is also congested, dominant_model_congested blocks entering BOTH_GPUS_HOT.
    classifier = LoadRegimeClassifier()
    metrics = {"gpu0": 0.9, "gpu1": 0.9, "cpu": 0.9}
    blocked = classifier.classify_with_guard(kv_metrics_by_tier=metrics)
    assert blocked.blocked_reason == "dominant_model_congested"
    assert blocked.candidate_regime is LoadRegime.BOTH_GPUS_HOT
    assert blocked.dominant_model == "frontdoor"
    assert not blocked.switched
    accepted = classifier.classify_with_guard(
        kv_metrics_by_tier=metrics, allow_congested_dominant=True,
    )
    assert accepted.switched
    assert accepted.dominant_model == "architect_general"
    assert accepted.estimated_quality_drop == pytest.approx(0.15)

    custom_profile = du.LoadRegimeProfile(LoadRegime.GPU0_HOT, dominant_model="frontdoor")
    custom = LoadRegimeClassifier(profiles={LoadRegime.GPU0_HOT: custom_profile})
    assert custom.classify(kv_metrics_by_tier={"gpu0": 0.9}) is LoadRegime.BALANCED


def test_feature_flag_enables_congestion_guard_on_classify(monkeypatch):
    all_hot = {"gpu0": 0.9, "gpu1": 0.9, "cpu": 0.9}
    monkeypatch.setattr(du, "decoupled_cost_utility_enabled", lambda: False)
    assert classify_load_regime(kv_metrics_by_tier=all_hot) is LoadRegime.BOTH_GPUS_HOT
    monkeypatch.setattr(du, "decoupled_cost_utility_enabled", lambda: True)
    assert classify_load_regime(kv_metrics_by_tier=all_hot) is LoadRegime.BALANCED
    assert classify_load_regime(kv_metrics_by_tier={"gpu0": 0.9, "gpu1": 0.9, "cpu": 0.3}) is LoadRegime.BOTH_GPUS_HOT


def test_dispatched_regime_guard_and_rebinding():
    classifier = LoadRegimeClassifier()
    blocked = classifier.classify_with_guard(kv_metrics_by_tier={"gpu0": 0.9}, dispatched=True)
    assert blocked.blocked_reason == "dispatched_in_flight"
    assert not blocked.switched
    assert blocked.regime is LoadRegime.BALANCED
    assert classifier.classify(kv_metrics_by_tier={"gpu0": 0.6}) is LoadRegime.BALANCED
    assert classifier.classify(kv_metrics_by_tier={"gpu0": 0.9}) is LoadRegime.GPU0_HOT
    assert classifier.classify(fleet(0.5, 0.9, 0.5), dispatched=True) is LoadRegime.GPU0_HOT

    nodes = [
        {"role": "frontdoor", "dispatched": True, "id": 0},
        {"role": "frontdoor", "dispatched": False, "id": 1},
        {"role": "worker_fast", "id": 2},
    ]
    assert du.rebind_undispatched_nodes(nodes, "coder_escalation") == [
        nodes[0], {**nodes[1], "role": "coder_escalation"}, {**nodes[2], "role": "coder_escalation"},
    ]
    assert [node["role"] for node in nodes] == ["frontdoor", "frontdoor", "worker_fast"]


def test_flag_off_skips_all_cost_and_deadline_work(monkeypatch):
    connection = Mock(side_effect=AssertionError("unexpected network operation"))
    monkeypatch.setattr(socket.socket, "connect", connection)
    monkeypatch.setattr(du, "decoupled_cost_utility_enabled", lambda: False)
    primitives = Mock()
    cost_model = Mock()
    dual = Mock()
    caps = {"a": CapabilityEstimate(0.7, 500), "b": CapabilityEstimate(0.9, 5000)}
    baseline = rank_roles_by_utility(caps, prompt_tokens=100, cost_model=cost_model)
    for enabled in (None, False):
        scores = rank_roles_by_utility(
            caps, prompt_tokens=100, cost_model=cost_model, enabled=enabled,
            primitives=primitives, now_s=100, dual_controller=dual,
        )
        assert repr(scores).encode() == repr(baseline).encode()
        assert all(
            score.budget_b_k is None and score.effective_lambda_ms == 0
            and score.expected_latency_ms == 0 and score.latency_cost == 0
            for score in scores
        )
    connection.assert_not_called()
    primitives.get_request_deadline_s.assert_not_called()
    cost_model.expected_latency_ms.assert_not_called()
    assert dual.mock_calls == []
