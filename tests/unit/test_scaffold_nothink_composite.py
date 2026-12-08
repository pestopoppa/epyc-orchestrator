"""Tests for src/autopilot_core/scaffold_nothink_composite.py (T1.1-T5.1)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.autopilot_core.scaffold_nothink_composite import (
    PROTOCOL_ID,
    NOTHINK_SATURATION_THRESHOLD,
    MIN_PAIRS_PER_ELIGIBLE_CLASS,
    QUALITY_PARITY_MARGIN,
    SCAFFOLD_ELIGIBLE_ACTION,
    BlendedCost,
    CompositeConfig,
    CompositeStatus,
    GatePair,
    GatingConfig,
    InjectionMode,
    MeasurementProtocol,
    ScaffoldEligibilityStore,
    blended_cost_ratio,
    build_beneficiary_request,
    compare_blended,
    composite_cost_tier,
    evaluate_deploy_gate,
    learn_gating_policy,
    render_eligibility_markdown,
    run_composite,
    sanitize_scaffold,
    scaffold_reward,
    write_eligibility_report,
)

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "2+2?"}]


class FakeClock:
    def __init__(self, ticks):
        self.ticks = list(ticks)

    def __call__(self):
        return self.ticks.pop(0)


# --------------------------------------------------------------------- T1.1


def test_default_off_calls_nothing():
    def boom(*_a):
        raise AssertionError("must not be called")

    res = run_composite(MSGS, boom, boom)
    assert res.status is CompositeStatus.DISABLED
    assert CompositeConfig().enabled is False


def test_continue_final_message_single_timed_window():
    seen = {}

    def scaffold(msgs):
        seen["scaffold_msgs"] = msgs
        return {"text": "<think>add</think> 2 plus 2 is 4", "tokens_generated": 50}

    def beneficiary(req):
        seen["req"] = req
        return {"text": "4", "decode_tokens": 120}

    cfg = CompositeConfig(enabled=True)
    res = run_composite(MSGS, scaffold, beneficiary, cfg, clock=FakeClock([10.0, 12.5, 13.0]))
    assert res.status is CompositeStatus.OK
    assert res.answer == "4"
    assert res.elapsed_s == pytest.approx(3.0)
    assert res.scaffold_elapsed_s == pytest.approx(2.5)
    assert res.beneficiary_elapsed_s == pytest.approx(0.5)
    assert res.in_decode_band is True
    assert res.scaffold_tokens == 50
    req = seen["req"]
    assert req["enable_thinking"] is False
    assert req["continue_final_message"] is True
    assert req["messages"][-1] == {"role": "assistant", "content": "add 2 plus 2 is 4"}
    # scaffold visible in trace
    assert res.trace[0]["scaffold_text"] == "add 2 plus 2 is 4"
    assert res.trace[1]["enable_thinking"] is False
    assert res.to_dict()["status"] == "ok"


def test_system_advisory_mode_inserted_after_system():
    req = build_beneficiary_request(MSGS, "hint", CompositeConfig(mode="system_advisory"))
    assert req["continue_final_message"] is False
    assert [m["role"] for m in req["messages"]] == ["system", "system", "user"]
    assert "<scaffold>\nhint\n</scaffold>" in req["messages"][1]["content"]
    assert MSGS[0] == {"role": "system", "content": "sys"}  # input not mutated


def test_decode_band_out_of_range_and_unknown():
    cfg = CompositeConfig(enabled=True, mode=InjectionMode.SYSTEM_ADVISORY)
    r1 = run_composite(MSGS, lambda m: "s", lambda r: {"text": "a", "decode_tokens": 900}, cfg)
    assert r1.in_decode_band is False
    r2 = run_composite(MSGS, lambda m: "s", lambda r: "a", cfg)
    assert r2.in_decode_band is None


def test_scaffold_error_and_empty_and_beneficiary_error():
    cfg = CompositeConfig(enabled=True)

    def bad(_):
        raise RuntimeError("gpu down")

    r = run_composite(MSGS, bad, lambda r: "x", cfg)
    assert r.status is CompositeStatus.SCAFFOLD_ERROR and "gpu down" in r.error
    r = run_composite(MSGS, lambda m: "<think></think>", lambda r: "x", cfg)
    assert r.status is CompositeStatus.EMPTY_SCAFFOLD
    r = run_composite(MSGS, lambda m: "s", bad, cfg)
    assert r.status is CompositeStatus.BENEFICIARY_ERROR and r.answer == ""


def test_sanitize_strips_control_tokens_and_clips():
    assert sanitize_scaffold("<|im_start|>a<|im_end|> b</think>") == "a b"
    assert sanitize_scaffold("x" * 50, max_chars=10) == "x" * 10
    assert sanitize_scaffold(None) == ""


def test_config_validation():
    with pytest.raises(ValueError):
        CompositeConfig(decode_band=(200, 100))
    with pytest.raises(ValueError):
        CompositeConfig(max_scaffold_chars=0)
    with pytest.raises(ValueError):
        CompositeConfig(mode="bogus")


# --------------------------------------------------------------------- T2.1


def test_blended_ordering_matches_overreason_inequality():
    # ownthink: 2000 CPU tokens at ~10 tok/s; scaffold: GPU 3s + 150 CPU tokens.
    ownthink = BlendedCost(wall_clock_ms=200_000, beneficiary_tokens=2000)
    scaffold = BlendedCost(
        wall_clock_ms=3_000 + 15_000, gpu_generation_ms=3_000, beneficiary_tokens=150,
        scaffold_tokens=600,
    )
    cmp = compare_blended(scaffold, ownthink, reference_ms=20_000)
    assert cmp["scaffold_cheaper"] is True
    assert cmp["scaffold_wall_faster"] is True
    assert cmp["scaffold_cost_ratio"] == pytest.approx(21_000 / 20_000)


def test_gpu_term_can_flip_ordering_in_saturated_regime():
    ownthink = BlendedCost(wall_clock_ms=10_000, beneficiary_tokens=100)
    scaffold = BlendedCost(wall_clock_ms=9_000, gpu_generation_ms=5_000, beneficiary_tokens=100)
    assert compare_blended(scaffold, ownthink, 10_000, gpu_weight=0.0)["scaffold_cheaper"]
    assert not compare_blended(scaffold, ownthink, 10_000, gpu_weight=1.0)["scaffold_cheaper"]


def test_blended_cost_metrics_speed_and_validation():
    c = BlendedCost(wall_clock_ms=2000, gpu_generation_ms=500, beneficiary_tokens=100,
                    scaffold_tokens=40)
    assert c.total_tokens == 140
    assert c.speed() == pytest.approx(50.0)
    m = c.to_cost_metrics()
    assert m["elapsed_seconds"] == 2.0 and m["gpu_generation_ms"] == 500
    assert BlendedCost(wall_clock_ms=0).speed() == 0.0
    with pytest.raises(ValueError):
        BlendedCost(wall_clock_ms=-1)
    with pytest.raises(ValueError):
        BlendedCost(wall_clock_ms=float("nan"))
    with pytest.raises(ValueError):
        BlendedCost(wall_clock_ms=1, beneficiary_tokens=-1)
    with pytest.raises(ValueError):
        c.blended_ms(gpu_weight=-1)
    with pytest.raises(ValueError):
        blended_cost_ratio(c, 0)


def test_composite_cost_tier_never_free():
    assert composite_cost_tier(0) == 1
    assert composite_cost_tier(2) == 3
    assert composite_cost_tier(4) == 4
    assert composite_cost_tier(2, gpu_resident=False) == 2
    with pytest.raises(ValueError):
        composite_cost_tier(-1)


# --------------------------------------------------------------------- T3.1


def test_store_retrieve_round_trip():
    st = ScaffoldEligibilityStore()
    st.store("math", "hard", 0.7)
    cell = st.retrieve_for_scaffold_eligibility("math", "hard")
    assert cell.q_value == 0.7 and cell.action_type == SCAFFOLD_ELIGIBLE_ACTION
    assert st.retrieve_for_scaffold_eligibility("math", "easy") is None
    st2 = ScaffoldEligibilityStore.from_rows(
        st.to_rows() + [{"task_class": "x", "difficulty_band": "easy", "q_value": 1,
                         "action_type": "other"}]
    )
    assert len(st2) == 1
    assert st2.retrieve_for_scaffold_eligibility("math", "hard").q_value == 0.7


def test_store_validates_keys():
    st = ScaffoldEligibilityStore()
    with pytest.raises(ValueError):
        st.store("math", "extreme", 0.1)
    with pytest.raises(ValueError):
        st.store("", "easy", 0.1)
    with pytest.raises(ValueError):
        ScaffoldEligibilityStore(learning_rate=0)


def test_q_learning_drives_gate_up_and_down():
    st = ScaffoldEligibilityStore(learning_rate=0.3)
    for _ in range(10):  # weak + overthinking: scaffold correct & cheaper
        st.update("math", "hard", scaffold_reward(True, False, 0.4, 2.0))
        st.update("trivia", "easy", scaffold_reward(True, True, 1.3, 0.8))  # saturated
    assert st.retrieve_for_scaffold_eligibility("math", "hard").q_value > 0.9
    assert st.retrieve_for_scaffold_eligibility("trivia", "easy").q_value < 0
    assert st.is_eligible("math", "hard")
    assert not st.is_eligible("trivia", "easy")
    assert not st.is_eligible("math", "medium")
    assert not st.is_eligible("math", "hard", min_updates=11)


def test_scaffold_reward_table():
    assert scaffold_reward(False, True, 0.1, 1.0) == -1.0
    assert scaffold_reward(True, True, 0.5, 1.0) == 1.0
    assert scaffold_reward(True, False, 2.0, 1.0) == 0.5
    assert scaffold_reward(True, True, 2.0, 1.0) == -0.5


# --------------------------------------------------------------------- T4.1


def _rows(tc, n, nothink, tokens):
    return [{"task_class": tc, "nothink_correct": nothink, "ownthink_tokens": tokens}] * n


def test_learn_gating_policy_table():
    rows = (
        _rows("math", 6, False, 3000)
        + _rows("math", 2, True, 3000)
        + _rows("trivia", 10, True, 200)
        + _rows("code", 2, False, 5000)
        + [
            {"task_class": "math", "nothink_correct": "yes", "ownthink_tokens": 5},
            {"task_class": "math", "nothink_correct": False},
            {"task_class": "math", "nothink_correct": 0, "ownthink_tokens": 3000,
             "status": "infra_error"},
            {"nothink_correct": False, "ownthink_tokens": 1},
            {"task_class": "math", "nothink_correct": False, "ownthink_tokens": True},
        ]
    )
    t = learn_gating_policy(rows, GatingConfig(overreason_tokens=1000, min_support=5))
    assert t["skipped_rows"] == 5
    by = {c["task_class"]: c for c in t["classes"]}
    assert by["math"]["support"] == 8 and by["math"]["eligible"] == 6
    assert by["math"]["decision"] == "eligible"
    assert by["math"]["eligible_rate"] == pytest.approx(0.75)
    assert by["trivia"]["decision"] == "ineligible"
    assert by["code"]["decision"] == "insufficient_support"
    assert [c["task_class"] for c in t["classes"]] == ["code", "math", "trivia"]


def test_learn_gating_policy_accepts_int_bools_and_empty():
    t = learn_gating_policy(_rows("a", 5, 0, 2000))
    assert t["classes"][0]["decision"] == "eligible"
    assert learn_gating_policy([])["classes"] == []


def test_report_writer(tmp_path):
    t = learn_gating_policy(_rows("math", 5, False, 3000))
    md = render_eligibility_markdown(t)
    assert "| math | 5 |" in md and "eligible" in md
    paths = write_eligibility_report(t, tmp_path / "reports", "scaffold_elig")
    assert json.loads(paths["json"].read_text())["schema"] == "scaffold_eligibility_table.v1"
    assert paths["markdown"].read_text() == md


# --------------------------------------------------------------------- T5.1

CHEAP = BlendedCost(wall_clock_ms=10_000, gpu_generation_ms=2_000)
DEAR = BlendedCost(wall_clock_ms=60_000)


def _pair(tc, eligible, b_ok=True, c_ok=True, base=DEAR, cand=CHEAP):
    return GatePair(tc, eligible, b_ok, c_ok, base, cand)


def _good_pairs():
    return [_pair("math", True) for _ in range(60)] + [_pair("trivia", False) for _ in range(5)]


def test_protocol_id_and_approved_thresholds():
    proto = MeasurementProtocol()
    assert PROTOCOL_ID == proto.protocol_id == "epyc.scaffold_deploy_gate.v1"
    assert NOTHINK_SATURATION_THRESHOLD == 0.90
    assert MIN_PAIRS_PER_ELIGIBLE_CLASS == proto.min_pairs_per_eligible_class == 60
    assert QUALITY_PARITY_MARGIN == proto.quality_parity_margin == 0.02
    assert proto.operator_approved is False


def test_gate_minimum_pairs_boundary():
    proto = MeasurementProtocol(operator_approved=True)
    pairs = [_pair("math", True) for _ in range(60)]
    assert "insufficient_pairs:math" in evaluate_deploy_gate(proto, pairs[:59])["blockers"]
    assert "insufficient_pairs:math" not in evaluate_deploy_gate(proto, pairs)["blockers"]


def test_gate_passes_when_all_conditions_met():
    proto = MeasurementProtocol(operator_approved=True)
    rep = evaluate_deploy_gate(proto, _good_pairs())
    assert rep["decision"] == "pass", rep["blockers"]
    assert rep["protocol_id"] == PROTOCOL_ID
    assert rep["eligible_classes"] == ["math"]
    assert rep["per_class"]["math"]["median_cost_ratio"] == pytest.approx(12_000 / 60_000)


def test_gate_requires_operator_approval():
    rep = evaluate_deploy_gate(MeasurementProtocol(), _good_pairs())
    assert rep["decision"] == "block"
    assert "protocol_not_operator_approved" in rep["blockers"]


def test_gate_blockers():
    proto = MeasurementProtocol(operator_approved=True)
    assert "no_eligible_class_pairs" in evaluate_deploy_gate(proto, [])["blockers"]
    assert "insufficient_pairs:math" in evaluate_deploy_gate(
        proto, [_pair("math", True)])["blockers"]
    bad_q = [_pair("math", True, c_ok=(i % 2 == 0)) for i in range(20)]
    assert "quality_parity_fail:math" in evaluate_deploy_gate(proto, bad_q)["blockers"]
    dear = [_pair("math", True, base=CHEAP, cand=DEAR) for _ in range(20)]
    assert "not_cheaper:math" in evaluate_deploy_gate(proto, dear)["blockers"]
    zero = [_pair("math", True, base=BlendedCost(wall_clock_ms=0)) for _ in range(20)]
    assert "missing_cost:math" in evaluate_deploy_gate(proto, zero)["blockers"]
    sat = _good_pairs() + [_pair("trivia", False, c_ok=False)]
    assert "saturated_regression:trivia" in evaluate_deploy_gate(proto, sat)["blockers"]


def test_protocol_digest_stable_and_sensitive():
    a = MeasurementProtocol()
    assert a.digest() == MeasurementProtocol().digest()
    assert a.digest() != replace(a, quality_parity_margin=0.05).digest()
    assert len(a.digest()) == 16
