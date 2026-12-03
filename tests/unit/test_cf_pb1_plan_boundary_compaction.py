"""CF-PB-1: plan-boundary compaction trigger priced by local break-even."""

from __future__ import annotations

import math

import pytest

from src.context_plan_boundary_compaction import (
    LocalCostModel,
    break_even_requests,
    build_summary_request,
    decide_plan_boundary_compaction,
    format_step_progress,
    price_from_measurements,
    price_rewrite,
)

# Attention-growth model: cold prefill dominates, cached tokens cheap, ctx term gives later savings.
MODEL = LocalCostModel(
    prefill_ms_per_token=1.0,
    cached_ms_per_token=0.01,
    decode_ms_per_token=20.0,
    prefill_ms_per_token_ctx=0.001,
    decode_ms_per_token_ctx=0.01,
)


# ---- cost model ---------------------------------------------------------------------------------


def test_request_cost_flat_terms():
    m = LocalCostModel(prefill_ms_per_token=2.0, cached_ms_per_token=0.5, decode_ms_per_token=10.0, fixed_request_ms=3.0)
    assert m.request_cost(100, 10, 2) == pytest.approx(3.0 + 50.0 + 20.0 + 20.0)


def test_request_cost_ctx_terms_closed_form_matches_loop():
    m = LocalCostModel(prefill_ms_per_token=0.0, prefill_ms_per_token_ctx=0.1, decode_ms_per_token_ctx=0.2)
    cached, processed, gen = 7, 5, 3
    expected = sum(0.1 * p for p in range(cached, cached + processed))
    expected += sum(0.2 * p for p in range(cached + processed, cached + processed + gen))
    assert m.request_cost(cached, processed, gen) == pytest.approx(expected)


def test_request_cost_zero():
    assert MODEL.request_cost(0, 0, 0) == 0.0


@pytest.mark.parametrize("field", ["prefill_ms_per_token", "cached_ms_per_token", "decode_ms_per_token",
                                   "prefill_ms_per_token_ctx", "decode_ms_per_token_ctx", "fixed_request_ms"])
def test_cost_model_rejects_negative(field):
    kwargs = {"prefill_ms_per_token": 1.0, field: -1.0}
    with pytest.raises(ValueError):
        LocalCostModel(**kwargs)


def test_cost_model_rejects_nan():
    with pytest.raises(ValueError):
        LocalCostModel(prefill_ms_per_token=float("nan"))


def test_cached_cannot_exceed_cold():
    with pytest.raises(ValueError):
        LocalCostModel(prefill_ms_per_token=1.0, cached_ms_per_token=2.0)


def test_request_cost_rejects_bad_counts():
    with pytest.raises(ValueError):
        MODEL.request_cost(-1, 0, 0)
    with pytest.raises(ValueError):
        MODEL.request_cost(0, 1.5, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MODEL.request_cost(True, 0, 0)  # type: ignore[arg-type]


# ---- break-even formula -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overhead,savings,expected",
    [(100.0, 10.0, 11), (101.0, 10.0, 12), (0.0, 5.0, 1), (-50.0, 5.0, 1), (10.0, 0.0, None), (10.0, -1.0, None),
     (float("nan"), 1.0, None), (1.0, float("nan"), None)],
)
def test_break_even_requests(overhead, savings, expected):
    assert break_even_requests(overhead, savings) == expected


# ---- analytic pricing ---------------------------------------------------------------------------


def test_price_rewrite_overhead_is_first_rewrite_minus_first_retain():
    p = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=4,
                      growth_tokens_per_request=32, generated_tokens_per_request=1)
    assert p.overhead_ms == pytest.approx(p.rewrite_costs_ms[0] - p.retain_costs_ms[0])
    assert p.overhead_ms > 0  # cold re-prefill of the replacement costs more than warm reuse
    assert len(p.retain_costs_ms) == len(p.rewrite_costs_ms) == 4


def test_price_rewrite_later_savings_mean_of_steps_2_to_n():
    p = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=4,
                      growth_tokens_per_request=32, generated_tokens_per_request=1)
    later = [r - w for r, w in zip(p.retain_costs_ms[1:], p.rewrite_costs_ms[1:])]
    assert p.later_savings_ms == pytest.approx(sum(later) / 3)
    assert p.later_savings_ms > 0
    assert p.break_even_requests == 1 + math.ceil(p.overhead_ms / p.later_savings_ms)


def test_net_benefit_definition():
    p = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=5,
                      growth_tokens_per_request=16, generated_tokens_per_request=200, summary_generation_ms=7.0)
    assert p.net_benefit_ms == pytest.approx(sum(p.retain_costs_ms) - sum(p.rewrite_costs_ms) - 7.0)


def test_summary_generation_cost_added_to_overhead():
    base = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=4)
    with_sum = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=4,
                             summary_generation_ms=500.0)
    assert with_sum.overhead_ms == pytest.approx(base.overhead_ms + 500.0)
    assert with_sum.net_benefit_ms == pytest.approx(base.net_benefit_ms - 500.0)


def test_no_ctx_growth_terms_means_no_later_savings_beyond_cached_cost():
    flat = LocalCostModel(prefill_ms_per_token=1.0, cached_ms_per_token=0.0, decode_ms_per_token=10.0)
    p = price_rewrite(flat, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=10,
                      growth_tokens_per_request=32, generated_tokens_per_request=50)
    assert p.later_savings_ms == pytest.approx(0.0)
    assert p.break_even_requests is None
    assert not p.positive


def test_cached_token_cost_alone_yields_savings():
    m = LocalCostModel(prefill_ms_per_token=1.0, cached_ms_per_token=0.1)
    p = price_rewrite(m, original_prefix_tokens=2000, compacted_prefix_tokens=500, remaining_requests=3)
    # later requests save (2000-500)*0.1 each
    assert p.later_savings_ms == pytest.approx(150.0)
    # first rewrite = 500 cold; first retain = 2000*0.1 = 200 -> overhead 300
    assert p.overhead_ms == pytest.approx(300.0)
    assert p.break_even_requests == 3
    assert p.net_benefit_ms == pytest.approx(0.0)


def test_more_remaining_requests_increases_net_benefit():
    nets = [price_rewrite(MODEL, original_prefix_tokens=8000, compacted_prefix_tokens=1000, remaining_requests=n,
                          generated_tokens_per_request=0).net_benefit_ms for n in (1, 5, 20, 80)]
    assert nets == sorted(nets)
    assert nets[0] < 0 < nets[-1]


def test_zero_remaining_requests():
    p = price_rewrite(MODEL, original_prefix_tokens=100, compacted_prefix_tokens=10, remaining_requests=0,
                      summary_generation_ms=3.0)
    assert p.retain_costs_ms == () and p.rewrite_costs_ms == ()
    assert p.overhead_ms == 3.0 and p.later_savings_ms == 0.0 and p.break_even_requests is None
    assert p.net_benefit_ms == -3.0


def test_single_request_has_no_later_savings():
    p = price_rewrite(MODEL, original_prefix_tokens=4000, compacted_prefix_tokens=1000, remaining_requests=1)
    assert p.later_savings_ms == 0.0 and p.break_even_requests is None


def test_price_rewrite_rejects_growing_rewrite_and_bad_inputs():
    with pytest.raises(ValueError):
        price_rewrite(MODEL, original_prefix_tokens=100, compacted_prefix_tokens=200, remaining_requests=1)
    with pytest.raises(ValueError):
        price_rewrite(MODEL, original_prefix_tokens=100, compacted_prefix_tokens=50, remaining_requests=-1)
    with pytest.raises(ValueError):
        price_rewrite(MODEL, original_prefix_tokens=100, compacted_prefix_tokens=50, remaining_requests=1,
                      summary_generation_ms=-1.0)


def test_no_hardcoded_sol_pi_cache_ratio():
    # Pricing must be driven by local coefficients only: scaling every coefficient scales every cost.
    p1 = price_rewrite(MODEL, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=6,
                       generated_tokens_per_request=64)
    scaled = LocalCostModel(**{k: getattr(MODEL, k) * 3 for k in MODEL.__dataclass_fields__})
    p3 = price_rewrite(scaled, original_prefix_tokens=4096, compacted_prefix_tokens=1024, remaining_requests=6,
                       generated_tokens_per_request=64)
    assert p3.net_benefit_ms == pytest.approx(3 * p1.net_benefit_ms)
    assert p3.break_even_requests == p1.break_even_requests


# ---- measured (protocol) pricing ----------------------------------------------------------------


def test_price_from_measurements_protocol_shape():
    retain = [100.0, 110.0, 120.0, 130.0]
    rewrite = [400.0, 90.0, 95.0, 100.0]
    m = price_from_measurements(retain, rewrite)
    assert m.overhead_ms == 300.0
    assert m.later_savings_ms == pytest.approx((20 + 25 + 30) / 3)
    assert m.total_delta_ms == pytest.approx(460 - 685)
    assert m.break_even_requests == 1 + math.ceil(300 / 25)


def test_price_from_measurements_nonpositive_savings_unresolved():
    m = price_from_measurements([100, 100, 100], [300, 101, 102])
    assert m.later_savings_ms < 0 and m.break_even_requests is None


def test_price_from_measurements_single_request():
    m = price_from_measurements([10.0], [30.0])
    assert m.later_savings_ms is None and m.break_even_requests is None and m.overhead_ms == 20.0


def test_price_from_measurements_negative_overhead_clamped():
    m = price_from_measurements([100, 100], [80, 90])
    assert m.overhead_ms == -20 and m.break_even_requests == 1


def test_price_from_measurements_validation():
    with pytest.raises(ValueError):
        price_from_measurements([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        price_from_measurements([], [])
    with pytest.raises(ValueError):
        price_from_measurements([1.0, -1.0], [1.0, 1.0])


# ---- trigger decision ---------------------------------------------------------------------------


_GOOD = dict(original_prefix_tokens=12000, compacted_prefix_tokens=1500, remaining_requests=40,
             generated_tokens_per_request=400, growth_tokens_per_request=64)


def test_fires_at_plan_boundary_when_break_even_positive():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **_GOOD)
    assert d.compact and d.reason == "local_break_even_positive"
    assert d.price is not None and d.price.net_benefit_ms > 0


def test_never_fires_off_plan_boundary_even_if_profitable():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=False, **_GOOD)
    assert not d.compact and d.reason == "not_plan_boundary" and d.price is None


def test_does_not_fire_when_too_few_remaining_turns():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **{**_GOOD, "remaining_requests": 1})
    assert not d.compact and d.reason in {"no_finite_break_even", "break_even_not_reached"}


def test_does_not_fire_when_summary_cost_dominates():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **_GOOD, summary_generation_ms=1e9)
    assert not d.compact and d.reason == "break_even_not_reached"


def test_does_not_fire_without_reduction():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **{**_GOOD, "compacted_prefix_tokens": 12000})
    assert not d.compact and d.reason == "no_reduction"


def test_does_not_fire_with_no_remaining_requests():
    d = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **{**_GOOD, "remaining_requests": 0})
    assert not d.compact and d.reason == "no_remaining_requests"


def test_no_finite_break_even_reason():
    flat = LocalCostModel(prefill_ms_per_token=1.0)
    d = decide_plan_boundary_compaction(flat, at_plan_boundary=True, **_GOOD)
    assert not d.compact and d.reason == "no_finite_break_even"


def test_min_net_benefit_margin():
    d0 = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **_GOOD)
    d1 = decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **_GOOD,
                                         min_net_benefit_ms=d0.price.net_benefit_ms + 1)
    assert d0.compact and not d1.compact
    with pytest.raises(ValueError):
        decide_plan_boundary_compaction(MODEL, at_plan_boundary=True, **_GOOD, min_net_benefit_ms=-1)


def test_exact_break_even_does_not_fire():
    m = LocalCostModel(prefill_ms_per_token=1.0, cached_ms_per_token=0.1)
    d = decide_plan_boundary_compaction(m, at_plan_boundary=True, original_prefix_tokens=2000,
                                        compacted_prefix_tokens=500, remaining_requests=3)
    assert d.price.net_benefit_ms == pytest.approx(0.0, abs=1e-9)
    assert not d.compact
    d4 = decide_plan_boundary_compaction(m, at_plan_boundary=True, original_prefix_tokens=2000,
                                         compacted_prefix_tokens=500, remaining_requests=4)
    assert d4.compact


# ---- step progress carried into the summary request ---------------------------------------------


STEPS = ["read spec", "implement module", "write tests", "run verification"]


def test_format_step_progress_marks():
    out = format_step_progress(STEPS, 2)
    assert "2/4 steps complete" in out
    assert "[x] 1. read spec" in out and "[x] 2. implement module" in out
    assert "[>] 3. write tests" in out and "[ ] 4. run verification" in out


def test_format_step_progress_all_and_none():
    assert "[x] 4." in format_step_progress(STEPS, 4) and ">" not in format_step_progress(STEPS, 4)
    assert "0/4" in format_step_progress(STEPS, 0) and "[>] 1." in format_step_progress(STEPS, 0)


def test_format_step_progress_validation():
    with pytest.raises(ValueError):
        format_step_progress(STEPS, 5)
    with pytest.raises(ValueError):
        format_step_progress(STEPS, -1)


def test_summary_request_includes_step_progress_and_history():
    req = build_summary_request("turn 1 ... turn 9", STEPS, 3)
    assert "3/4 steps complete" in req and "[>] 4. run verification" in req
    assert req.index("Plan progress") < req.index("--- HISTORY ---") < req.index("turn 1 ... turn 9")


def test_summary_request_custom_instruction():
    req = build_summary_request("h", STEPS, 1, instruction="CUSTOM")
    assert req.startswith("CUSTOM") and "1/4" in req


def test_summary_request_requires_steps():
    with pytest.raises(ValueError):
        build_summary_request("h", [], 0)
