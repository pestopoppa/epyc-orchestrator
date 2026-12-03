"""Unit tests for TB-6-ROUTER np x budget surface router queries."""

from __future__ import annotations

import dataclasses

import pytest

import src.routing.np_budget_surface as nbs
from src.routing.gpu_concurrency_admission import GpuServingSurface, SurfacePoint
from src.routing.np_budget_surface import (
    REASON_CAPACITY_EXHAUSTED,
    REASON_CLAMPED_CAPACITY,
    REASON_CLAMPED_CEILING,
    REASON_FORBIDDEN_NP,
    REASON_NP_CEILING_EXCEEDED,
    REASON_OK,
    interpolate_throughput,
    kv_capacity_tokens,
    max_budget_for_np,
    max_slots_for_budget,
    query_dispatch_budget,
    router_dispatch_budget,
)

# kv 1024 B/tok, cap = min(1.0, 0.5) GiB -> 524288 tokens
CAPACITY = 524288


def _dense() -> GpuServingSurface:
    return GpuServingSurface(
        model_id="Dense-Test",
        role="dense_role",
        port=9001,
        is_moe=False,
        kv_bytes_per_token=1024,
        vram_cap_gib=1.0,
        bw_collapse_budget_gib=0.5,
        np_ceiling_by_budget={2048: 8, 8192: 4, 16384: 1},
        surface_points=(
            SurfacePoint(2048, 1, 10.0, 10.0),
            SurfacePoint(2048, 4, 32.0, 8.0),
            SurfacePoint(2048, 8, 48.0, 6.0),
            SurfacePoint(8192, 1, 8.0, 8.0),
            SurfacePoint(8192, 4, 24.0, 6.0),
        ),
        cpu_fallback_role="dense_cpu",
        aliases=("dense_alias",),
    )


def _moe() -> GpuServingSurface:
    return GpuServingSurface(
        model_id="Moe-Test",
        role="moe_role",
        port=9002,
        is_moe=True,
        kv_bytes_per_token=1024,
        vram_cap_gib=0.5,
        bw_collapse_budget_gib=1.0,
        np_ceiling_by_budget={2048: 8, 8192: 2},
        surface_points=(SurfacePoint(2048, 1, 10.0, 10.0), SurfacePoint(2048, 4, 30.0, 7.5)),
        forbidden_nps=(2,),
        cpu_fallback_role="moe_cpu",
    )


@pytest.fixture
def catalog() -> dict[str, GpuServingSurface]:
    return {"dense": _dense(), "moe": _moe()}


# --------------------------------------------------------------------------- capacity / ceiling


def test_kv_capacity_uses_tighter_cap() -> None:
    assert kv_capacity_tokens(_dense()) == CAPACITY  # bw cap tighter
    assert kv_capacity_tokens(_moe()) == CAPACITY  # vram cap tighter


@pytest.mark.parametrize(
    ("np_slots", "expected"), [(1, None), (4, 8192), (5, 2048), (8, 2048), (9, 0)]
)
def test_max_budget_for_np(np_slots: int, expected: int | None) -> None:
    assert max_budget_for_np(_dense(), np_slots) == expected


def test_max_budget_for_np_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        max_budget_for_np(_dense(), 0)


def test_max_slots_for_budget_ceiling_bound() -> None:
    assert max_slots_for_budget(_dense(), 1024) == 8
    assert max_slots_for_budget(_dense(), 4096) == 4
    assert max_slots_for_budget(_dense(), 65536) == 1


def test_max_slots_for_budget_capacity_bound() -> None:
    # Free = 3 * 2048 tokens -> only 3 slots fit despite ceiling 8.
    assert max_slots_for_budget(_dense(), 2048, active_kv_tokens=CAPACITY - 3 * 2048) == 3
    assert max_slots_for_budget(_dense(), 2048, active_kv_tokens=CAPACITY - 100) == 0


def test_max_slots_for_budget_skips_forbidden_np() -> None:
    assert max_slots_for_budget(_moe(), 8192) == 1  # ceiling 2 is forbidden -> 1


def test_max_slots_for_budget_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        max_slots_for_budget(_dense(), 0)


# --------------------------------------------------------------------------- interpolation


def test_interpolate_exact_point_not_extrapolated() -> None:
    est = interpolate_throughput(_dense(), 4, 2048)
    assert (est.agg_tps, est.per_req_tps, est.extrapolated) == (32.0, 8.0, False)


def test_interpolate_log2_over_np() -> None:
    est = interpolate_throughput(_dense(), 2, 2048)  # midway np1..np4 in log2
    assert est.agg_tps == pytest.approx(21.0)
    assert est.per_req_tps == pytest.approx(10.5)
    assert not est.extrapolated


def test_interpolate_log2_over_budget() -> None:
    est = interpolate_throughput(_dense(), 1, 4096)  # midway 2k..8k in log2
    assert est.agg_tps == pytest.approx(9.0)
    assert not est.extrapolated


def test_interpolate_clamps_np_beyond_hull() -> None:
    est = interpolate_throughput(_dense(), 16, 2048)
    assert est.agg_tps == 48.0 and est.extrapolated
    est2 = interpolate_throughput(_dense(), 8, 8192)  # 8k bucket only measured to np4
    assert est2.agg_tps == 24.0 and est2.extrapolated


@pytest.mark.parametrize(("budget", "agg"), [(1024, 10.0), (100000, 8.0)])
def test_interpolate_clamps_budget_beyond_hull(budget: int, agg: float) -> None:
    est = interpolate_throughput(_dense(), 1, budget)
    assert est.agg_tps == agg and est.extrapolated


@pytest.mark.parametrize(("np_slots", "budget"), [(0, 2048), (1, 0)])
def test_interpolate_rejects_nonpositive(np_slots: int, budget: int) -> None:
    with pytest.raises(ValueError):
        interpolate_throughput(_dense(), np_slots, budget)


# --------------------------------------------------------------------------- dispatch query


def test_query_ok_unclamped(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense_role", 4096, catalog=catalog)
    assert d.feasible and d.reason == REASON_OK and not d.clamped
    assert d.safe_max_tokens == 4096
    assert d.slot_budget == 4 and d.np_ceiling == 4 and d.target_np == 1
    assert d.capacity_tokens == CAPACITY and d.remaining_kv_tokens == CAPACITY
    assert d.estimate is not None and d.estimate.agg_tps == pytest.approx(9.0)
    assert d.model_id == "Dense-Test" and d.cpu_fallback_role == "dense_cpu"


def test_query_resolves_alias_and_port(catalog: dict[str, GpuServingSurface]) -> None:
    assert query_dispatch_budget("dense_alias", 1024, catalog=catalog).role == "dense_role"
    assert query_dispatch_budget(":9001", 1024, catalog=catalog).role == "dense_role"


def test_query_clamps_to_np_ceiling(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 20000, active_slots=3, catalog=catalog)
    assert d.feasible and d.clamped and d.reason == REASON_CLAMPED_CEILING
    assert d.safe_max_tokens == 8192 and d.target_np == 4 and d.np_ceiling == 4


def test_query_single_slot_unbounded_by_ceiling(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 100000, catalog=catalog)
    assert d.feasible and not d.clamped and d.safe_max_tokens == 100000
    assert d.slot_budget == 1


def test_query_np_ceiling_exceeded(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 1024, active_slots=8, catalog=catalog)
    assert not d.feasible and d.reason == REASON_NP_CEILING_EXCEEDED
    assert d.safe_max_tokens == 0 and d.estimate is None


def test_query_clamps_to_capacity(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 4096, active_kv_tokens=CAPACITY - 1000, catalog=catalog)
    assert d.feasible and d.clamped and d.reason == REASON_CLAMPED_CAPACITY
    assert d.safe_max_tokens == 1000 and d.remaining_kv_tokens == 1000


def test_query_capacity_exhausted(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 4096, active_kv_tokens=CAPACITY + 5, catalog=catalog)
    assert not d.feasible and d.reason == REASON_CAPACITY_EXHAUSTED
    assert d.remaining_kv_tokens == 0


def test_query_min_useful_tokens_threshold(catalog: dict[str, GpuServingSurface]) -> None:
    kv = CAPACITY - 300
    assert query_dispatch_budget("dense", 4096, active_kv_tokens=kv, catalog=catalog).feasible
    d = query_dispatch_budget(
        "dense", 4096, active_kv_tokens=kv, min_useful_tokens=512, catalog=catalog
    )
    assert not d.feasible and d.reason == REASON_CAPACITY_EXHAUSTED


def test_query_forbidden_moe_np2(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("moe_role", 1024, active_slots=1, catalog=catalog)
    assert not d.feasible and d.reason == REASON_FORBIDDEN_NP and d.target_np == 2
    assert d.cpu_fallback_role == "moe_cpu"
    assert query_dispatch_budget("moe_role", 1024, active_slots=2, catalog=catalog).feasible


def test_query_unknown_raises(catalog: dict[str, GpuServingSurface]) -> None:
    with pytest.raises(KeyError):
        query_dispatch_budget("nope", 1024, catalog=catalog)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"requested_max_tokens": 0},
        {"requested_max_tokens": 10, "active_slots": -1},
        {"requested_max_tokens": 10, "active_kv_tokens": -1},
        {"requested_max_tokens": 10, "min_useful_tokens": 0},
    ],
)
def test_query_validation(catalog: dict[str, GpuServingSurface], kwargs: dict) -> None:
    with pytest.raises(ValueError):
        query_dispatch_budget("dense", catalog=catalog, **kwargs)


def test_dispatch_budget_is_frozen(catalog: dict[str, GpuServingSurface]) -> None:
    d = query_dispatch_budget("dense", 1024, catalog=catalog)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.safe_max_tokens = 1  # type: ignore[misc]


# --------------------------------------------------------------------------- flag-gated hook


def test_router_hook_disabled_returns_none(monkeypatch, catalog) -> None:
    monkeypatch.setattr(nbs, "gpu_np_budget_admission_enabled", lambda: False)
    assert router_dispatch_budget("dense", 1024, catalog=catalog) is None


def test_router_hook_enabled(monkeypatch, catalog) -> None:
    monkeypatch.setattr(nbs, "gpu_np_budget_admission_enabled", lambda: True)
    assert router_dispatch_budget("not_gpu_role", 1024, catalog=catalog) is None
    d = router_dispatch_budget("dense", 20000, active_slots=3, catalog=catalog)
    assert d is not None and d.safe_max_tokens == 8192


# --------------------------------------------------------------------------- default catalog smoke


def test_default_catalog_architect_critic() -> None:
    d = query_dispatch_budget(":8083", 32768, active_slots=1)
    # np2 is only admitted up to the 16k bucket on the dense 27B surface.
    assert d.feasible and d.reason == REASON_CLAMPED_CEILING and d.safe_max_tokens == 16384
    assert d.capacity_tokens == int(4.25 * 1024**3) // 34816
    single = query_dispatch_budget("architect_critic", 32768)
    assert single.feasible and single.safe_max_tokens == 32768 and single.slot_budget == 1


def test_default_catalog_frontdoor_mi210_forbids_np2() -> None:
    d = query_dispatch_budget("frontdoor_mi210_vram", 1024, active_slots=1)
    assert not d.feasible and d.reason == REASON_FORBIDDEN_NP
