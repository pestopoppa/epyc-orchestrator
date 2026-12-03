"""np x context/token-budget feasibility surface queries for router dispatch (TB-6-ROUTER).

``gpu_concurrency_admission`` freezes the measured ``(budget, np)`` operating points and
``np_ceiling(budget)`` buckets per GPU-resident model and runs a *stateful* admission
controller. This module is the *stateless* read side the router consults at dispatch
time: given a role/model, a requested ``max_tokens`` and the current slot occupancy it
answers "how many tokens may this request safely be granted, and how many concurrent
slots can the pool sustain at that budget?".

Feasibility of a request with budget ``B`` landing as slot ``n`` (``n = active_slots+1``):

1. ``n <= np_ceiling(B)`` (bandwidth-collapse concurrency ceiling, step function);
2. ``n`` is not a forbidden operating point (MoE ``np=2`` dip);
3. ``active_kv_tokens + B <= capacity_tokens`` where ``capacity_tokens`` is
   ``min(vram_cap_gib, bw_collapse_budget_gib) / kv_bytes_per_token``.

Throughput estimates are interpolated over the measured grid in ``log2`` space
(log2(np) within a budget bucket, then log2(budget) across buckets); queries outside
the measured hull are clamped to the nearest measured edge and flagged
``extrapolated=True`` rather than extrapolated.

Pure functions only; ``router_dispatch_budget`` is the flag-gated entry point and returns
``None`` when ``features().gpu_np_budget_admission`` is OFF (zero behavior change).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from src.routing.gpu_concurrency_admission import (
    GpuServingSurface,
    SurfacePoint,
    find_gpu_serving_surface,
    get_gpu_serving_surface,
    gpu_np_budget_admission_enabled,
)

_GIB_BYTES = 1024 * 1024 * 1024
DEFAULT_MIN_USEFUL_TOKENS = 256

REASON_OK = "ok"
REASON_CLAMPED_CEILING = "clamped_np_ceiling"
REASON_CLAMPED_CAPACITY = "clamped_kv_capacity"
REASON_FORBIDDEN_NP = "forbidden_np"
REASON_NP_CEILING_EXCEEDED = "np_ceiling_exceeded"
REASON_CAPACITY_EXHAUSTED = "kv_capacity_exhausted"


@dataclass(frozen=True)
class ThroughputEstimate:
    """Interpolated throughput at an ``(np, budget)`` point."""

    np: int
    budget_tokens: int
    agg_tps: float
    per_req_tps: float
    extrapolated: bool


@dataclass(frozen=True)
class DispatchBudget:
    """Router-facing answer for one dispatch query."""

    model_id: str
    role: str
    feasible: bool
    requested_max_tokens: int
    safe_max_tokens: int
    slot_budget: int
    target_np: int
    np_ceiling: int
    capacity_tokens: int
    remaining_kv_tokens: int
    clamped: bool
    reason: str
    cpu_fallback_role: str
    estimate: ThroughputEstimate | None


# --------------------------------------------------------------------------- helpers


def kv_capacity_tokens(surface: GpuServingSurface) -> int:
    """Total KV tokens admissible before hitting the tighter of the VRAM / BW-collapse caps."""
    cap_gib = min(float(surface.vram_cap_gib), float(surface.bw_collapse_budget_gib))
    return int(cap_gib * _GIB_BYTES) // int(surface.kv_bytes_per_token)


def max_budget_for_np(surface: GpuServingSurface, np_slots: int) -> int | None:
    """Largest budget whose ``np_ceiling`` still admits ``np_slots`` concurrent slots.

    Scans ceiling buckets in ascending order and stops at the first bucket that no longer
    admits ``np_slots``. Returns ``None`` when every bucket (and hence the open tail beyond
    the last bucket) admits it, ``0`` when even the smallest bucket does not.
    """
    n = int(np_slots)
    if n <= 0:
        raise ValueError(f"np_slots must be > 0, got {n}")
    best = 0
    for bucket, ceiling in surface.np_ceiling_by_budget.items():
        if ceiling < n:
            return best
        best = bucket
    return None


def _lerp_log2(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x0 == x1:
        return y0
    t = (math.log2(x) - math.log2(x0)) / (math.log2(x1) - math.log2(x0))
    return y0 + t * (y1 - y0)


def _interp_over_np(points: list[SurfacePoint], np_slots: int) -> tuple[float, float, bool]:
    pts = sorted(points, key=lambda sp: sp.np)
    if np_slots <= pts[0].np:
        p = pts[0]
        return p.agg_tps, p.per_req_tps, np_slots < p.np
    if np_slots >= pts[-1].np:
        p = pts[-1]
        return p.agg_tps, p.per_req_tps, np_slots > p.np
    for lo, hi in zip(pts, pts[1:]):
        if lo.np <= np_slots <= hi.np:
            agg = _lerp_log2(np_slots, lo.np, hi.np, lo.agg_tps, hi.agg_tps)
            return agg, agg / np_slots, False
    raise AssertionError("unreachable")  # pragma: no cover


def interpolate_throughput(
    surface: GpuServingSurface, np_slots: int, budget_tokens: int
) -> ThroughputEstimate:
    """Estimate aggregate / per-request t/s at ``(np, budget)`` from the measured grid."""
    n = int(np_slots)
    b = int(budget_tokens)
    if n <= 0:
        raise ValueError(f"np_slots must be > 0, got {n}")
    if b <= 0:
        raise ValueError(f"budget_tokens must be > 0, got {b}")

    by_bucket: dict[int, list[SurfacePoint]] = {}
    for sp in surface.surface_points:
        by_bucket.setdefault(int(sp.budget_tokens), []).append(sp)
    buckets = sorted(by_bucket)

    def at(bucket: int) -> tuple[float, float, bool]:
        return _interp_over_np(by_bucket[bucket], n)

    if b <= buckets[0] or b >= buckets[-1]:
        edge = buckets[0] if b <= buckets[0] else buckets[-1]
        agg, per, extr = at(edge)
        return ThroughputEstimate(n, b, agg, per, extr or b != edge)

    lo = max(k for k in buckets if k <= b)
    hi = min(k for k in buckets if k >= b)
    agg_lo, _, ex_lo = at(lo)
    agg_hi, _, ex_hi = at(hi)
    agg = _lerp_log2(b, lo, hi, agg_lo, agg_hi) if lo != hi else agg_lo
    return ThroughputEstimate(n, b, agg, agg / n, ex_lo or ex_hi)


def max_slots_for_budget(
    surface: GpuServingSurface, budget_tokens: int, *, active_kv_tokens: int = 0
) -> int:
    """Max concurrent slots at a uniform per-slot budget, honoring ceiling, KV cap, forbidden np.

    ``active_kv_tokens`` is KV already reserved by in-flight requests (counted against the
    capacity, not against the slot count).
    """
    b = int(budget_tokens)
    if b <= 0:
        raise ValueError(f"budget_tokens must be > 0, got {b}")
    free = kv_capacity_tokens(surface) - max(0, int(active_kv_tokens))
    if free < b:
        return 0
    n = min(surface.np_ceiling(b), free // b)
    forbidden = set(surface.forbidden_nps)
    while n > 0 and n in forbidden:
        n -= 1
    return n


# --------------------------------------------------------------------------- dispatch query


def query_dispatch_budget(
    model_or_role: str,
    requested_max_tokens: int,
    *,
    active_slots: int = 0,
    active_kv_tokens: int = 0,
    min_useful_tokens: int = DEFAULT_MIN_USEFUL_TOKENS,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> DispatchBudget:
    """Compute the safe ``max_tokens`` and slot budget for dispatching one request.

    Raises ``KeyError`` for unknown models/roles and ``ValueError`` for invalid inputs.
    The request is ``feasible`` iff it can be granted at least ``min_useful_tokens``
    tokens without violating the ceiling, forbidden-np, or KV-capacity constraints.
    """
    requested = int(requested_max_tokens)
    slots = int(active_slots)
    active_kv = int(active_kv_tokens)
    floor = int(min_useful_tokens)
    if requested <= 0:
        raise ValueError(f"requested_max_tokens must be > 0, got {requested}")
    if slots < 0 or active_kv < 0:
        raise ValueError("active_slots and active_kv_tokens must be >= 0")
    if floor <= 0:
        raise ValueError(f"min_useful_tokens must be > 0, got {floor}")

    surface = get_gpu_serving_surface(model_or_role, catalog=catalog)
    capacity = kv_capacity_tokens(surface)
    remaining = max(0, capacity - active_kv)
    target_np = slots + 1

    def result(*, feasible: bool, safe: int, reason: str, clamped: bool) -> DispatchBudget:
        eff_budget = safe if safe > 0 else requested
        slot_budget = max_slots_for_budget(surface, eff_budget, active_kv_tokens=0)
        estimate = interpolate_throughput(surface, target_np, eff_budget) if feasible else None
        return DispatchBudget(
            model_id=surface.model_id,
            role=surface.role,
            feasible=feasible,
            requested_max_tokens=requested,
            safe_max_tokens=safe,
            slot_budget=slot_budget,
            target_np=target_np,
            np_ceiling=surface.np_ceiling(eff_budget),
            capacity_tokens=capacity,
            remaining_kv_tokens=remaining,
            clamped=clamped,
            reason=reason,
            cpu_fallback_role=surface.cpu_fallback_role,
            estimate=estimate,
        )

    if target_np in set(surface.forbidden_nps):
        return result(feasible=False, safe=0, reason=REASON_FORBIDDEN_NP, clamped=False)

    ceiling_limit = max_budget_for_np(surface, target_np)
    safe = requested
    reason = REASON_OK
    if ceiling_limit is not None and safe > ceiling_limit:
        safe = ceiling_limit
        reason = REASON_CLAMPED_CEILING
    if safe > remaining:
        safe = remaining
        reason = REASON_CLAMPED_CAPACITY

    if safe < floor:
        fail = (
            REASON_NP_CEILING_EXCEEDED
            if ceiling_limit is not None and ceiling_limit < floor
            else REASON_CAPACITY_EXHAUSTED
        )
        return result(feasible=False, safe=0, reason=fail, clamped=False)
    return result(feasible=True, safe=safe, reason=reason, clamped=safe < requested)


def router_dispatch_budget(
    model_or_role: str,
    requested_max_tokens: int,
    *,
    active_slots: int = 0,
    active_kv_tokens: int = 0,
    min_useful_tokens: int = DEFAULT_MIN_USEFUL_TOKENS,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> DispatchBudget | None:
    """Flag-gated router hook.

    Returns ``None`` (caller keeps its own ``max_tokens``) when the
    ``gpu_np_budget_admission`` flag is OFF or the target is not a GPU-surfaced model.
    """
    if not gpu_np_budget_admission_enabled():
        return None
    if find_gpu_serving_surface(model_or_role, catalog=catalog) is None:
        return None
    return query_dispatch_budget(
        model_or_role,
        requested_max_tokens,
        active_slots=active_slots,
        active_kv_tokens=active_kv_tokens,
        min_useful_tokens=min_useful_tokens,
        catalog=catalog,
    )


__all__ = [
    "DEFAULT_MIN_USEFUL_TOKENS",
    "REASON_CAPACITY_EXHAUSTED",
    "REASON_CLAMPED_CAPACITY",
    "REASON_CLAMPED_CEILING",
    "REASON_FORBIDDEN_NP",
    "REASON_NP_CEILING_EXCEEDED",
    "REASON_OK",
    "DispatchBudget",
    "ThroughputEstimate",
    "interpolate_throughput",
    "kv_capacity_tokens",
    "max_budget_for_np",
    "max_slots_for_budget",
    "query_dispatch_budget",
    "router_dispatch_budget",
]
