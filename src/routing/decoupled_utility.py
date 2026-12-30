"""Capability/cost-decoupled expected utility + Dyserve-style load-regime profiles (RTG-DECOUPLED-UTILITY-1).

U(m|x,s) = p_success - lam*latency_ms - p_escalation*escalation_penalty_ms*lam.
Capability beliefs are hardware-independent; latency comes from live hardware cost.
Default off (``features().decoupled_cost_utility``); no HTTP is ever performed here.
"""

from __future__ import annotations

import json
import math
import time
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import urlparse

from src.routing.cache_affinity import SlotPrefixSnapshot

__all__ = [
    "DEFAULT_LOAD_REGIME_PROFILES", "DEFAULT_ROLE_SPEED_PROFILES", "CapabilityEstimate", "DualLambdaController",
    "HardwareCostModel", "LatencyBreakdown", "LoadRegime", "LoadRegimeClassifier",
    "LoadRegimeProfile", "RegimeSwitchDecision", "RoleSpeedProfile", "UtilityScore", "classify_load_regime",
    "compute_expected_utility", "decoupled_cost_utility_enabled", "get_regime_profile",
    "kv_occupancy_ratio", "rank_roles_by_utility", "rebind_undispatched_nodes",
    "remaining_deadline_budget_pressure", "select_aragog_role",
    "RoleTierLatencyCell", "RoleTierLatencyDB", "evaluate_latency_db_mae",
    "ENV_R2ROUTER_PCHIP", "PCHIP_COMPLIANT_ROLE_EFFORTS", "BudgetQualityCurve",
    "pchip_effort_compliant", "r2router_pchip_enabled", "rank_role_budget_pairs",
]

ENV_R2ROUTER_PCHIP = "ORCHESTRATOR_R2ROUTER_PCHIP"

# Empirically verified >=75% length-compliant (role, effort) pairs on v14.2.3/v14.2.2
# (EIR@97fa382a6: data/r2router_length_compliance_20261230/receipt.json).
# Explicitly excludes frontdoor:medium (66/66 template HTTP error), coder_escalation:low/medium
# (62.7%/51.5%), and architect_general:low (56.0%, -22.6pp quality drop).
PCHIP_COMPLIANT_ROLE_EFFORTS: Mapping[str, frozenset[str]] = {
    "worker_fast": frozenset({"off"}),
    "frontdoor": frozenset({"off", "low"}),
    "coder_escalation": frozenset({"off"}),
    "architect_general": frozenset({"off"}),
}


def pchip_effort_compliant(
    role: str,
    effort: str | None = None,
    allowlist: Mapping[str, frozenset[str]] | None = None,
) -> bool:
    """Return True iff (role, effort) is empirically certified >=75% budget-compliant."""
    eff = "off" if effort is None else str(effort).strip().lower()
    allowed = (PCHIP_COMPLIANT_ROLE_EFFORTS if allowlist is None else allowlist).get(role)
    return bool(allowed and eff in allowed)


def r2router_pchip_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Default-off flag for joint (role, output-budget) ranking via PCHIP curves."""
    import os

    raw = (env if env is not None else os.environ).get(ENV_R2ROUTER_PCHIP, "")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}

_TIERS = ("gpu0", "gpu1", "cpu", "other")
_PORT_TIER = {8070: "gpu0", 8102: "gpu0", 8083: "gpu1", 8074: "cpu"}
_ROLE_PORT = {
    "frontdoor": 8070,
    "worker_fast": 8102,
    "coder_escalation": 8083,
    "architect_critic": 8083,
    "architect_general": 8074,
}


def decoupled_cost_utility_enabled() -> bool:
    try:
        from src.features import features as _f

        return bool(_f().decoupled_cost_utility)
    except Exception:  # noqa: BLE001 - fail closed
        return False


def _clamp01(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(f) else min(1.0, max(0.0, f))


@dataclass(frozen=True)
class RoleSpeedProfile:
    role: str
    prefill_tps: float
    decode_tps: float
    base_overhead_ms: float = 0.0
    kvpcspl2_reload_speedup: float = 12.77
    total_slots: int = 1
    hardware_tier: str = "other"

    def __post_init__(self) -> None:
        if not self.prefill_tps > 0 or not self.decode_tps > 0:
            raise ValueError("prefill_tps and decode_tps must be > 0")
        if not self.base_overhead_ms >= 0:
            raise ValueError("base_overhead_ms must be >= 0")
        if not self.kvpcspl2_reload_speedup >= 1.0:
            raise ValueError("kvpcspl2_reload_speedup must be >= 1.0")
        if int(self.total_slots) < 1:
            raise ValueError("total_slots must be >= 1")
        if self.hardware_tier not in _TIERS:
            raise ValueError(f"hardware_tier must be one of {_TIERS}")


DEFAULT_ROLE_SPEED_PROFILES: Mapping[str, RoleSpeedProfile] = {
    # Real EPYC 9655 + dual MI210 (v14.2.2/v14.2.3) steady-state priors (overridden by live_lineup.json).
    "worker_fast": RoleSpeedProfile("worker_fast", 3000.0, 436.0, 25.0, 12.77, 16, "gpu0"),
    "frontdoor": RoleSpeedProfile("frontdoor", 2200.0, 280.0, 40.0, 12.77, 4, "gpu0"),
    "coder_escalation": RoleSpeedProfile("coder_escalation", 1600.0, 194.6, 50.0, 12.77, 4, "gpu1"),
    "architect_critic": RoleSpeedProfile("architect_critic", 1600.0, 194.6, 50.0, 12.77, 4, "gpu1"),
    "architect_general": RoleSpeedProfile("architect_general", 160.0, 15.4, 80.0, 4.57, 4, "cpu"),
}


@dataclass(frozen=True)
class BudgetQualityCurve:
    """Fritsch-Carlson monotone cubic Hermite (PCHIP) quality-vs-output-budget curve."""

    budgets: tuple[int, ...]
    qualities: tuple[float, ...]

    def __post_init__(self) -> None:
        b = tuple(int(x) for x in self.budgets)
        q = tuple(float(x) for x in self.qualities)
        if len(b) < 2 or len(b) != len(q):
            raise ValueError("need >=2 budgets with matching qualities")
        if b[0] <= 0 or any(b[i] >= b[i + 1] for i in range(len(b) - 1)):
            raise ValueError("budgets must be positive and strictly increasing")
        if any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in q):
            raise ValueError("qualities must be finite in [0, 1]")
        object.__setattr__(self, "budgets", b)
        object.__setattr__(self, "qualities", q)

    def _slopes(self) -> list[float]:
        x, y = self.budgets, self.qualities
        n = len(x)
        h = [x[i + 1] - x[i] for i in range(n - 1)]
        d = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
        if n == 2:
            return [d[0], d[0]]
        m = [0.0] * n
        for i in range(1, n - 1):
            if d[i - 1] * d[i] > 0:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

        def _end(h0: float, h1: float, d0: float, d1: float) -> float:
            v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if v * d0 <= 0:
                return 0.0
            if d0 * d1 <= 0 and abs(v) > 3 * abs(d0):
                return 3 * d0
            return v

        m[0] = _end(h[0], h[1], d[0], d[1])
        m[-1] = _end(h[-1], h[-2], d[-1], d[-2])
        return m

    def evaluate(self, budget: float) -> float:
        x, y = self.budgets, self.qualities
        t = float(budget)
        if math.isnan(t) or t <= x[0]:
            return _clamp01(y[0])
        if t >= x[-1]:
            return _clamp01(y[-1])
        i = bisect_left(x, t)
        if x[i] == t:
            return _clamp01(y[i])
        i -= 1
        m = self._slopes()
        h = x[i + 1] - x[i]
        s = (t - x[i]) / h
        h00 = (1 + 2 * s) * (1 - s) ** 2
        h10 = s * (1 - s) ** 2
        h01 = s * s * (3 - 2 * s)
        h11 = s * s * (s - 1)
        v = h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]
        return _clamp01(v)

    @classmethod
    def from_probe_cells(
        cls, cells: Iterable[Mapping[str, Any]], anchors: Sequence[int] = (50, 100, 200, 500, 1000, 2000),
    ) -> BudgetQualityCurve:
        """Build a curve from probe cells ({budget, mean_quality[, n]}); missing 2000 anchor
        is extrapolated conservatively as the quality at the largest measured budget."""
        acc: dict[int, list[tuple[float, float]]] = {}
        for c in cells:
            q = c.get("mean_quality", c.get("quality"))
            if q is None:
                continue
            acc.setdefault(int(c["budget"]), []).append((float(q), max(1.0, float(c.get("n", 1)))))
        pts = {b: sum(q * w for q, w in v) / sum(w for _, w in v) for b, v in acc.items()}
        if not pts:
            raise ValueError("no usable probe cells")
        top = max(pts)
        for a in anchors:
            if a not in pts and a > top:
                pts[a] = pts[top]
        bs = sorted(b for b in pts if b in set(anchors) or b in acc)
        return cls(tuple(bs), tuple(_clamp01(pts[b]) for b in bs))


@dataclass(frozen=True)
class CapabilityEstimate:
    p_success: float
    expected_output_tokens: float = 0.0
    p_escalation: float = 0.0
    expected_tool_ms: float = 0.0
    budget_quality_curve: BudgetQualityCurve | None = None
    certified_efforts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "p_success", _clamp01(self.p_success))
        object.__setattr__(self, "p_escalation", _clamp01(self.p_escalation))
        object.__setattr__(self, "expected_output_tokens", max(0.0, float(self.expected_output_tokens)))
        object.__setattr__(self, "expected_tool_ms", max(0.0, float(self.expected_tool_ms)))


@dataclass(frozen=True)
class LatencyBreakdown:
    role: str
    cold_prefill_tokens: int
    warm_prefix_tokens: int
    prefill_ms: float
    decode_ms: float
    queue_wait_ms: float
    tool_ms: float
    overhead_ms: float
    total_latency_ms: float
    busy_slots: int
    total_slots: int


def _snap_matches(profile: RoleSpeedProfile, snap: SlotPrefixSnapshot) -> bool:
    try:
        port = urlparse(snap.server_url).port
    except ValueError:
        return False
    expected_port = _ROLE_PORT.get(profile.role)
    if expected_port is not None and port is not None:
        return port == expected_port
    return _PORT_TIER.get(port or -1, "other") == profile.hardware_tier


@dataclass(frozen=True)
class RoleTierLatencyCell:
    """Phase latencies in milliseconds at the database's reference token counts."""

    role: str
    tier: str
    concurrency: int
    prefill_p50_ms: float
    decode_p50_ms: float
    prefill_p95_ms: float | None = None
    decode_p95_ms: float | None = None

    def __post_init__(self) -> None:
        if not self.role or self.tier not in _TIERS:
            raise ValueError("expected a role and known hardware tier")
        if type(self.concurrency) is not int or not 1 <= self.concurrency <= 8:
            raise ValueError("concurrency must be an integer from 1 to 8")
        for median, tail in (
            (self.prefill_p50_ms, self.prefill_p95_ms),
            (self.decode_p50_ms, self.decode_p95_ms),
        ):
            if not math.isfinite(median) or median < 0:
                raise ValueError("P50 latency must be finite and nonnegative")
            if tail is not None and (not math.isfinite(tail) or tail < median):
                raise ValueError("P95 latency must be finite and at least P50")
        if (self.prefill_p95_ms is None) != (self.decode_p95_ms is None):
            raise ValueError("P95 must be supplied for both phases or neither")

    def phases(self) -> tuple[float, float]:
        if self.prefill_p95_ms is not None and self.decode_p95_ms is not None:
            return self.prefill_p95_ms, self.decode_p95_ms
        return self.prefill_p50_ms, self.decode_p50_ms


class RoleTierLatencyDB:
    """Versioned measurements with interpolation between observed depths and no extrapolation."""

    def __init__(
        self,
        cells: Iterable[RoleTierLatencyCell],
        *,
        reference_prompt_tokens: int,
        reference_decode_tokens: int,
    ) -> None:
        for count in (reference_prompt_tokens, reference_decode_tokens):
            if type(count) is not int or count <= 0:
                raise ValueError("reference token counts must be positive integers")
        self.reference_prompt_tokens = reference_prompt_tokens
        self.reference_decode_tokens = reference_decode_tokens
        self._cells: dict[tuple[str, str, int], RoleTierLatencyCell] = {}
        self._depths: dict[tuple[str, str], list[int]] = {}
        for cell in sorted(cells, key=lambda cell: cell.concurrency):
            key = (cell.role, cell.tier, cell.concurrency)
            if key in self._cells:
                raise ValueError(f"duplicate latency cell {key!r}")
            depths = self._depths.setdefault((cell.role, cell.tier), [])
            if depths:
                previous = self._cells[cell.role, cell.tier, depths[-1]]
                if any(
                    a > b
                    for a, b in zip(
                        (previous.prefill_p50_ms, previous.decode_p50_ms, *previous.phases()),
                        (cell.prefill_p50_ms, cell.decode_p50_ms, *cell.phases()),
                        strict=True,
                    )
                ):
                    raise ValueError(f"latency must be monotonic at {key!r}")
            self._cells[key] = cell
            depths.append(cell.concurrency)

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": 1,
                "reference_prompt_tokens": self.reference_prompt_tokens,
                "reference_decode_tokens": self.reference_decode_tokens,
                "cells": [asdict(cell) for cell in self._cells.values()],
            },
            allow_nan=False,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> RoleTierLatencyDB:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("unsupported role-tier latency database version")
        return cls(
            (RoleTierLatencyCell(**cell) for cell in data["cells"]),
            reference_prompt_tokens=data["reference_prompt_tokens"],
            reference_decode_tokens=data["reference_decode_tokens"],
        )

    def interpolate(
        self, role: str, tier: str, concurrency: float,
    ) -> tuple[float, float] | None:
        """Return prefill and decode at reference scale, preferring P95 over P50."""
        if not 1 <= concurrency <= 8:
            return None
        depths = self._depths.get((role, tier), [])
        idx = bisect_left(depths, concurrency)
        if idx < len(depths) and depths[idx] == concurrency:
            return self._cells[role, tier, depths[idx]].phases()
        if idx == 0 or idx == len(depths):
            return None
        low, high = depths[idx - 1], depths[idx]
        fraction = (concurrency - low) / (high - low)
        low_prefill, low_decode = self._cells[role, tier, low].phases()
        high_prefill, high_decode = self._cells[role, tier, high].phases()
        return (
            low_prefill + fraction * (high_prefill - low_prefill),
            low_decode + fraction * (high_decode - low_decode),
        )


class HardwareCostModel:
    def __init__(
        self, profiles: Mapping[str, RoleSpeedProfile] | None = None,
        latency_db: RoleTierLatencyDB | None = None,
    ) -> None:
        self.latency_db = latency_db
        self.profiles: dict[str, RoleSpeedProfile] = dict(profiles or DEFAULT_ROLE_SPEED_PROFILES)

    @classmethod
    def from_live_lineup(cls, lineup_or_path: Mapping[str, Any] | str | Path | None) -> HardwareCostModel:
        profiles = dict(DEFAULT_ROLE_SPEED_PROFILES)
        data: Any = lineup_or_path
        if isinstance(lineup_or_path, (str, Path)):
            try:
                data = json.loads(Path(lineup_or_path).read_text())
            except Exception:  # noqa: BLE001 - fall back to priors
                data = None
        roles = data.get("roles") if isinstance(data, Mapping) else None
        if isinstance(roles, Mapping):
            for name, info in roles.items():
                tps = info.get("live_decode_tps") if isinstance(info, Mapping) else None
                try:
                    tps_f = float(tps)
                except (TypeError, ValueError):
                    continue
                if name in profiles and math.isfinite(tps_f) and tps_f > 0:
                    profiles[name] = replace(profiles[name], decode_tps=tps_f)
        return cls(profiles)

    def with_role(self, role: str, **changes: Any) -> HardwareCostModel:
        p = dict(self.profiles)
        p[role] = replace(p[role], **changes)
        return HardwareCostModel(p, latency_db=self.latency_db)

    def _profile(self, role: str) -> RoleSpeedProfile:
        p = self.profiles.get(role)
        if p is None:
            raise KeyError(f"no speed profile for role {role!r}")
        return p

    def expected_latency_ms(
        self, role: str, prompt_tokens: int, expected_output_tokens: float, *,
        slot_snapshot: SlotPrefixSnapshot | None = None,
        slot_snapshots: Sequence[SlotPrefixSnapshot] | None = None,
        prefix_hit_tokens: int = 0, expected_tool_ms: float = 0.0,
        latency_db: RoleTierLatencyDB | None = None,
    ) -> LatencyBreakdown:
        p = self._profile(role)
        prompt = max(0, int(prompt_tokens))
        snaps = list(slot_snapshots or [])
        if slot_snapshot is not None:
            snaps.append(slot_snapshot)
        snaps = [s for s in snaps if _snap_matches(p, s)] if slot_snapshots else snaps
        warm = max(0, int(prefix_hit_tokens))
        if warm == 0 and snaps:
            warm = max(int(s.warm_tokens) for s in snaps)
        warm = min(warm, prompt)
        cold = prompt - warm
        prefill = cold / p.prefill_tps * 1000.0 + warm / (p.prefill_tps * p.kvpcspl2_reload_speedup) * 1000.0
        decode = max(0.0, float(expected_output_tokens)) / p.decode_tps * 1000.0
        busy = sum(1 for s in snaps if s.is_processing)
        total = max(p.total_slots, len(snaps))
        queue = 0.0
        db = self.latency_db if latency_db is None else latency_db
        measured = db.interpolate(role, p.hardware_tier, 1 + busy) if db is not None else None
        if db is not None and measured is not None:
            effective_prompt = cold + warm / p.kvpcspl2_reload_speedup
            prefill = measured[0] * (effective_prompt / db.reference_prompt_tokens)
            decode = measured[1] * (max(0.0, float(expected_output_tokens)) / db.reference_decode_tokens)
        elif busy >= total:
            queue = (busy - total + 1) / total * (prefill + decode)
        tool = max(0.0, float(expected_tool_ms))
        return LatencyBreakdown(
            role, cold, warm, prefill, decode, queue, tool, p.base_overhead_ms,
            prefill + decode + queue + tool + p.base_overhead_ms, busy, total,
        )

    def estimate_latency_ms(self, *args: Any, **kwargs: Any) -> float:
        return self.expected_latency_ms(*args, **kwargs).total_latency_ms


def evaluate_latency_db_mae(
    traces: Iterable[Mapping[str, Any]],
    cost_model_db: HardwareCostModel,
    cost_model_linear: HardwareCostModel,
) -> dict[str, float]:
    """Compare MAE in ms against observed P95 total latency on held-out traces.

    Each trace contains observed_p95_ms and keyword arguments for expected_latency_ms.
    At least one trace is required.
    """
    db_errors = []
    linear_errors = []
    for trace in traces:
        inputs = dict(trace)
        observed = inputs.pop("observed_p95_ms")
        if not math.isfinite(observed) or observed < 0:
            raise ValueError("observed_p95_ms must be finite and nonnegative")
        db_errors.append(abs(cost_model_db.expected_latency_ms(**inputs).total_latency_ms - observed))
        linear_errors.append(abs(cost_model_linear.expected_latency_ms(**inputs).total_latency_ms - observed))
    if not db_errors:
        raise ValueError("at least one held-out trace is required")
    return {"db_mae_ms": mean(db_errors), "linear_mae_ms": mean(linear_errors)}


class LoadRegime(str, Enum):
    BALANCED = "balanced"
    GPU0_HOT = "gpu0_hot"
    GPU1_HOT = "gpu1_hot"
    BOTH_GPUS_HOT = "both_gpus_hot"
    CPU_IDLE = "cpu_idle"
    CPU_SATURATED = "cpu_saturated"


@dataclass(frozen=True)
class LoadRegimeProfile:
    regime: LoadRegime
    fast_worker_admission_delta: float = 0.0
    specialist_threshold_delta: float = 0.0
    architect_threshold_delta: float = 0.0
    lambda_ms_scale: float = 1.0
    dominant_model: str = ""
    estimated_quality: float = 1.0

    def __post_init__(self) -> None:
        for n in ("fast_worker_admission_delta", "specialist_threshold_delta",
                  "architect_threshold_delta", "lambda_ms_scale", "estimated_quality"):
            if not math.isfinite(getattr(self, n)):
                raise ValueError(f"{n} must be finite")


_L = LoadRegime
DEFAULT_LOAD_REGIME_PROFILES: Mapping[LoadRegime, LoadRegimeProfile] = {
    _L.BALANCED: LoadRegimeProfile(_L.BALANCED, dominant_model="frontdoor"),
    _L.GPU0_HOT: LoadRegimeProfile(_L.GPU0_HOT, -0.10, 0.0, 0.0, 1.25, "coder_escalation", 0.98),
    _L.GPU1_HOT: LoadRegimeProfile(_L.GPU1_HOT, 0.0, 0.10, 0.0, 1.15, "frontdoor", 0.95),
    _L.BOTH_GPUS_HOT: LoadRegimeProfile(_L.BOTH_GPUS_HOT, -0.05, 0.10, 0.10, 1.5, "architect_general", 0.85),
    _L.CPU_IDLE: LoadRegimeProfile(_L.CPU_IDLE, 0.0, 0.0, -0.05, 1.0, "architect_general"),
    _L.CPU_SATURATED: LoadRegimeProfile(_L.CPU_SATURATED, 0.0, 0.0, 0.15, 1.1, "coder_escalation", 0.97),
}
_DELTA_BOUND = 0.5
_SCALE_BOUNDS = (0.25, 4.0)


def get_regime_profile(regime: LoadRegime, overrides: Mapping[str, float] | None = None) -> LoadRegimeProfile:
    base = DEFAULT_LOAD_REGIME_PROFILES[LoadRegime(regime)]
    if not overrides:
        return base
    changes: dict[str, float] = {}
    for k, v in overrides.items():
        if k not in ("fast_worker_admission_delta", "specialist_threshold_delta",
                     "architect_threshold_delta", "lambda_ms_scale"):
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f):
            continue
        if k == "lambda_ms_scale":
            f = min(_SCALE_BOUNDS[1], max(_SCALE_BOUNDS[0], f))
        else:
            f = min(_DELTA_BOUND, max(-_DELTA_BOUND, f))
        changes[k] = f
    return replace(base, **changes)


def kv_occupancy_ratio(raw: str | Mapping[str, Any] | float | None) -> float | None:
    """Return measured KV-cell occupancy, or None when telemetry is invalid."""
    try:
        if isinstance(raw, str):
            from src.backends.context_limits import parse_kv_cell_metrics

            raw = parse_kv_cell_metrics(raw)
        if isinstance(raw, Mapping):
            used, size = raw.get("used"), raw.get("size")
            if type(used) is int and type(size) is int and size > 0 and 0 <= used <= size:
                return used / size
        elif isinstance(raw, (float, int)) and not isinstance(raw, bool) and 0 <= raw <= 1:
            return float(raw)
    except Exception:  # noqa: BLE001 - malformed telemetry is optional
        return None
    return None


def _tier_utils(
    slot_snapshots: Iterable[SlotPrefixSnapshot] | None = None,
    tier_loads: Mapping[str, Any] | None = None,
    kv_metrics_by_tier: Mapping[str | int, Any] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if tier_loads:
        for tier, v in tier_loads.items():
            try:
                if isinstance(v, Mapping):
                    busy, total = float(v.get("busy", 0)), float(v.get("total", 0))
                    queue = float(v.get("queue_depth", 0) or 0)
                else:
                    busy, total = float(v[0]), float(v[1])
                    queue = float(v[2]) if len(v) > 2 else 0.0
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if total > 0:
                out[str(tier)] = (busy + queue) / total
    else:
        agg: dict[str, list[int]] = {}
        for s in slot_snapshots or ():
            try:
                port = urlparse(s.server_url).port
            except ValueError:
                continue
            tier = _PORT_TIER.get(port or -1)
            if tier is None:
                continue
            counts = agg.setdefault(tier, [0, 0])
            counts[0] += 1 if s.is_processing else 0
            counts[1] += 1
        out = {tier: busy / total for tier, (busy, total) in agg.items()}
    for key, raw in (kv_metrics_by_tier or {}).items():
        tier = str(key)
        if tier not in _TIERS:
            try:
                port = int(tier) if tier.isdecimal() else urlparse(tier).port
            except ValueError:
                continue
            tier = _PORT_TIER.get(port or -1, "")
        if not tier:
            continue
        ratio = kv_occupancy_ratio(raw)
        if ratio is not None:
            out[tier] = max(ratio, out.get(tier, ratio))
    return out


@dataclass(frozen=True)
class RegimeSwitchDecision:
    """Describe the active regime and the estimated quality drop of its candidate."""

    regime: LoadRegime
    previous_regime: LoadRegime
    candidate_regime: LoadRegime
    switched: bool
    blocked_reason: str | None
    dominant_model: str
    estimated_quality_drop: float


class LoadRegimeClassifier:
    """Stateful classifier with enter/exit hysteresis and optional switch guards."""

    def __init__(
        self, enter_high_util: float = 0.75, exit_high_util: float = 0.55,
        cpu_idle_util: float = 0.15, cpu_exit_idle_util: float = 0.35, *,
        min_dwell_s: float = 0.0, max_quality_drop: float | None = None,
        clock: Callable[[], float] | None = None,
        profiles: Mapping[LoadRegime, LoadRegimeProfile] | None = None,
    ) -> None:
        if not (0 <= exit_high_util <= enter_high_util <= 1.5 and 0 <= cpu_idle_util <= cpu_exit_idle_util):
            raise ValueError("invalid hysteresis thresholds")
        self.enter, self.exit = enter_high_util, exit_high_util
        self.idle_in, self.idle_out = cpu_idle_util, cpu_exit_idle_util
        self._hot = {"gpu0": False, "gpu1": False, "cpu": False}
        self._cpu_idle = False
        self.regime = LoadRegime.BALANCED
        self._min_dwell_s = min_dwell_s
        self._max_quality_drop = max_quality_drop
        self._clock = time.perf_counter if clock is None else clock
        self._profiles = {**DEFAULT_LOAD_REGIME_PROFILES, **(profiles or {})}
        self._guards_configured = min_dwell_s > 0 or max_quality_drop is not None or bool(profiles)
        self._last_switch_s: float | None = None

    def classify(
        self, snapshots: Iterable[SlotPrefixSnapshot] | None = None, *,
        tier_loads: Mapping[str, Any] | None = None,
        kv_metrics_by_tier: Mapping[str | int, Any] | None = None,
        dispatched: bool = False, now_s: float | None = None,
    ) -> LoadRegime:
        # Preserve raw regime classification for legacy callers with the flag off.
        return self.classify_with_guard(
            snapshots, tier_loads=tier_loads, kv_metrics_by_tier=kv_metrics_by_tier,
            dispatched=dispatched, now_s=now_s,
            allow_congested_dominant=not (self._guards_configured or decoupled_cost_utility_enabled()),
        ).regime

    def classify_with_guard(
        self, slot_snapshots: Iterable[SlotPrefixSnapshot] | None = None, *,
        tier_loads: Mapping[str, Any] | None = None,
        kv_metrics_by_tier: Mapping[str | int, Any] | None = None,
        dispatched: bool = False, now_s: float | None = None,
        max_quality_drop: float | None = None, allow_congested_dominant: bool = False,
    ) -> RegimeSwitchDecision:
        previous = self.regime
        current_profile = self._profiles[previous]
        if dispatched:
            return RegimeSwitchDecision(
                previous, previous, previous, False, "dispatched_in_flight",
                current_profile.dominant_model, 0.0,
            )
        try:
            utils = _tier_utils(slot_snapshots, tier_loads, kv_metrics_by_tier)
        except Exception:  # noqa: BLE001 - fail open
            utils = {}
        candidate = self._candidate_regime(utils)
        profile = self._profiles[candidate]
        drop = max(0.0, current_profile.estimated_quality - profile.estimated_quality)
        blocked_reason = None
        if candidate != previous:
            now = self._clock() if now_s is None else now_s
            tier = _PORT_TIER.get(_ROLE_PORT.get(profile.dominant_model, -1), "")
            util = utils.get(tier)
            tolerance = self._max_quality_drop if max_quality_drop is None else max_quality_drop
            if (
                self._min_dwell_s > 0 and self._last_switch_s is not None
                and now - self._last_switch_s < self._min_dwell_s
            ):
                blocked_reason = "min_dwell_time"
            elif not allow_congested_dominant and util is not None and util >= self.enter:
                blocked_reason = "dominant_model_congested"
            elif tolerance is not None and drop > tolerance and not math.isclose(drop, tolerance):
                blocked_reason = "quality_drop_exceeded"
            else:
                self.regime = candidate
                self._last_switch_s = now
        return RegimeSwitchDecision(
            self.regime, previous, candidate, self.regime != previous, blocked_reason,
            self._profiles[self.regime].dominant_model, drop,
        )

    def _candidate_regime(self, utils: Mapping[str, float]) -> LoadRegime:
        if not utils:
            self._hot = dict.fromkeys(self._hot, False)
            self._cpu_idle = False
            return LoadRegime.BALANCED
        for tier in self._hot:
            u = utils.get(tier)
            if u is None:
                continue
            self._hot[tier] = (u > self.exit) if self._hot[tier] else (u >= self.enter)
        cu = utils.get("cpu")
        if cu is not None:
            self._cpu_idle = (cu < self.idle_out) if self._cpu_idle else (cu <= self.idle_in)
        g0, g1 = self._hot["gpu0"], self._hot["gpu1"]
        if g0 and g1:
            return LoadRegime.BOTH_GPUS_HOT
        if g0:
            return LoadRegime.GPU0_HOT
        if g1:
            return LoadRegime.GPU1_HOT
        if self._hot["cpu"]:
            return LoadRegime.CPU_SATURATED
        if self._cpu_idle and cu is not None:
            return LoadRegime.CPU_IDLE
        return LoadRegime.BALANCED


def classify_load_regime(snapshots: Iterable[SlotPrefixSnapshot] | None = None, *,
                         tier_loads: Mapping[str, Any] | None = None,
                         kv_metrics_by_tier: Mapping[str | int, Any] | None = None,
                         classifier: LoadRegimeClassifier | None = None) -> LoadRegime:
    classifier = classifier or LoadRegimeClassifier()
    if kv_metrics_by_tier is None:
        return classifier.classify(snapshots, tier_loads=tier_loads)
    return classifier.classify(snapshots, tier_loads=tier_loads, kv_metrics_by_tier=kv_metrics_by_tier)


def rebind_undispatched_nodes(nodes: Sequence[Mapping[str, Any]], new_role: str) -> list[dict[str, Any]]:
    """Copy nodes and change the role of pending work only."""
    return [dict(node) if node.get("dispatched", False) else dict(node, role=new_role) for node in nodes]


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _request_deadline_s(deadline_s: float | None, primitives: Any | None) -> float | None:
    if deadline_s is None and primitives is not None:
        try:
            getter = getattr(primitives, "get_request_deadline_s", None)
            if callable(getter):
                deadline_s = getter()
        except Exception:  # noqa: BLE001 - deadline telemetry is optional
            return None
    return _finite_float(deadline_s)


def remaining_deadline_budget_pressure(
    *, deadline_s: float | None = None, primitives: Any | None = None,
    now_s: float | None = None, reference_s: float = 300.0,
) -> tuple[float | None, float]:
    """Return the log-scaled remaining budget and its latency price multiplier."""
    deadline = _request_deadline_s(deadline_s, primitives)
    if deadline is None:
        return None, 1.0
    now = time.perf_counter() if now_s is None else _finite_float(now_s)
    reference = _finite_float(reference_s)
    if now is None or reference is None:
        return None, 1.0
    remaining = max(0.0, deadline - now)
    budget = min(1.0, math.log(max(remaining, 1.0)) / math.log(max(reference, 2.0)))
    scale = min(4.0, 1.0 / max(budget, 0.25)) if remaining < reference else 1.0
    return round(budget, 6), round(scale, 6)


class DualLambdaController:
    """Adjust latency pricing with clipped dual ascent on realized cost."""

    def __init__(
        self, *, lambda_0: float = 0.2, eta: float = 0.001, lambda_min: float = 0.0,
        lambda_max: float = 1.0, target_cost: float = 1.0,
    ) -> None:
        if not (
            all(math.isfinite(v) for v in (lambda_0, eta, lambda_min, lambda_max))
            and eta >= 0 and 0 <= lambda_min <= lambda_max
        ):
            raise ValueError("invalid dual ascent parameters")
        self._eta = eta
        self._lambda_min = float(lambda_min)
        self._lambda_max = float(lambda_max)
        self._target_cost = target_cost
        self._value = float(min(lambda_max, max(lambda_min, lambda_0)))

    @property
    def value(self) -> float:
        return self._value

    def update(self, realized_cost: float, *, target_cost: float | None = None) -> float:
        cost = _finite_float(realized_cost)
        target = _finite_float(self._target_cost if target_cost is None else target_cost)
        if cost is None or cost < 0 or target is None or target <= 0 or self._eta == 0:
            return self.value
        new_value = self.value + self._eta * (cost / target - 1.0)
        self._value = min(self._lambda_max, max(self._lambda_min, new_value))
        return self.value

    def update_from_wal_records(
        self, records: Iterable[Mapping[str, Any]], *, cost_key: str = "latency_ms",
        budget_ms: float = 3000.0,
    ) -> float:
        """Apply one update using batch mean cost normalized by the WAL budget."""
        budget = _finite_float(budget_ms)
        if budget is None or budget <= 0:
            return self.value
        costs: list[float] = []
        for record in records:
            cost = _finite_float(record.get(cost_key)) if isinstance(record, Mapping) else None
            if cost is None or cost < 0:
                return self.value
            costs.append(cost)
        return self.update(mean(costs) / budget) if costs else self.value


@dataclass(frozen=True)
class UtilityScore:
    role: str
    utility: float
    p_success: float
    expected_latency_ms: float
    latency_cost: float
    escalation_cost: float
    slo_violated: bool
    regime: LoadRegime | None
    breakdown: LatencyBreakdown | None = field(default=None, compare=False)
    budget_b_k: float | None = field(default=None, compare=False, repr=False)
    effective_lambda_ms: float = field(default=0.0, compare=False, repr=False)
    selected_budget_tokens: int | None = field(default=None, compare=False, repr=False)
    selected_effort: str | None = field(default=None, compare=False, repr=False)


def compute_expected_utility(
    role: str, capability: CapabilityEstimate, *, prompt_tokens: int, cost_model: HardwareCostModel,
    lambda_ms: float = 0.0001, escalation_penalty_ms: float = 3000.0,
    max_latency_ms: float | None = None, slot_snapshot: SlotPrefixSnapshot | None = None,
    slot_snapshots: Sequence[SlotPrefixSnapshot] | None = None, prefix_hit_tokens: int = 0,
    regime_profile: LoadRegimeProfile | None = None,
    deadline_s: float | None = None, primitives: Any | None = None, now_s: float | None = None,
    dual_controller: DualLambdaController | None = None,
) -> UtilityScore:
    """Price latency by regime, deadline pressure, and one plus the dual value."""
    budget, deadline_scale = remaining_deadline_budget_pressure(
        deadline_s=deadline_s, primitives=primitives, now_s=now_s,
    )
    lam = lambda_ms * (regime_profile.lambda_ms_scale if regime_profile else 1.0)
    lam *= deadline_scale
    if dual_controller is not None:
        lam *= 1.0 + dual_controller.value
    bd = cost_model.expected_latency_ms(
        role, prompt_tokens, capability.expected_output_tokens, slot_snapshot=slot_snapshot,
        slot_snapshots=slot_snapshots, prefix_hit_tokens=prefix_hit_tokens,
        expected_tool_ms=capability.expected_tool_ms,
    )
    lat_cost = lam * bd.total_latency_ms
    esc_cost = capability.p_escalation * escalation_penalty_ms * lam
    return UtilityScore(
        role, capability.p_success - lat_cost - esc_cost, capability.p_success, bd.total_latency_ms,
        lat_cost, esc_cost, max_latency_ms is not None and bd.total_latency_ms > max_latency_ms,
        regime_profile.regime if regime_profile else None, bd,
        budget_b_k=budget, effective_lambda_ms=lam,
    )


def rank_roles_by_utility(
    capabilities: Mapping[str, CapabilityEstimate], *, prompt_tokens: int, cost_model: HardwareCostModel,
    lambda_ms: float = 0.0001, escalation_penalty_ms: float = 3000.0, max_latency_ms: float | None = None,
    slot_snapshots_by_role: Mapping[str, Sequence[SlotPrefixSnapshot]] | None = None,
    prefix_hits_by_role: Mapping[str, int] | None = None,
    regime_profile: LoadRegimeProfile | None = None, enabled: bool | None = None,
    deadline_s: float | None = None, primitives: Any | None = None, now_s: float | None = None,
    dual_controller: DualLambdaController | None = None,
    candidate_budgets: Sequence[int] | None = None, pchip_enabled: bool | None = None,
    effort_by_role: Mapping[str, str] | None = None,
    compliance_allowlist: Mapping[str, frozenset[str]] | None = None,
) -> list[UtilityScore]:
    on = decoupled_cost_utility_enabled() if enabled is None else bool(enabled)
    pchip = r2router_pchip_enabled() if pchip_enabled is None else bool(pchip_enabled)
    if on and pchip and candidate_budgets is not None and any(
        c.budget_quality_curve is not None for c in capabilities.values()
    ):
        pairs = rank_role_budget_pairs(
            capabilities, prompt_tokens=prompt_tokens, cost_model=cost_model, lambda_ms=lambda_ms,
            escalation_penalty_ms=escalation_penalty_ms, max_latency_ms=max_latency_ms,
            slot_snapshots_by_role=slot_snapshots_by_role, prefix_hits_by_role=prefix_hits_by_role,
            regime_profile=regime_profile, deadline_s=deadline_s, primitives=primitives, now_s=now_s,
            dual_controller=dual_controller, candidate_budgets=candidate_budgets,
            effort_by_role=effort_by_role, compliance_allowlist=compliance_allowlist,
        )
        best: dict[str, UtilityScore] = {}
        for sc in pairs:  # pairs are ranked; first per role wins
            best.setdefault(sc.role, sc)
        return sorted(best.values(), key=lambda s: (s.slo_violated, -s.utility, s.role))
    if not on:
        order = sorted(capabilities, key=lambda r: (-capabilities[r].p_success, r))
        return [UtilityScore(r, capabilities[r].p_success, capabilities[r].p_success, 0.0, 0.0, 0.0, False, None)
                for r in order]
    deadline_s = _request_deadline_s(deadline_s, primitives)
    if deadline_s is not None and now_s is None:
        now_s = time.perf_counter()
    scores = [
        compute_expected_utility(
            r, c, prompt_tokens=prompt_tokens, cost_model=cost_model, lambda_ms=lambda_ms,
            escalation_penalty_ms=escalation_penalty_ms, max_latency_ms=max_latency_ms,
            slot_snapshots=(slot_snapshots_by_role or {}).get(r),
            prefix_hit_tokens=int((prefix_hits_by_role or {}).get(r, 0)), regime_profile=regime_profile,
            deadline_s=deadline_s, now_s=now_s, dual_controller=dual_controller,
        )
        for r, c in capabilities.items()
    ]
    return sorted(scores, key=lambda s: (s.slo_violated, -s.utility, s.role))


def rank_role_budget_pairs(
    capabilities: Mapping[str, CapabilityEstimate], *, prompt_tokens: int, cost_model: HardwareCostModel,
    lambda_ms: float = 0.0001, escalation_penalty_ms: float = 3000.0, max_latency_ms: float | None = None,
    slot_snapshots_by_role: Mapping[str, Sequence[SlotPrefixSnapshot]] | None = None,
    prefix_hits_by_role: Mapping[str, int] | None = None,
    regime_profile: LoadRegimeProfile | None = None,
    deadline_s: float | None = None, primitives: Any | None = None, now_s: float | None = None,
    dual_controller: DualLambdaController | None = None,
    candidate_budgets: Sequence[int] | None = None,
    effort_by_role: Mapping[str, str] | None = None,
    compliance_allowlist: Mapping[str, frozenset[str]] | None = None,
) -> list[UtilityScore]:
    """All compliant (role, budget) UtilityScores ranked best-first.

    Roles without a curve OR with a non-compliant (role, effort) outside ``compliance_allowlist``
    fall back to one unbudgeted scalar entry (never emitting soft-budget pairs for non-compliant efforts).
    """
    deadline_s = _request_deadline_s(deadline_s, primitives)
    if deadline_s is not None and now_s is None:
        now_s = time.perf_counter()
    out: list[UtilityScore] = []
    for r, c in capabilities.items():
        curve = c.budget_quality_curve
        eff = (effort_by_role or {}).get(r, "off")
        eff_ok = pchip_effort_compliant(r, eff, compliance_allowlist)
        budgets: Sequence[int | None] = [None]
        if curve is not None and eff_ok:
            budgets = list(candidate_budgets) if candidate_budgets is not None else list(curve.budgets)
        for b in budgets:
            cap = c if b is None or curve is None else replace(
                c, p_success=curve.evaluate(b), expected_output_tokens=float(b),
            )
            sc = compute_expected_utility(
                r, cap, prompt_tokens=prompt_tokens, cost_model=cost_model, lambda_ms=lambda_ms,
                escalation_penalty_ms=escalation_penalty_ms, max_latency_ms=max_latency_ms,
                slot_snapshots=(slot_snapshots_by_role or {}).get(r),
                prefix_hit_tokens=int((prefix_hits_by_role or {}).get(r, 0)), regime_profile=regime_profile,
                deadline_s=deadline_s, now_s=now_s, dual_controller=dual_controller,
            )
            out.append(replace(
                sc,
                selected_budget_tokens=None if b is None else int(b),
                selected_effort=(eff if b is not None else None),
            ))
    return sorted(out, key=lambda s: (s.slo_violated, -s.utility, s.role, s.selected_budget_tokens or 0))


def select_aragog_role(
    capabilities: Mapping[str, CapabilityEstimate],
    *,
    prompt_tokens: int,
    cost_model: HardwareCostModel,
    slot_snapshots_by_role: Mapping[str, Sequence[SlotPrefixSnapshot]] | None = None,
    epsilon: float = 0.02,
    enabled: bool = False,
    deadline_ema_ms: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> str | None:
    """Choose from the accuracy-equivalent roles using caller-supplied TD-33 snapshots.

    The first-stage queue EMA, when supplied, caps time spent routing. Missing
    live estimates or a spent routing budget fall back to the strongest role.
    """
    started = clock() if enabled and deadline_ema_ms is not None else None
    strongest = min(capabilities, key=lambda r: (-capabilities[r].p_success, r), default=None)
    if not enabled or strongest is None:
        return strongest
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    if deadline_ema_ms is not None and (
        not math.isfinite(deadline_ema_ms) or deadline_ema_ms < 0
    ):
        raise ValueError("deadline_ema_ms must be finite and nonnegative")

    threshold = capabilities[strongest].p_success - epsilon
    candidates = []
    for role, snapshots in (slot_snapshots_by_role or {}).items():
        if started is not None and (clock() - started) * 1000 >= deadline_ema_ms:
            return strongest
        capability = capabilities.get(role)
        if capability is None or capability.p_success < threshold or not snapshots:
            continue
        if role not in cost_model.profiles:
            continue
        latency = cost_model.expected_latency_ms(
            role,
            prompt_tokens,
            capability.expected_output_tokens,
            slot_snapshots=snapshots,
            expected_tool_ms=capability.expected_tool_ms,
        )
        if math.isfinite(latency.total_latency_ms):
            candidates.append((latency.total_latency_ms, -capability.p_success, role))
    if started is not None and (clock() - started) * 1000 >= deadline_ema_ms:
        return strongest
    return min(candidates)[2] if candidates else strongest
