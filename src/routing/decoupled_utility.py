"""Capability/cost-decoupled expected utility + Dyserve-style load-regime profiles (RTG-DECOUPLED-UTILITY-1).

U(m|x,s) = p_success - lam*latency_ms - p_escalation*escalation_penalty_ms*lam.
Capability beliefs are hardware-independent; latency comes from live hardware cost.
Default off (``features().decoupled_cost_utility``); no HTTP is ever performed here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.routing.cache_affinity import SlotPrefixSnapshot

__all__ = [
    "DEFAULT_LOAD_REGIME_PROFILES", "DEFAULT_ROLE_SPEED_PROFILES", "CapabilityEstimate",
    "HardwareCostModel", "LatencyBreakdown", "LoadRegime", "LoadRegimeClassifier",
    "LoadRegimeProfile", "RoleSpeedProfile", "UtilityScore", "classify_load_regime",
    "compute_expected_utility", "decoupled_cost_utility_enabled", "get_regime_profile",
    "rank_roles_by_utility",
]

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
class CapabilityEstimate:
    p_success: float
    expected_output_tokens: float = 0.0
    p_escalation: float = 0.0
    expected_tool_ms: float = 0.0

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


class HardwareCostModel:
    def __init__(self, profiles: Mapping[str, RoleSpeedProfile] | None = None) -> None:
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
        return HardwareCostModel(p)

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
        if busy >= total:
            queue = (busy - total + 1) / total * (prefill + decode)
        tool = max(0.0, float(expected_tool_ms))
        return LatencyBreakdown(
            role, cold, warm, prefill, decode, queue, tool, p.base_overhead_ms,
            prefill + decode + queue + tool + p.base_overhead_ms, busy, total,
        )

    def estimate_latency_ms(self, *args: Any, **kwargs: Any) -> float:
        return self.expected_latency_ms(*args, **kwargs).total_latency_ms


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

    def __post_init__(self) -> None:
        for n in ("fast_worker_admission_delta", "specialist_threshold_delta",
                  "architect_threshold_delta", "lambda_ms_scale"):
            if not math.isfinite(getattr(self, n)):
                raise ValueError(f"{n} must be finite")


_L = LoadRegime
DEFAULT_LOAD_REGIME_PROFILES: Mapping[LoadRegime, LoadRegimeProfile] = {
    _L.BALANCED: LoadRegimeProfile(_L.BALANCED),
    _L.GPU0_HOT: LoadRegimeProfile(_L.GPU0_HOT, -0.10, 0.0, 0.0, 1.25),
    _L.GPU1_HOT: LoadRegimeProfile(_L.GPU1_HOT, 0.0, 0.10, 0.0, 1.15),
    _L.BOTH_GPUS_HOT: LoadRegimeProfile(_L.BOTH_GPUS_HOT, -0.05, 0.10, 0.10, 1.5),
    _L.CPU_IDLE: LoadRegimeProfile(_L.CPU_IDLE, 0.0, 0.0, -0.05, 1.0),
    _L.CPU_SATURATED: LoadRegimeProfile(_L.CPU_SATURATED, 0.0, 0.0, 0.15, 1.1),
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


def _tier_utils(
    snapshots: Iterable[SlotPrefixSnapshot] | None, tier_loads: Mapping[str, Any] | None,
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
        return out
    agg: dict[str, list[int]] = {}
    for s in snapshots or ():
        try:
            port = urlparse(s.server_url).port
        except ValueError:
            continue
        t = _PORT_TIER.get(port or -1)
        if t is None:
            continue
        a = agg.setdefault(t, [0, 0])
        a[0] += 1 if s.is_processing else 0
        a[1] += 1
    return {t: b / n for t, (b, n) in agg.items() if n > 0}


class LoadRegimeClassifier:
    """Stateful classifier with enter/exit hysteresis per tier."""

    def __init__(self, enter_high_util: float = 0.75, exit_high_util: float = 0.55,
                 cpu_idle_util: float = 0.15, cpu_exit_idle_util: float = 0.35) -> None:
        if not (0 <= exit_high_util <= enter_high_util <= 1.5 and 0 <= cpu_idle_util <= cpu_exit_idle_util):
            raise ValueError("invalid hysteresis thresholds")
        self.enter, self.exit = enter_high_util, exit_high_util
        self.idle_in, self.idle_out = cpu_idle_util, cpu_exit_idle_util
        self._hot = {"gpu0": False, "gpu1": False, "cpu": False}
        self._cpu_idle = False
        self.regime = LoadRegime.BALANCED

    def classify(self, snapshots: Iterable[SlotPrefixSnapshot] | None = None, *,
                 tier_loads: Mapping[str, Any] | None = None) -> LoadRegime:
        try:
            utils = _tier_utils(snapshots, tier_loads)
        except Exception:  # noqa: BLE001 - fail open
            utils = {}
        if not utils:
            return self._set(LoadRegime.BALANCED, reset=True)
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
            r = LoadRegime.BOTH_GPUS_HOT
        elif g0:
            r = LoadRegime.GPU0_HOT
        elif g1:
            r = LoadRegime.GPU1_HOT
        elif self._hot["cpu"]:
            r = LoadRegime.CPU_SATURATED
        elif self._cpu_idle and cu is not None:
            r = LoadRegime.CPU_IDLE
        else:
            r = LoadRegime.BALANCED
        return self._set(r)

    def _set(self, r: LoadRegime, reset: bool = False) -> LoadRegime:
        if reset:
            self._hot = dict.fromkeys(self._hot, False)
            self._cpu_idle = False
        self.regime = r
        return r


def classify_load_regime(snapshots: Iterable[SlotPrefixSnapshot] | None = None, *,
                         tier_loads: Mapping[str, Any] | None = None,
                         classifier: LoadRegimeClassifier | None = None) -> LoadRegime:
    return (classifier or LoadRegimeClassifier()).classify(snapshots, tier_loads=tier_loads)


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


def compute_expected_utility(
    role: str, capability: CapabilityEstimate, *, prompt_tokens: int, cost_model: HardwareCostModel,
    lambda_ms: float = 0.0001, escalation_penalty_ms: float = 3000.0,
    max_latency_ms: float | None = None, slot_snapshot: SlotPrefixSnapshot | None = None,
    slot_snapshots: Sequence[SlotPrefixSnapshot] | None = None, prefix_hit_tokens: int = 0,
    regime_profile: LoadRegimeProfile | None = None,
) -> UtilityScore:
    lam = lambda_ms * (regime_profile.lambda_ms_scale if regime_profile else 1.0)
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
    )


def rank_roles_by_utility(
    capabilities: Mapping[str, CapabilityEstimate], *, prompt_tokens: int, cost_model: HardwareCostModel,
    lambda_ms: float = 0.0001, escalation_penalty_ms: float = 3000.0, max_latency_ms: float | None = None,
    slot_snapshots_by_role: Mapping[str, Sequence[SlotPrefixSnapshot]] | None = None,
    prefix_hits_by_role: Mapping[str, int] | None = None,
    regime_profile: LoadRegimeProfile | None = None, enabled: bool | None = None,
) -> list[UtilityScore]:
    on = decoupled_cost_utility_enabled() if enabled is None else bool(enabled)
    if not on:
        order = sorted(capabilities, key=lambda r: (-capabilities[r].p_success, r))
        return [UtilityScore(r, capabilities[r].p_success, capabilities[r].p_success, 0.0, 0.0, 0.0, False, None)
                for r in order]
    scores = [
        compute_expected_utility(
            r, c, prompt_tokens=prompt_tokens, cost_model=cost_model, lambda_ms=lambda_ms,
            escalation_penalty_ms=escalation_penalty_ms, max_latency_ms=max_latency_ms,
            slot_snapshots=(slot_snapshots_by_role or {}).get(r),
            prefix_hit_tokens=int((prefix_hits_by_role or {}).get(r, 0)), regime_profile=regime_profile,
        )
        for r, c in capabilities.items()
    ]
    return sorted(scores, key=lambda s: (s.slo_violated, -s.utility, s.role))
