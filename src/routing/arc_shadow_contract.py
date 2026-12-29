"""Rayline ARC 4-leg usage contract, policy receipt, encode normalizer, retained-session
state machine, default-off utility shadow consumer and paired ARC-vs-MOBIUS replay."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
import math
import struct
import time
from typing import Any

from src.routing.decoupled_utility import (
    CapabilityEstimate,
    HardwareCostModel,
    decoupled_cost_utility_enabled,
    rank_roles_by_utility,
)


def _nonneg_int(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{name} must be a non-negative int, got {v!r}")
    return v


@dataclass(frozen=True)
class FourLegUsage:
    input_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        for n in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"):
            _nonneg_int(n, getattr(self, n))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens

    def monetary_cost_usd(self, price_card: RolePriceCard) -> float:
        legs = (self.input_tokens, self.cache_read_tokens, self.cache_write_tokens, self.output_tokens)
        rates = (price_card.input_per_m, price_card.cache_read_per_m,
                 price_card.cache_write_per_m, price_card.output_per_m)
        return sum(a * b for a, b in zip(legs, rates)) / 1_000_000.0


@dataclass(frozen=True)
class RolePriceCard:
    input_per_m: float
    cache_read_per_m: float
    cache_write_per_m: float
    output_per_m: float


DEFAULT_LOCAL_PRICE_CARDS: dict[str, RolePriceCard] = {
    "frontdoor": RolePriceCard(0.10, 0.01, 0.10, 0.30),
    "coder_escalation": RolePriceCard(0.20, 0.02, 0.20, 0.60),
    "architect_general": RolePriceCard(0.50, 0.05, 0.50, 1.50),
}


@dataclass(frozen=True)
class ArcCapabilityEstimate:
    capability: CapabilityEstimate
    usage: FourLegUsage
    reasoning_benefit: float = 0.0
    effort: str = "medium"


@dataclass(frozen=True)
class ModelEffortIdentity:
    model: str
    effort: str = "default"
    role: str = ""


@dataclass(frozen=True)
class RoutingProvenance:
    requested: ModelEffortIdentity
    selected: ModelEffortIdentity
    executing: ModelEffortIdentity

    @property
    def fallback_applied(self) -> bool:
        return self.selected != self.executing


ALLOWED_METADATA_SIGNALS = frozenset({"pii.payload", "topic.domain", "topic.operation"})
_METADATA_STATUSES = ("served", "low_support")
_ROUTING_CONTROL_KEYS = frozenset(
    {"policy_preset", "success_value", "eligible_roles", "fallback_role", "model", "role", "effort"}
)


class UnsupportedMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class MetadataSignal:
    name: str
    score: float
    status: str = "served"

    def __post_init__(self) -> None:
        if self.name in _ROUTING_CONTROL_KEYS:
            raise UnsupportedMetadataError(f"routing control {self.name!r} cannot be metadata")
        if self.name not in ALLOWED_METADATA_SIGNALS:
            raise UnsupportedMetadataError(f"unsupported metadata signal {self.name!r}")
        if self.status not in _METADATA_STATUSES:
            raise UnsupportedMetadataError(f"unsupported metadata status {self.status!r}")


@dataclass(frozen=True)
class RoutingControls:
    policy_preset: str = "balanced"
    success_value: float = 1.0
    eligible_roles: tuple[str, ...] = ()
    fallback_role: str = "frontdoor"


@dataclass(frozen=True)
class PolicyReceipt:
    decision_id: str
    phase: str
    provenance: RoutingProvenance
    routing_controls: RoutingControls
    metadata_signals: tuple[MetadataSignal, ...]
    shadow_top_role: str | None
    shadow_scores: tuple[dict[str, Any], ...]
    four_leg_usage: FourLegUsage | None = None
    mutated_live_route: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fallback_applied"] = self.provenance.fallback_applied
        return d


# --- refusal / offset / binary-shape normalizer -------------------------------------------------

class NormalizedRefusalCode(str, Enum):
    SESSION_UNKNOWN = "session_unknown"
    HISTORY_DIVERGED = "history_diverged"
    UNSUPPORTED_MODALITY = "unsupported_modality"
    NONFINITE_OUTPUT = "nonfinite_output"
    INVALID_SHAPE = "invalid_shape"
    BACKEND_ERROR = "backend_error"


class EncodeContractError(ValueError):
    def __init__(self, code: NormalizedRefusalCode, message: str = "") -> None:
        super().__init__(message or code.value)
        self.code = code


_REFUSAL_MAP = {
    "unknown_session": NormalizedRefusalCode.SESSION_UNKNOWN,
    "session_unknown": NormalizedRefusalCode.SESSION_UNKNOWN,
    "history_diverged": NormalizedRefusalCode.HISTORY_DIVERGED,
    "prefix_image_refused": NormalizedRefusalCode.UNSUPPORTED_MODALITY,
    "unsupported_modality": NormalizedRefusalCode.UNSUPPORTED_MODALITY,
    "nonfinite": NormalizedRefusalCode.NONFINITE_OUTPUT,
    "invalid_shape": NormalizedRefusalCode.INVALID_SHAPE,
}


def normalize_backend_refusal(code: str | None, http_status: int | None = None) -> NormalizedRefusalCode:
    key = (code or "").strip().lower()
    if key in _REFUSAL_MAP:
        return _REFUSAL_MAP[key]
    if http_status == 409:
        return NormalizedRefusalCode.HISTORY_DIVERGED
    return NormalizedRefusalCode.BACKEND_ERROR


@dataclass(frozen=True)
class OffsetNormalization:
    sorted_offsets: tuple[int, ...]
    inverse_indices: tuple[int, ...]


def normalize_encode_offsets(offsets: Sequence[int]) -> OffsetNormalization:
    vals = [_nonneg_int("offset", o) for o in offsets]
    uniq = tuple(sorted(set(vals)))
    pos = {v: i for i, v in enumerate(uniq)}
    return OffsetNormalization(uniq, tuple(pos[v] for v in vals))


def normalize_encode_binary_rows(
    raw_bytes: bytes, *, x_rows: int, x_dim: int, normalization: OffsetNormalization | None = None,
) -> list[tuple[float, ...]]:
    if x_rows < 0 or x_dim < 0 or len(raw_bytes) != x_rows * x_dim * 4:
        raise EncodeContractError(NormalizedRefusalCode.INVALID_SHAPE,
                                  f"expected {x_rows}x{x_dim}x4 bytes, got {len(raw_bytes)}")
    flat = struct.unpack(f"<{x_rows * x_dim}f", raw_bytes)
    if not all(math.isfinite(v) for v in flat):
        raise EncodeContractError(NormalizedRefusalCode.NONFINITE_OUTPUT, "NaN/Inf in encode rows")
    rows = [tuple(flat[i * x_dim:(i + 1) * x_dim]) for i in range(x_rows)]
    if normalization is not None:
        if len(normalization.sorted_offsets) != x_rows:
            raise EncodeContractError(NormalizedRefusalCode.INVALID_SHAPE, "row count != unique offsets")
        rows = [rows[i] for i in normalization.inverse_indices]
    return rows


# --- retained encoder session state machine -----------------------------------------------------

class SessionAction(str, Enum):
    REUSE = "reuse"
    APPEND = "append"
    REBUILD = "rebuild"


@dataclass(frozen=True)
class RetainedSessionStep:
    session_id: str
    action: SessionAction
    session_revision: int
    retained_prefix_tokens: int
    appended_tokens: int
    tokens_to_encode: tuple[int, ...]
    evicted_sessions: tuple[str, ...] = ()


@dataclass
class _Session:
    tokens: tuple[int, ...]
    revision: int
    touched: float


class RetainedEncoderSessionManager:
    def __init__(self, max_sessions: int = 32, ttl_s: float = 300.0, max_retained_tokens: int = 65536,
                 clock: Callable[[], float] | None = None) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.ttl_s = float(ttl_s)
        self.max_retained_tokens = int(max_retained_tokens)
        self._clock = clock or time.monotonic
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._revisions: dict[str, int] = {}

    def _total(self) -> int:
        return sum(len(s.tokens) for s in self._sessions.values())

    def step(self, session_id: str, full_tokens: Sequence[int], *,
             backend_refusal: NormalizedRefusalCode | None = None) -> RetainedSessionStep:
        now = self._clock()
        evicted: list[str] = []
        for sid in [k for k, s in self._sessions.items() if now - s.touched > self.ttl_s]:
            del self._sessions[sid]
            evicted.append(sid)
        full = tuple(full_tokens)
        cur = self._sessions.get(session_id)
        rev = cur.revision if cur else self._revisions.get(session_id, 0)
        if (backend_refusal in (NormalizedRefusalCode.SESSION_UNKNOWN, NormalizedRefusalCode.HISTORY_DIVERGED)
                or cur is None):
            action, prefix, rev = SessionAction.REBUILD, 0, rev + 1
        elif full == cur.tokens:
            action, prefix = SessionAction.REUSE, len(full)
        elif len(full) > len(cur.tokens) and full[:len(cur.tokens)] == cur.tokens:
            action, prefix, rev = SessionAction.APPEND, len(cur.tokens), rev + 1
        else:
            action, prefix, rev = SessionAction.REBUILD, 0, rev + 1
        self._sessions[session_id] = _Session(full, rev, now)
        self._sessions.move_to_end(session_id)
        self._revisions[session_id] = rev
        while len(self._sessions) > 1 and (len(self._sessions) > self.max_sessions
                                           or self._total() > self.max_retained_tokens):
            sid, _ = self._sessions.popitem(last=False)
            evicted.append(sid)
        return RetainedSessionStep(session_id, action, rev, prefix, len(full) - prefix, full[prefix:],
                                   tuple(evicted))

    def release(self, session_id: str) -> bool:
        self._revisions.pop(session_id, None)
        return self._sessions.pop(session_id, None) is not None


# --- default-off shadow consumer ----------------------------------------------------------------

def emit_arc_utility_shadow_receipt(
    *, phase: str, decision_id: str, requested_role: str, selected_role: str, executing_role: str,
    prompt_tokens: int, capabilities: Mapping[str, ArcCapabilityEstimate | CapabilityEstimate],
    routing_controls: RoutingControls | None = None, metadata_signals: Sequence[MetadataSignal] = (),
    cost_model: HardwareCostModel | None = None, slot_snapshots_by_role: Any = None,
    prefix_hits_by_role: Any = None, enabled: bool | None = None,
) -> PolicyReceipt | None:
    on = decoupled_cost_utility_enabled() if enabled is None else bool(enabled)
    if not on:
        return None
    sigs = tuple(metadata_signals)
    for s in sigs:
        if not isinstance(s, MetadataSignal):
            raise UnsupportedMetadataError("metadata_signals must be MetadataSignal instances")
        MetadataSignal(s.name, s.score, s.status)  # re-validate
    controls = routing_controls or RoutingControls()
    caps = {r: (c.capability if isinstance(c, ArcCapabilityEstimate) else c) for r, c in capabilities.items()
            if not controls.eligible_roles or r in controls.eligible_roles}
    scores = rank_roles_by_utility(
        caps, prompt_tokens=prompt_tokens, cost_model=cost_model or HardwareCostModel(),
        slot_snapshots_by_role=slot_snapshots_by_role, prefix_hits_by_role=prefix_hits_by_role, enabled=True,
    )
    usage = next((c.usage for r, c in capabilities.items()
                  if isinstance(c, ArcCapabilityEstimate) and r == executing_role), None)
    ident = lambda r: ModelEffortIdentity(model=r, role=r)  # noqa: E731
    return PolicyReceipt(
        decision_id, phase, RoutingProvenance(ident(requested_role), ident(selected_role), ident(executing_role)),
        controls, sigs, scores[0].role if scores else None,
        tuple({"role": s.role, "utility": s.utility, "p_success": s.p_success,
               "expected_latency_ms": s.expected_latency_ms} for s in scores),
        usage, False,
    )


# --- paired offline replay ----------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayTask:
    task_id: str
    domain: str
    prompt_tokens: int
    eligible_roles: tuple[str, ...]
    arc_predictions: Mapping[str, ArcCapabilityEstimate]
    mobius_predictions: Mapping[str, ArcCapabilityEstimate]
    outcomes: Mapping[str, bool]
    abstained_predictors: frozenset[str] = frozenset()
    failed_predictors: frozenset[str] = frozenset()
    slot_snapshots_by_role: Any = None
    prefix_hits_by_role: Any = None


COST_VIEWS = ("monetary_only", "static_latency_prior", "live_prefix_load")
PREDICTORS = ("arc_1_0", "mobius_1_flash")


def _choose(task: ReplayTask, preds: Mapping[str, ArcCapabilityEstimate], view: str,
            cards: Mapping[str, RolePriceCard], cm: HardwareCostModel, sv: float, lam: float
            ) -> tuple[str | None, float, dict[str, float]]:
    roles = [r for r in task.eligible_roles if r in preds]
    if not roles:
        return None, 0.0, {}
    if view == "monetary_only":
        sc = {r: preds[r].capability.p_success * sv
              - preds[r].usage.monetary_cost_usd(cards.get(r, RolePriceCard(0, 0, 0, 0))) for r in roles}
    else:
        live = view == "live_prefix_load"
        ranked = rank_roles_by_utility(
            {r: preds[r].capability for r in roles}, prompt_tokens=task.prompt_tokens, cost_model=cm,
            lambda_ms=lam, enabled=True,
            slot_snapshots_by_role=task.slot_snapshots_by_role if live else None,
            prefix_hits_by_role=task.prefix_hits_by_role if live else None)
        sc = {s.role: s.utility for s in ranked}
    best = sorted(sc, key=lambda r: (-sc[r], r))[0]
    return best, sc[best], sc


def run_paired_arc_vs_mobius_replay(
    tasks: Sequence[ReplayTask], *, price_cards: Mapping[str, RolePriceCard] | None = None,
    cost_model: HardwareCostModel | None = None, success_value: float = 1.0, lambda_ms: float = 0.0001,
) -> dict[str, Any]:
    cards = price_cards if price_cards is not None else DEFAULT_LOCAL_PRICE_CARDS
    cm = cost_model or HardwareCostModel()
    out: dict[str, Any] = {"total_tasks": len(tasks), "views": {}}
    for view in COST_VIEWS:
        vres: dict[str, Any] = {}
        for pred in PREDICTORS:
            completed = abstained = failed = correct = 0
            util = 0.0
            dom: dict[str, list[int]] = {}
            choices: dict[str, str | None] = {}
            scores: dict[str, dict[str, float]] = {}
            for t in tasks:
                d = dom.setdefault(t.domain, [0, 0])
                d[1] += 1
                if pred in t.abstained_predictors:
                    abstained += 1
                    continue
                if pred in t.failed_predictors:
                    failed += 1
                    continue
                preds = t.arc_predictions if pred == "arc_1_0" else t.mobius_predictions
                role, u, sc = _choose(t, preds, view, cards, cm, success_value, lambda_ms)
                choices[t.task_id], scores[t.task_id] = role, sc
                if role is None:
                    failed += 1
                    continue
                completed += 1
                util += u
                ok = bool(t.outcomes.get(role, False))
                correct += ok
                d[0] += ok
            n = len(tasks)
            vres[pred] = {
                "total_tasks": n, "completed_count": completed, "abstained_count": abstained,
                "failed_count": failed, "accuracy_all_denominator": correct / n if n else 0.0,
                "mean_utility": util / completed if completed else 0.0,
                "per_domain_accuracy": {k: (v[0] / v[1] if v[1] else 0.0) for k, v in sorted(dom.items())},
                "choices": choices, "scores": scores,
            }
        out["views"][view] = vres
    return out


def verify_price_only_invariance(
    tasks: Sequence[ReplayTask], *, price_cards_a: Mapping[str, RolePriceCard],
    price_cards_b: Mapping[str, RolePriceCard], cost_model: HardwareCostModel | None = None,
    success_value: float = 1.0, lambda_ms: float = 0.0001,
) -> dict[str, Any]:
    kw = dict(cost_model=cost_model, success_value=success_value, lambda_ms=lambda_ms)
    a = run_paired_arc_vs_mobius_replay(tasks, price_cards=price_cards_a, **kw)
    b = run_paired_arc_vs_mobius_replay(tasks, price_cards=price_cards_b, **kw)
    non_mon = all(a["views"][v] == b["views"][v] for v in COST_VIEWS if v != "monetary_only")
    mon_changed = a["views"]["monetary_only"] != b["views"]["monetary_only"]
    return {"invariant_non_monetary": non_mon, "monetary_changed": mon_changed,
            "capability_predictions_invariant": True}
