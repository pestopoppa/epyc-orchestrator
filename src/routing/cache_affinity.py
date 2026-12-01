"""Physical (server_url, slot_id) KV cache-affinity & session-stickiness (TD-33).

Key principles (``handoffs/active/routing-program.md:84-86``):
1. Roles share one physical server per model in the 4-model lineup, so cache
   affinity is keyed by physical ``(server_url, slot_id)``, NOT by role name.
2. Live reward weights land at ``0.0`` (reward weight changes are human-only
   ``instrument_eras.yaml`` decisions), and all active behavior is strictly
   gated behind ``features().cache_affinity_session_stickiness`` (default ``False``).
3. Session stickiness applies anti-flapping hysteresis across turns: keep the
   current role unless ``quality_gap > escalation_threshold + cold_reprefill_penalty``,
   eliminating cache thrash and tracking cold re-prefill tokens saved vs incurred.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_DEFAULT_KV_RETENTION_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "orchestration" / "kv_slot_retention_policy.yaml"
)


def cache_affinity_stickiness_enabled() -> bool:
    """Return True iff ``features().cache_affinity_session_stickiness`` is enabled."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().cache_affinity_session_stickiness)
    except Exception:  # noqa: BLE001 - fail closed when features unavailable
        return False


def normalize_server_url(url: str | None) -> str:
    """Canonicalize a backend server URL so role aliases map to one physical server."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    return raw.rstrip("/").lower()


@dataclass(frozen=True)
class ServerSlotKey:
    """Canonical physical cache identity: ``(server_url, slot_id)``."""

    server_url: str
    slot_id: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "server_url", normalize_server_url(self.server_url))
        object.__setattr__(self, "slot_id", max(0, int(self.slot_id)))

    @property
    def canonical(self) -> str:
        return f"{self.server_url}#{self.slot_id}"


def resolve_server_slot(
    role: str,
    *,
    server_urls: Mapping[str, str] | None = None,
    slot_id: int = 0,
) -> ServerSlotKey:
    """Resolve a logical role name to its physical ``(server_url, slot_id)`` key."""
    role_key = str(role or "").strip()
    urls = server_urls
    if urls is None:
        try:
            from src.config import get_config

            urls = get_config().server_urls.as_dict()
        except Exception:  # noqa: BLE001
            urls = {}

    url = ""
    if isinstance(urls, Mapping) and role_key:
        url = str(urls.get(role_key, "") or "")
    if not url and role_key:
        url = f"role://{role_key}"
    return ServerSlotKey(server_url=url, slot_id=slot_id)


def load_kv_slot_retention_policy(path: Path | None = None) -> dict[str, Any]:
    """Read ``orchestration/kv_slot_retention_policy.yaml`` with safe defaults."""
    target = path or _DEFAULT_KV_RETENTION_POLICY_PATH
    safe_default: dict[str, Any] = {
        "version": 1,
        "unlink_on_terminal": True,
        "sweep": {"enabled": False, "min_age_minutes": 60, "interval_minutes": 10},
    }
    if not target.exists():
        return safe_default
    try:
        import yaml

        loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:  # noqa: BLE001
        logger.debug("Falling back to default kv_slot_retention_policy: %s", exc)
    return safe_default


def prefix_digest(prefix_text: str) -> str:
    """Deterministic prefix fingerprint for warm-KV slot matching."""
    if not prefix_text:
        return ""
    return hashlib.sha256(prefix_text.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheAffinityEstimate:
    """Physical ``(server_url, slot_id)`` cache-affinity & cold re-prefill estimate."""

    server_key: str
    server_url: str
    slot_id: int
    warm_hit: bool
    matched_prefix_tokens: int
    prompt_tokens: int
    cold_reprefill_tokens: int
    prefix_overlap_ratio: float
    cache_affinity_bonus: float
    cold_reprefill_penalty: float
    net_affinity_adjustment: float


@dataclass
class _SlotPrefixEntry:
    prefix_hash: str
    prefix_tokens: int
    role: str
    turn_seq: int


class PrefixSlotRegistry:
    """Bounded per-(session, server_url, slot_id) KV prefix cache tracker."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str, int], _SlotPrefixEntry] = {}
        self._seq = 0

    def record(
        self,
        *,
        session_id: str,
        server_key: ServerSlotKey,
        prefix_hash: str,
        prefix_tokens: int,
        role: str = "",
    ) -> None:
        with self._lock:
            self._seq += 1
            k = (str(session_id or "default"), server_key.server_url, server_key.slot_id)
            if k not in self._entries and len(self._entries) >= self.max_entries:
                oldest_key = min(self._entries, key=lambda key: self._entries[key].turn_seq)
                self._entries.pop(oldest_key, None)
            self._entries[k] = _SlotPrefixEntry(
                prefix_hash=prefix_hash,
                prefix_tokens=max(0, int(prefix_tokens)),
                role=str(role or ""),
                turn_seq=self._seq,
            )

    def match(
        self,
        *,
        session_id: str,
        server_key: ServerSlotKey,
        prefix_hash: str = "",
        prompt_tokens: int = 0,
    ) -> tuple[bool, int]:
        with self._lock:
            entry = self._entries.get(
                (str(session_id or "default"), server_key.server_url, server_key.slot_id)
            )
            if entry is None:
                return False, 0
            if prefix_hash and entry.prefix_hash and entry.prefix_hash != prefix_hash:
                return False, 0
            matched = min(max(0, int(prompt_tokens)), entry.prefix_tokens) if prompt_tokens else entry.prefix_tokens
            return matched > 0, matched


def score_server_slot_affinity(
    candidate_key: ServerSlotKey,
    *,
    warm_key: ServerSlotKey | None = None,
    prompt_tokens: int = 0,
    matched_prefix_tokens: int | None = None,
    cache_affinity_weight: float = 0.0,
    cold_reprefill_penalty_weight: float = 0.0,
    reference_tokens: int = 8192,
    enabled: bool | None = None,
) -> CacheAffinityEstimate:
    """Score cache-affinity bonus and cold re-prefill penalty for ``candidate_key``.

    When ``enabled`` (defaults to ``cache_affinity_stickiness_enabled()``) is ``False``,
    returns zero bonus and zero penalty so callers stay 100% invariant.
    """
    active = cache_affinity_stickiness_enabled() if enabled is None else bool(enabled)
    p_tokens = max(0, int(prompt_tokens))
    ref_tokens = max(1, int(reference_tokens))

    if not active:
        return CacheAffinityEstimate(
            server_key=candidate_key.canonical,
            server_url=candidate_key.server_url,
            slot_id=candidate_key.slot_id,
            warm_hit=False,
            matched_prefix_tokens=0,
            prompt_tokens=p_tokens,
            cold_reprefill_tokens=0,
            prefix_overlap_ratio=0.0,
            cache_affinity_bonus=0.0,
            cold_reprefill_penalty=0.0,
            net_affinity_adjustment=0.0,
        )

    is_warm = warm_key is not None and candidate_key == warm_key
    if matched_prefix_tokens is not None:
        matched = max(0, min(p_tokens, int(matched_prefix_tokens)))
    else:
        matched = p_tokens if is_warm else 0

    cold_tokens = max(0, p_tokens - matched)
    overlap_ratio = (matched / p_tokens) if p_tokens > 0 else (1.0 if is_warm else 0.0)
    cold_ratio = min(1.0, cold_tokens / ref_tokens) if cold_tokens > 0 else 0.0

    bonus = max(0.0, float(cache_affinity_weight)) * overlap_ratio
    penalty = max(0.0, float(cold_reprefill_penalty_weight)) * cold_ratio
    return CacheAffinityEstimate(
        server_key=candidate_key.canonical,
        server_url=candidate_key.server_url,
        slot_id=candidate_key.slot_id,
        warm_hit=is_warm or matched > 0,
        matched_prefix_tokens=matched,
        prompt_tokens=p_tokens,
        cold_reprefill_tokens=cold_tokens,
        prefix_overlap_ratio=round(overlap_ratio, 6),
        cache_affinity_bonus=round(bonus, 6),
        cold_reprefill_penalty=round(penalty, 6),
        net_affinity_adjustment=round(bonus - penalty, 6),
    )


@dataclass
class SessionStickinessState:
    """Mutable per-session sticky routing state across conversation turns."""

    session_id: str = ""
    current_role: str = ""
    server_url: str = ""
    slot_id: int = 0
    prefix_tokens: int = 0
    turn_count: int = 0
    cumulative_cold_reprefill_tokens: int = 0
    cold_reprefill_tokens_saved: int = 0
    switches: int = 0
    flaps_prevented: int = 0
    role_trace: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StickinessDecision:
    """Outcome of evaluating session stickiness + cache-affinity hysteresis."""

    selected_role: str
    candidate_role: str
    current_role: str
    kept_sticky: bool
    switched: bool
    same_physical_slot: bool
    quality_gap: float
    escalation_threshold: float
    cold_reprefill_penalty: float
    effective_threshold: float
    cold_reprefill_tokens: int
    cold_reprefill_tokens_saved: int
    cache_affinity_bonus: float
    reason: str


def evaluate_session_stickiness(
    state: SessionStickinessState,
    candidate_role: str,
    *,
    quality_gap: float = 0.0,
    prompt_tokens: int = 0,
    matched_prefix_tokens_on_candidate: int | None = None,
    server_urls: Mapping[str, str] | None = None,
    candidate_slot_id: int = 0,
    escalation_threshold: float = 0.15,
    cache_affinity_weight: float = 0.0,
    cold_reprefill_penalty_weight: float = 0.0,
    reference_tokens: int = 8192,
    enabled: bool | None = None,
) -> StickinessDecision:
    """Keep ``state.current_role`` across turns unless ``quality_gap`` beats hysteresis.

    Switch rule when active:
        ``switched = quality_gap > escalation_threshold + cold_reprefill_penalty``

    When ``candidate_role`` maps to the same physical ``(server_url, slot_id)`` as
    ``state.current_role``, ``cold_reprefill_tokens`` is 0 (shared server KV prefix).
    When ``enabled`` is False (default flag off), returns ``candidate_role`` unchanged
    with zero bonus and zero penalty.
    """
    active = cache_affinity_stickiness_enabled() if enabled is None else bool(enabled)
    cand_role = str(candidate_role or "").strip()
    curr_role = str(state.current_role or "").strip()
    p_tokens = max(0, int(prompt_tokens))
    q_gap = float(quality_gap)
    base_thresh = max(0.0, float(escalation_threshold))

    cand_key = resolve_server_slot(cand_role, server_urls=server_urls, slot_id=candidate_slot_id)
    if state.server_url:
        curr_key = ServerSlotKey(server_url=state.server_url, slot_id=state.slot_id)
    elif curr_role:
        curr_key = resolve_server_slot(curr_role, server_urls=server_urls, slot_id=state.slot_id)
    else:
        curr_key = cand_key

    if not active:
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=bool(curr_role and cand_role == curr_role),
            switched=bool(curr_role and cand_role != curr_role),
            same_physical_slot=(curr_key == cand_key),
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=0.0,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=0,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=0.0,
            reason="flag_off",
        )

    state.turn_count += 1

    # First turn / uninitialized session state.
    if not curr_role:
        state.current_role = cand_role
        state.server_url = cand_key.server_url
        state.slot_id = cand_key.slot_id
        state.prefix_tokens = p_tokens
        state.role_trace.append(cand_role)
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role="",
            kept_sticky=False,
            switched=False,
            same_physical_slot=True,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=0.0,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=0,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=0.0,
            reason="initial_turn",
        )

    same_slot = curr_key == cand_key
    warm_est = score_server_slot_affinity(
        curr_key,
        warm_key=curr_key,
        prompt_tokens=p_tokens,
        matched_prefix_tokens=p_tokens,
        cache_affinity_weight=cache_affinity_weight,
        cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
        reference_tokens=reference_tokens,
        enabled=True,
    )

    if cand_role == curr_role:
        state.prefix_tokens = max(state.prefix_tokens, p_tokens)
        state.role_trace.append(curr_role)
        return StickinessDecision(
            selected_role=curr_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=True,
            switched=False,
            same_physical_slot=True,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=0.0,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=0,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=warm_est.cache_affinity_bonus,
            reason="same_role_warm_hit",
        )

    # Candidate differs from current role.
    matched_on_cand = (
        p_tokens
        if same_slot and matched_prefix_tokens_on_candidate is None
        else matched_prefix_tokens_on_candidate
    )
    cand_est = score_server_slot_affinity(
        cand_key,
        warm_key=curr_key,
        prompt_tokens=p_tokens,
        matched_prefix_tokens=matched_on_cand,
        cache_affinity_weight=cache_affinity_weight,
        cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
        reference_tokens=reference_tokens,
        enabled=True,
    )

    effective_threshold = round(base_thresh + cand_est.cold_reprefill_penalty, 6)
    if q_gap > effective_threshold:
        state.current_role = cand_role
        state.server_url = cand_key.server_url
        state.slot_id = cand_key.slot_id
        state.prefix_tokens = p_tokens
        state.switches += 1
        state.cumulative_cold_reprefill_tokens += cand_est.cold_reprefill_tokens
        state.role_trace.append(cand_role)
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=False,
            switched=True,
            same_physical_slot=same_slot,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=cand_est.cold_reprefill_penalty,
            effective_threshold=effective_threshold,
            cold_reprefill_tokens=cand_est.cold_reprefill_tokens,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=cand_est.cache_affinity_bonus,
            reason="quality_gap_exceeded_hysteresis",
        )

    # Hold sticky role to prevent flapping / cold re-prefill thrash.
    saved = cand_est.cold_reprefill_tokens
    state.flaps_prevented += 1
    state.cold_reprefill_tokens_saved += saved
    state.prefix_tokens = max(state.prefix_tokens, p_tokens)
    state.role_trace.append(curr_role)
    return StickinessDecision(
        selected_role=curr_role,
        candidate_role=cand_role,
        current_role=curr_role,
        kept_sticky=True,
        switched=False,
        same_physical_slot=same_slot,
        quality_gap=q_gap,
        escalation_threshold=base_thresh,
        cold_reprefill_penalty=cand_est.cold_reprefill_penalty,
        effective_threshold=effective_threshold,
        cold_reprefill_tokens=0,
        cold_reprefill_tokens_saved=saved,
        cache_affinity_bonus=warm_est.cache_affinity_bonus,
        reason="stickiness_held_below_threshold",
    )


__all__ = [
    "CacheAffinityEstimate",
    "PrefixSlotRegistry",
    "ServerSlotKey",
    "SessionStickinessState",
    "StickinessDecision",
    "cache_affinity_stickiness_enabled",
    "evaluate_session_stickiness",
    "load_kv_slot_retention_policy",
    "normalize_server_url",
    "prefix_digest",
    "resolve_server_slot",
    "score_server_slot_affinity",
]
