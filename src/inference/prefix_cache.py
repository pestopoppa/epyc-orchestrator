#!/usr/bin/env python3
"""Prefix caching infrastructure for RadixAttention-style KV reuse.

This module provides:
- PrefixRouter: Routes requests to slots based on prefix matching
- Prompt canonicalization for improved cache hit rates
- Cache metrics and monitoring

The design is inspired by SGLang's RadixAttention but adapted for
CPU inference via llama-server's slot-based caching.

Usage:
    from src.prefix_cache import PrefixRouter, canonicalize_prompt

    router = PrefixRouter(num_slots=4)

    # Route a prompt to an optimal slot
    slot_id = router.get_slot_for_prompt(prompt)

    # Canonicalize for better cache hits
    normalized = canonicalize_prompt(prompt)

See research/radix_attention_handoff.md for implementation plan.

RTG-58 P2 / KPF-23 decision (2026-10-04). ``PrefixRouter`` is kept as is, as
the legacy opt-in pin path (``ORCHESTRATOR_PREFIX_ROUTER_PIN_SLOTS=1``, UFH14-B4).
It is neither replaced nor wrapped by the prefix index
(``src/inference/prefix_index.py``, flag ``ORCHESTRATOR_PREFIX_INDEX``): the index
is a separate per-physical-server structure that the KV pool gate and the
serving record drive. With the index on and ``ORCHESTRATOR_PREFIX_INDEX_PIN=idle``,
``CachingBackend`` asks the index first and pins only a VERIFIED IDLE slot that
holds the request's longest prefix; otherwise this module behaves exactly as
before.

KPF-23 RECONCILED POLICY. (1) ``id_slot`` pinning is SESSION CONTINUITY ONLY: same
session -> its own slot, only when that slot is idle, never a hard pin that defers
(the UFH14-B4 failure mode). Prefix affinity does not need ``id_slot``: a
``--kv-unified`` server picks the fork source by LCP across all slots. (2) The
256-char hash routing is RETIRED on ``--kv-unified`` servers; it survives only as the
legacy opt-in pin path on non-unified servers. (3) ``canonicalize_prompt`` is
CONDITIONAL on INF-05 KV-6: it is kept only if KV-6 measures it cheap, and it never
runs on the default production path (pinning off).

UFH14-B4h (2026-10-05): with pinning off (the default) ``CachingBackend`` returns
before ``get_slot_for_prompt``, so ``canonicalize_prompt`` never runs on the
production path and costs nothing there.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Callable, Sequence

from src.inference.barter_slot_valuation import (
    DEFAULT_HORIZON_S,
    DEFAULT_PRESSURE_LAMBDA,
    DEFAULT_TAU_S,
    MAX_READY_CANDIDATES,
    SHORT_WAIT_TTL_S,
    GDNSuffixTruncationError,
    JointAdmissionDecision,
    PrefillCostProfile,
    ReadyWorkflow,
    ReclamationPlan,
    SlotRecoveryUnit,
    ToolWaitHistogram,
    WorkflowProgress,
    assert_no_gdn_suffix_truncation,
    evaluate_joint_slot_valuation,
    validate_reclamation_plan,
)

from src.features import features as _get_features

logger = logging.getLogger(__name__)


def barter_slot_valuation_enabled() -> bool:
    """Return True iff ``features().barter_slot_valuation`` is enabled (default off)."""
    try:
        return bool(_get_features().barter_slot_valuation)
    except Exception:  # noqa: BLE001 - unreadable == off
        return False


# =============================================================================
# Prompt Canonicalization (Phase C)
# =============================================================================


def canonicalize_prompt(prompt: str) -> str:
    """Normalize a prompt to maximize cache hits.

    Applies transformations that preserve semantic meaning while
    removing variation that would cause cache misses.

    Transformations:
    - Strip trailing whitespace
    - Normalize line endings (CRLF -> LF)
    - Normalize timestamps to [TIMESTAMP] placeholder
    - Normalize UUIDs to [UUID] placeholder
    - Collapse multiple blank lines

    Args:
        prompt: Raw prompt text.

    Returns:
        Canonicalized prompt.
    """
    # Strip trailing whitespace
    prompt = prompt.rstrip()

    # Normalize line endings
    prompt = prompt.replace("\r\n", "\n")
    prompt = prompt.replace("\r", "\n")

    # Normalize ISO timestamps: 2024-01-15T10:30:00 -> [TIMESTAMP]
    prompt = re.sub(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?",
        "[TIMESTAMP]",
        prompt,
    )

    # Normalize date-only: 2024-01-15 -> [DATE]
    prompt = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "[DATE]", prompt)

    # Normalize UUIDs: 550e8400-e29b-41d4-a716-446655440000 -> [UUID]
    prompt = re.sub(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        "[UUID]",
        prompt,
    )

    # Collapse multiple blank lines to single
    prompt = re.sub(r"\n{3,}", "\n\n", prompt)

    return prompt


# =============================================================================
# Prefix Router (Phase B)
# =============================================================================


@dataclass
class SlotState:
    """State tracked for a server slot."""

    slot_id: int
    prefix_hash: str = ""
    prefix_length: int = 0  # Chars in cached prefix
    last_access: float = field(default_factory=time.time)
    hit_count: int = 0
    miss_count: int = 0
    last_role: str | None = None
    last_session_id: str | None = None
    # ORCH-BARTER-SLOT-VAL-1 optional whole-slot recovery-unit metadata (unused when flag is off)
    workflow_id: str | None = None
    cached_tokens: int = 0
    shared_prefix_tokens: int = 0
    recovery_unit_bytes: int = 0
    is_hybrid_gdn: bool = True
    in_flight: bool = False
    tool_pending: bool = False
    tool_name: str | None = None
    tool_wait_start: float | None = None

    @property
    def hit_rate(self) -> float:
        """Hit rate for this slot."""
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0


class PrefixRouter:
    """Routes prompts to slots for optimal cache utilization.

    Uses prefix hashing to map prompts with similar beginnings to the
    same slot, enabling KV cache reuse. Implements LRU eviction when
    all slots are occupied with different prefixes.

    Algorithm:
    1. Hash the first N tokens/chars of the prompt
    2. If a slot exists with that prefix hash, return it (cache hit)
    3. Otherwise, allocate the LRU slot (cache miss)
    4. Update slot's prefix hash for future matching

    Attributes:
        num_slots: Number of server slots available.
        prefix_length: Characters to use for prefix hashing.
        slots: Mapping of slot_id to SlotState.
        prefix_to_slot: Mapping of prefix_hash to slot_id.
    """

    def __init__(
        self,
        num_slots: int = 4,
        prefix_length: int = 256,
        *,
        short_wait_ttl_s: float = SHORT_WAIT_TTL_S,
        tau_s: float = DEFAULT_TAU_S,
        pressure_lambda: float = DEFAULT_PRESSURE_LAMBDA,
        horizon_s: float = DEFAULT_HORIZON_S,
        cost_profile: PrefillCostProfile | None = None,
    ):
        """Initialize the prefix router.

        Args:
            num_slots: Number of server slots to manage.
            prefix_length: Number of characters to use for prefix hashing.
            short_wait_ttl_s: Minimum tool-wait hold duration (<1 s) preserved by
                Barter whole-slot valuation when ``barter_slot_valuation`` is on.
            tau_s: Positive reference time scale for Barter priority weights.
            pressure_lambda: Holding-cost pressure weight for Barter valuation.
            horizon_s: Discounting horizon for tool-wait survival moments.
            cost_profile: Offline prefill/recovery-unit rebuild cost profile.
        """
        self.num_slots = num_slots
        self.prefix_length = prefix_length

        # Slot state tracking
        self.slots: dict[int, SlotState] = {i: SlotState(slot_id=i) for i in range(num_slots)}

        # LRU order for eviction (slot_id -> None, ordered by access time)
        self._lru_order: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_slots))

        # Prefix -> slot mapping for O(1) lookup
        self.prefix_to_slot: dict[str, int] = {}

        # Statistics
        self.total_routes = 0
        self.cache_hits = 0
        self.cache_misses = 0

        # ORCH-BARTER-SLOT-VAL-1 state (only consulted when feature flag is True)
        self.short_wait_ttl_s = short_wait_ttl_s
        self.tau_s = tau_s
        self.pressure_lambda = pressure_lambda
        self._barter_histogram = ToolWaitHistogram(horizon_s=horizon_s)
        self._barter_profile = cost_profile if cost_profile is not None else PrefillCostProfile()
        self._workflows: dict[str, WorkflowProgress] = {}
        self._slot_views: list[SlotRecoveryUnit] = [
            SlotRecoveryUnit(slot_id=i) for i in range(num_slots)
        ]

    def get_slot_for_prompt(
        self,
        prompt: str,
        canonicalize: bool = True,
        *,
        role: str | None = None,
        session_id: str | None = None,
        workflow_id: str | None = None,
        prompt_tokens: int | None = None,
        reusable_prefix_tokens: int = 0,
        recovery_unit_bytes: int = 0,
        is_hybrid_gdn: bool = True,
        now: float | None = None,
    ) -> int:
        """Get the optimal slot for a prompt.

        Routes the prompt to a slot that:
        1. Has the same prefix cached (cache hit), or
        2. Is the least recently used (cache miss with eviction) — or, when
           ``features().barter_slot_valuation`` is enabled, the lowest-cost legal
           whole-slot recovery unit respecting ``< 1 s`` short-wait TTL hold.

        Args:
            prompt: The prompt to route.
            canonicalize: Whether to canonicalize the prompt first.
            role: Role of this caller, retained as slot metadata.
            session_id: Session of this caller, retained as slot metadata.
                Identity does not partition prefixes or change LRU selection.
            workflow_id: Optional workflow ID for Barter cross-turn progress.
            prompt_tokens: Optional token count (estimated from chars if omitted).
            reusable_prefix_tokens: Optional reusable prefix depth.
            recovery_unit_bytes: Optional GDN recurrent-state + private KV bytes.
            is_hybrid_gdn: Whether the slot holds hybrid GDN state (forbids suffix cuts).
            now: Optional wall/monotonic timestamp for deterministic testing.

        Returns:
            Slot ID (0 to num_slots-1).
        """
        self.total_routes += 1

        # Canonicalize if requested
        if canonicalize:
            prompt = canonicalize_prompt(prompt)

        # Hash the prefix
        prefix_hash = self._hash_prefix(prompt)

        # Check for existing slot with this prefix
        if prefix_hash in self.prefix_to_slot:
            slot_id = self.prefix_to_slot[prefix_hash]
            slot = self.slots[slot_id]
            slot.last_role = role
            slot.last_session_id = session_id
            slot.hit_count += 1
            slot.last_access = now if now is not None else time.time()
            if barter_slot_valuation_enabled():
                slot.tool_pending = False
                slot.tool_name = None
                slot.tool_wait_start = None
                if workflow_id is not None:
                    slot.workflow_id = workflow_id
                if prompt_tokens is not None and prompt_tokens > slot.cached_tokens:
                    slot.cached_tokens = prompt_tokens
                if recovery_unit_bytes > 0:
                    slot.recovery_unit_bytes = recovery_unit_bytes
                slot.is_hybrid_gdn = is_hybrid_gdn
            self._touch_lru(slot_id)
            self.cache_hits += 1
            logger.debug(f"Cache HIT: slot {slot_id} for prefix {prefix_hash[:8]}...")
            return slot_id

        # Cache miss - allocate via Barter whole-slot valuation when flag is on,
        # otherwise legacy LRU (zero behavior change when flag is off).
        if barter_slot_valuation_enabled():
            est_tokens = prompt_tokens if prompt_tokens is not None else max(1, len(prompt) // 4)
            slot_id = self._allocate_slot_barter(
                prefix_hash,
                workflow_id=workflow_id,
                prompt_tokens=est_tokens,
                reusable_prefix_tokens=reusable_prefix_tokens,
                recovery_unit_bytes=recovery_unit_bytes,
                is_hybrid_gdn=is_hybrid_gdn,
                now=now,
            )
        else:
            slot_id = self._allocate_slot(prefix_hash)
        self.slots[slot_id].last_role = role
        self.slots[slot_id].last_session_id = session_id
        self.cache_misses += 1
        logger.debug(f"Cache MISS: allocated slot {slot_id} for prefix {prefix_hash[:8]}...")
        return slot_id

    def _hash_prefix(self, prompt: str) -> str:
        """Hash the prefix of a prompt for slot matching.

        Args:
            prompt: The prompt to hash.

        Returns:
            SHA-256 hex digest of the prefix.
        """
        prefix = prompt[: self.prefix_length]
        return hashlib.sha256(prefix.encode("utf-8")).hexdigest()

    def _allocate_slot(self, prefix_hash: str) -> int:
        """Allocate a slot for a new prefix (LRU eviction).

        Args:
            prefix_hash: Hash of the new prefix.

        Returns:
            Allocated slot ID.
        """
        # Get LRU slot (first in OrderedDict)
        slot_id = next(iter(self._lru_order))

        # Evict old prefix mapping if exists
        old_slot = self.slots[slot_id]
        if old_slot.prefix_hash and old_slot.prefix_hash in self.prefix_to_slot:
            del self.prefix_to_slot[old_slot.prefix_hash]

        # Update slot state
        old_slot.prefix_hash = prefix_hash
        old_slot.last_access = time.time()
        old_slot.miss_count += 1

        # Update mappings
        self.prefix_to_slot[prefix_hash] = slot_id
        self._touch_lru(slot_id)

        return slot_id

    def _touch_lru(self, slot_id: int) -> None:
        """Move a slot to the end of the LRU order (most recently used).

        Args:
            slot_id: Slot to touch.
        """
        self._lru_order.move_to_end(slot_id)

    # -------------------------------------------------------------------------
    # ORCH-BARTER-SLOT-VAL-1: Whole-slot joint (ready, victim) valuation
    # -------------------------------------------------------------------------

    def _slot_snapshots(self) -> list[SlotRecoveryUnit]:
        """Populate reusable SlotRecoveryUnit views in LRU order (zero allocations)."""
        views = self._slot_views
        workflows = self._workflows
        slots = self.slots
        for rank, sid in enumerate(self._lru_order):
            s = slots[sid]
            v = views[rank]
            v.slot_id = sid
            v.prefix_hash = s.prefix_hash
            v.workflow_id = s.workflow_id
            v.cached_tokens = s.cached_tokens
            v.shared_prefix_tokens = s.shared_prefix_tokens
            v.recovery_unit_bytes = s.recovery_unit_bytes
            v.is_hybrid_gdn = s.is_hybrid_gdn
            v.in_flight = s.in_flight
            v.tool_pending = s.tool_pending
            v.tool_name = s.tool_name
            v.tool_wait_start = s.tool_wait_start
            if s.workflow_id and workflows:
                wf = workflows.get(s.workflow_id)
                if wf is not None:
                    v.workflow_eligible_wait_s = wf.eligible_wait_s
                    v.workflow_useful_service_s = wf.useful_service_s
                else:
                    v.workflow_eligible_wait_s = 0.0
                    v.workflow_useful_service_s = 0.0
            else:
                v.workflow_eligible_wait_s = 0.0
                v.workflow_useful_service_s = 0.0
            v.lru_rank = rank
        return views

    def _commit_whole_slot(
        self,
        slot_id: int,
        prefix_hash: str,
        *,
        workflow_id: str | None = None,
        cached_tokens: int = 0,
        recovery_unit_bytes: int = 0,
        is_hybrid_gdn: bool = True,
        role: str | None = None,
        session_id: str | None = None,
        now: float | None = None,
        is_hit: bool = False,
    ) -> int:
        """Commit a whole-slot assignment (full recovery-unit replacement on miss)."""
        slot = self.slots[slot_id]
        if not is_hit:
            if slot.prefix_hash and slot.prefix_hash in self.prefix_to_slot:
                del self.prefix_to_slot[slot.prefix_hash]
            slot.prefix_hash = prefix_hash
            slot.miss_count += 1
            self.prefix_to_slot[prefix_hash] = slot_id
        else:
            slot.hit_count += 1
        slot.last_access = now if now is not None else time.time()
        slot.last_role = role
        slot.last_session_id = session_id
        slot.workflow_id = workflow_id
        slot.cached_tokens = cached_tokens
        slot.shared_prefix_tokens = 0
        slot.recovery_unit_bytes = recovery_unit_bytes
        slot.is_hybrid_gdn = is_hybrid_gdn
        slot.tool_pending = False
        slot.tool_name = None
        slot.tool_wait_start = None
        self._touch_lru(slot_id)
        return slot_id

    def _allocate_slot_barter(
        self,
        prefix_hash: str,
        *,
        workflow_id: str | None = None,
        prompt_tokens: int = 1,
        reusable_prefix_tokens: int = 0,
        recovery_unit_bytes: int = 0,
        is_hybrid_gdn: bool = True,
        now: float | None = None,
    ) -> int:
        """Whole-slot miss allocation via Barter valuation (respects <1 s TTL hold)."""
        ts = now if now is not None else time.time()
        wf = self._workflows.get(workflow_id) if workflow_id else None
        req = ReadyWorkflow(
            workflow_id=workflow_id or prefix_hash[:12],
            prefix_hash=prefix_hash,
            prompt_tokens=prompt_tokens,
            reusable_prefix_tokens=reusable_prefix_tokens,
            eligible_wait_s=wf.eligible_wait_s if wf is not None else 0.0,
            useful_service_s=wf.useful_service_s if wf is not None else 0.0,
            recovery_unit_bytes=recovery_unit_bytes,
            is_hybrid_gdn=is_hybrid_gdn,
        )
        decision = evaluate_joint_slot_valuation(
            (req,),
            self._slot_snapshots(),
            now=ts,
            histogram=self._barter_histogram,
            cost_profile=self._barter_profile,
            tau_s=self.tau_s,
            pressure_lambda=self.pressure_lambda,
            short_wait_ttl_s=self.short_wait_ttl_s,
            max_ready_candidates=1,
            allow_defer=False,
        )
        if decision.slot_id is not None:
            slot_id = decision.slot_id
        else:
            # All slots were in-flight or <1 s TTL-held; forced int fallback picks
            # the oldest non-in-flight slot (or overall LRU if all in-flight).
            slot_id = next(
                (sid for sid in self._lru_order if not self.slots[sid].in_flight),
                next(iter(self._lru_order)),
            )
        return self._commit_whole_slot(
            slot_id,
            prefix_hash,
            workflow_id=workflow_id,
            cached_tokens=prompt_tokens,
            recovery_unit_bytes=recovery_unit_bytes,
            is_hybrid_gdn=is_hybrid_gdn,
            now=ts,
            is_hit=False,
        )

    def mark_slot_in_flight(
        self,
        slot_id: int,
        in_flight: bool = True,
        *,
        workflow_id: str | None = None,
        cached_tokens: int | None = None,
        recovery_unit_bytes: int | None = None,
        is_hybrid_gdn: bool | None = None,
    ) -> None:
        """Update whether a slot has an active in-flight request."""
        slot = self.slots[slot_id]
        slot.in_flight = in_flight
        if in_flight:
            slot.tool_pending = False
            slot.tool_name = None
            slot.tool_wait_start = None
        if workflow_id is not None:
            slot.workflow_id = workflow_id
        if cached_tokens is not None:
            slot.cached_tokens = cached_tokens
        if recovery_unit_bytes is not None:
            slot.recovery_unit_bytes = recovery_unit_bytes
        if is_hybrid_gdn is not None:
            slot.is_hybrid_gdn = is_hybrid_gdn

    def mark_slot_tool_pending(
        self,
        slot_id: int,
        tool_name: str,
        *,
        now: float | None = None,
        workflow_id: str | None = None,
        cached_tokens: int | None = None,
        recovery_unit_bytes: int | None = None,
        is_hybrid_gdn: bool | None = None,
    ) -> None:
        """Mark a slot as holding retained state for a tool-pending workflow."""
        slot = self.slots[slot_id]
        slot.in_flight = False
        slot.tool_pending = True
        slot.tool_name = tool_name
        slot.tool_wait_start = now if now is not None else time.time()
        if workflow_id is not None:
            slot.workflow_id = workflow_id
        if cached_tokens is not None:
            slot.cached_tokens = cached_tokens
        if recovery_unit_bytes is not None:
            slot.recovery_unit_bytes = recovery_unit_bytes
        if is_hybrid_gdn is not None:
            slot.is_hybrid_gdn = is_hybrid_gdn

    def observe_tool_return(
        self,
        tool_name: str,
        wait_s: float,
        *,
        returned: bool = True,
    ) -> None:
        """Update per-tool survival histogram when a tool call finishes."""
        self._barter_histogram.observe(tool_name, wait_s, returned=returned)

    def record_workflow_progress(
        self,
        workflow_id: str,
        *,
        eligible_wait_delta_s: float = 0.0,
        useful_service_delta_s: float = 0.0,
        reprefill_delta_s: float = 0.0,
        completed_turn: bool = False,
    ) -> WorkflowProgress:
        """Accumulate non-resetting cross-turn workflow wait and useful service."""
        wf = self._workflows.get(workflow_id)
        if wf is None:
            wf = WorkflowProgress(workflow_id=workflow_id)
            self._workflows[workflow_id] = wf
        if eligible_wait_delta_s > 0.0:
            wf.eligible_wait_s += eligible_wait_delta_s
        if useful_service_delta_s > 0.0:
            wf.useful_service_s += useful_service_delta_s
        if reprefill_delta_s > 0.0:
            wf.reprefill_s += reprefill_delta_s
        if completed_turn:
            wf.completed_turns += 1
        return wf

    def truncate_slot_suffix(self, slot_id: int, keep_tokens: int) -> None:
        """Reject arbitrary GDN suffix truncation; whole recovery-unit eviction only."""
        slot = self.slots[slot_id]
        assert_no_gdn_suffix_truncation(
            slot.cached_tokens, keep_tokens, is_hybrid_gdn=slot.is_hybrid_gdn
        )
        if keep_tokens == 0:
            if slot.prefix_hash and slot.prefix_hash in self.prefix_to_slot:
                del self.prefix_to_slot[slot.prefix_hash]
            slot.prefix_hash = ""
            slot.cached_tokens = 0
            slot.shared_prefix_tokens = 0
            slot.recovery_unit_bytes = 0
            slot.workflow_id = None
            slot.tool_pending = False
            slot.tool_name = None
            slot.tool_wait_start = None

    def select_joint_admission(
        self,
        ready_workflows: Sequence[ReadyWorkflow],
        *,
        now: float | None = None,
        allow_defer: bool = True,
        commit: bool = False,
        max_ready_candidates: int = MAX_READY_CANDIDATES,
    ) -> JointAdmissionDecision:
        """Jointly select ``(ready_workflow, victim_slot)`` (or defer).

        When ``features().barter_slot_valuation`` is ``False`` (default),
        performs legacy FCFS + LRU slot selection with zero valuation overhead.
        When ``True``, runs the ``< 50 us`` whole-slot Barter/FlashStates
        joint valuation preserving ``< 1 s`` short-wait TTL hold and whole
        recovery-unit eviction.
        """
        ts = now if now is not None else time.time()
        if not ready_workflows:
            return JointAdmissionDecision(
                action="defer",
                workflow_id=None,
                slot_id=None,
                margin=0.0,
                opportunity=0.0,
                reclamation_cost=0.0,
                plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
            )

        if not barter_slot_valuation_enabled():
            # Legacy FCFS + LRU fallback (flag off = zero Barter behavior change).
            req = ready_workflows[0]
            if req.prefix_hash and req.prefix_hash in self.prefix_to_slot:
                sid = self.prefix_to_slot[req.prefix_hash]
                if not self.slots[sid].in_flight:
                    if commit:
                        self.total_routes += 1
                        self.cache_hits += 1
                        self._commit_whole_slot(
                            sid,
                            req.prefix_hash,
                            workflow_id=req.workflow_id,
                            cached_tokens=req.prompt_tokens,
                            recovery_unit_bytes=req.recovery_unit_bytes,
                            is_hybrid_gdn=req.is_hybrid_gdn,
                            role=req.role,
                            session_id=req.session_id,
                            now=ts,
                            is_hit=True,
                        )
                    return JointAdmissionDecision(
                        action="admit_hit",
                        workflow_id=req.workflow_id,
                        slot_id=sid,
                        margin=0.0,
                        opportunity=0.0,
                        reclamation_cost=0.0,
                        plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
                    )
            lru_sid = next(
                (sid for sid in self._lru_order if not self.slots[sid].in_flight),
                None,
            )
            if lru_sid is None:
                return JointAdmissionDecision(
                    action="defer",
                    workflow_id=None,
                    slot_id=None,
                    margin=0.0,
                    opportunity=0.0,
                    reclamation_cost=0.0,
                    plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
                )
            old = self.slots[lru_sid]
            action = "admit_free" if not old.prefix_hash else "admit_evict"
            plan = (
                ReclamationPlan(victim_slot_id=None, eviction_granularity="none")
                if action == "admit_free"
                else ReclamationPlan(
                    victim_slot_id=lru_sid,
                    eviction_granularity="whole_slot",
                    evicted_tokens=old.cached_tokens,
                    retained_tokens_after_cut=0,
                    is_hybrid_gdn=old.is_hybrid_gdn,
                )
            )
            if commit:
                self.total_routes += 1
                self.cache_misses += 1
                self._commit_whole_slot(
                    lru_sid,
                    req.prefix_hash,
                    workflow_id=req.workflow_id,
                    cached_tokens=req.prompt_tokens,
                    recovery_unit_bytes=req.recovery_unit_bytes,
                    is_hybrid_gdn=req.is_hybrid_gdn,
                    role=req.role,
                    session_id=req.session_id,
                    now=ts,
                    is_hit=False,
                )
            return JointAdmissionDecision(
                action=action,
                workflow_id=req.workflow_id,
                slot_id=lru_sid,
                margin=0.0,
                opportunity=0.0,
                reclamation_cost=0.0,
                plan=plan,
            )

        # Hydrate workflow progress onto ready candidates only when needed.
        workflows = self._workflows
        candidates: Sequence[ReadyWorkflow] = ready_workflows
        if workflows:
            need_hydrate = False
            for req in ready_workflows:
                if req.eligible_wait_s == 0.0 and req.useful_service_s == 0.0 and req.workflow_id in workflows:
                    need_hydrate = True
                    break
            if need_hydrate:
                hydrated: list[ReadyWorkflow] = []
                for req in ready_workflows:
                    wf = workflows.get(req.workflow_id)
                    if wf is not None and req.eligible_wait_s == 0.0 and req.useful_service_s == 0.0:
                        hydrated.append(
                            ReadyWorkflow(
                                workflow_id=req.workflow_id,
                                prefix_hash=req.prefix_hash,
                                prompt_tokens=req.prompt_tokens,
                                reusable_prefix_tokens=req.reusable_prefix_tokens,
                                eligible_wait_s=wf.eligible_wait_s,
                                useful_service_s=wf.useful_service_s,
                                recovery_unit_bytes=req.recovery_unit_bytes,
                                is_hybrid_gdn=req.is_hybrid_gdn,
                                role=req.role,
                                session_id=req.session_id,
                            )
                        )
                    else:
                        hydrated.append(req)
                candidates = hydrated

        decision = evaluate_joint_slot_valuation(
            candidates,
            self._slot_snapshots(),
            now=ts,
            histogram=self._barter_histogram,
            cost_profile=self._barter_profile,
            tau_s=self.tau_s,
            pressure_lambda=self.pressure_lambda,
            short_wait_ttl_s=self.short_wait_ttl_s,
            max_ready_candidates=max_ready_candidates,
            allow_defer=allow_defer,
        )
        if commit and decision.action != "defer" and decision.slot_id is not None:
            chosen = next(r for r in candidates if r.workflow_id == decision.workflow_id)
            is_hit = decision.action == "admit_hit"
            self.total_routes += 1
            if is_hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
            self._commit_whole_slot(
                decision.slot_id,
                chosen.prefix_hash,
                workflow_id=chosen.workflow_id,
                cached_tokens=chosen.prompt_tokens,
                recovery_unit_bytes=chosen.recovery_unit_bytes,
                is_hybrid_gdn=chosen.is_hybrid_gdn,
                role=chosen.role,
                session_id=chosen.session_id,
                now=ts,
                is_hit=is_hit,
            )
        return decision

    def get_stats(self) -> dict[str, float | int]:
        """Get routing statistics.

        Returns:
            Dictionary with hit rate, miss rate, and counts.
        """
        hit_rate = self.cache_hits / self.total_routes if self.total_routes > 0 else 0.0
        return {
            "total_routes": self.total_routes,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": hit_rate,
            "hit_rate_pct": hit_rate * 100,
        }

    def get_slot_stats(self) -> list[dict[str, int | float | str | None]]:
        """Get per-slot statistics.

        Returns:
            List of stats for each slot.
        """
        return [
            {
                "slot_id": slot.slot_id,
                "prefix_hash": slot.prefix_hash[:8] + "..." if slot.prefix_hash else "",
                "hit_count": slot.hit_count,
                "miss_count": slot.miss_count,
                "hit_rate": slot.hit_rate,
                "last_access": slot.last_access,
                "last_role": slot.last_role,
                "last_session_id": slot.last_session_id,
            }
            for slot in self.slots.values()
        ]

    def reset_stats(self) -> None:
        """Reset all routing statistics."""
        self.total_routes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        for slot in self.slots.values():
            slot.hit_count = 0
            slot.miss_count = 0

    def clear(self) -> None:
        """Clear all slot assignments and statistics."""
        self.reset_stats()
        self.prefix_to_slot.clear()
        for slot in self.slots.values():
            slot.prefix_hash = ""
            slot.prefix_length = 0
            slot.last_role = None
            slot.last_session_id = None
            slot.workflow_id = None
            slot.cached_tokens = 0
            slot.shared_prefix_tokens = 0
            slot.recovery_unit_bytes = 0
            slot.is_hybrid_gdn = True
            slot.in_flight = False
            slot.tool_pending = False
            slot.tool_name = None
            slot.tool_wait_start = None
        self._workflows.clear()
        self._barter_histogram.clear()


# =============================================================================
# Caching Backend Integration
# =============================================================================


class CachingBackend:
    """Wrapper that adds prefix caching to a LlamaServerBackend.

    Integrates PrefixRouter with the backend to automatically:
    - Route requests to optimal slots
    - Track cache performance metrics
    - Report savings from prefix reuse

    Usage:
        from src.backends.llama_server import LlamaServerBackend, ServerConfig
        from src.prefix_cache import CachingBackend, PrefixRouter

        backend = LlamaServerBackend(ServerConfig(base_url="http://localhost:8080"))
        router = PrefixRouter(num_slots=4)
        caching = CachingBackend(backend, router)

        result = caching.infer(role_config, request)
        print(f"Cache hit rate: {caching.get_hit_rate():.1%}")

    The Phase E hot-prefix persistence (``save_hot_prefixes`` / ``restore_hot_prefixes``
    / ``clear_saved_prefixes``, slot files under the server's ``--slot-save-path``) was
    deleted in UFH14-B4h (2026-10-05): it had no production caller, and a slot file
    carries no context checkpoints, so a restored prefix on a hybrid model cannot be
    partially reused. The server's own host-RAM prompt cache (``--cache-ram``) is the
    prefix store. ``--slot-save-path`` itself stays on the launch argv: KV migration
    (``src/backends/concurrency_aware.py``) saves and restores slot files under it.
    """

    def __init__(
        self,
        backend: "LlamaServerBackend",  # noqa: F821 - forward reference
        router: PrefixRouter | None = None,
        canonicalize: bool = True,
    ):
        """Initialize the caching wrapper.

        Args:
            backend: The LlamaServerBackend to wrap.
            router: PrefixRouter instance. Creates default if None.
            canonicalize: Whether to canonicalize prompts (pin path only).
        """
        self.backend = backend
        self.router = router if router is not None else PrefixRouter()
        self.canonicalize = canonicalize
        self.frontdoor_repl_bypass_count = 0

    def _frontdoor_repl_bypass_enabled(self) -> bool:
        raw = os.environ.get("ORCHESTRATOR_PREFIX_CACHE_BYPASS_FRONTDOOR_REPL", "1")
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _pin_slots_enabled() -> bool:
        """Whether the client-side PrefixRouter may pin ``id_slot`` (default: NO).

        UFH14-B4 (2026-10-03). Pinning is off by default because, against llama-server
        v10, it can only lose:

        * The router keys on the first 256 characters, and every root-LM prompt for a
          role starts with the same static system prompt, so all of a role's calls
          map to ONE slot. A pinned task whose slot is busy is DEFERRED by the server
          (``server-context.cpp:2444-2449``) even while other slots are free — the
          admission gates above, which count slots and tokens, cannot see that wait.
        * ``num_slots`` is one process-wide value (``ORCHESTRATOR_SERVER_NUM_SLOTS``,
          default 2), not each server's ``-np``.
        * The server already does token-level affinity on its own: LCP-similarity
          slot selection, then its host-RAM prompt cache (``--cache-ram``). Under
          ``--kv-unified`` idle slots are cleared after every launch
          (``server-context.cpp:2469-2484``), so a pinned slot holds nothing anyway.

        Set ``ORCHESTRATOR_PREFIX_ROUTER_PIN_SLOTS=1`` to restore the old behaviour.
        """
        raw = os.environ.get("ORCHESTRATOR_PREFIX_ROUTER_PIN_SLOTS", "0")
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    def _prefix_index_pin(self, request: "InferenceRequest") -> int | None:  # noqa: F821
        """RTG-58 P2 (c): the slot to pin from the prefix index, or None.

        Only with ``ORCHESTRATOR_PREFIX_INDEX=1`` and
        ``ORCHESTRATOR_PREFIX_INDEX_PIN=idle`` (default ``off``). Reconciled with
        UFH14-B4, which made the 256-char-hash pin opt-in because it sent every
        call of a role to ONE slot and v10 deferred it while other slots were
        free. This pin is never that: it names a slot only when the index has
        VERIFIED (via ``/slots``, within ``ORCHESTRATOR_PREFIX_INDEX_PIN_FRESH_S``)
        that the slot is IDLE and holds this request's longest prefix of at least
        ``ORCHESTRATOR_PREFIX_INDEX_PIN_MIN_TOKENS``. A caller's explicit slot_id
        wins; the chat lane never sends ``id_slot``, so it is never pinned.
        Never raises."""
        try:
            from src.inference import prefix_index

            if prefix_index.pin_policy() != "idle":
                return None
            if getattr(request, "slot_id", None) is not None:
                return None
            if getattr(request, "chat_payload", None) is not None:
                return None
            config = getattr(self.backend, "config", None)
            if config is None or getattr(config, "use_chat_completions", False):
                return None
            url = getattr(config, "base_url", "") or ""
            idx = prefix_index.peek_index(url)
            if idx is None:
                return None
            # Server truth first: the resolver's cached /slots (no extra HTTP
            # inside its TTL); None (live reads off) only ages the view.
            from src.backends.context_limits import get_context_limit_resolver

            idx.reconcile(get_context_limit_resolver().pool_occupancy(url))
            return idx.pin_candidate(
                prefix_index.key_text_for_request(request),
                min_tokens=prefix_index._env_int(
                    prefix_index.PIN_MIN_TOKENS_ENV, prefix_index.DEFAULT_PIN_MIN_TOKENS
                ),
                fresh_s=prefix_index._env_float(
                    prefix_index.PIN_FRESH_S_ENV, prefix_index.DEFAULT_PIN_FRESH_S
                ),
            )
        except Exception:
            return None

    def _should_bypass_slot_routing(self, request: "InferenceRequest") -> bool:  # noqa: F821
        """Return True when slot routing should be skipped for this request."""
        if not self._frontdoor_repl_bypass_enabled():
            return False
        role = (request.role or "").strip().lower()
        if role not in {"frontdoor", "role.frontdoor"}:
            return False
        stop_sequences = request.stop_sequences or []
        return "\n```\n" in stop_sequences

    def _backend_supports_streaming(self) -> bool:
        """Return True when wrapped backend provides a real stream API."""
        try:
            attr = inspect.getattr_static(self.backend, "infer_stream_text")
        except AttributeError:
            return False
        except Exception:
            attr = None
        if attr is None:
            return False
        return callable(getattr(self.backend, "infer_stream_text", None))

    def _request_with_slot(self, request: "InferenceRequest", slot_id: int | None):  # noqa: F821
        """Attach slot_id to dataclass or test-double request objects."""
        if is_dataclass(request):
            return replace(request, slot_id=slot_id)
        try:
            setattr(request, "slot_id", slot_id)
        except Exception:
            pass
        return request

    def infer(
        self,
        role_config: "RoleConfig",  # noqa: F821 - forward reference
        request: "InferenceRequest",  # noqa: F821 - forward reference
    ) -> "InferenceResult":  # noqa: F821 - forward reference
        """Run inference with automatic slot routing.

        Args:
            role_config: Configuration for the role/model.
            request: Inference request parameters.

        Returns:
            InferenceResult with output and metrics.
        """
        if self._should_bypass_slot_routing(request):
            self.frontdoor_repl_bypass_count += 1
            return self.backend.infer(role_config, self._request_with_slot(request, None))

        pinned = self._prefix_index_pin(request)
        if pinned is not None:
            return self.backend.infer(role_config, self._request_with_slot(request, pinned))

        if not self._pin_slots_enabled():
            # Server-side affinity (LCP + --cache-ram); an explicit caller slot_id is kept.
            return self.backend.infer(role_config, request)

        # Get optimal slot from prefix router
        prompt = request.prompt or ""
        slot_id = self.router.get_slot_for_prompt(
            prompt,
            canonicalize=self.canonicalize,
            role=request.role,
            session_id=getattr(request, "session_id", None),
        )

        # Pass computed slot_id to backend via request (id_slot in llama-server)
        routed_request = self._request_with_slot(request, slot_id)

        # Forward to backend
        # NOTE: Canonicalization is intentionally NOT applied to the actual prompt.
        # It is only used for cache key computation in get_slot_for_prompt() above.
        # Applying it here was a bug — it replaced ISO dates with "[DATE]" in the
        # prompt sent to the model, contaminating inference output.
        return self.backend.infer(role_config, routed_request)

    def infer_stream_text(
        self,
        role_config: "RoleConfig",  # noqa: F821
        request: "InferenceRequest",  # noqa: F821
        on_chunk=None,
    ) -> "InferenceResult":  # noqa: F821
        """Stream inference with prefix caching (delegates to backend)."""
        if not self._backend_supports_streaming():
            # Test doubles may expose dynamic attributes but no real streaming API.
            return self.infer(role_config, request)
        if self._should_bypass_slot_routing(request):
            self.frontdoor_repl_bypass_count += 1
            return self.backend.infer_stream_text(
                role_config,
                self._request_with_slot(request, None),
                on_chunk=on_chunk,
            )

        pinned = self._prefix_index_pin(request)
        if pinned is not None:
            return self.backend.infer_stream_text(
                role_config, self._request_with_slot(request, pinned), on_chunk=on_chunk
            )

        if not self._pin_slots_enabled():
            return self.backend.infer_stream_text(role_config, request, on_chunk=on_chunk)

        prompt = request.prompt or ""
        slot_id = self.router.get_slot_for_prompt(
            prompt,
            canonicalize=self.canonicalize,
            role=request.role,
            session_id=getattr(request, "session_id", None),
        )
        routed_request = self._request_with_slot(request, slot_id)
        return self.backend.infer_stream_text(role_config, routed_request, on_chunk=on_chunk)

    def get_hit_rate(self) -> float:
        """Get the current cache hit rate.

        Returns:
            Hit rate as a float (0.0 to 1.0).
        """
        stats = self.router.get_stats()
        return stats["hit_rate"]

    def get_stats(self) -> dict[str, float | int | list]:
        """Get combined statistics including per-slot details.

        Returns:
            Dictionary with router stats, backend stats, per-slot stats,
            and token savings percentage.
        """
        router_stats = self.router.get_stats()
        backend_stats = self.backend.get_cache_stats()

        return {
            # Router stats
            "router_total_routes": router_stats["total_routes"],
            "router_hit_rate": router_stats["hit_rate"],
            # Backend stats (actual cache performance)
            "backend_hit_rate": backend_stats.hit_rate / 100,
            "backend_token_savings": backend_stats.token_savings_rate / 100,
            "total_prompt_tokens": backend_stats.total_prompt_tokens,
            "cached_prompt_tokens": backend_stats.cached_prompt_tokens,
            # Per-slot stats (C4)
            "slot_stats": self.router.get_slot_stats(),
            # Convenience: token savings as a percentage (0-100)
            "token_savings_pct": backend_stats.token_savings_rate,
            # Bypass diagnostics for WS3A validation
            "frontdoor_repl_bypass_enabled": self._frontdoor_repl_bypass_enabled(),
            "frontdoor_repl_bypass_count": self.frontdoor_repl_bypass_count,
        }


# =============================================================================
# Utility Functions
# =============================================================================


def create_prefix_filter(
    patterns: list[str],
) -> Callable[[str], str]:
    """Create a custom prompt filter for domain-specific canonicalization.

    Args:
        patterns: List of regex patterns to normalize (replaced with [FILTERED]).

    Returns:
        Function that applies all filters to a prompt.
    """
    compiled = [(re.compile(p), "[FILTERED]") for p in patterns]

    def filter_prompt(prompt: str) -> str:
        result = prompt
        for pattern, replacement in compiled:
            result = pattern.sub(replacement, result)
        return result

    return filter_prompt
