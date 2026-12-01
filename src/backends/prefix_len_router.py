"""Pre-call prompt-length fit router + SMG prefix-hash cache-affinity scorer.

Implements RTG-W27-PREFIX-LEN-ROUTER (superseding ``W-27``):

1. **LiteLLM-style pre-call fit check and ordered fallback** (``intake-1800#record``):
   Every candidate slot/instance is filtered BEFORE dispatch with the exact
   budget rule::

       prompt_tokens + effective_max_tokens + safety_margin <= slot.n_ctx
       and prompt_tokens < slot.n_ctx

   When exact tokenizer counts are not pre-supplied, the router falls back to
   ``estimate_tokens_conservative`` (3.0 chars/token ceil) from
   ``src/backends/context_limits.py`` so fit decisions err on the side of
   routing to a wider slot rather than risking an HTTP 400
   ``exceed_context_size_error``.

   Candidates are grouped into ordered fallback tiers (Tier 0: heterogeneous
   instances of the requested role such as ``:8070`` 16k vs ``:8080``/``:8180``
   64k; Tier 1+: ordered fallback roles such as ``ingest_long_context``
   128k–256k). If NO healthy candidate in ANY tier fits, the router returns a
   structured refusal (and converts it to ``ContextOverflowError`` with
   ``source="prefix_len_router"``) without issuing any HTTP request.

2. **SMG / SGLang-Router deterministic prefix-hash cache-affinity scoring**
   (``intake-1786#record``):
   Maintains a bounded per-instance chunked prefix-hash radix tree with
   deterministic LRU eviction. Among fitting, non-overloaded candidates in the
   winning tier, candidates are ranked by cache-affinity score minus load
   penalty, with anti-starvation overload diversion (``balance_abs_threshold``
   / ``balance_rel_threshold`` + saturation check), narrowest-fit bin-packing
   on cold ties, and balanced cold dispersion across identical-``n_ctx`` slots.

Strictly gated behind ``features().prefix_len_router`` (default ``False`` in
both test and production). When the flag is off, callers execute legacy
dispatch byte-identically.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from src.backends.context_limits import estimate_tokens_conservative
from src.exceptions import ContextOverflowError

logger = logging.getLogger(__name__)

SAFETY_MARGIN_ENV = "ORCHESTRATOR_PREFIX_LEN_ROUTER_SAFETY_MARGIN"
CHUNK_CHARS_ENV = "ORCHESTRATOR_PREFIX_LEN_ROUTER_CHUNK_CHARS"
MAX_ENTRIES_ENV = "ORCHESTRATOR_PREFIX_LEN_ROUTER_MAX_ENTRIES"

DEFAULT_SAFETY_MARGIN_TOKENS = 64
DEFAULT_GENERATION_BUDGET_TOKENS = 4096
DEFAULT_CHUNK_CHARS = 256
DEFAULT_MAX_PREFIX_ENTRIES_PER_INSTANCE = 512
DEFAULT_BALANCE_ABS_THRESHOLD = 2
DEFAULT_BALANCE_REL_THRESHOLD = 1.5
DEFAULT_AFFINITY_WEIGHT = 1.0
DEFAULT_LOAD_WEIGHT = 0.25
DEFAULT_MIN_MATCH_CHUNKS = 1
_HASH_HEX = 16


def prefix_len_router_enabled() -> bool:
    """Return True iff ``features().prefix_len_router`` is enabled (default off)."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().prefix_len_router)
    except Exception:  # noqa: BLE001 - unreadable features fails closed to off
        return False


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw.strip()))
    except (TypeError, ValueError):
        return default


def default_safety_margin_tokens() -> int:
    return _env_int(SAFETY_MARGIN_ENV, DEFAULT_SAFETY_MARGIN_TOKENS, minimum=0)


def _positive_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _nonneg_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def extract_request_prompt_text(request: Any, prompt: str | None = None) -> str:
    """Extract deterministic prompt text from a string, InferenceRequest, or TaskIR."""
    if request is not None:
        chat_payload = (
            request.get("chat_payload")
            if isinstance(request, dict)
            else getattr(request, "chat_payload", None)
        )
        if isinstance(chat_payload, dict) and (
            chat_payload.get("messages") or chat_payload.get("tools")
        ):
            canonical: dict[str, Any] = {}
            if chat_payload.get("tools"):
                canonical["tools"] = chat_payload["tools"]
            if chat_payload.get("messages"):
                canonical["messages"] = chat_payload["messages"]
            rendered = json.dumps(
                canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
            if isinstance(prompt, str) and len(prompt) > len(rendered):
                return prompt
            return rendered

    if isinstance(prompt, str) and prompt:
        return prompt

    if request is None:
        return ""

    if isinstance(request, dict):
        parts: list[str] = []
        for key in ("prompt", "context", "context_preview", "objective"):
            val = request.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
        inputs = request.get("inputs")
        if isinstance(inputs, list):
            for item in inputs:
                if isinstance(item, dict):
                    content = item.get("content")
                    if isinstance(content, str) and content:
                        parts.append(content)
                elif isinstance(item, str) and item:
                    parts.append(item)
        return "\n".join(parts)

    req_prompt = getattr(request, "prompt", None)
    req_context = getattr(request, "context", None)
    if isinstance(req_prompt, str) and isinstance(req_context, str) and req_context:
        return f"{req_prompt}\n{req_context}"
    if isinstance(req_prompt, str):
        return req_prompt
    if isinstance(req_context, str):
        return req_context
    return ""


def extract_request_prompt_tokens(request: Any) -> int | None:
    """Read an optional caller-supplied exact prompt token count from ``request``."""
    if request is None:
        return None
    if isinstance(request, dict):
        for key in ("exact_prompt_tokens", "prompt_tokens"):
            parsed = _nonneg_int_or_none(request.get(key))
            if parsed is not None:
                return parsed
        return None
    for attr in ("exact_prompt_tokens", "prompt_tokens"):
        parsed = _nonneg_int_or_none(getattr(request, attr, None))
        if parsed is not None:
            return parsed
    extra = getattr(request, "extra", None)
    if isinstance(extra, dict):
        for key in ("exact_prompt_tokens", "prompt_tokens"):
            parsed = _nonneg_int_or_none(extra.get(key))
            if parsed is not None:
                return parsed
    return None


def extract_request_max_tokens(request: Any, max_tokens: int | None = None) -> int | None:
    """Read requested output-token budget from explicit arg or request object."""
    if max_tokens is not None and not isinstance(max_tokens, bool):
        return int(max_tokens)
    if request is None:
        return None
    if isinstance(request, dict):
        for key in ("max_tokens", "n_tokens"):
            val = request.get(key)
            if val is not None and not isinstance(val, bool):
                try:
                    return int(val)
                except (TypeError, ValueError):
                    continue
        return None
    for attr in ("max_tokens", "n_tokens"):
        val = getattr(request, attr, None)
        if val is not None and not isinstance(val, bool):
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return None


def estimate_prompt_tokens(
    prompt_text: str | None,
    *,
    exact_prompt_tokens: int | None = None,
    tokenizer: Callable[[str], int] | None = None,
) -> tuple[int, str]:
    """Return ``(prompt_tokens, source)`` using exact count, tokenizer, or conservative fallback."""
    exact = _nonneg_int_or_none(exact_prompt_tokens)
    if exact is not None:
        return exact, "exact"
    text = prompt_text or ""
    if tokenizer is not None:
        try:
            counted = _nonneg_int_or_none(tokenizer(text))
            if counted is not None:
                return counted, "tokenizer"
        except Exception:  # noqa: BLE001 - fall back conservatively
            logger.debug("prefix_len_router: tokenizer failed, using conservative estimate", exc_info=True)
    return estimate_tokens_conservative(text), "conservative_estimate"


def effective_decode_budget(
    max_tokens: int | None,
    *,
    default_max_tokens: int = DEFAULT_GENERATION_BUDGET_TOKENS,
) -> int:
    """Normalise decode token reserve: negative/None uses ``default_max_tokens``; 0 stays 0."""
    if max_tokens is None or isinstance(max_tokens, bool):
        return max(0, int(default_max_tokens))
    val = int(max_tokens)
    if val < 0:
        return max(0, int(default_max_tokens))
    return val


@dataclass(frozen=True)
class FitCheckResult:
    """Result of a pre-call prompt-length fit check against a single slot."""

    fits: bool
    prompt_tokens: int
    max_tokens: int
    safety_margin: int
    required_tokens: int
    slot_n_ctx: int
    headroom: int
    reason: str = "fits"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fits": self.fits,
            "prompt_tokens": self.prompt_tokens,
            "max_tokens": self.max_tokens,
            "safety_margin": self.safety_margin,
            "required_tokens": self.required_tokens,
            "slot_n_ctx": self.slot_n_ctx,
            "headroom": self.headroom,
            "reason": self.reason,
        }


def check_slot_fit(
    prompt_tokens: int,
    max_tokens: int,
    slot_n_ctx: int,
    *,
    safety_margin: int = DEFAULT_SAFETY_MARGIN_TOKENS,
) -> FitCheckResult:
    """Exact pre-call fit check: ``prompt_tokens + max_tokens + safety_margin <= slot_n_ctx``.

    Also enforces ``prompt_tokens < slot_n_ctx`` to match llama-server's strict
    ``n_prompt >= n_ctx`` rejection rule even when ``max_tokens == 0`` and
    ``safety_margin == 0``.
    """
    p_tok = max(0, int(prompt_tokens))
    m_tok = max(0, int(max_tokens))
    margin = max(0, int(safety_margin))
    n_ctx = int(slot_n_ctx)
    required = p_tok + m_tok + margin
    headroom = n_ctx - required
    if n_ctx <= 0:
        return FitCheckResult(
            fits=False,
            prompt_tokens=p_tok,
            max_tokens=m_tok,
            safety_margin=margin,
            required_tokens=required,
            slot_n_ctx=n_ctx,
            headroom=headroom,
            reason="invalid_slot_n_ctx",
        )
    if p_tok >= n_ctx:
        return FitCheckResult(
            fits=False,
            prompt_tokens=p_tok,
            max_tokens=m_tok,
            safety_margin=margin,
            required_tokens=required,
            slot_n_ctx=n_ctx,
            headroom=headroom,
            reason="prompt_exceeds_n_ctx",
        )
    if required > n_ctx:
        return FitCheckResult(
            fits=False,
            prompt_tokens=p_tok,
            max_tokens=m_tok,
            safety_margin=margin,
            required_tokens=required,
            slot_n_ctx=n_ctx,
            headroom=headroom,
            reason="budget_exceeds_n_ctx",
        )
    return FitCheckResult(
        fits=True,
        prompt_tokens=p_tok,
        max_tokens=m_tok,
        safety_margin=margin,
        required_tokens=required,
        slot_n_ctx=n_ctx,
        headroom=headroom,
        reason="fits",
    )


# =============================================================================
# SMG / SGLang-Router Deterministic Prefix-Hash Radix/LRU Table
# =============================================================================


def chunk_prefix_hashes(
    text: str | None,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
) -> tuple[str, ...]:
    """Return chained cumulative SHA-256 hashes over fixed-size prompt chunks.

    Each hash ``h_i = H(h_{i-1} || chunk_i)[:16]`` binds the exact prefix
    ``text[:(i + 1) * chunk_chars]``. For non-empty prompts shorter than one
    chunk, emits a single domain-separated ``short:`` hash so identical short
    prompts still obtain deterministic cache affinity without colliding with
    full-chunk prefixes.
    """
    if not text:
        return ()
    step = max(16, int(chunk_chars))
    if len(text) < step:
        digest = hashlib.sha256(b"short:")
        digest.update(text.encode("utf-8", errors="surrogatepass"))
        return (f"s:{digest.hexdigest()[:_HASH_HEX]}",)

    digest = hashlib.sha256()
    out: list[str] = []
    for end in range(step, len(text) + 1, step):
        chunk = text[end - step : end]
        digest.update(chunk.encode("utf-8", errors="surrogatepass"))
        out.append(digest.hexdigest()[:_HASH_HEX])
    return tuple(out)


@dataclass(frozen=True)
class PrefixMatch:
    """Longest prefix match against one instance's radix cache."""

    matched_chunks: int
    total_chunks: int
    affinity_score: float
    matched_chars: int


class _RadixNode:
    __slots__ = ("chunk_hash", "depth", "parent", "children", "ref_count", "last_access_seq")

    def __init__(self, chunk_hash: str, depth: int, parent: "_RadixNode | None") -> None:
        self.chunk_hash = chunk_hash
        self.depth = depth
        self.parent = parent
        self.children: dict[str, _RadixNode] = {}
        self.ref_count: int = 0
        self.last_access_seq: int = 0


class _InstanceRadixTree:
    __slots__ = ("root", "entries", "node_count")

    def __init__(self) -> None:
        self.root = _RadixNode("", 0, None)
        # Keyed by (depth, terminal_hash) in deterministic LRU access order.
        self.entries: OrderedDict[tuple[int, str], _RadixNode] = OrderedDict()
        self.node_count: int = 0


class PrefixHashRadixCache:
    """Per-instance bounded prefix-hash radix tree with deterministic LRU eviction."""

    def __init__(
        self,
        *,
        chunk_chars: int | None = None,
        max_entries_per_instance: int | None = None,
    ) -> None:
        self.chunk_chars = max(
            16,
            int(chunk_chars)
            if chunk_chars is not None
            else _env_int(CHUNK_CHARS_ENV, DEFAULT_CHUNK_CHARS, minimum=16),
        )
        self.max_entries_per_instance = max(
            1,
            int(max_entries_per_instance)
            if max_entries_per_instance is not None
            else _env_int(MAX_ENTRIES_ENV, DEFAULT_MAX_PREFIX_ENTRIES_PER_INSTANCE, minimum=1),
        )
        self._lock = threading.Lock()
        self._trees: dict[str, _InstanceRadixTree] = {}
        self._seq: int = 0
        self._evictions: int = 0

    def hash_prompt(self, prompt: str | None) -> tuple[str, ...]:
        return chunk_prefix_hashes(prompt, chunk_chars=self.chunk_chars)

    def match_hashes(self, instance_id: str, hashes: Sequence[str]) -> PrefixMatch:
        total = len(hashes)
        if total == 0:
            return PrefixMatch(0, 0, 0.0, 0)
        with self._lock:
            tree = self._trees.get(instance_id)
            if tree is None:
                return PrefixMatch(0, total, 0.0, 0)
            cur = tree.root
            matched = 0
            for h in hashes:
                nxt = cur.children.get(h)
                if nxt is None:
                    break
                cur = nxt
                matched += 1
        return PrefixMatch(
            matched_chunks=matched,
            total_chunks=total,
            affinity_score=matched / total,
            matched_chars=matched * self.chunk_chars,
        )

    def match(self, instance_id: str, prompt: str | None) -> PrefixMatch:
        return self.match_hashes(instance_id, self.hash_prompt(prompt))

    def record_hashes(self, instance_id: str, hashes: Sequence[str]) -> None:
        if not instance_id or not hashes:
            return
        key = (len(hashes), hashes[-1])
        with self._lock:
            self._seq += 1
            seq = self._seq
            tree = self._trees.get(instance_id)
            if tree is None:
                tree = _InstanceRadixTree()
                self._trees[instance_id] = tree

            existing = tree.entries.get(key)
            if existing is not None:
                tree.entries.move_to_end(key)
                cur: _RadixNode | None = existing
                while cur is not None and cur.parent is not None:
                    cur.last_access_seq = seq
                    cur = cur.parent
                return

            cur = tree.root
            for depth, h in enumerate(hashes, start=1):
                nxt = cur.children.get(h)
                if nxt is None:
                    nxt = _RadixNode(h, depth, cur)
                    cur.children[h] = nxt
                    tree.node_count += 1
                nxt.ref_count += 1
                nxt.last_access_seq = seq
                cur = nxt
            tree.entries[key] = cur

            while len(tree.entries) > self.max_entries_per_instance:
                _ev_key, ev_leaf = tree.entries.popitem(last=False)
                self._evictions += 1
                prune: _RadixNode | None = ev_leaf
                while prune is not None and prune.parent is not None:
                    prune.ref_count -= 1
                    parent = prune.parent
                    if prune.ref_count <= 0:
                        if parent.children.pop(prune.chunk_hash, None) is not None:
                            tree.node_count = max(0, tree.node_count - 1)
                    prune = parent

    def record(self, instance_id: str, prompt: str | None) -> None:
        self.record_hashes(instance_id, self.hash_prompt(prompt))

    def clear(self, instance_id: str | None = None) -> None:
        with self._lock:
            if instance_id is None:
                self._trees.clear()
                self._seq = 0
                self._evictions = 0
            else:
                self._trees.pop(instance_id, None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "chunk_chars": self.chunk_chars,
                "max_entries_per_instance": self.max_entries_per_instance,
                "instances": len(self._trees),
                "evictions": self._evictions,
                "per_instance": {
                    inst_id: {
                        "entries": len(tree.entries),
                        "nodes": tree.node_count,
                    }
                    for inst_id, tree in sorted(self._trees.items())
                },
            }


# =============================================================================
# Slot Candidate, Evaluation & PrefixLenRouter
# =============================================================================


@dataclass(frozen=True)
class SlotCandidate:
    """One routable serving instance or fallback role slot."""

    instance_id: str
    role: str
    n_ctx: int | None
    url: str = ""
    tier: int = 0
    priority: int = 0
    in_flight: int = 0
    max_concurrency: int = 1
    healthy: bool = True
    internal_idx: int | None = None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Audit record for one evaluated candidate during routing."""

    instance_id: str
    role: str
    tier: int
    n_ctx: int | None
    healthy: bool
    fits: bool
    in_flight: int
    max_concurrency: int
    overloaded: bool
    matched_chunks: int
    cache_affinity: float
    score: float
    status: str  # selected | eligible | unhealthy | n_ctx_exceeded | overloaded_deprioritized | deferred_unknown_n_ctx

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "role": self.role,
            "tier": self.tier,
            "n_ctx": self.n_ctx,
            "healthy": self.healthy,
            "fits": self.fits,
            "in_flight": self.in_flight,
            "max_concurrency": self.max_concurrency,
            "overloaded": self.overloaded,
            "matched_chunks": self.matched_chunks,
            "cache_affinity": round(self.cache_affinity, 6),
            "score": round(self.score, 6),
            "status": self.status,
        }


@dataclass(frozen=True)
class RouteDecision:
    """Outcome of a pre-call fit + ordered fallback + cache-affinity route."""

    admitted: bool
    selected: SlotCandidate | None
    tier_used: int | None
    fallback_used: bool
    cross_role_fallback: bool
    prompt_tokens: int
    token_source: str
    max_tokens: int
    safety_margin: int
    required_tokens: int
    cache_affinity: float
    matched_chunks: int
    total_chunks: int
    score: float
    overloaded_avoided: bool
    fit_verified: bool = True
    refusal_reason: str = ""
    max_available_n_ctx: int | None = None
    evaluations: tuple[CandidateEvaluation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "selected_instance": self.selected.instance_id if self.selected else None,
            "selected_role": self.selected.role if self.selected else None,
            "selected_url": self.selected.url if self.selected else None,
            "selected_n_ctx": self.selected.n_ctx if self.selected else None,
            "tier_used": self.tier_used,
            "fallback_used": self.fallback_used,
            "cross_role_fallback": self.cross_role_fallback,
            "prompt_tokens": self.prompt_tokens,
            "token_source": self.token_source,
            "max_tokens": self.max_tokens,
            "safety_margin": self.safety_margin,
            "required_tokens": self.required_tokens,
            "cache_affinity": round(self.cache_affinity, 6),
            "matched_chunks": self.matched_chunks,
            "total_chunks": self.total_chunks,
            "score": round(self.score, 6),
            "overloaded_avoided": self.overloaded_avoided,
            "fit_verified": self.fit_verified,
            "refusal_reason": self.refusal_reason,
            "max_available_n_ctx": self.max_available_n_ctx,
            "checked_candidates": len(self.evaluations),
        }


class PrefixLenRouter:
    """Pre-call length-aware + prefix-cache-affinity router across heterogeneous slots."""

    def __init__(
        self,
        *,
        safety_margin: int | None = None,
        default_max_tokens: int = DEFAULT_GENERATION_BUDGET_TOKENS,
        chunk_chars: int | None = None,
        max_entries_per_instance: int | None = None,
        balance_abs_threshold: int = DEFAULT_BALANCE_ABS_THRESHOLD,
        balance_rel_threshold: float = DEFAULT_BALANCE_REL_THRESHOLD,
        affinity_weight: float = DEFAULT_AFFINITY_WEIGHT,
        load_weight: float = DEFAULT_LOAD_WEIGHT,
        min_match_chunks: int = DEFAULT_MIN_MATCH_CHUNKS,
        prefer_narrowest_fit: bool = True,
        prefix_cache: PrefixHashRadixCache | None = None,
    ) -> None:
        self.safety_margin = (
            max(0, int(safety_margin))
            if safety_margin is not None
            else default_safety_margin_tokens()
        )
        self.default_max_tokens = max(0, int(default_max_tokens))
        self.balance_abs_threshold = max(1, int(balance_abs_threshold))
        self.balance_rel_threshold = max(1.0, float(balance_rel_threshold))
        self.affinity_weight = float(affinity_weight)
        self.load_weight = float(load_weight)
        self.min_match_chunks = max(1, int(min_match_chunks))
        self.prefer_narrowest_fit = bool(prefer_narrowest_fit)
        self.prefix_cache = (
            prefix_cache
            if prefix_cache is not None
            else PrefixHashRadixCache(
                chunk_chars=chunk_chars,
                max_entries_per_instance=max_entries_per_instance,
            )
        )
        self._lock = threading.Lock()
        self._dispatch_counts: dict[str, int] = {}
        self._stats = {
            "total_routes": 0,
            "admitted_routes": 0,
            "refusals": 0,
            "fit_fallbacks": 0,
            "cross_role_fallbacks": 0,
            "cache_affinity_hits": 0,
            "overload_diversions": 0,
        }

    def _is_overloaded(self, candidate: SlotCandidate, min_load: int) -> bool:
        cap = max(1, int(candidate.max_concurrency))
        load = max(0, int(candidate.in_flight))
        if load >= cap:
            return True
        if (load - min_load) >= self.balance_abs_threshold and load >= self.balance_rel_threshold * max(
            1, min_load
        ):
            return True
        return False

    def rank_candidates(
        self,
        candidates: Sequence[SlotCandidate],
        *,
        prompt: str | None = None,
        exact_prompt_tokens: int | None = None,
        max_tokens: int | None = None,
        primary_role: str = "",
        safety_margin: int | None = None,
        record_prefix: bool = True,
        tokenizer: Callable[[str], int] | None = None,
    ) -> tuple[RouteDecision, list[SlotCandidate]]:
        """Evaluate ordered fallback tiers and return ``(decision, ranked_fitting_candidates)``."""
        margin = self.safety_margin if safety_margin is None else max(0, int(safety_margin))
        p_tokens, token_source = estimate_prompt_tokens(
            prompt,
            exact_prompt_tokens=exact_prompt_tokens,
            tokenizer=tokenizer,
        )
        decode_budget = effective_decode_budget(
            max_tokens, default_max_tokens=self.default_max_tokens
        )
        required_tokens = p_tokens + decode_budget + margin
        hashes = self.prefix_cache.hash_prompt(prompt)
        total_chunks = len(hashes)

        if not candidates:
            decision = RouteDecision(
                admitted=False,
                selected=None,
                tier_used=None,
                fallback_used=False,
                cross_role_fallback=False,
                prompt_tokens=p_tokens,
                token_source=token_source,
                max_tokens=decode_budget,
                safety_margin=margin,
                required_tokens=required_tokens,
                cache_affinity=0.0,
                matched_chunks=0,
                total_chunks=total_chunks,
                score=0.0,
                overloaded_avoided=False,
                fit_verified=True,
                refusal_reason="no_candidates_configured",
                max_available_n_ctx=None,
                evaluations=(),
            )
            with self._lock:
                self._stats["total_routes"] += 1
                self._stats["refusals"] += 1
            return decision, []

        tiers: dict[int, list[tuple[int, SlotCandidate]]] = {}
        for pos, cand in enumerate(candidates):
            tiers.setdefault(int(cand.tier), []).append((pos, cand))

        evaluations: list[CandidateEvaluation] = []
        any_n_ctx_rejected = False
        any_known_n_ctx = any(c.n_ctx is not None for c in candidates)
        healthy_known_ctxs: list[int] = []
        all_known_ctxs: list[int] = []
        any_healthy = False

        with self._lock:
            dispatch_snapshot = dict(self._dispatch_counts)

        for tier_id in sorted(tiers):
            tier_entries = tiers[tier_id]
            known_fitting: list[tuple[int, SlotCandidate]] = []
            unknown_ctx: list[tuple[int, SlotCandidate]] = []

            for pos, cand in tier_entries:
                if cand.n_ctx is not None:
                    all_known_ctxs.append(int(cand.n_ctx))
                if not cand.healthy:
                    evaluations.append(
                        CandidateEvaluation(
                            instance_id=cand.instance_id,
                            role=cand.role,
                            tier=tier_id,
                            n_ctx=cand.n_ctx,
                            healthy=False,
                            fits=False,
                            in_flight=cand.in_flight,
                            max_concurrency=cand.max_concurrency,
                            overloaded=False,
                            matched_chunks=0,
                            cache_affinity=0.0,
                            score=0.0,
                            status="unhealthy",
                        )
                    )
                    continue

                any_healthy = True
                if cand.n_ctx is None:
                    unknown_ctx.append((pos, cand))
                    continue

                healthy_known_ctxs.append(int(cand.n_ctx))
                fit = check_slot_fit(
                    p_tokens, decode_budget, int(cand.n_ctx), safety_margin=margin
                )
                if not fit.fits:
                    any_n_ctx_rejected = True
                    evaluations.append(
                        CandidateEvaluation(
                            instance_id=cand.instance_id,
                            role=cand.role,
                            tier=tier_id,
                            n_ctx=cand.n_ctx,
                            healthy=True,
                            fits=False,
                            in_flight=cand.in_flight,
                            max_concurrency=cand.max_concurrency,
                            overloaded=False,
                            matched_chunks=0,
                            cache_affinity=0.0,
                            score=0.0,
                            status="n_ctx_exceeded",
                        )
                    )
                    continue
                known_fitting.append((pos, cand))

            if known_fitting:
                eligible = known_fitting
                fit_verified = True
                for _pos, ucand in unknown_ctx:
                    evaluations.append(
                        CandidateEvaluation(
                            instance_id=ucand.instance_id,
                            role=ucand.role,
                            tier=tier_id,
                            n_ctx=None,
                            healthy=True,
                            fits=True,
                            in_flight=ucand.in_flight,
                            max_concurrency=ucand.max_concurrency,
                            overloaded=False,
                            matched_chunks=0,
                            cache_affinity=0.0,
                            score=0.0,
                            status="deferred_unknown_n_ctx",
                        )
                    )
            elif unknown_ctx and not any_n_ctx_rejected and not any_known_n_ctx:
                # Fail-open only when telemetry is completely absent (no known n_ctx anywhere).
                eligible = unknown_ctx
                fit_verified = False
            else:
                # No fitting candidate in this tier; fall through to the next ordered tier.
                for _pos, ucand in unknown_ctx:
                    evaluations.append(
                        CandidateEvaluation(
                            instance_id=ucand.instance_id,
                            role=ucand.role,
                            tier=tier_id,
                            n_ctx=None,
                            healthy=True,
                            fits=False,
                            in_flight=ucand.in_flight,
                            max_concurrency=ucand.max_concurrency,
                            overloaded=False,
                            matched_chunks=0,
                            cache_affinity=0.0,
                            score=0.0,
                            status="deferred_unknown_n_ctx",
                        )
                    )
                continue

            min_load = min(max(0, c.in_flight) for _, c in eligible)
            scored_non_overloaded: list[tuple[tuple[Any, ...], SlotCandidate, PrefixMatch, float, bool]] = []
            scored_overloaded: list[tuple[tuple[Any, ...], SlotCandidate, PrefixMatch, float, bool]] = []

            for pos, cand in eligible:
                match = self.prefix_cache.match_hashes(cand.instance_id, hashes)
                eff_affinity = (
                    match.affinity_score if match.matched_chunks >= self.min_match_chunks else 0.0
                )
                cap = max(1, int(cand.max_concurrency))
                load = max(0, int(cand.in_flight))
                load_ratio = load / cap
                overloaded = self._is_overloaded(cand, min_load)
                score = self.affinity_weight * eff_affinity - self.load_weight * load_ratio

                narrowest_key = -(int(cand.n_ctx) if cand.n_ctx is not None else 10**9)
                cold_balance_key = (
                    -dispatch_snapshot.get(cand.instance_id, 0) if eff_affinity == 0.0 else 0
                )
                rank_key = (
                    round(score, 9),
                    -load,
                    match.matched_chunks,
                    narrowest_key if self.prefer_narrowest_fit else 0,
                    cold_balance_key,
                    -int(cand.priority),
                    -pos,
                )
                entry = (rank_key, cand, match, score, overloaded)
                if overloaded:
                    scored_overloaded.append(entry)
                else:
                    scored_non_overloaded.append(entry)

            overloaded_avoided = False
            if scored_non_overloaded:
                scored_non_overloaded.sort(key=lambda item: item[0], reverse=True)
                scored_overloaded.sort(key=lambda item: item[0], reverse=True)
                if scored_overloaded:
                    best_overloaded_aff = max(item[2].affinity_score for item in scored_overloaded)
                    winner_aff = scored_non_overloaded[0][2].affinity_score
                    overloaded_avoided = best_overloaded_aff > winner_aff or bool(scored_overloaded)
                ordered_entries = scored_non_overloaded + scored_overloaded
            else:
                # Every fitting slot is busy/saturated: pick least-loaded fitting slot
                # with cache affinity as tie-breaker so we never drop a fitting request.
                scored_overloaded.sort(
                    key=lambda item: (
                        -max(0, item[1].in_flight),
                        round(item[3], 9),
                        item[2].matched_chunks,
                        -int(item[1].priority),
                    ),
                    reverse=True,
                )
                ordered_entries = scored_overloaded

            winner_key, winner, winner_match, winner_score, _winner_ov = ordered_entries[0]
            _ = winner_key
            for idx, (_rk, cand, match, score, ov) in enumerate(ordered_entries):
                if idx == 0:
                    status = "selected"
                elif ov and scored_non_overloaded:
                    status = "overloaded_deprioritized"
                else:
                    status = "eligible"
                evaluations.append(
                    CandidateEvaluation(
                        instance_id=cand.instance_id,
                        role=cand.role,
                        tier=tier_id,
                        n_ctx=cand.n_ctx,
                        healthy=True,
                        fits=True,
                        in_flight=cand.in_flight,
                        max_concurrency=cand.max_concurrency,
                        overloaded=ov,
                        matched_chunks=match.matched_chunks,
                        cache_affinity=match.affinity_score,
                        score=score,
                        status=status,
                    )
                )

            cross_role_fallback = bool(primary_role) and (winner.role != primary_role)
            fallback_used = tier_id > 0 or any_n_ctx_rejected or cross_role_fallback
            eff_winner_affinity = (
                winner_match.affinity_score
                if winner_match.matched_chunks >= self.min_match_chunks
                else 0.0
            )
            max_avail = max(healthy_known_ctxs) if healthy_known_ctxs else (
                max(all_known_ctxs) if all_known_ctxs else None
            )

            decision = RouteDecision(
                admitted=True,
                selected=winner,
                tier_used=tier_id,
                fallback_used=fallback_used,
                cross_role_fallback=cross_role_fallback,
                prompt_tokens=p_tokens,
                token_source=token_source,
                max_tokens=decode_budget,
                safety_margin=margin,
                required_tokens=required_tokens,
                cache_affinity=eff_winner_affinity,
                matched_chunks=winner_match.matched_chunks,
                total_chunks=total_chunks,
                score=winner_score,
                overloaded_avoided=overloaded_avoided,
                fit_verified=fit_verified,
                refusal_reason="",
                max_available_n_ctx=max_avail,
                evaluations=tuple(evaluations),
            )
            if record_prefix:
                self.record_dispatch(winner.instance_id, hashes=hashes)

            with self._lock:
                self._stats["total_routes"] += 1
                self._stats["admitted_routes"] += 1
                if fallback_used:
                    self._stats["fit_fallbacks"] += 1
                if cross_role_fallback:
                    self._stats["cross_role_fallbacks"] += 1
                if eff_winner_affinity > 0.0:
                    self._stats["cache_affinity_hits"] += 1
                if overloaded_avoided:
                    self._stats["overload_diversions"] += 1

            return decision, [item[1] for item in ordered_entries]

        # No tier had a fitting healthy candidate → structured refusal, zero HTTP 400.
        refusal_reason = (
            "all_candidates_unhealthy"
            if not any_healthy
            else "context_overflow_no_fitting_slot"
        )
        max_avail = max(healthy_known_ctxs) if healthy_known_ctxs else (
            max(all_known_ctxs) if all_known_ctxs else None
        )
        decision = RouteDecision(
            admitted=False,
            selected=None,
            tier_used=None,
            fallback_used=False,
            cross_role_fallback=False,
            prompt_tokens=p_tokens,
            token_source=token_source,
            max_tokens=decode_budget,
            safety_margin=margin,
            required_tokens=required_tokens,
            cache_affinity=0.0,
            matched_chunks=0,
            total_chunks=total_chunks,
            score=0.0,
            overloaded_avoided=False,
            fit_verified=True,
            refusal_reason=refusal_reason,
            max_available_n_ctx=max_avail,
            evaluations=tuple(evaluations),
        )
        with self._lock:
            self._stats["total_routes"] += 1
            self._stats["refusals"] += 1
        return decision, []

    def route(
        self,
        candidates: Sequence[SlotCandidate],
        *,
        prompt: str | None = None,
        exact_prompt_tokens: int | None = None,
        max_tokens: int | None = None,
        primary_role: str = "",
        safety_margin: int | None = None,
        record_prefix: bool = True,
        tokenizer: Callable[[str], int] | None = None,
    ) -> RouteDecision:
        """Select a fitting, cache-affine candidate or return a structured refusal."""
        decision, _ranked = self.rank_candidates(
            candidates,
            prompt=prompt,
            exact_prompt_tokens=exact_prompt_tokens,
            max_tokens=max_tokens,
            primary_role=primary_role,
            safety_margin=safety_margin,
            record_prefix=record_prefix,
            tokenizer=tokenizer,
        )
        return decision

    def record_dispatch(
        self,
        instance_id: str,
        *,
        prompt: str | None = None,
        hashes: Sequence[str] | None = None,
    ) -> None:
        """Record a completed/admitted dispatch for prefix cache and cold balancing."""
        if not instance_id:
            return
        with self._lock:
            self._dispatch_counts[instance_id] = self._dispatch_counts.get(instance_id, 0) + 1
        if hashes is not None:
            self.prefix_cache.record_hashes(instance_id, hashes)
        elif prompt:
            self.prefix_cache.record(instance_id, prompt)

    @staticmethod
    def to_overflow_error(decision: RouteDecision, *, role: str = "") -> ContextOverflowError:
        """Build a structured ``ContextOverflowError`` from an unadmitted decision."""
        max_ctx = decision.max_available_n_ctx
        where = f" on role {role}" if role else ""
        msg = (
            f"context overflow (pre-call prefix_len_router refusal: {decision.refusal_reason})"
            f"{where}: prompt={decision.prompt_tokens} ({decision.token_source}) + "
            f"max_tokens={decision.max_tokens} + margin={decision.safety_margin} = "
            f"{decision.required_tokens} tokens exceeds max available slot n_ctx={max_ctx}; "
            f"never dispatched (0 HTTP 400)"
        )
        return ContextOverflowError(
            msg,
            kind=ContextOverflowError.REQUEST_TOO_LARGE,
            role=role,
            backend_url="",
            n_prompt_tokens=decision.prompt_tokens,
            n_ctx=max_ctx,
            http_status=None,
            server_message=decision.refusal_reason,
            source="prefix_len_router",
            recovery=[
                {
                    "step": "prefix_len_router_preflight",
                    "outcome": decision.refusal_reason,
                    "required_tokens": decision.required_tokens,
                    "prompt_tokens": decision.prompt_tokens,
                    "max_tokens": decision.max_tokens,
                    "safety_margin": decision.safety_margin,
                    "max_available_n_ctx": max_ctx,
                    "checked_candidates": len(decision.evaluations),
                }
            ],
        )

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["dispatch_counts"] = dict(self._dispatch_counts)
        out["prefix_cache"] = self.prefix_cache.stats()
        return out

    def reset(self) -> None:
        self.prefix_cache.clear()
        with self._lock:
            self._dispatch_counts.clear()
            for key in self._stats:
                self._stats[key] = 0


_global_router: PrefixLenRouter | None = None
_global_router_lock = threading.Lock()


def get_prefix_len_router() -> PrefixLenRouter:
    """Return the process-wide ``PrefixLenRouter`` singleton."""
    global _global_router
    with _global_router_lock:
        if _global_router is None:
            _global_router = PrefixLenRouter()
        return _global_router


def set_prefix_len_router(router: PrefixLenRouter | None) -> None:
    """Install (or with None, clear) the process-wide ``PrefixLenRouter``."""
    global _global_router
    with _global_router_lock:
        _global_router = router


def reset_prefix_len_router() -> None:
    """Reset the process-wide ``PrefixLenRouter`` (for tests)."""
    set_prefix_len_router(None)
