"""Shared (unified) KV pool admission — queue, never oversubscribe.

See the block comment below for the failure it prevents and the design.
"""

from __future__ import annotations

import contextlib
import logging
import os
import math
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

from src.runtime.xproc_reservations import ReservationStore, ReservationUnavailable

logger = logging.getLogger(__name__)


# ── Shared (unified) KV pool admission ────────────────────────────────────
#
# The per-backend semaphores in src/api/admission.py count REQUESTS (== -np).
# Under --kv-unified that is not the binding constraint: every slot may take a
# request as large as the whole -c, and the server admits each one against slot
# n_ctx only
# (server-context.cpp:3303-3310) — it never checks the pool's occupancy. Two
# long requests (e.g. 120k + 90k on a 196608 pool) are both admitted, and when
# llama_decode runs out of cells the server purges idle slots, halves the batch
# to 1 and then fails EVERY in-flight request with "Context size has been
# exceeded." (:3759-3764, :2949-2951).
#
# So this is the PRIMARY mechanism, modelled on how vLLM/SGLang schedule a
# shared KV pool: never oversubscribe it. A request whose token reservation
# (prompt + generation budget) does not fit alongside the in-flight ones is
# QUEUED, not dispatched, strictly first-come-first-served per server (a
# stream of small requests cannot starve a waiting long one), until it fits or
# its own deadline / cancellation ends the wait. Retry-on-exhaustion in the
# inference layer (src/llm_primitives/context_recovery.py) is only the
# FALLBACK, for load this process cannot see (clients that bypass the
# orchestrator, e.g. opencode straight to :8083) and estimate error.
#
# A lone request is always admitted whatever its size — the server decides
# whether it fits one slot (HTTP 400 → reroute/typed error).
#
# ── One long prefill at a time, per server (2026-10-03, :8083 decision step 1) ─
#
# A long prefill shares the GPU with its neighbours' decode: on :8083 a slot
# decoding at 28.6 tok/s solo fell to 7.8 tok/s while a neighbour prefilled, and
# two concurrent cold prefills of 46,230 tokens took 395 s and 665 s instead of
# finishing one after the other (tmp/prefill-share-20261003/report.md §2, §4).
# So a request whose estimated prompt is at least LONG_PREFILL_TOKENS takes a
# per-server "long prefill" lease when admitted, and a second long request waits
# while the lease is held. The lease ends at the first sign the prefill is over
# (``prefill_done``: the caller saw the first output chunk), at ``release``, or
# when the prefill must be over at a conservative rate floor (PREFILL_FLOOR_TPS;
# a batch-transport caller never reports a first chunk, and holding the lease
# through its whole decode would serialise long decodes, which is not the rule).
#
# The wait is the same wait as the token wait above: one FCFS queue, bounded by
# the request's deadline / ORCHESTRATOR_KV_POOL_WAIT_S / cancellation, and the
# same queue bound. One refinement keeps short traffic moving: while EVERY
# request ahead of a ticket is a long one held back by the lease, a SHORT request
# may pass them if it fits with their reservations counted as already taken —
# so passing can never starve the long requests of pool tokens.
#
# ── KVU-15a: the lease is HOST-WIDE, and sized on NEW tokens (2026-10-03) ──────
#
# Cross-process. The API runs six uvicorn workers; a per-process lease let two
# of them start long prefills on one server seconds apart. The lease is now an
# exclusive flock on ``{tmp_dir}/kv_prefill_lease.{host}_{port}.lock``
# (src/runtime/long_prefill_lease.py — the same primitive and tmp dir as the
# per-region inference locks). The in-process record (``_prefill_lease``) still
# maps the lease to its ticket and expiry; the open file description held next
# to it is what other workers see. It is released on prefill_done (first chunk),
# release (completion, error, cancel, timeout — the caller's ``finally``), at the
# rate-floor expiry (a timer in the holding process, so an idle holder still
# lets go on time), and by the kernel when the holding worker dies. Lease
# acquisition is non-blocking and sits between the request semaphore and the
# inference/region locks in the lock order (see long_prefill_lease.py), so it
# cannot deadlock with them. ORCHESTRATOR_KV_POOL_CROSS_PROCESS_LEASE=0 returns
# to the per-process lease.
#
# New tokens, not the whole prompt. A long prompt that is mostly a cache hit
# prefills only its suffix, so holding it behind the lease cost a wait for
# nothing. When the caller passes the prompt text, ``/slots`` (which already
# returns each slot's detokenized ``prompt``) gives the longest prefix an IDLE
# slot still holds; the request is sized at
#     min(whole, ceil(uncached_chars / 3) + ORCHESTRATOR_KV_POOL_CACHE_CREDIT_MARGIN_TOKENS)
# The margin (default 4096 tokens, two -ub 2048 batches) covers what the server
# may re-process anyway: a hybrid/recurrent model can only resume from a context
# checkpoint at or before the divergence point, and tokenizer boundaries move a
# little. The credit is a heuristic and stays conservative: no prompt text (the
# chat-payload path — the server's chat template renders a text the orchestrator
# never sees), no /slots, no prompt in /slots, or no matching idle slot all fall
# back to the whole-prompt estimate; only an idle slot counts (a busy one cannot
# take the request); a negative margin disables the credit. Residual risk: the
# matched slot is purged or taken by another request between admission and
# dispatch, and a long cold prefill runs without the lease — the /slots
# observation below then catches it for everyone else. The KV RESERVATION is
# never credited: cached cells still occupy the pool.
#
# ── KVU-15c: the credit's sources — prefix HISTORY first, /slots text second ──
#
# The /slots text above exists only under LLAMA_SERVER_SLOTS_DEBUG (v10
# server-context.cpp to_json :699-730, ``slot.to_json(slots_debug == 0)`` at
# :2541), so in production that credit never applied. The primary source is now
# the orchestrator's own history of what it served on the server
# (src/scheduling/prefix_history.py): the caller passes ``prefix_ladder`` (the
# UFH14-B4 ``prefix_fp`` fingerprint at a denser depth ladder,
# ``serving_calls.prefix_ladder``) and the LONGEST depth at which it equals a
# call that finished on the same server — within that server's ``--cache-ram``
# survival, a time window and the same server launch — is credited:
#     min(whole, ceil((ladder_chars - matched_chars) * rate) + margin)
# ``rate`` is the larger of 1/3 token per char (the conservative estimator) and
# the matched call's MEASURED prompt tokens per fingerprinted char, so the suffix
# is never under-sized. The ladder of a chat payload fingerprints the JSON of
# ``tools`` + ``messages`` (the same text on the passthrough and client-tool
# lanes), not the rendered template, so its suffix is measured in JSON chars —
# longer than the content, i.e. again conservative. The same margin env var
# applies (< 0 disables both sources). When /slots does carry text (a debug
# window) both sources are computed and the larger credit wins; the decision is
# recorded per ticket (``admission_record``) with ``cache_credit_source``
# (``fp_history`` | ``slots_text`` | ``fork`` | None), the credited tokens, and — when no
# credit applied — ``cache_credit_unavailable`` naming why for each source (e.g.
# ``slots_no_prompt``), so an inert credit never looks like zero hits (KVU-15b).
#
# Clients that bypass the orchestrator hold no lease at all. So the rule also
# reads the server: a slot that is still in prefill (``n_decoded == 0``) and has
# already processed LONG_PREFILL_OBSERVE_TOKENS uncached tokens (``/slots``
# ``n_prompt_tokens_processed``) counts as a long prefill in flight, whoever sent
# it.

KV_POOL_WAIT_ENV = "ORCHESTRATOR_KV_POOL_WAIT_S"
# Used only when the request carries no deadline of its own. Long on purpose:
# queueing is the correct behaviour under pool pressure, and a long in-flight
# request can legitimately hold the pool for many minutes.
DEFAULT_KV_POOL_WAIT_S = 1800.0

# Bounded queue (vLLM `max_num_queued_reqs`, SGLang `--max-queued-requests`,
# TGI `--max-concurrent-requests`): past this many waiters per server a new
# request is refused at once (503 + Retry-After) instead of waiting silently.
# <= 0 disables the bound.
KV_POOL_MAX_QUEUED_ENV = "ORCHESTRATOR_KV_POOL_MAX_QUEUED"
DEFAULT_KV_POOL_MAX_QUEUED = 8

# Adaptive decode reservation (SGLang `new_token_ratio`): reserve
# prompt + ceil(max_new_tokens * ratio). The ratio starts at INIT, decays by
# DECAY per request that completes without pool trouble, never below MIN, and
# snaps back to INIT on any POOL_EXHAUSTED for that server. Reserving the full
# max_tokens over-serialises thinking-mode calls (max_tokens 32768 that finish
# far below it); a ratio that is too low shows up as POOL_EXHAUSTED, which
# resets it and is absorbed by the retry fallback.
KV_POOL_RATIO_INIT_ENV = "ORCHESTRATOR_KV_POOL_NEW_TOKEN_RATIO"
KV_POOL_RATIO_MIN_ENV = "ORCHESTRATOR_KV_POOL_NEW_TOKEN_RATIO_MIN"
KV_POOL_RATIO_DECAY_ENV = "ORCHESTRATOR_KV_POOL_NEW_TOKEN_RATIO_DECAY"
DEFAULT_NEW_TOKEN_RATIO = 1.0
DEFAULT_MIN_NEW_TOKEN_RATIO = 0.3
DEFAULT_NEW_TOKEN_RATIO_DECAY = 0.05

# One-long-prefill rule (see the block comment above). <= 0 disables the rule.
# Default 16384: on :8083 the new-token prefill p90 is 20,702, so the rule bites
# on roughly the heaviest decile of prefills, which run >= ~25 s even solo
# (8-32k solo prefill ~658 tok/s), and leaves ordinary agentic turns alone.
KV_POOL_LONG_PREFILL_ENV = "ORCHESTRATOR_KV_POOL_LONG_PREFILL_TOKENS"
DEFAULT_LONG_PREFILL_TOKENS = 16384
# Default leases use the conservative measured rate at the whole prompt's
# context, with this fallback/minimum. An explicit env rate wins; <= 0 holds
# until prefill_done or release.
KV_POOL_PREFILL_FLOOR_TPS_ENV = "ORCHESTRATOR_KV_POOL_PREFILL_FLOOR_TPS"
DEFAULT_PREFILL_FLOOR_TPS = 250.0
# A /slots prefill that has already processed this many uncached tokens is a
# long prefill in flight (capped at the threshold; <= 0 disables observation).
# 4096 = two -ub 2048 batches, ~6 s of :8083 prefill.
KV_POOL_LONG_PREFILL_OBSERVE_ENV = "ORCHESTRATOR_KV_POOL_LONG_PREFILL_OBSERVE_TOKENS"
DEFAULT_LONG_PREFILL_OBSERVE_TOKENS = 4096
# KVU-15a: host-wide lease (flock per server). "0"/"false"/"off" = per-process.
KV_POOL_CROSS_PROCESS_LEASE_ENV = "ORCHESTRATOR_KV_POOL_CROSS_PROCESS_LEASE"
# Host-wide token reservations and queue depth (``uvicorn --workers N`` = N
# processes, each with its own ``SharedKVPoolAdmission``). Every worker publishes
# its in-flight reserved tokens and queue depth into one flock-guarded file per
# server (``src.runtime.xproc_reservations``) and admits / enqueues against the
# SUM of the other processes' numbers plus its own, check-and-publish atomic under
# that flock. "0"/"false"/"off" = per-process (single-worker dev, legacy).
# FAIL CLOSED: store unavailable => admit nothing (the request keeps waiting until
# its deadline), never over-admit; queue entry falls back to the local bound.
KV_POOL_CROSS_PROCESS_RESERVE_ENV = "ORCHESTRATOR_KV_POOL_CROSS_PROCESS_RESERVE"
KV_POOL_RESERVE_DIR_ENV = "EPYC_KVPOOL_RESERVE_DIR"
KV_POOL_RESERVE_TTL_ENV = "EPYC_KVPOOL_RESERVE_TTL_S"
# A worker's aggregate entry is refreshed on every change and reaped when its
# owner dies; the TTL only backstops pid-reuse races, so it is long (a request
# can hold the pool for many minutes).
DEFAULT_KV_POOL_RESERVE_TTL_S = 6 * 3600.0
_XP_INFLIGHT = "inflight"
_XP_QUEUE = "queue"
_XP_STORE = ReservationStore(
    "kvpool-reserve", dir_env=KV_POOL_RESERVE_DIR_ENV, ttl_env=KV_POOL_RESERVE_TTL_ENV,
    default_ttl_s=DEFAULT_KV_POOL_RESERVE_TTL_S)
# KVU-15a: tokens added back to the uncached-suffix estimate when a cached
# prefix is credited (< 0 disables the credit: whole-prompt sizing).
KV_POOL_CACHE_CREDIT_MARGIN_ENV = "ORCHESTRATOR_KV_POOL_CACHE_CREDIT_MARGIN_TOKENS"
KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV = "ORCHESTRATOR_KV_FP_HISTORY_CREDIT_DISABLED_PORTS"
# KVU-15b: fp_history credit is OFF on every port by default (74% miss rate, EIR@0edb998c6).
# Env opt-in: "" / "none" = enabled everywhere; "8070,8083" = disable only those ports.
DEFAULT_FP_HISTORY_CREDIT_DISABLED_PORTS = "*"
DEFAULT_CACHE_CREDIT_MARGIN_TOKENS = 4096
# Same ratio as context_limits.CONSERVATIVE_CHARS_PER_TOKEN (the estimator the
# caller sizes the whole prompt with), so whole and suffix estimates agree.
_SUFFIX_CHARS_PER_TOKEN = 3.0
# KPF-26: with the prefix index on, trunk-held waiters do not count toward
# ORCHESTRATOR_KV_POOL_MAX_QUEUED; the whole queue is still capped at this
# multiple of it.
TRUNK_QUEUE_FACTOR = 4


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class KVPoolQueueFull(RuntimeError):
    """The per-server admission queue is at its bound; retry later (503)."""

    def __init__(self, url: str, queued: int, limit: int) -> None:
        super().__init__(
            f"KV pool admission queue for {url} is full ({queued} waiting, limit {limit})"
        )
        self.url = url
        self.queued = queued
        self.limit = limit


def _default_occupancy(url: str) -> Any:
    from src.backends.context_limits import get_context_limit_resolver

    return get_context_limit_resolver().pool_occupancy(url)


def _default_fork_caps(url: str) -> Any:
    from src.backends.context_limits import get_context_limit_resolver

    return get_context_limit_resolver().fork_caps(url)


class SharedKVPoolAdmission:
    """FCFS token reservations against each server's shared KV pool.

    ``_fits`` counts the larger of (a) this process's own reservations and
    (b) the server's REAL occupancy from ``GET /slots`` (in-flight cells plus
    their ratio-weighted remaining decode), so load that bypasses the
    orchestrator is seen. When /slots is unavailable it degrades to (a).
    """

    def __init__(
        self,
        occupancy: Callable[[str], Any] | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        cross_process: bool | None = None,
        history: Any = None,
        fork_caps: Callable[[str], Any] | None = None,
        cross_process_reserve: bool | None = None,
        preemption_coordinator: Any = None,
        preemption_loop: Any = None,
    ) -> None:
        self._caller_preemption_runtime = None
        self._preemption_coordinator = preemption_coordinator
        self._preemption_loop = preemption_loop
        self._preemption_tickets: dict[str, tuple[str, int]] = {}
        self._cond = threading.Condition()
        # Host-wide reservations (see KV_POOL_CROSS_PROCESS_RESERVE_ENV). None =
        # decided per call from the env. ``_foreign_inflight`` is the other
        # processes' reserved tokens, set under ``_cond`` AND the store flock just
        # before a verdict and read only by ``_fits``.
        self._cross_process_reserve = cross_process_reserve
        self._foreign_inflight: dict[str, int] = {}
        self._inflight: dict[str, dict[int, int]] = {}
        self._queue: dict[str, list[int]] = {}
        self._ratio: dict[str, float] = {}
        self._next_ticket = 0
        self._occupancy_fn = occupancy if occupancy is not None else _default_occupancy
        self._clock = clock
        # ticket -> (reservation tokens, is_long) for every queued ticket.
        self._waiting: dict[int, tuple[int, bool]] = {}
        # url -> (holder ticket, lease expiry on self._clock or None = no expiry).
        self._prefill_lease: dict[str, tuple[int, float | None]] = {}
        # KVU-15a: url -> the host-wide flock behind that lease, and the timer
        # that drops it at its expiry. None = decided per call from the env.
        self._cross_process = cross_process
        self._lease_handles: dict[str, Any] = {}
        self._lease_timers: dict[str, threading.Timer] = {}
        # url -> queue-wait accounting (see get_status).
        self._stats: dict[str, dict[str, float]] = {}
        # KVU-15c: the prefix-history source (None = the process-wide one) and
        # each admitted ticket's admission decision, until release.
        self._history = history
        self._admission_info: dict[int, dict[str, Any]] = {}
        # RTG-58 P2 prefix index (ORCHESTRATOR_PREFIX_INDEX, default OFF). These
        # stay EMPTY with the flag off, which keeps ``_admissible`` on its legacy
        # path: ticket -> LPM score (reusable prefix tokens), -> passes suffered,
        # -> held behind an in-flight sibling's trunk prefill (since when).
        self._lpm_score: dict[int, int] = {}
        self._lpm_skips: dict[int, int] = {}
        self._trunk_held: dict[int, bool] = {}
        self._trunk_since: dict[int, float] = {}
        # Review D3: admitted ticket -> (url, fork source ticket, credited
        # tokens), so a source's release hands its shared cells to a survivor.
        self._fork_source: dict[int, tuple[str, int, int]] = {}
        # Fable re-review (MEDIUM, P1): admitted ticket -> (url, source slot,
        # its id_task, credited tokens) for a fork credit taken against a BUSY
        # slot. That source has no ticket, so its cells are counted only by
        # /slots while it is processing; once it is not (idle, gone, another
        # task) or /slots is unreadable, ``_reinflate_busy_fork`` puts the
        # credit back on the dependant's reservation. Empty with the flag off.
        self._busy_fork: dict[int, tuple[str, int, int | None, int]] = {}
        # KPF-27e: url -> the server's ``/props.slot_fork`` (or None). Read only
        # with the flag on. An injected occupancy (tests) without an injected
        # reader never reads /props.
        if fork_caps is not None:
            self._fork_caps_fn: Callable[[str], Any] = fork_caps
        elif occupancy is not None:
            self._fork_caps_fn = lambda _url: None
        else:
            self._fork_caps_fn = _default_fork_caps

    def caller_preemption_runtime(self):
        """Create the caller bridge only on the enabled path."""
        with self._cond:
            if self._caller_preemption_runtime is None:
                from src.scheduling.kv_preemption import CallerPreemptionRuntime

                if self._preemption_coordinator is not None:
                    raise RuntimeError("pool already has an external preemption owner")
                runtime = CallerPreemptionRuntime(self)
                self._caller_preemption_runtime = runtime
                self._preemption_coordinator = runtime.coordinator
                self._preemption_loop = runtime.loop
            return self._caller_preemption_runtime

    def bind_preemption_attempt(self, attempt: Any, ticket: int) -> None:
        """Bind an owner-registered attempt to its live local reservation.

        Owners supply the coordinator and its running asyncio loop, register
        capabilities/task identity, guard output with registry.commit_output,
        and consume pop_requeue retaining priority, arrival order and incremented
        preemption count. Foreign workers are never cancelled.
        """
        with self._cond:
            if ticket not in self._inflight.get(attempt.server_url, {}):
                raise ValueError("attempt has no live local reservation")
            if attempt.attempt_id in self._preemption_tickets:
                raise ValueError("attempt already bound")
            self._preemption_tickets[attempt.attempt_id] = (attempt.server_url, ticket)

    def _preempt_shortage(self, url: str, request_id: str, priority: int,
                          queue_sequence: int) -> bool:
        """Run on the owner's event loop without holding any admission lock."""
        from src.features import features

        if not features().kv_pool_preemption:
            return False
        coordinator, loop = self._preemption_coordinator, self._preemption_loop
        if coordinator is None or loop is None or not loop.is_running():
            return False
        import asyncio

        # acquire is synchronous. Calling it on the owner loop would deadlock.
        try:
            if asyncio.get_running_loop() is loop:
                return False
        except RuntimeError:
            pass
        with self._cond:
            eligible = frozenset(self._preemption_tickets)
        future = asyncio.run_coroutine_threadsafe(
                coordinator.preempt(waiter_id=request_id, server_url=url,
                                    priority=priority, queue_sequence=queue_sequence,
                                    eligible_attempt_ids=eligible), loop
        )
        try:
            victim = future.result(timeout=5.0)
        except Exception:
            future.cancel()
            logger.warning("KV preemption failed; retaining admission wait", exc_info=True)
            return False
        if victim is None:
            return False
        with self._cond:
            reservation = self._preemption_tickets.pop(victim.attempt_id, None)
        if reservation is None:
            return False
        # Native drain is independently verified and same-request_id retry queued.
        self.release(*reservation, success=False)
        notify = getattr(coordinator, "reservation_released", None)
        if notify is not None:
            notify(victim)
        return True

    # -- long-prefill rule -----------------------------------------------------
    @staticmethod
    def long_prefill_threshold() -> int:
        """Estimated prompt tokens at/above which a request is a long prefill (0 = off)."""
        return max(0, _env_int(KV_POOL_LONG_PREFILL_ENV, DEFAULT_LONG_PREFILL_TOKENS))

    def is_long_prefill(self, prompt_tokens: int) -> bool:
        threshold = self.long_prefill_threshold()
        return threshold > 0 and int(prompt_tokens) >= threshold

    def cross_process_lease(self) -> bool:
        if self._cross_process is not None:
            return bool(self._cross_process)
        return os.environ.get(KV_POOL_CROSS_PROCESS_LEASE_ENV, "1").strip().lower() not in {
            "0", "false", "no", "off"}

    def _drop_lease(self, url: str) -> None:
        """End ``url``'s lease here: forget the ticket, release the host-wide
        flock, stop the expiry timer. Caller holds the lock."""
        self._prefill_lease.pop(url, None)
        handle = self._lease_handles.pop(url, None)
        if handle is not None:
            handle.release()
        timer = self._lease_timers.pop(url, None)
        if timer is not None:
            timer.cancel()

    def _expire_lease(self, url: str, ticket: int) -> None:
        """Timer callback: the rate-floor expiry, in real time, so a holder whose
        process has no other admission traffic still lets the lease go."""
        with self._cond:
            lease = self._prefill_lease.get(url)
            if lease is not None and lease[0] == ticket:
                self._drop_lease(url)
                self._cond.notify_all()

    def _take_lease(self, url: str, ticket: int, expires: float | None) -> bool:
        """Take ``url``'s lease for ``ticket`` (host-wide flock first when
        enabled). False = another holder has it. Caller holds the lock."""
        handle = None
        if self.cross_process_lease():
            from src.runtime import long_prefill_lease

            handle = long_prefill_lease.try_acquire(url, payload={
                "ticket": ticket,
                "expires_in_s": None if expires is None else round(expires - self._clock(), 3),
            })
            if handle is None:
                return False
        self._drop_lease(url)  # defensive: never two records for one url
        self._prefill_lease[url] = (ticket, expires)
        if handle is not None:
            self._lease_handles[url] = handle
        if expires is not None:
            timer = threading.Timer(max(0.0, expires - self._clock()), self._expire_lease,
                                    args=(url, ticket))
            timer.daemon = True
            self._lease_timers[url] = timer
            timer.start()
        return True

    def _lease_holder(self, url: str) -> int | None:
        """The ticket holding ``url``'s long-prefill lease IN THIS PROCESS,
        dropping an expired one."""
        lease = self._prefill_lease.get(url)
        if lease is None:
            return None
        holder, expires = lease
        if expires is not None and self._clock() >= expires:
            self._drop_lease(url)
            return None
        return holder

    def _lease_busy(self, url: str) -> bool:
        """Is ``url``'s lease held by anyone — this process or another worker?
        Caller holds the lock."""
        if self._lease_holder(url) is not None:
            return True
        if self.cross_process_lease():
            from src.runtime import long_prefill_lease

            return long_prefill_lease.is_held(url)
        return False

    def long_prefill_holder(self, url: str) -> int | None:
        """This process's ticket holding ``url``'s lease, or None."""
        with self._cond:
            return self._lease_holder(url)

    def long_prefill_lease_busy(self, url: str) -> bool:
        """Whether any process holds ``url``'s long-prefill lease."""
        with self._cond:
            return self._lease_busy(url)

    # -- new-token estimate (KVU-15a) -------------------------------------------
    @staticmethod
    def cache_credit_margin() -> int:
        return _env_int(KV_POOL_CACHE_CREDIT_MARGIN_ENV, DEFAULT_CACHE_CREDIT_MARGIN_TOKENS)

    def prefill_tokens_estimate(self, prompt_tokens: int, prompt_text: str | None,
                                cached_chars: int) -> int:
        """Tokens the server will actually prefill: the whole-prompt estimate,
        lowered to the uncached suffix + margin when an idle slot's cached prompt
        covers a prefix of ``prompt_text`` (see the KVU-15a block comment)."""
        prompt_tokens = int(prompt_tokens)
        margin = self.cache_credit_margin()
        if margin < 0 or not prompt_text or cached_chars <= 0:
            return prompt_tokens
        suffix_chars = max(0, len(prompt_text) - int(cached_chars))
        suffix_tokens = int(math.ceil(suffix_chars / _SUFFIX_CHARS_PER_TOKEN))
        return max(0, min(prompt_tokens, suffix_tokens + margin))

    def _history_source(self) -> Any:
        if self._history is not None:
            return self._history
        from src.scheduling.prefix_history import get_prefix_history

        return get_prefix_history()

    def history_prefill_estimate(self, url: str, prompt_tokens: int,
                                 prefix_ladder: dict[str, Any] | None, *,
                                 role: str | None = None, format_fixer: bool = False
                                 ) -> tuple[int, dict[str, Any]]:
        """``(new-token estimate, facts)`` from the KVU-15c prefix history.
        ``facts`` carries ``matched_chars`` / ``prefix_tokens_est`` on a match,
        else ``reason``."""
        prompt_tokens = int(prompt_tokens)
        disabled_ports = os.environ.get(
            KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV, DEFAULT_FP_HISTORY_CREDIT_DISABLED_PORTS)
        all_disabled = disabled_ports.strip() == "*"
        ports = {int(part.strip()) for part in disabled_ports.split(",")
                 if part.strip().isdigit()}
        try:
            port = urlparse(url).port
        except ValueError:
            port = None
        if all_disabled or port in ports:
            return prompt_tokens, {"reason": "disabled_port"}
        margin = self.cache_credit_margin()
        if margin < 0:
            return prompt_tokens, {"reason": "disabled"}
        try:
            hist_src = self._history_source()
            if role is not None or format_fixer:
                try:
                    match, reason = hist_src.lookup(
                        url, prefix_ladder, role=role, format_fixer=format_fixer
                    )
                except TypeError:
                    match, reason = hist_src.lookup(url, prefix_ladder)
            else:
                match, reason = hist_src.lookup(url, prefix_ladder)
        except Exception:
            logger.debug("KV pool admission: prefix history lookup failed", exc_info=True)
            match, reason = None, "no_history"
        if match is None or match.matched_chars <= 0:
            return prompt_tokens, {"reason": reason or "no_match"}
        measured = match.tokens_per_char()
        rate = max(1.0 / _SUFFIX_CHARS_PER_TOKEN, measured or 0.0)
        ladder_chars = int((prefix_ladder or {}).get("chars") or 0)
        suffix_chars = max(0, ladder_chars - int(match.matched_chars))
        suffix_tokens = int(math.ceil(suffix_chars * rate))
        estimate = max(0, min(prompt_tokens, suffix_tokens + margin))
        # Best estimate of the cached prefix in tokens (what the server's
        # ``cache_n`` should reach): the measured ratio, else ~4 chars/token.
        prefix_tokens = int(match.matched_chars * measured) if measured else (
            int(match.matched_chars) // 4)
        return estimate, {
            "matched_chars": int(match.matched_chars),
            "prefix_tokens_est": prefix_tokens,
            "history_age_s": match.age_s,
            "history_tokens_since": match.tokens_since,
        }

    def _credit(self, url: str, tokens: int, prompt_text: str | None,
                prefix_ladder: dict[str, Any] | None, observed: tuple | None, *,
                role: str | None = None, format_fixer: bool = False
                ) -> tuple[int, dict[str, Any]]:
        """The new-token estimate and the admission-record credit fields: the
        better of the history and /slots-text sources (KVU-15c)."""
        tokens = int(tokens)
        hist_tokens, hist = self.history_prefill_estimate(
            url, tokens, prefix_ladder, role=role, format_fixer=format_fixer
        )
        exact_bypass = hist.get("reason") == "exact_agent_bypass"
        cached_chars = 0 if exact_bypass else (
            int(observed[3]) if observed is not None and len(observed) > 3 else 0
        )
        slots_tokens = tokens if exact_bypass else self.prefill_tokens_estimate(
            tokens, prompt_text, cached_chars
        )
        if exact_bypass:
            slots_reason: str | None = "exact_agent_bypass"
        elif self.cache_credit_margin() < 0:
            slots_reason = "disabled"
        elif observed is None:
            slots_reason = "no_prompt_text" if not prompt_text else "slots_unavailable"
        else:
            slots_reason = observed[4] if len(observed) > 4 else None
            if slots_reason is None and cached_chars <= 0:
                slots_reason = "no_slot_match"
        info: dict[str, Any] = {
            "prompt_tokens_est": tokens,
            "cache_credit_source": None,
            "cache_credited_tokens": 0,
            "cache_credit_prefix_tokens_est": None,
            "cache_credit_matched_chars": None,
            "cache_credit_unavailable": None,
        }
        best = tokens
        if "matched_chars" in hist and hist_tokens <= slots_tokens:
            best = hist_tokens
            info.update(cache_credit_source="fp_history",
                        cache_credit_prefix_tokens_est=hist["prefix_tokens_est"],
                        cache_credit_matched_chars=hist["matched_chars"],
                        cache_credit_history_age_s=hist["history_age_s"],
                        cache_credit_history_tokens_since=hist["history_tokens_since"])
        elif cached_chars > 0 and slots_tokens < tokens:
            best = slots_tokens
            info.update(cache_credit_source="slots_text",
                        cache_credit_prefix_tokens_est=cached_chars // 4,
                        cache_credit_matched_chars=cached_chars)
        if info["cache_credit_source"] is None:
            info["cache_credit_unavailable"] = {
                "fp_history": hist.get("reason") or "no_credit",
                "slots_text": slots_reason or "no_credit",
            }
        elif hist.get("reason") == "disabled_port":
            info["cache_credit_unavailable"] = {"fp_history": "disabled_port"}
        info["cache_credited_tokens"] = max(0, tokens - best)
        info["prefill_tokens_est"] = best
        return best, info

    def admission_record(self, ticket: int | None) -> dict[str, Any] | None:
        """The admission decision for an admitted ``ticket`` (KVU-15c): the
        long-prefill verdict and the cached-prefix credit with its source, for
        the serving record. None once released or for an unknown ticket."""
        if ticket is None:
            return None
        with self._cond:
            info = self._admission_info.get(ticket)
            return dict(info) if info is not None else None

    def prefill_done(self, url: str, ticket: int | None) -> None:
        """The request holding ``ticket`` finished its prefill (first output seen):
        hand the long-prefill lease on. Harmless for any other ticket."""
        if ticket is None:
            return
        self._prefix_index_note(url, "prefilled", ticket)
        with self._cond:
            lease = self._prefill_lease.get(url)
            if lease is not None and lease[0] == ticket:
                self._drop_lease(url)
                self._cond.notify_all()

    def _stat(self, url: str) -> dict[str, float]:
        return self._stats.setdefault(url, {
            "admitted": 0, "queued_admissions": 0, "queue_wait_s_total": 0.0,
            "queue_wait_s_max": 0.0, "long_prefill_admitted": 0,
            "long_prefill_waits": 0, "long_prefill_wait_s_total": 0.0,
            "short_passed_long": 0, "abandoned": 0, "cache_credited": 0,
            "cache_credit_fp_history": 0, "cache_credit_slots_text": 0,
            "cache_credit_unavailable": 0,
        })

    # -- adaptive decode reservation -----------------------------------------
    def new_token_ratio(self, url: str) -> float:
        with self._cond:
            return self._ratio.get(url, self._ratio_init())

    @staticmethod
    def _ratio_init() -> float:
        return max(0.0, _env_float(KV_POOL_RATIO_INIT_ENV, DEFAULT_NEW_TOKEN_RATIO))

    def _decay(self, url: str) -> None:
        floor = max(0.0, _env_float(KV_POOL_RATIO_MIN_ENV, DEFAULT_MIN_NEW_TOKEN_RATIO))
        step = max(0.0, _env_float(KV_POOL_RATIO_DECAY_ENV, DEFAULT_NEW_TOKEN_RATIO_DECAY))
        current = self._ratio.get(url, self._ratio_init())
        self._ratio[url] = max(min(floor, current), current - step)

    def report_pool_exhausted(self, url: str) -> None:
        """The server ran out of KV cells: stop being optimistic about decode."""
        with self._cond:
            before = self._ratio.get(url, self._ratio_init())
            self._ratio[url] = self._ratio_init()
        logger.warning(
            "KV pool exhausted on %s: new_token_ratio %.2f -> %.2f", url, before, self._ratio_init()
        )

    def reservation_tokens(self, url: str, prompt_tokens: int, max_new_tokens: int) -> int:
        """Whole prompt plus ratio-weighted decode, before verified fork credit.

        acquire subtracts only prompt credit once a live fork source is known;
        cached history/text changes prefill sizing, never this reservation.
        """
        ratio = self.new_token_ratio(url)
        return int(prompt_tokens) + int(math.ceil(max(0, int(max_new_tokens)) * ratio))

    # -- accounting ------------------------------------------------------------
    def in_flight_tokens(self, url: str) -> int:
        with self._cond:
            return sum(self._inflight.get(url, {}).values())

    def queued(self, url: str) -> int:
        with self._cond:
            return len(self._queue.get(url, []))

    def _observe_min_tokens(self) -> int:
        threshold = self.long_prefill_threshold()
        observe = _env_int(KV_POOL_LONG_PREFILL_OBSERVE_ENV, DEFAULT_LONG_PREFILL_OBSERVE_TOKENS)
        if threshold <= 0 or observe <= 0:
            return 0
        return min(observe, threshold)

    def _observed(self, url: str, prompt_text: str | None = None
                  ) -> tuple[int, int, int, int, str | None, int | None] | None:
        """(projected in-flight tokens, processing slots, long prefills in flight,
        chars of ``prompt_text`` an idle slot has cached, why that is 0 or None)
        from /slots, plus native unique-cell capacity when available, or None."""
        try:
            occ = self._occupancy_fn(url)
        except Exception:
            logger.debug("KV pool admission: occupancy read failed for %s", url, exc_info=True)
            occ = None
        if self._busy_fork:  # RTG-58 P2 fork credit against a busy slot only
            self._reinflate_busy_fork(url, occ)
        if occ is None:
            return None
        ratio = self.new_token_ratio(url)
        long_prefills = 0
        min_tokens = self._observe_min_tokens()
        if min_tokens > 0 and hasattr(occ, "long_prefills"):
            try:
                long_prefills = int(occ.long_prefills(min_tokens))
            except Exception:
                long_prefills = 0
        cached_chars = 0
        slots_reason: str | None = None
        if not prompt_text:
            slots_reason = "no_prompt_text"
        elif hasattr(occ, "best_cached_prefix_chars"):
            try:
                cached_chars = int(occ.best_cached_prefix_chars(prompt_text))
            except Exception:
                cached_chars = 0
            if cached_chars <= 0:
                # v10 reports slot text only under LLAMA_SERVER_SLOTS_DEBUG.
                try:
                    has_text = any(not s.is_processing and s.prompt_text
                                   for s in getattr(occ, "slots", ()))
                except Exception:
                    has_text = False
                slots_reason = "no_slot_match" if has_text else "slots_no_prompt"
        else:
            slots_reason = "slots_no_prompt"
        projected = int(occ.projected_tokens(ratio))
        native_capacity = None
        if getattr(occ, "unique_cell_capacity", None) is not None:
            # KPF-27e: the server reports its unique cells (fork on); count
            # forked cells once. Only with the prefix index flag on.
            from src.inference import prefix_index as pi

            if pi.enabled():
                try:
                    projected = int(occ.projected_unique_tokens(ratio))
                    native_capacity = occ.unique_cell_capacity
                except Exception:
                    pass
        return (projected, int(occ.processing), long_prefills, cached_chars, slots_reason,
                native_capacity)

    def cross_process_reserve(self) -> bool:
        if self._cross_process_reserve is not None:
            return bool(self._cross_process_reserve)
        return os.environ.get(KV_POOL_CROSS_PROCESS_RESERVE_ENV, "1").strip().lower() not in {
            "0", "false", "no", "off"}

    def _xp_publish(self, slate: Any, url: str) -> None:
        """Write this process's reserved tokens and queue depth into the locked
        store view. Caller holds ``_cond`` and the slate's flock."""
        slate.set_own(_XP_INFLIGHT, sum(self._inflight.get(url, {}).values()))
        slate.set_own(_XP_QUEUE, len(self._queue.get(url, [])))

    def _xp_publish_best_effort(self, url: str) -> None:
        """Re-publish after a local change that is not itself an admission
        (release, queue leave, fork-credit re-inflation). An unavailable store is
        logged, not raised: a stale entry is bounded (next publish overwrites it, the
        owner's death or the TTL reaps it) and only ever errs toward under-admission
        on release paths. Caller holds ``_cond``."""
        if not self.cross_process_reserve():
            return
        try:
            with _XP_STORE.locked(url) as slate:
                self._xp_publish(slate, url)
        except ReservationUnavailable as exc:
            logger.warning("KV pool admission: host-wide reservation store unavailable "
                           "for %s (publish skipped): %s", url, exc)

    def _queue_full(self, queue: list[int], max_queued: int, foreign: int = 0) -> bool:
        """The queue bound. ``foreign`` = the OTHER worker processes' queued
        requests for this server (host-wide bound; counted whole, their trunk-held
        status is not known here). Trunk-held waiters (RTG-58 P2, flag on) do not
        count toward it, so a fan-out wave of up to ``TRUNK_QUEUE_FACTOR x
        max_queued`` siblings held behind one trunk is not refused (KPF-26); the
        total stays bounded by that factor. Flag off: ``_trunk_held`` is empty, so
        this is ``len(queue) + foreign >= max_queued``. Caller holds the lock."""
        if not self._trunk_held:
            return len(queue) + foreign >= max_queued
        active = sum(1 for t in queue if t not in self._trunk_held) + foreign
        return active >= max_queued or len(queue) + foreign >= max_queued * TRUNK_QUEUE_FACTOR

    def fork_caps(self, url: str) -> dict[str, Any] | None:
        """The server's ``/props.slot_fork`` (KPF-27e), or None. Never raises."""
        try:
            caps = self._fork_caps_fn(url)
        except Exception:
            logger.debug("KV pool admission: fork capability read failed", exc_info=True)
            return None
        return caps if isinstance(caps, dict) else None

    def _fits(self, url: str, tokens: int, pool_tokens: int, observed: tuple | None) -> bool:
        reserved = self._inflight.get(url, {})
        # Host-wide: this process's tickets plus every OTHER worker's published
        # reservations (0 when cross-process reservations are off).
        foreign = self._foreign_inflight.get(url, 0)
        own = sum(reserved.values()) + foreign
        seen, processing = (observed[0], observed[1]) if observed is not None else (0, 0)
        native_capacity = observed[5] if observed is not None and len(observed) > 5 else None
        if native_capacity is not None:
            # KPF-24: native used cells include other clients and idle slots.
            # Tickets are admitted BEFORE dispatch and carry no exact server
            # task binding, so none can safely be subtracted from this snapshot.
            # This is a conservative upper bound: overlapping own cells can be
            # reserved twice, but external cells plus pending tickets never
            # disappear behind max(own, seen). The candidate is added once.
            return seen + own + tokens <= min(pool_tokens, native_capacity)
        if not reserved and foreign == 0 and processing == 0:
            return True  # a lone request is always admitted; the server decides
        return max(own, seen) + tokens <= pool_tokens

    def acquire(
        self,
        url: str,
        tokens: int,
        pool_tokens: int,
        *,
        max_new_tokens: int = 0,
        deadline_s: float | None = None,
        timeout_s: float | None = None,
        cancel_check=None,
        poll_s: float = 0.25,
        max_queued: int | None = None,
        prompt_text: str | None = None,
        prefix_ladder: dict[str, Any] | None = None,
        prefix_key: str | None = None,
        role: str | None = None,
        format_fixer: bool = False,
        request_id: str | None = None,
        priority: int = 0,
        queue_sequence: int | None = None,
    ) -> int | None:
        """Queue for ``tokens`` (+ ratio-weighted ``max_new_tokens``) of ``url``'s
        pool; return a ticket, or None when the wait ends (deadline, timeout,
        cancellation) before it fits. Raises KVPoolQueueFull when ``max_queued``
        (default ``ORCHESTRATOR_KV_POOL_MAX_QUEUED``) requests already wait.

        ``tokens`` is the estimated prompt; when the request's NEW tokens (the
        whole prompt, less a prefix an idle slot has cached when ``prompt_text``
        is given — KVU-15a) are at or above
        ``ORCHESTRATOR_KV_POOL_LONG_PREFILL_TOKENS`` the request is a long
        prefill and also waits for ``url``'s host-wide long-prefill lease (one
        long prefill in flight per server, across every worker process). Call
        ``prefill_done`` on the first output chunk.

        ``prefix_ladder`` (``serving_calls.prefix_ladder``) is the KVU-15c
        primary credit source: the longest prefix a call that finished on this
        server shares with the request. ``admission_record(ticket)`` returns the
        decision (verdict, credit, source) for the serving record.

        ``prefix_key`` (RTG-58 P2) is the request's prefix-index key
        (``prefix_index.key_text_for_request``). It is read only with
        ``ORCHESTRATOR_PREFIX_INDEX`` on, and callers pass it only then.

        ``deadline_s`` is a ``time.perf_counter`` deadline (the primitives clock).
        ``timeout_s`` defaults to ``ORCHESTRATOR_KV_POOL_WAIT_S`` only when there
        is no deadline; with a deadline the deadline alone bounds the wait.
        """
        pool_tokens = max(1, int(pool_tokens))
        want = self.reservation_tokens(url, tokens, max_new_tokens)
        want = max(1, min(want, pool_tokens))
        is_long = self.is_long_prefill(tokens)
        prefill_tokens = int(tokens)
        if timeout_s is None and deadline_s is None:
            timeout_s = _env_float(KV_POOL_WAIT_ENV, DEFAULT_KV_POOL_WAIT_S)
        if max_queued is None:
            max_queued = _env_int(KV_POOL_MAX_QUEUED_ENV, DEFAULT_KV_POOL_MAX_QUEUED)
        start = time.perf_counter()
        pidx = None
        phashes: tuple[str, ...] = ()
        caps: dict[str, Any] | None = None
        fork_witness: dict[str, Any] | None = None
        if prefix_key:
            from src.inference import prefix_index as _prefix_index

            if _prefix_index.enabled():
                pidx = _prefix_index.get_index(url)
                # Hash the key ONCE per ticket, outside the lock (review D4).
                phashes = _prefix_index.block_hashes(prefix_key, pidx.block)
                if _prefix_index.fork_requested():
                    caps = self.fork_caps(url)
                    # KPF-26: the per-sibling attestation of what the server
                    # reported, built here from the value already read, outside
                    # the lock. Flag off: never built, no new record field.
                    fork_witness = _fork_witness(caps)
        pview: dict[str, Any] | None = None
        with self._cond:
            queue = self._queue.setdefault(url, [])
            # Host-wide queue bound: check the other workers' queue depth and publish
            # ours under ONE flock so six workers cannot each fill a full queue. An
            # unavailable store falls back to the local bound (logged); admission
            # itself still fails closed below.
            try:
                if self.cross_process_reserve():
                    with _XP_STORE.locked(url) as xp:
                        foreign_q = xp.foreign_total(_XP_QUEUE)
                        if max_queued > 0 and self._queue_full(queue, max_queued, foreign_q):
                            if not queue:
                                self._queue.pop(url, None)
                            raise KVPoolQueueFull(url, len(queue) + foreign_q, max_queued)
                        self._next_ticket += 1
                        ticket = self._next_ticket
                        queue.append(ticket)
                        self._waiting[ticket] = (want, is_long)
                        self._xp_publish(xp, url)
                else:
                    raise ReservationUnavailable("cross-process reservations off")
            except ReservationUnavailable as exc:
                if self.cross_process_reserve():
                    logger.warning("KV pool admission: host-wide reservation store unavailable "
                                   "for %s (local queue bound only): %s", url, exc)
                if max_queued > 0 and self._queue_full(queue, max_queued):
                    if not queue:
                        self._queue.pop(url, None)
                    raise KVPoolQueueFull(url, len(queue), max_queued)
                self._next_ticket += 1
                ticket = self._next_ticket
                queue.append(ticket)
                self._waiting[ticket] = (want, is_long)
        xp_stack = contextlib.ExitStack()
        xp_warned = False
        logged = False
        cancel_check_failed = False
        waited_on_lease = False
        lease_wait_observed_s = 0.0
        admitted = False
        preemption_tried = False
        try:
            while True:
                # Read the server outside the lock (an HTTP GET, cached ~1.5 s).
                observed = self._observed(url, prompt_text)
                if not preemption_tried and request_id is not None:
                    from src.features import features

                    if features().kv_pool_preemption:
                        with self._cond:
                            shortage = (queue[0] == ticket and not self._fits(
                                url, want, pool_tokens, observed))
                        if shortage:
                            preemption_tried = True
                            if self._preempt_shortage(
                                url, request_id, priority,
                                ticket if queue_sequence is None else queue_sequence):
                                observed = self._observed(url, prompt_text)
                prefill_tokens, credit = self._credit(
                    url, tokens, prompt_text, prefix_ladder, observed,
                    role=role, format_fixer=format_fixer,
                )
                exact_bypass = (
                    (credit.get("cache_credit_unavailable") or {}).get("fp_history")
                    == "exact_agent_bypass"
                )
                if pidx is not None and not exact_bypass:
                    prefill_tokens, credit, pview = self._prefix_index_view(
                        url, ticket, pidx, prefix_key, tokens, want, prefill_tokens, credit,
                        first=pview is None, hashes=phashes, caps=caps,
                        slots_up=observed is not None)
                # The resolver may refresh its log tail; keep that I/O outside
                # the shared admission lock, like the server observation above.
                lease_rate = (self._prefill_lease_rate(url, tokens)
                              if self.is_long_prefill(prefill_tokens)
                              else DEFAULT_PREFILL_FLOOR_TPS)
                with self._cond:
                    is_long = self.is_long_prefill(prefill_tokens)
                    want_eff = pview["want"] if pview is not None else want
                    fork_src = pview.get("fork_source_ticket") if pview is not None else None
                    if fork_src is not None and fork_src not in self._inflight.get(url, {}):
                        # The source released since the view: nothing left to share.
                        want_eff, fork_src = want, None
                        pview["want"], pview["fork_credit_tokens"] = want, 0
                    self._waiting[ticket] = (want_eff, is_long)
                    if pview is not None:
                        self._lpm_score[ticket] = int(pview["lpm_score"])
                        if pview["trunk_hold"]:
                            self._trunk_held[ticket] = True
                            self._trunk_since.setdefault(ticket, time.perf_counter())
                        else:
                            self._trunk_held.pop(ticket, None)
                    # Host-wide fit: hold the store flock from the verdict through
                    # the reservation publish, so two workers cannot both read the
                    # same free tokens. Fail CLOSED: no store => no admission.
                    xp_slate = None
                    xp_down = False
                    self._foreign_inflight.pop(url, None)
                    if self.cross_process_reserve():
                        try:
                            xp_slate = xp_stack.enter_context(_XP_STORE.locked(url))
                            self._foreign_inflight[url] = xp_slate.foreign_total(_XP_INFLIGHT)
                        except ReservationUnavailable as exc:
                            xp_down = True
                            if not xp_warned:
                                xp_warned = True
                                logger.warning(
                                    "KV pool admission: host-wide reservation store unavailable "
                                    "for %s; failing closed (admitting nothing): %s", url, exc)
                    if xp_down:
                        verdict = "store"
                    elif pview is not None and pview["trunk_hold"]:
                        verdict = "trunk"  # an earlier sibling is prefilling our trunk
                    else:
                        verdict = self._admissible(url, ticket, queue, want_eff, is_long,
                                                   pool_tokens, observed)
                    if verdict == "head" and is_long and not self._take_lease(
                            url, ticket, self._lease_expiry(prefill_tokens, rate=lease_rate)):
                        verdict = "lease"  # another worker took it first
                    if verdict in ("head", "pass", "pass_trunk", "lpm"):
                        want = want_eff
                        self._inflight.setdefault(url, {})[ticket] = want
                        if xp_slate is not None:
                            # The queue entry we leave in the ``finally`` is published
                            # there; here only the new reservation matters.
                            self._xp_publish(xp_slate, url)
                        if fork_src is not None and pview is not None:
                            # Review D3: when the source releases first, its shared
                            # cells live on in this ticket: release re-attributes.
                            self._fork_source[ticket] = (
                                url, int(fork_src), int(pview["fork_credit_tokens"]))
                        busy_src = pview.get("fork_busy_slot") if pview is not None else None
                        if busy_src is not None and int(pview["fork_credit_tokens"] or 0) > 0:
                            self._busy_fork[ticket] = (
                                url, busy_src[0], busy_src[1], int(pview["fork_credit_tokens"]))
                        admitted = True
                        waited = time.perf_counter() - start
                        stat = self._stat(url)
                        stat["admitted"] += 1
                        if logged:
                            stat["queued_admissions"] += 1
                        stat["queue_wait_s_total"] += waited
                        stat["queue_wait_s_max"] = max(stat["queue_wait_s_max"], waited)
                        if is_long:
                            stat["long_prefill_admitted"] += 1
                        if waited_on_lease:
                            stat["long_prefill_waits"] += 1
                            stat["long_prefill_wait_s_total"] += waited
                        if verdict == "pass":
                            stat["short_passed_long"] += 1
                        cache_credited = not is_long and self.is_long_prefill(tokens)
                        if cache_credited:
                            stat["cache_credited"] += 1
                        if pview is not None and int(pview.get("fork_credit_tokens") or 0) > 0:
                            # Label only the effective reservation credit, after
                            # the source-liveness check under this mutex. Keep
                            # prefill sizing provenance separate from sharing.
                            credit = dict(credit,
                                          cache_credit_prefill_source=credit.get("cache_credit_source"),
                                          cache_credit_source="fork",
                                          reservation_fork_credit_tokens=int(pview["fork_credit_tokens"]))
                        source = credit.get("cache_credit_source")
                        if source:
                            # .get: ``prefix_index`` (RTG-58 P2, flag on) is not a
                            # pre-seeded counter; the legacy sources are.
                            stat[f"cache_credit_{source}"] = stat.get(f"cache_credit_{source}", 0) + 1
                        else:
                            stat["cache_credit_unavailable"] += 1
                        lease_holder = (self._prefill_lease.get(url) or (None,))[0]
                        self._admission_info[ticket] = dict(
                            credit,
                            long_prefill=bool(is_long),
                            # Captured under the admission mutex; classification alone
                            # does not prove that this ticket actually held the lease.
                            admission_ticket=ticket,
                            lease_held_at_admission=lease_holder == ticket,
                            lease_holder_ticket=lease_holder if lease_holder == ticket else None,
                            # Condition waits whose observed verdict was "lease";
                            # other queue predicates can overlap and polling is bounded.
                            lease_wait_observed_ms=round(lease_wait_observed_s * 1000.0, 3),
                            cache_credited=bool(cache_credited),
                            long_prefill_threshold=self.long_prefill_threshold(),
                            queue_wait_ms=round(waited * 1000.0, 3),
                        )
                        if pidx is not None and pview is not None:
                            self._admission_info[ticket]["prefix_index"] = self._prefix_index_admit(
                                pidx, ticket, prefix_key, prefill_tokens, pview, verdict,
                                hashes=phashes)
                            if fork_witness is not None:
                                # Pure dict copies of values computed above; no
                                # I/O, no new lock. A failure never touches the
                                # verdict or the reservation already taken.
                                try:
                                    self._admission_info[ticket]["prefix_index"][
                                        "fork_witness"] = _fork_witness_for_ticket(
                                            fork_witness, pview)
                                except Exception:
                                    logger.debug("KV pool admission: fork witness failed",
                                                 exc_info=True)
                        if logged:
                            logger.info(
                                "KV pool admission: %s request of %d tokens admitted after %.1fs%s",
                                url, want, waited,
                                " (waited for the long-prefill lease)" if waited_on_lease else "",
                            )
                        xp_stack.close()  # publishes the reservation, drops the flock
                        self._foreign_inflight.pop(url, None)
                        break
                    xp_stack.close()  # not admitted: drop the store flock before waiting
                    self._foreign_inflight.pop(url, None)
                    if verdict == "lease":
                        waited_on_lease = True
                    now = time.perf_counter()
                    if deadline_s is not None and now >= deadline_s:
                        return None
                    if timeout_s is not None and now - start >= max(0.0, timeout_s):
                        return None
                    if cancel_check is not None:
                        try:
                            if cancel_check():
                                return None
                        except Exception:
                            if not cancel_check_failed:
                                cancel_check_failed = True
                                logger.warning(
                                    "KV pool admission: cancel_check raised; cancellation "
                                    "may be ineffective for this wait", exc_info=True)
                    if not logged:
                        logger.warning(
                            "KV pool admission: %s own=%d observed=%s pool=%d, %d queued ahead; "
                            "request of %d tokens%s queued (not dispatched)%s",
                            url, sum(self._inflight.get(url, {}).values()),
                            observed[0] if observed else "n/a", pool_tokens,
                            queue.index(ticket), want,
                            " (long prefill)" if is_long else "",
                            " — another long prefill is in flight" if verdict == "lease" else "",
                        )
                        logged = True
                    lease_wait_start = time.perf_counter() if verdict == "lease" else None
                    self._cond.wait(timeout=poll_s)
                    if lease_wait_start is not None:
                        lease_wait_observed_s += time.perf_counter() - lease_wait_start
            if pidx is not None and pview is not None:
                # The tree walk runs once, after admission and outside the gate's
                # lock (review D4); the record is completed under a brief lock.
                cells = self._prefix_index_unique_cells(pidx)
                with self._cond:
                    block = (self._admission_info.get(ticket) or {}).get("prefix_index")
                    if isinstance(block, dict) and cells is not None:
                        block["unique_cells"] = cells
            return ticket
        finally:
            # Leave the queue whether admitted or abandoned, and wake the next
            # waiter (the head may have changed).
            with self._cond:
                xp_stack.close()  # any flock still held by an early exit/exception
                self._foreign_inflight.pop(url, None)
                try:
                    queue.remove(ticket)
                except ValueError:
                    pass
                self._waiting.pop(ticket, None)
                self._lpm_score.pop(ticket, None)
                self._lpm_skips.pop(ticket, None)
                self._trunk_held.pop(ticket, None)
                held_since = self._trunk_since.pop(ticket, None)
                if pidx is not None and held_since is not None:
                    with pidx._lock:
                        pidx.stats["trunk_hold_s_total"] += time.perf_counter() - held_since
                if not admitted:
                    self._stat(url)["abandoned"] += 1
                if not queue and self._queue.get(url) is queue:
                    self._queue.pop(url, None)
                self._xp_publish_best_effort(url)  # queue depth left
                self._cond.notify_all()

    def _prefill_lease_rate(self, url: str, context_tokens: int) -> float:
        """Resolve the whole context's rate without holding the admission lock."""
        rate = None
        try:
            override = float(os.environ[KV_POOL_PREFILL_FLOOR_TPS_ENV])
            if math.isfinite(override):
                rate = override
        except (KeyError, ValueError):
            pass
        if rate is None:
            rate = DEFAULT_PREFILL_FLOOR_TPS
            if url:
                try:
                    from urllib.parse import urlparse
                    from src.backends.serving_params import get_serving_params_resolver, rate_at

                    port = urlparse(url).port
                    if port is not None:
                        samples = get_serving_params_resolver().samples_for_port(port)
                        context = max(1, int(context_tokens))
                        measured = rate_at(samples, context)
                        if measured is not None and math.isfinite(measured):
                            rate = max(rate, measured)
                except Exception:
                    logger.debug("KV pool admission: measured prefill rate unavailable", exc_info=True)
        return rate

    def _lease_expiry(self, prompt_tokens: int, *, rate: float = DEFAULT_PREFILL_FLOOR_TPS) -> float | None:
        """Time the uncached work from actual lease acquisition."""
        if rate <= 0:
            return None
        return self._clock() + max(1, int(prompt_tokens)) / rate

    def _admissible(
        self,
        url: str,
        ticket: int,
        queue: list[int],
        want: int,
        is_long: bool,
        pool_tokens: int,
        observed: tuple | None,
    ) -> str:
        """``head``/``pass`` = admit now; ``lease`` = blocked only by the
        long-prefill rule; ``wait`` = anything else. Caller holds the lock."""
        observed_long = int(observed[2]) if observed is not None and len(observed) > 2 else 0
        lease_held = observed_long > 0 or self._lease_busy(url)
        position = queue.index(ticket)
        if position == 0:
            if not self._fits(url, want, pool_tokens, observed):
                return "wait"
            if is_long and lease_held:
                return "lease"
            return "head"
        if self._lpm_score or self._trunk_held:  # RTG-58 P2 (flag on) only
            verdict = self._prefix_index_admissible(url, ticket, queue, position, want,
                                                    is_long, lease_held, pool_tokens, observed)
            if verdict is not None:
                return verdict
        if is_long or not lease_held:
            return "wait"
        # A short request behind long ones that only the lease holds back may
        # pass them, with their reservations counted as already taken.
        ahead = [self._waiting.get(t, (0, False)) for t in queue[:position]]
        if not all(long_ for _, long_ in ahead):
            return "wait"
        held_for_ahead = sum(w for w, _ in ahead)
        if self._fits(url, want + held_for_ahead, pool_tokens, observed):
            return "pass"
        return "wait"

    # -- RTG-58 P2: the prefix index (ORCHESTRATOR_PREFIX_INDEX, default OFF) ---------
    def _prefix_index_view(self, url: str, ticket: int, pidx: Any, key: str, tokens: int,
                           want: int, prefill_tokens: int, credit: dict[str, Any], *,
                           first: bool, hashes: tuple[str, ...] | None = None,
                           caps: dict[str, Any] | None = None,
                           slots_up: bool = True) -> tuple[int, dict[str, Any], dict[str, Any]]:
        """Reconcile the index with ``/slots``, then derive this waiter's prefix
        facts: a ``prefix_index`` credit when it beats the others, the fork credit
        on the reservation, the trunk hold and the LPM score. Called outside the
        lock; never raises (a failure leaves the legacy decision untouched).

        ``hashes`` = the key's block hashes, computed once per ticket (D4).
        ``caps`` = the server's ``/props.slot_fork`` (KPF-27e): the fork is on
        only when it reports ``kv`` / ``checkpoint`` (None = off, for ``FORK=1``
        too: never a fork credit without real sharing), raises the trunk and
        credit floors to the server's ``min_tokens`` (no fork happens below it)
        and, in ``checkpoint`` mode, cuts a busy source to its checkpoints."""
        from src.inference import prefix_index as pi

        view: dict[str, Any] = {"want": want, "trunk_hold": False, "lpm_score": 0,
                                "match": None, "fork": False, "fork_credit_tokens": 0,
                                "trunk_owner": None, "fork_source_ticket": None,
                                "fork_busy_slot": None}
        try:
            try:
                occ = self._occupancy_fn(url)
            except Exception:
                occ = None
            pidx.reconcile(occ)
            fork = pi.fork_enabled(caps)
            fork_mode = caps.get("mode") if caps else None
            server_min = int(caps.get("min_tokens") or 0) if caps else 0
            view["fork"] = fork
            if caps:
                view["server_fork"] = dict(caps)
            m = pidx.lookup(key, exclude_ticket=ticket, fork=fork, count=first,
                            hashes=hashes, fork_mode=fork_mode)
            view["match"] = m
            forkable = fork and m.source in ("slot_busy", "inflight") and m.tokens_est >= max(
                1, server_min)
            reusable = m.source == "slot_idle" or forkable
            margin = self.cache_credit_margin()
            if reusable and m.matched_chars > 0 and margin >= 0:
                rate = max(1.0 / _SUFFIX_CHARS_PER_TOKEN, m.tokens_per_char or 0.0)
                suffix = int(math.ceil(max(0, len(key) - m.matched_chars) * rate))
                est = max(0, min(int(tokens), suffix + margin))
                if est < prefill_tokens:
                    prior_source = credit.get("cache_credit_source")
                    prior_reason = credit.get("cache_credit_unavailable")
                    prefill_tokens = est
                    credit = dict(credit, cache_credit_source="prefix_index",
                                  cache_credited_tokens=max(0, int(tokens) - est),
                                  prefill_tokens_est=est,
                                  cache_credit_prefix_tokens_est=m.tokens_est,
                                  cache_credit_matched_chars=m.matched_chars,
                                  cache_credit_unavailable=None)
                    if prior_reason and prior_reason.get("fp_history") == "disabled_port":
                        credit["cache_credit_unavailable"] = {"fp_history": "disabled_port"}
                    # Review D5: keep why the legacy sources gave nothing (or
                    # which one this credit beat) instead of erasing it.
                    if prior_reason is not None:
                        credit["cache_credit_history_reason"] = prior_reason
                    if prior_source:
                        credit["cache_credit_superseded_source"] = prior_source
            # Cells a busy source holds are already counted (its reservation /
            # /slots); a fork shares them instead of allocating them again. An
            # in-flight source is one of OUR tickets, so its release can hand
            # the shared cells on (D3); a busy slot has no ticket here, so it is
            # credited only while /slots (which counts its cells) is readable.
            src_ticket = None
            if forkable and m.source == "inflight" and m.entry_id:
                try:
                    src_ticket = int(str(m.entry_id).split(":", 1)[1])
                except (IndexError, ValueError):
                    src_ticket = None
            busy_slot = None
            if forkable and m.source == "slot_busy" and slots_up and m.slot_id is not None:
                # Credited only while /slots shows that slot processing the task
                # it runs now; _reinflate_busy_fork undoes it when that ends.
                s = next((x for x in getattr(occ, "slots", ()) or ()
                          if getattr(x, "slot_id", None) == m.slot_id
                          and getattr(x, "is_processing", False)), None)
                if s is not None:
                    task = getattr(s, "id_task", None)
                    busy_slot = (int(m.slot_id), task if isinstance(task, int) else None)
            if forkable and (src_ticket is not None or busy_slot is not None):
                view["fork_credit_tokens"] = min(int(m.tokens_est), max(0, int(tokens) - 1),
                                                  max(0, want - 1))
                view["want"] = max(1, want - view["fork_credit_tokens"])
                view["fork_source_ticket"] = src_ticket
                view["fork_busy_slot"] = busy_slot
            if pi.lpm_enabled() and reusable:
                view["lpm_score"] = int(m.tokens_est)
            if fork:
                min_tokens = max(1, server_min, pi._env_int(pi.TRUNK_MIN_TOKENS_ENV,
                                                            pi.DEFAULT_TRUNK_MIN_TOKENS))
                prefilling = None
                prefilling_slots: set[int] | None = None
                if occ is not None and getattr(occ, "slots", None) is not None:
                    pre = [s for s in occ.slots if getattr(s, "prefilling", False)]
                    prefilling = len(pre)
                    ids = [getattr(s, "slot_id", None) for s in pre]
                    if all(isinstance(i, int) for i in ids):
                        prefilling_slots = set(ids)
                owner = pidx.trunk_owner(ticket, key, min_tokens=min_tokens,
                                         server_prefilling=prefilling, hashes=hashes,
                                         prefilling_slots=prefilling_slots)
                if owner is not None and reusable and m.matched_chars >= owner.matched_chars:
                    # The trunk is already shareable elsewhere (a prefilled
                    # sibling or a slot): the "owner" itself forked from it and
                    # prefills only its suffix, so waiting for it buys nothing.
                    owner = None
                if owner is not None:
                    hold_s = pi._env_float(pi.TRUNK_HOLD_S_ENV, pi.DEFAULT_TRUNK_HOLD_S)
                    with self._cond:
                        since = self._trunk_since.get(ticket)
                    if since is not None and time.perf_counter() - since >= hold_s:
                        view["trunk_timeout"] = True  # stop holding; counted at admit
                    else:
                        if since is None:
                            with pidx._lock:
                                pidx.stats["trunk_holds"] += 1
                        view["trunk_hold"] = True
                        view["trunk_owner"] = owner
        except Exception:
            logger.debug("KV pool admission: prefix index view failed", exc_info=True)
        return prefill_tokens, credit, view

    def _prefix_index_admit(self, pidx: Any, ticket: int, key: str, prefill_tokens: int,
                            view: dict[str, Any], verdict: str, *,
                            hashes: tuple[str, ...] | None = None) -> dict[str, Any]:
        """Register the admitted request as an in-flight trunk and return the
        admission record's ``prefix_index`` block (the prediction the serving
        record is checked against). Caller holds the lock; the index lock is a
        leaf, so this nests safely. Cheap by construction (D4): the key is
        already hashed, and ``unique_cells`` is filled in after the lock."""
        m = view.get("match")
        # Snapshot before acquire's finally block removes the ticket's queue
        # bookkeeping. This counts times this ticket was bypassed, not times it
        # bypassed another ticket; queue_wait_ms is recorded alongside it.
        info: dict[str, Any] = {
            "verdict": verdict,
            "fork": bool(view.get("fork")),
            "lpm_skips_observed": self._lpm_skips.get(ticket, 0),
        }
        try:
            floor = _env_float(KV_POOL_PREFILL_FLOOR_TPS_ENV, DEFAULT_PREFILL_FLOOR_TPS)
            pidx.begin(ticket, key, prompt_tokens=int(prefill_tokens),
                       prefill_s=(max(1, int(prefill_tokens)) / floor) if floor > 0 else None,
                       hashes=hashes)
            reusable = m is not None and (m.source == "slot_idle" or (
                view.get("fork") and m.source in ("slot_busy", "inflight")))
            info.update(
                match=m.as_dict() if m is not None else None,
                predicted_cache_tokens=int(m.tokens_est) if reusable else 0,
                predicted_slot=m.slot_id if m is not None and m.source == "slot_idle" else None,
                fork_credit_tokens=int(view.get("fork_credit_tokens") or 0),
                lpm_score=int(view.get("lpm_score") or 0),
                trunk_hold_timeout=bool(view.get("trunk_timeout")),
                unique_cells=None,
            )
            if view.get("server_fork"):
                info["server_fork"] = view["server_fork"]
            if view.get("fork") and m is not None and m.source in ("slot_busy", "inflight",
                                                                   "slot_idle"):
                # RTG-58 (e): where the server's fork should come from.
                info["fork_plan"] = {"source": m.source, "slot_id": m.slot_id,
                                     "junction_chars": m.junction_chars or m.matched_chars}
                if view.get("fork_source_ticket") is not None:
                    info["fork_plan"]["source_ticket"] = view["fork_source_ticket"]
            with pidx._lock:
                pidx.stats["fork_credit_tokens"] += info["fork_credit_tokens"]
                if verdict == "lpm":
                    pidx.stats["lpm_passes"] += 1
                if info["trunk_hold_timeout"]:
                    pidx.stats["trunk_hold_timeouts"] += 1
        except Exception:
            logger.debug("KV pool admission: prefix index admit failed", exc_info=True)
        return info

    @staticmethod
    def _prefix_index_unique_cells(pidx: Any) -> dict[str, Any] | None:
        try:
            return pidx.unique_cells()
        except Exception:
            logger.debug("KV pool admission: prefix index unique cells failed", exc_info=True)
            return None

    def _prefix_index_admissible(self, url: str, ticket: int, queue: list[int], position: int,
                                 want: int, is_long: bool, lease_held: bool, pool_tokens: int,
                                 observed: tuple | None) -> str | None:
        """The two flag-on queue rules; None = fall through to the legacy rules.
        Caller holds the lock.

        * Trunk-held waiters ahead (and long ones the lease holds back) do not
          block a request that could run: it passes them with their reservations
          counted as taken, exactly like the short-passes-long rule.
        * LPM bypass: a request with a reusable prefix of at least
          ``ORCHESTRATOR_PREFIX_INDEX_LPM_MIN_TOKENS`` that fits NOW is admitted
          ahead of waiters with a lower score that do not fit, but each waiter can
          be passed at most ``ORCHESTRATOR_PREFIX_INDEX_LPM_MAX_SKIPS`` times, so
          FCFS stays starvation free (a bounded reorder, SGLang's LPM). With the
          queue bound at 8, LPM is SGLang's DFS-weight order in all but name, so
          DFS-weight is not separately implemented."""
        if position == 0 or is_long:
            return None
        from src.inference import prefix_index as pi

        ahead = queue[:position]
        held_for_ahead = sum(self._waiting.get(t, (0, False))[0] for t in ahead)
        if any(t in self._trunk_held for t in ahead) and all(
                t in self._trunk_held or (self._waiting.get(t, (0, False))[1] and lease_held)
                for t in ahead):
            if self._fits(url, want + held_for_ahead, pool_tokens, observed):
                return "pass_trunk"
        score = self._lpm_score.get(ticket, 0)
        min_tokens = pi._env_int(pi.LPM_MIN_TOKENS_ENV, pi.DEFAULT_LPM_MIN_TOKENS)
        max_skips = pi._env_int(pi.LPM_MAX_SKIPS_ENV, pi.DEFAULT_LPM_MAX_SKIPS)
        if score <= 0 or score < min_tokens or max_skips <= 0:
            return None
        # A prefix hit only bypasses waiters that cannot fit now.  A head
        # whose capacity just became available must retain FCFS priority even
        # if this later waiter wakes first.  Unknown reservations fail closed.
        if all(t in self._waiting
               and not self._fits(url, self._waiting[t][0], pool_tokens, observed)
               and self._lpm_score.get(t, 0) < score
               and self._lpm_skips.get(t, 0) < max_skips
               for t in ahead):
            if self._fits(url, want, pool_tokens, observed):
                for t in ahead:
                    self._lpm_skips[t] = self._lpm_skips.get(t, 0) + 1
                return "lpm"
        return None

    @staticmethod
    def _prefix_index_note(url: str, method: str, ticket: int) -> None:
        """Forward a ticket boundary to ``url``'s index, if the flag is on and an
        index exists. Never raises."""
        try:
            from src.inference import prefix_index as pi

            if not pi.enabled():
                return
            idx = pi.peek_index(url)
            if idx is not None:
                getattr(idx, method)(ticket)
        except Exception:
            logger.debug("KV pool admission: prefix index %s failed", method, exc_info=True)

    def _ticket_state_sizes(self) -> dict[str, int]:
        """Sizes of every per-ticket structure (leak check; all 0 when idle)."""
        with self._cond:
            return {
                name: len(getattr(self, name))
                for name in ("_waiting", "_lpm_score", "_lpm_skips", "_trunk_held",
                             "_trunk_since", "_fork_source", "_busy_fork",
                             "_admission_info")
            }

    def release(self, url: str, ticket: int | None, *, success: bool = True) -> None:
        """Return a reservation. ``success`` = the request finished without pool
        trouble, which decays the decode ratio toward its floor."""
        if ticket is None:
            return
        self._prefix_index_note(url, "end", ticket)
        reattributed = 0
        with self._cond:
            self._admission_info.pop(ticket, None)
            for attempt_id, reservation in list(self._preemption_tickets.items()):
                if reservation == (url, ticket):
                    self._preemption_tickets.pop(attempt_id, None)
            reserved = self._inflight.get(url)
            if reserved is not None:
                reserved.pop(ticket, None)
                if self._fork_source:  # RTG-58 P2 fork credit (flag + FORK on) only
                    reattributed = self._reattribute_fork_credit(url, ticket, reserved)
                if not reserved:
                    self._inflight.pop(url, None)
            else:
                self._fork_source.pop(ticket, None)
            self._busy_fork.pop(ticket, None)
            lease = self._prefill_lease.get(url)
            if lease is not None and lease[0] == ticket:
                self._drop_lease(url)
            if success:
                self._decay(url)
            self._xp_publish_best_effort(url)  # host-wide: tokens returned
            self._cond.notify_all()
        if reattributed:
            try:
                from src.inference import prefix_index as pi

                idx = pi.peek_index(url)
                if idx is not None:
                    with idx._lock:
                        idx.stats["fork_credit_reattributed"] += reattributed
            except Exception:
                logger.debug("KV pool admission: fork credit stat failed", exc_info=True)

    def _reinflate_busy_fork(self, url: str, occ: Any) -> int:
        """Fable re-review (MEDIUM, P1). A fork credit taken against a BUSY slot
        relied on /slots counting that slot's cells. ``projected_tokens`` counts
        only processing slots, so once the source is idle (its cells live on,
        shared with the dependant), gone, running another task, or /slots is
        unreadable, nothing counts them: put the credit back on the dependant's
        reservation. One-way (conservative). Returns the tokens re-inflated."""
        by_id: dict[Any, Any] | None = None
        if occ is not None:
            by_id = {getattr(s, "slot_id", None): s for s in getattr(occ, "slots", ()) or ()}
        total = 0
        with self._cond:
            reserved = self._inflight.get(url, {})
            for t, (u, sid, task, credit) in list(self._busy_fork.items()):
                if u != url:
                    continue
                if t not in reserved:
                    self._busy_fork.pop(t, None)  # defensive: already released
                    continue
                s = by_id.get(sid) if by_id is not None else None
                cur = getattr(s, "id_task", None) if s is not None else None
                still_busy = (s is not None and getattr(s, "is_processing", False)
                              and (task is None or not isinstance(cur, int) or cur == task))
                if still_busy:
                    continue
                reserved[t] = reserved[t] + credit
                self._busy_fork.pop(t, None)
                total += credit
                info = (self._admission_info.get(t) or {}).get("prefix_index")
                if isinstance(info, dict):
                    info["fork_credit_reinflated"] = credit
            if total:
                self._xp_publish_best_effort(url)  # reservations grew: tell the other workers
        if total:
            try:
                from src.inference import prefix_index as pi

                idx = pi.peek_index(url)
                if idx is not None:
                    with idx._lock:
                        idx.stats["fork_credit_reinflated"] += total
            except Exception:
                logger.debug("KV pool admission: fork credit stat failed", exc_info=True)
        return total

    def _reattribute_fork_credit(self, url: str, ticket: int, reserved: dict[int, int]) -> int:
        """Review D3. ``ticket`` left; tickets that forked from it share cells it
        no longer reserves. The dependent with the largest credit (it references
        the most of the source) takes its credit back onto its reservation, and
        the others now share with IT, so every live cell is reserved exactly
        once. Returns the tokens re-attributed. Caller holds the lock."""
        self._fork_source.pop(ticket, None)
        deps = [(t, c) for t, (u, src, c) in self._fork_source.items()
                if u == url and src == ticket]
        if not deps:
            return 0
        live = [(t, c) for t, c in deps if t in reserved]
        for t, _c in deps:
            if t not in reserved:
                self._fork_source.pop(t, None)  # defensive: already released
        if not live:
            return 0
        heir, credit = max(live, key=lambda tc: (tc[1], -tc[0]))
        reserved[heir] = reserved[heir] + credit
        self._fork_source.pop(heir, None)
        for t, c in live:
            if t != heir:
                self._fork_source[t] = (url, heir, c)
        return credit

    def get_status(self) -> dict[str, dict[str, Any]]:
        with self._cond:
            urls = (set(self._inflight) | set(self._queue) | set(self._ratio)
                    | set(self._stats) | set(self._prefill_lease))
            out: dict[str, dict[str, Any]] = {}
            for url in urls:
                stat = dict(self._stats.get(url, {}))
                for key in ("queue_wait_s_total", "queue_wait_s_max", "long_prefill_wait_s_total"):
                    if key in stat:
                        stat[key] = round(stat[key], 3)
                out[url] = {
                    "reserved_tokens": sum(self._inflight.get(url, {}).values()),
                    "in_flight": len(self._inflight.get(url, {})),
                    "queued": len(self._queue.get(url, [])),
                    "new_token_ratio": round(self._ratio.get(url, self._ratio_init()), 4),
                    "long_prefill_threshold": self.long_prefill_threshold(),
                    # Held by any worker process (host-wide flock) / by this one.
                    "long_prefill_lease_held": self._lease_busy(url),
                    "long_prefill_lease_held_here": self._lease_holder(url) is not None,
                    "long_prefill_lease_cross_process": self.cross_process_lease(),
                    "queued_long_prefills": sum(
                        1 for t in self._queue.get(url, []) if self._waiting.get(t, (0, False))[1]
                    ),
                    "admission_stats": stat,
                }
        from src.inference import prefix_index as pi

        if pi.enabled():  # RTG-58 P2; absent with the flag off
            for url, entry in out.items():
                idx = pi.peek_index(url)
                if idx is not None:
                    entry["prefix_index"] = idx.status()
        return out


def _fork_witness(caps: Any) -> dict[str, Any]:
    """KPF-26 / KPF-18.2: what this ticket's ``fork_caps`` read reported. Only
    built with the fork requested. Null or non-dict caps (an unreadable
    ``/props``, a v10 server, or a ``fork_caps`` failure) are ``unknown``: the
    anti-vacuity rule, a missing witness never reads as a fork capability."""
    if not isinstance(caps, dict):
        return {"caps_state": "unknown", "attestation": "unknown",
                "server_fork_mode": None, "server_min_tokens": None,
                "server_checkpoint_at": None}
    mode = caps.get("mode")
    return {
        "caps_state": "present",
        "attestation": "fork_capable" if mode in ("kv", "checkpoint") else "fork_not_capable",
        "server_fork_mode": mode,
        "server_min_tokens": caps.get("min_tokens"),
        "server_checkpoint_at": caps.get("checkpoint_at"),
    }


def _fork_witness_for_ticket(base: dict[str, Any], view: dict[str, Any] | None) -> dict[str, Any]:
    """The per-sibling witness: the server report plus the fork facts the
    admission view derived for THIS ticket. Copies only; never raises upward
    of its caller's try."""
    out = dict(base)
    view = view or {}
    busy = view.get("fork_busy_slot")
    out.update(
        view_fork=bool(view.get("fork")),
        fork_source_ticket=view.get("fork_source_ticket"),
        fork_busy_slot=list(busy) if busy is not None else None,
        fork_credit_tokens=int(view.get("fork_credit_tokens") or 0),
        trunk_hold=bool(view.get("trunk_hold")),
    )
    if out["attestation"] != "fork_capable":
        # The view cannot have forked without capable caps; record it if it did.
        out["view_fork_without_capable_caps"] = out["view_fork"]
    return out


_shared_pool_admission = SharedKVPoolAdmission()


def get_shared_pool_admission() -> SharedKVPoolAdmission:
    return _shared_pool_admission
