"""Owner-bound, in-process KV preemption primitives for admission owners.

The registry selects victims and verifies drain evidence; the coordinator uses
injected owner callbacks and a local retry queue. Neither releases reservations.
Owners must use the registry commit boundary before exposing output. Owner IDs
are correlation tokens supplied by trusted callers, not authentication.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import secrets
from threading import Lock
from typing import Callable


@dataclass(frozen=True, slots=True)
class Attempt:
    """Immutable attempt identity and facts certified by its owner.

    Larger ``priority`` means higher priority. ``queue_sequence`` is the
    original arrival order, retained across attempts; smaller is older.
    """

    attempt_id: str
    request_id: str
    owner_id: str
    server_url: str
    priority: int
    queue_sequence: int
    preemptions: int = 0
    cancellable: bool = False
    replayable: bool = False
    output_uncommitted_verified: bool = False
    server_task_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("attempt_id", "request_id", "owner_id", "server_url"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("priority", "queue_sequence", "preemptions"):
            value = getattr(self, name)
            if type(value) is not int or (name != "priority" and value < 0):
                raise ValueError(f"{name} must be an integer" + (" >= 0" if name != "priority" else ""))
        if any(type(flag) is not bool for flag in
               (self.cancellable, self.replayable, self.output_uncommitted_verified)):
            raise ValueError("eligibility flags must be booleans")
        if self.server_task_id is not None and (
            not isinstance(self.server_task_id, str) or not self.server_task_id.strip()
        ):
            raise ValueError("server_task_id must be a nonempty string when present")


@dataclass(frozen=True, slots=True)
class Victim:
    """A selection, not a cancellation or evidence of freed capacity."""

    waiter_id: str
    attempt_id: str
    request_id: str
    owner_id: str
    server_url: str


@dataclass(frozen=True, slots=True)
class CancelCommand:
    """Owner-facing cancellation intent; issuing it does not cancel a task."""

    victim: Victim
    server_task_id: str
    nonce: str


@dataclass(frozen=True, slots=True)
class NativeDrainWitness:
    """A task-bound receipt requiring independent verification."""

    attempt_id: str
    server_url: str
    server_task_id: str
    cancel_nonce: str
    kind: str
    receipt_sha256: str


@dataclass(slots=True)
class _Entry:
    attempt: Attempt
    output_committed: bool = False
    selected_by: str | None = None
    finished: bool = False
    cancel_command: CancelCommand | None = None
    cancel_acknowledged: bool = False
    drain_witness: NativeDrainWitness | None = None


class AttemptRegistry:
    """Serialize owner updates and select at most one victim per waiter.

    A returned decision is retained even after the victim finishes: repeated
    calls by the same waiter return the same victim, never a second one. A
    different waiter cannot select an already selected attempt. Registry scope
    is one process; cross-worker ownership must be implemented separately.
    """

    def __init__(self, *, max_preemptions: int = 1,
                 verify_drain: Callable[[NativeDrainWitness], bool] | None = None) -> None:
        if type(max_preemptions) is not int or max_preemptions < 0:
            raise ValueError("max_preemptions must be an integer >= 0")
        self._max_preemptions = max_preemptions
        self._verify_drain = verify_drain
        self._lock = Lock()
        self._entries: dict[str, _Entry] = {}
        self._decisions: dict[str, Victim] = {}
        self._waiter_facts: dict[str, tuple[str, int, int]] = {}
        self._request_preemption_floor: dict[str, int] = {}

    def register(self, attempt: Attempt) -> None:
        with self._lock:
            if attempt.attempt_id in self._entries:
                raise ValueError("attempt_id already registered")
            if any(not entry.finished and entry.attempt.request_id == attempt.request_id
                   for entry in self._entries.values()):
                raise ValueError("request already has an active attempt")
            if any(entry.attempt.request_id == attempt.request_id
                   and entry.selected_by is not None and entry.drain_witness is None
                   for entry in self._entries.values()):
                raise ValueError("selected predecessor has no verified native drain")
            if attempt.preemptions < self._request_preemption_floor.get(attempt.request_id, 0):
                raise ValueError("preemption count fell below request history")
            self._request_preemption_floor[attempt.request_id] = attempt.preemptions
            self._entries[attempt.attempt_id] = _Entry(attempt)

    def _owned(self, attempt_id: str, owner_id: str) -> _Entry:
        entry = self._entries.get(attempt_id)
        if entry is None or entry.attempt.owner_id != owner_id:
            raise ValueError("unknown attempt or owner")
        return entry

    def commit_output(self, attempt_id: str, owner_id: str) -> bool:
        """Claim the response-commit boundary; false means do not expose output.

        Owners must call this *before* external headers or content are exposed.
        A selected or finished attempt cannot subsequently commit output.
        """
        with self._lock:
            entry = self._owned(attempt_id, owner_id)
            if entry.selected_by is not None or entry.finished:
                return False
            entry.output_committed = True
            return True

    def finish_unselected(self, attempt_id: str, owner_id: str) -> bool:
        """Atomically finish ordinary cleanup or leave a selected task to drain."""
        with self._lock:
            entry = self._owned(attempt_id, owner_id)
            if entry.selected_by is not None:
                return False
            entry.finished = True
            return True

    def finish(self, attempt_id: str, owner_id: str) -> None:
        """Record owner-side terminal state; this does not free server capacity."""
        with self._lock:
            self._owned(attempt_id, owner_id).finished = True

    def select(self, *, waiter_id: str, server_url: str, priority: int,
               queue_sequence: int, eligible_attempt_ids: frozenset[str] | None = None) -> Victim | None:
        """Select a lower-priority or same-priority younger eligible attempt.

        Lowest priority wins; within a priority, the youngest attempt wins.
        Selection is advisory. The caller still needs separate owner cancellation,
        server-drain proof, reservation release and idempotent retry protocols.
        """
        if not isinstance(waiter_id, str) or not waiter_id.strip():
            raise ValueError("waiter_id must be a nonempty string")
        if not isinstance(server_url, str) or not server_url.strip():
            raise ValueError("server_url must be a nonempty string")
        if type(priority) is not int or type(queue_sequence) is not int or queue_sequence < 0:
            raise ValueError("invalid waiter priority or sequence")
        facts = (server_url, priority, queue_sequence)
        with self._lock:
            previous = self._waiter_facts.get(waiter_id)
            if previous is not None and previous != facts:
                raise ValueError("waiter facts changed")
            self._waiter_facts[waiter_id] = facts
            if waiter_id in self._decisions:
                return self._decisions[waiter_id]
            candidates = [entry for entry in self._entries.values()
                          if not entry.finished and not entry.output_committed
                          and (eligible_attempt_ids is None
                               or entry.attempt.attempt_id in eligible_attempt_ids)
                          and entry.selected_by is None
                          and entry.attempt.server_url == server_url
                          and entry.attempt.request_id != waiter_id
                          and entry.attempt.cancellable and entry.attempt.replayable
                          and entry.attempt.output_uncommitted_verified
                          and entry.attempt.server_task_id is not None
                          and entry.attempt.preemptions < self._max_preemptions
                          and (entry.attempt.priority < priority or (
                              entry.attempt.priority == priority
                              and entry.attempt.queue_sequence > queue_sequence))]
            if not candidates:
                return None
            entry = min(candidates, key=lambda e: (e.attempt.priority,
                                                    -e.attempt.queue_sequence,
                                                    e.attempt.attempt_id))
            entry.selected_by = waiter_id
            attempt = entry.attempt
            self._request_preemption_floor[attempt.request_id] = attempt.preemptions + 1
            victim = Victim(waiter_id, attempt.attempt_id, attempt.request_id,
                            attempt.owner_id, attempt.server_url)
            self._decisions[waiter_id] = victim
            return victim

    def begin_cancel(self, victim: Victim, owner_id: str) -> CancelCommand:
        """Issue one owner-bound intent for an existing task-bound selection.

        The owner, not this class, performs any cancellation. A finished task
        without a previously issued intent cannot begin a new cancellation.
        """
        with self._lock:
            entry = self._owned(victim.attempt_id, owner_id)
            if self._decisions.get(victim.waiter_id) != victim:
                raise ValueError("unknown victim selection")
            if entry.cancel_command is not None:
                return entry.cancel_command
            if entry.finished or entry.attempt.server_task_id is None:
                raise ValueError("attempt finished or server task identity missing")
            entry.cancel_command = CancelCommand(victim, entry.attempt.server_task_id,
                                                  secrets.token_hex(16))
            return entry.cancel_command

    def acknowledge_cancel(self, command: CancelCommand, owner_id: str) -> None:
        """Record owner acknowledgement, not proof of server-side drain."""
        with self._lock:
            entry = self._owned(command.victim.attempt_id, owner_id)
            if entry.cancel_command != command:
                raise ValueError("unknown cancellation intent")
            entry.cancel_acknowledged = True

    def confirm_native_drain(self, command: CancelCommand, owner_id: str,
                             witness: NativeDrainWitness) -> bool:
        """Verify a matching native receipt; never release a reservation.

        No verifier, a verifier error, an unrecognized result or missing receipt
        fails closed. Verify outside the lock, then recheck state before recording.
        The verifier must validate native source, receipt custody and that the
        observation follows this cancellation intent; a supplied digest alone
        is not proof. This registry does not infer drain from a socket close.
        """
        with self._lock:
            entry = self._owned(command.victim.attempt_id, owner_id)
            if entry.cancel_command != command or not entry.cancel_acknowledged:
                return False
            if (witness.attempt_id != command.victim.attempt_id
                    or witness.server_url != command.victim.server_url
                    or witness.server_task_id != command.server_task_id
                    or witness.cancel_nonce != command.nonce
                    or witness.kind not in {"terminal", "absent"}
                    or not isinstance(witness.receipt_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", witness.receipt_sha256) is None):
                return False
            if entry.drain_witness is not None:
                return entry.drain_witness == witness
        if self._verify_drain is None:
            return False
        try:
            if self._verify_drain(witness) is not True:
                return False
        except Exception:
            return False
        with self._lock:
            entry = self._owned(command.victim.attempt_id, owner_id)
            if entry.cancel_command != command or not entry.cancel_acknowledged:
                return False
            if entry.drain_witness is not None:
                return entry.drain_witness == witness
            entry.drain_witness = witness
            return True


class PreemptionCoordinator:
    """Coordinate owner cancellation and a process-local, idempotent retry queue.

    Callbacks are async. ``cancel_fn`` must cancel the owner task and return a
    native drain witness for the supplied command; the registry independently
    verifies it before a retry is exposed. Consumers must retain the attempt's
    incremented preemption count when registering the retry. This coordinator is
    process-local and does not release server reservations.
    """

    def __init__(self, registry: AttemptRegistry, *, cancel_fn, slot_save_fn=None,
                 save_timeout: float = 1.0, save_target=None, reservation_released=None):
        import asyncio

        if save_timeout <= 0:
            raise ValueError("save_timeout must be positive")
        self.reservation_released = reservation_released
        self._registry = registry
        self._cancel_fn = cancel_fn
        self._slot_save_fn = slot_save_fn
        self._save_target = save_target
        self._save_timeout = save_timeout
        self._lock = asyncio.Lock()
        self._queued: dict[str, Victim] = {}
        self._completed: set[str] = set()

    async def preempt(self, *, waiter_id: str, server_url: str, priority: int,
                      queue_sequence: int, slot_id=None, filename=None,
                      eligible_attempt_ids: frozenset[str] | None = None) -> Victim | None:
        """Select and cancel a victim, then queue it only after verified drain.

        Retries of the same selection are serialized; failed cancellation or
        drain verification leaves the selection available for another retry.
        Slot saves are optional and failures never prevent cancellation.
        """
        import asyncio

        async with self._lock:
            victim = self._registry.select(waiter_id=waiter_id, server_url=server_url,
                                           priority=priority, queue_sequence=queue_sequence,
                                           eligible_attempt_ids=eligible_attempt_ids)
            if victim is None or victim.attempt_id in self._completed:
                return victim
            command = self._registry.begin_cancel(victim, victim.owner_id)
            if self._save_target is not None:
                try:
                    slot_id, filename = self._save_target(victim)
                except Exception:
                    slot_id, filename = None, None
            if self._slot_save_fn is not None and slot_id is not None and filename is not None:
                try:
                    await asyncio.wait_for(self._slot_save_fn(slot_id, filename),
                                           timeout=self._save_timeout)
                except Exception:
                    pass
            witness = await self._cancel_fn(command)
            self._registry.acknowledge_cancel(command, victim.owner_id)
            if not self._registry.confirm_native_drain(command, victim.owner_id, witness):
                raise ValueError("native drain could not be verified")
            self._registry.finish(victim.attempt_id, victim.owner_id)
            self._queued.setdefault(victim.request_id, victim)
            self._completed.add(victim.attempt_id)
            return victim

    async def pop_requeue(self, request_id: str | None = None) -> Victim | None:
        """Remove the oldest queued victim; its request_id remains unchanged."""
        async with self._lock:
            if not self._queued:
                return None
            if request_id is None:
                request_id = next(iter(self._queued))
            return self._queued.pop(request_id, None)


@dataclass(frozen=True)
class NativeAttemptCallbacks:
    """Transport-owned capabilities for one actual native task.

    cancel_and_drain returns a task-bound native receipt. verify_drain must
    independently verify receipt custody and native state. Socket closure and
    worker completion are never evidence. Unsupported transports stay ineligible.
    """

    server_task_id: str
    cancel_and_drain: Callable
    verify_drain: Callable[[NativeDrainWitness], bool]
    slot_id: int | None = None
    save_filename: str | None = None
    save: Callable | None = None
    cancellable: bool = True
    replayable: bool = True


class AttemptPreempted(RuntimeError):
    """Internal control flow; no output from this attempt may escape."""


class CallerPreemptionRuntime:
    """Lazy, pool-scoped bridge from synchronous callers to async cancellation."""

    def __init__(self, pool):
        import asyncio
        import itertools
        import threading

        self.pool = pool
        self.sequence = itertools.count()
        self._owners = {}
        self._lock = Lock()
        self.registry = AttemptRegistry(verify_drain=self._verify)
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.call_soon(ready.set)
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, daemon=True, name="kv-preemption")
        self.thread.start()
        ready.wait()
        self.coordinator = PreemptionCoordinator(
            self.registry, cancel_fn=self._cancel, slot_save_fn=self._save,
            save_target=self._save_target, reservation_released=self._released,
        )

    def close(self):
        """Stop an idle runtime (primarily for offline tests)."""
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        self.loop.close()

    def _owner(self, attempt_id):
        with self._lock:
            return self._owners[attempt_id]

    def _verify(self, witness):
        return self._owner(witness.attempt_id).callbacks.verify_drain(witness)

    async def _cancel(self, command):
        return await self._owner(command.victim.attempt_id).callbacks.cancel_and_drain(command)

    def _save_target(self, victim):
        owner = self._owner(victim.attempt_id)
        return owner.attempt.attempt_id, owner.callbacks.save_filename

    async def _save(self, attempt_id, filename):
        owner = self._owner(attempt_id)
        callbacks = owner.callbacks
        if callbacks.slot_id is None:
            return
        if callbacks.save is not None:
            await callbacks.save(callbacks.slot_id, filename)
        else:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{owner.server_url}/slots/{callbacks.slot_id}?action=save",
                    json={"filename": filename}, timeout=1.0,
                )
                response.raise_for_status()

    def _released(self, victim):
        self._owner(victim.attempt_id).released.set()

    def register(self, owner):
        with self._lock:
            self._owners[owner.attempt.attempt_id] = owner
        registered = False
        try:
            self.registry.register(owner.attempt)
            registered = True
            self.pool.bind_preemption_attempt(owner.attempt, owner.ticket)
        except BaseException:
            if registered:
                self.registry.finish(owner.attempt.attempt_id, owner.attempt.owner_id)
            with self._lock:
                self._owners.pop(owner.attempt.attempt_id, None)
            raise

    def forget(self, owner):
        with self._lock:
            self._owners.pop(owner.attempt.attempt_id, None)


class CallerAttempt:
    """Logical call identity and arrival order retained across native attempts."""

    def __init__(self):
        import threading

        self.request_id = secrets.token_hex(16)
        self.priority = 0
        self.queue_sequence = None
        self.preemptions = 0
        self.runtime = None
        self.attempt = None
        self.callbacks = None
        self.ticket = None
        self.released = threading.Event()

    def bind(self, runtime, ticket, request, priority, server_url):
        self.runtime = runtime
        self.server_url = server_url
        self.ticket = ticket
        self.priority = priority
        self.attempt = None
        self.callbacks = None
        self.released.clear()
        self.output_committed = False

        def register(callbacks):
            if self.ticket != ticket:
                raise ValueError("stale native attempt registration")
            self.register(callbacks)
            request.preemption_cancellable = callbacks.cancellable
            request.preemption_replayable = callbacks.replayable

        request.register_preemption_attempt = register
        request.preemption_cancellable = False
        request.preemption_replayable = False
        request.preemptions = self.preemptions
        request.queue_sequence = self.queue_sequence

    def register(self, callbacks: NativeAttemptCallbacks):
        """Transport calls this after native task ownership, before output."""
        if self.attempt is not None or self.output_committed:
            raise ValueError("native attempt already registered or output committed")
        if not isinstance(callbacks, NativeAttemptCallbacks):
            raise TypeError("native task capabilities required")
        self.callbacks = callbacks
        self.attempt = Attempt(
            secrets.token_hex(16), self.request_id, self.request_id,
            self.server_url, self.priority, self.queue_sequence,
            preemptions=self.preemptions, cancellable=callbacks.cancellable,
            replayable=callbacks.replayable,
            output_uncommitted_verified=True, server_task_id=callbacks.server_task_id,
        )
        try:
            self.runtime.register(self)
        except BaseException:
            self.attempt = None
            self.callbacks = None
            raise

    def commit(self):
        self.output_committed = True
        if self.attempt is not None and not self.runtime.registry.commit_output(
            self.attempt.attempt_id, self.attempt.owner_id
        ):
            raise AttemptPreempted("attempt cancelled before output commit")

    def finish(self, lease):
        """Keep capacity reserved until verified native drain and release."""
        if self.attempt is None:
            return False
        import asyncio

        registry = self.runtime.registry
        selected = not registry.finish_unselected(self.attempt.attempt_id, self.attempt.owner_id)
        if selected:
            if not self.released.wait(timeout=6):
                # Transfer reservation custody to the coordinator. Ordinary
                # cleanup must never free unverified native capacity.
                lease._pool_ticket = None
                lease._admitted = False
                raise RuntimeError("preemption drain unverified; reservation retained")
            victim = asyncio.run_coroutine_threadsafe(
                self.runtime.coordinator.pop_requeue(self.request_id), self.runtime.loop
            ).result(timeout=2)
            if victim is None or victim.attempt_id != self.attempt.attempt_id:
                raise RuntimeError("preemption retry already consumed")
            self.preemptions += 1
        self.runtime.forget(self)
        self.attempt = None
        self.ticket = None
        return selected
