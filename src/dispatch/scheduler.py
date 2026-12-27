"""P2: readiness-DAG dispatcher with live-/slots admission and a process-wide reservation pool.

Design §8.1. No wave barriers: a subtask starts as soon as its ``depends_on`` are done and
admission grants a slot; the ready queue is plan order (deterministic). R2: ``run_dispatch``
joins every worker thread before it returns, so nothing outlives the request.

Dependencies are injected so tests use a fake /slots and a fake transport:
  * ``slots_reader(url) -> (total_slots, busy) | None`` (None = unavailable; production binds
    ``get_context_limit_resolver().pool_occupancy`` via `resolver_slots_reader`),
  * ``transport(role, subtask, inputs_text, cancel_event) -> str`` (raise `TransportError`
    for a transport failure; any other exception is a content failure, never retried).
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

DEFAULT_MAX_INFLIGHT = 4
DEFAULT_RESERVE = 1
DEFAULT_POLL_S = 1.0
DEFAULT_AGGREGATE_RESERVE_S = 30.0

SlotsReader = Callable[[str], "tuple[int, int] | None"]


class TransportError(Exception):
    """A transport-level failure (retried once on the next candidate role)."""


class SlotReservationPool:
    """In-process reservation counter (the EmbeddingScheduler.try_reserve/release pattern):
    grants are counted so two concurrent plans cannot both spend the same free slot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[str, str] = {}      # token -> url

    def reserved(self, url: str) -> int:
        with self._lock:
            return sum(1 for u in self._held.values() if u == url)

    def try_reserve(self, url: str, *, free: int, reserve: int) -> str | None:
        """Grant iff ``free - reserve - reserved_in_process > 0``; decide and reserve atomically."""
        with self._lock:
            mine = sum(1 for u in self._held.values() if u == url)
            if free - reserve - mine <= 0:
                return None
            token = uuid.uuid4().hex
            self._held[token] = url
            return token

    def release(self, token: str | None) -> bool:
        if token is None:
            return False
        with self._lock:
            return self._held.pop(token, None) is not None


_POOL = SlotReservationPool()


def default_pool() -> SlotReservationPool:
    return _POOL


def resolver_slots_reader(resolver: Any = None) -> SlotsReader:
    """Bind the production live-/slots source (same one `scout_stage.resolve_cap` reads)."""
    def read(url: str) -> tuple[int, int] | None:
        r = resolver
        if r is None:
            from src.backends.context_limits import get_context_limit_resolver

            r = get_context_limit_resolver()
        try:
            occ = r.pool_occupancy(url)
        except Exception:  # noqa: BLE001
            return None
        if occ is None or not getattr(occ, "slots", None):
            return None
        return len(occ.slots), int(occ.processing)
    return read


@dataclass(frozen=True)
class Candidate:
    role: str
    url: str


@dataclass
class Admission:
    granted: bool
    url: str
    token: str | None = None
    total: int | None = None
    busy: int | None = None
    free: int | None = None
    reserve: int = DEFAULT_RESERVE
    reserved_in_process: int = 0
    source: str = "unavailable"          # live_slots | unavailable | no_url

    def snapshot(self) -> dict[str, Any]:
        return {"url": self.url, "total": self.total, "busy": self.busy, "free": self.free,
                "reserve": self.reserve, "reserved_in_process": self.reserved_in_process,
                "source": self.source, "granted": self.granted}


def admit(url: str, *, slots_reader: SlotsReader, pool: SlotReservationPool,
          reserve: int = DEFAULT_RESERVE) -> Admission:
    """Generalised `resolve_cap`: grant one slot iff live ``free - reserve - in_process > 0``.
    Non-live capacity is never a guess (``source='unavailable'``, not granted)."""
    reserve = max(1, int(reserve))
    if not url:
        return Admission(False, url, reserve=reserve, source="no_url")
    try:
        occ = slots_reader(url)
    except Exception:  # noqa: BLE001
        occ = None
    if occ is None:
        return Admission(False, url, reserve=reserve, source="unavailable")
    total, busy = int(occ[0]), int(occ[1])
    free = max(0, total - busy)
    mine = pool.reserved(url)
    token = pool.try_reserve(url, free=free, reserve=reserve)
    return Admission(token is not None, url, token, total, busy, free, reserve, mine, "live_slots")


def capacity_now(candidates_by_role: dict[str, str], *, slots_reader: SlotsReader,
                 pool: SlotReservationPool, reserve: int = DEFAULT_RESERVE,
                 max_inflight: int = DEFAULT_MAX_INFLIGHT) -> tuple[int | None, str]:
    """N_now = sum over distinct servers of max(0, free - reserve - in_process), capped.
    ``(None, 'unavailable')`` when any server's occupancy is unknown (caller goes direct)."""
    total = 0
    for url in sorted(set(candidates_by_role.values())):
        try:
            occ = slots_reader(url)
        except Exception:  # noqa: BLE001
            occ = None
        if occ is None:
            return None, "unavailable"
        free = max(0, int(occ[0]) - int(occ[1]))
        total += max(0, free - max(1, reserve) - pool.reserved(url))
    return min(total, max_inflight), "live_slots"


@dataclass
class SubtaskResult:
    id: str
    type: str
    status: str = "pending"      # pending|running|done|failed|skipped
    result: str | None = None
    error: str | None = None     # failed/skipped reason, e.g. "upstream_failed", "deadline"
    role: str | None = None
    retried: bool = False
    queued_s: float = 0.0
    wall_s: float = 0.0
    admission: dict[str, Any] | None = None
    roles_tried: list[str] = field(default_factory=list)


@dataclass
class DispatchOutcome:
    results: dict[str, SubtaskResult]
    order: list[str]
    partial: bool = False
    cancelled: bool = False
    reason: str | None = None

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in self.results.values():
            c[r.status] = c.get(r.status, 0) + 1
        return c


def run_dispatch(
    subtasks: Sequence[dict[str, Any]],
    *,
    candidates: Callable[[dict[str, Any]], Sequence[Candidate]],
    transport: Callable[[str, dict[str, Any], str, threading.Event], str],
    slots_reader: SlotsReader,
    pool: SlotReservationPool | None = None,
    max_inflight: int = DEFAULT_MAX_INFLIGHT,
    reserve: int = DEFAULT_RESERVE,
    deadline_s: float | None = None,
    aggregate_reserve_s: float = DEFAULT_AGGREGATE_RESERVE_S,
    cancel_event: threading.Event | None = None,
    poll_s: float = DEFAULT_POLL_S,
    clock: Callable[[], float] = time.monotonic,
) -> DispatchOutcome:
    """Run ``subtasks`` (validated plan order) as a readiness DAG.

    ``deadline_s`` is the absolute ``clock()`` time the request must be done by; the dispatch
    budget ends ``aggregate_reserve_s`` earlier. Blocks until every worker thread has exited."""
    pool = pool or _POOL
    order = [s["id"] for s in subtasks]
    by_id = {s["id"]: s for s in subtasks}
    res = {s["id"]: SubtaskResult(s["id"], s["type"]) for s in subtasks}
    stop = threading.Event()                      # handed to transports; set on cancel/deadline
    done_q: queue.Queue = queue.Queue()
    threads: list[threading.Thread] = []
    inflight = 0
    start_idx: dict[str, int] = {i: 0 for i in order}
    t0 = clock()
    dispatch_deadline = None if deadline_s is None else deadline_s - aggregate_reserve_s
    out = DispatchOutcome(res, order)

    def terminal(i: str) -> bool:
        return res[i].status in ("done", "failed", "skipped")

    def worker(sid: str, idx: int, cand: Candidate, adm: Admission) -> None:
        s = by_id[sid]
        t = clock()
        text, err, kind = None, None, "ok"
        try:
            parts = []
            for d in s.get("depends_on", []):
                parts.append(f"[{d}] ({res[d].type}) result:\n{res[d].result or ''}")
            text = transport(cand.role, s, "\n\n".join(parts), stop)
        except TransportError as exc:
            err, kind = str(exc) or "transport_error", "transport"
        except Exception as exc:  # noqa: BLE001 -- content failure, never retried
            err, kind = f"{type(exc).__name__}: {exc}"[:300], "content"
        finally:
            pool.release(adm.token)
        done_q.put((sid, idx, cand.role, kind, text, err, clock() - t))

    def skip_rest(reason: str) -> None:
        for i in order:
            if not terminal(i) and res[i].status != "running":
                res[i].status, res[i].error = "skipped", reason

    cancelled_reason: str | None = None
    while True:
        # --- cancellation / deadline
        if cancelled_reason is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled_reason = "cancelled"
            elif dispatch_deadline is not None and clock() >= dispatch_deadline:
                cancelled_reason = "deadline"
            if cancelled_reason:
                stop.set()
                skip_rest(cancelled_reason)
                out.partial = True
                out.cancelled = cancelled_reason == "cancelled"
                out.reason = cancelled_reason
        # --- upstream failure propagation (independent siblings keep going)
        if cancelled_reason is None:
            changed = True
            while changed:
                changed = False
                for i in order:
                    if res[i].status == "pending" and any(
                            res[d].status in ("failed", "skipped") for d in by_id[i].get("depends_on", [])):
                        res[i].status, res[i].error = "skipped", "upstream_failed"
                        changed = True
        # --- start ready subtasks in plan order
        if cancelled_reason is None:
            for i in order:
                if inflight >= max_inflight:
                    break
                if res[i].status != "pending":
                    continue
                if not all(res[d].status == "done" for d in by_id[i].get("depends_on", [])):
                    continue
                cands = list(candidates(by_id[i]))[start_idx[i]:]
                granted = None
                last_adm = None
                sources: list[str] = []
                for c in cands:                      # saturation skip: later candidate may have a slot
                    adm = admit(c.url, slots_reader=slots_reader, pool=pool, reserve=reserve)
                    last_adm = adm
                    sources.append(adm.source)
                    if adm.granted:
                        granted = (c, adm)
                        break
                if granted is None:
                    if sources and all(x != "live_slots" for x in sources):
                        # capacity is never a guess: fail, don't spin
                        res[i].status, res[i].error = "failed", "capacity_unavailable"
                    res[i].admission = last_adm.snapshot() if last_adm else None
                    continue                          # waits (queue, not skip)
                c, adm = granted
                r = res[i]
                r.status, r.role, r.admission = "running", c.role, adm.snapshot()
                r.queued_s = clock() - t0
                r.roles_tried.append(c.role)
                inflight += 1
                th = threading.Thread(target=worker, args=(i, start_idx[i], c, adm), daemon=True,
                                      name=f"dispatch-{i}")
                threads.append(th)
                th.start()
        if all(terminal(i) for i in order) and inflight == 0:
            break
        # --- wait for a completion (re-evaluate at most every poll_s otherwise)
        try:
            sid, idx, role, kind, text, err, wall = done_q.get(timeout=poll_s)
        except queue.Empty:
            continue
        inflight -= 1
        r = res[sid]
        r.wall_s += wall
        if kind == "ok":
            r.status, r.result = "done", text
        elif kind == "transport" and not r.retried and cancelled_reason is None \
                and len(list(candidates(by_id[sid]))) > idx + 1:
            r.retried, r.status = True, "pending"     # one retry on the next candidate role
            start_idx[sid] = idx + 1
        else:
            r.status, r.error = "failed", err or kind
            if cancelled_reason is not None and kind != "ok":
                r.error = f"{cancelled_reason}: {r.error}"
    for th in threads:                               # R2: nothing outlives the request
        th.join()
    return out

