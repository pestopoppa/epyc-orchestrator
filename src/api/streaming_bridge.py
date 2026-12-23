"""Shared helpers for bridging synchronous inference threads into async responses."""

from __future__ import annotations

import asyncio
import contextlib
import threading

import anyio

__all__ = ["ByteBoundedChannel", "ByteBudgetExceeded", "drain_thread_task"]


async def drain_thread_task(task: asyncio.Task, cancel_event: threading.Event) -> None:
    """Keep caller-owned state until a ``to_thread`` worker truly exits.

    Repeated cancellation sets ``cancel_event`` and is re-raised only after the
    worker has finished.
    """
    drain = asyncio.ensure_future(asyncio.gather(task, return_exceptions=True))
    interrupted = False
    with anyio.CancelScope(shield=True):
        while not drain.done():
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError:
                interrupted = True
                cancel_event.set()
    if interrupted:
        raise asyncio.CancelledError


class ByteBudgetExceeded(Exception):
    """Cumulative encoded bytes admitted for one stream passed the hard cap."""


class ByteBoundedChannel:
    """Thread-producer / asyncio-consumer queue bounded by encoded bytes.

    ``put`` blocks the producer thread while buffered bytes exceed ``max_buffered``
    (slow consumer) and wakes on ``cancel_event`` so an aborted connection can
    never park a worker (and its upstream reservation) forever. ``max_total`` is a
    cumulative admission cap. Control items (``size`` 0) are never blocked.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, cancel_event: threading.Event, *,
                 max_buffered: int = 1 << 20, max_total: int | None = None) -> None:
        self._loop = loop
        self._cancel = cancel_event
        self._max_buffered = max_buffered
        self._max_total = max_total
        self._cv = threading.Condition()
        self._items: list[tuple[str, object, int]] = []
        self._buffered = 0
        self._total = 0
        self._closed = False
        self._wake = asyncio.Event()

    @property
    def buffered(self) -> int:
        return self._buffered

    @property
    def total(self) -> int:
        return self._total

    def put(self, kind: str, payload: object, size: int = 0, poll_s: float = 0.05) -> bool:
        """Producer side. Returns False when dropped (cancelled/closed)."""
        with self._cv:
            while size and self._buffered >= self._max_buffered:
                if self._cancel.is_set() or self._closed:
                    return False
                self._cv.wait(poll_s)
            if self._closed or (self._cancel.is_set() and size):
                return False
            if size and self._max_total is not None and self._total + size > self._max_total:
                self._cancel.set()
                raise ByteBudgetExceeded(f"{self._total + size} > {self._max_total}")
            self._items.append((kind, payload, size))
            self._buffered += size
            self._total += size
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._wake.set)
        return True

    async def get(self) -> tuple[str, object]:
        while True:
            with self._cv:
                if self._items:
                    kind, payload, size = self._items.pop(0)
                    self._buffered -= size
                    self._cv.notify_all()
                    return kind, payload
                self._wake.clear()
            await self._wake.wait()

    def close(self) -> None:
        """Consumer gone: drop buffered bytes and release any blocked producer."""
        with self._cv:
            self._closed = True
            self._items.clear()
            self._buffered = 0
            self._cv.notify_all()
