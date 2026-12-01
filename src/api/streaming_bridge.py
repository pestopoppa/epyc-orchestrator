"""Shared helpers for bridging synchronous inference threads into async responses."""

from __future__ import annotations

import asyncio
import threading

import anyio

__all__ = ["drain_thread_task"]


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
