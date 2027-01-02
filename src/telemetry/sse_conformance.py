"""Offline acceptance checks for recorded SSE and loopback rollback drills."""

from __future__ import annotations

import asyncio
import re
import sqlite3
import subprocess
import sys
from bisect import bisect_left
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from src.telemetry.wal_sink import WalTelemetrySink

_LINE_END = re.compile(rb"\r\n|\r|\n")


class ConformanceError(AssertionError):
    """An offline acceptance gate failed."""


@dataclass(frozen=True)
class SSERecording:
    """Wire fragments paired with elapsed nanoseconds since request start."""

    fragments: tuple[tuple[int, bytes], ...]

    @property
    def body(self) -> bytes:
        return b"".join(fragment for _, fragment in self.fragments)

    def _events(self, is_token: Callable[[bytes], bool]) -> tuple[list[bytes], int]:
        ends = []
        size = 0
        previous = -1
        for elapsed, fragment in self.fragments:
            if elapsed < 0 or elapsed < previous:
                raise ConformanceError("SSE fragment times must be nonnegative and ordered")
            previous = elapsed
            size += len(fragment)
            ends.append(size)

        body = self.body
        frame_start = line_start = 0
        data = []
        frames = []
        ttft = None
        for match in _LINE_END.finditer(body):
            line = body[line_start : match.start()]
            if line_start == 0:
                line = line.removeprefix(b"\xef\xbb\xbf")
            line_start = match.end()
            if line:
                field, _, value = line.partition(b":")
                if field == b"data":
                    data.append(value.removeprefix(b" "))
                continue

            frames.append(body[frame_start:line_start])
            if ttft is None and data and is_token(b"\n".join(data)):
                ttft = self.fragments[bisect_left(ends, line_start)][0]
            frame_start = line_start
            data.clear()

        if frame_start != len(body):
            raise ConformanceError("SSE stream ended with an incomplete frame")
        if ttft is None:
            raise ConformanceError("SSE stream contained no token event")
        return frames, ttft


@dataclass(frozen=True)
class TTFTParity:
    direct_p95_ns: int
    proxy_p95_ns: int


def verify_sse(
    corpus: Mapping[str, tuple[SSERecording, SSERecording]],
    *,
    is_token: Callable[[bytes], bool],
) -> TTFTParity:
    """Compare direct and proxy frames per request, then gate nearest-rank p95 TTFT."""
    if not corpus:
        raise ConformanceError("SSE corpus is empty")
    direct_times = []
    proxy_times = []
    for name, (direct, proxy) in corpus.items():
        try:
            direct_frames, direct_ttft = direct._events(is_token)
            proxy_frames, proxy_ttft = proxy._events(is_token)
            if direct_frames != proxy_frames:
                raise ConformanceError("SSE frame payloads or ordering differ")
        except ConformanceError as exc:
            raise ConformanceError(f"{name}: {exc}") from exc
        direct_times.append(direct_ttft)
        proxy_times.append(proxy_ttft)

    rank = len(corpus) - len(corpus) // 20 - 1
    direct_p95 = sorted(direct_times)[rank]
    proxy_p95 = sorted(proxy_times)[rank]
    if proxy_p95 * 100 > direct_p95 * 102:
        raise ConformanceError(f"p95 TTFT exceeds 2% budget ({direct_p95} -> {proxy_p95} ns)")
    return TTFTParity(direct_p95, proxy_p95)


async def verify_disconnect(
    connect: Callable[[], AbstractAsyncContextManager[AsyncIterator[bytes]]],
    upstream_cancelled: asyncio.Event,
    *,
    timeout_s: float = 2,
) -> None:
    """Read from a live fixture stream, close the client, and await upstream cancellation."""
    try:
        async with asyncio.timeout(timeout_s):
            async with connect() as stream:
                if not await anext(stream, b""):
                    raise ConformanceError("SSE stream ended before the disconnect drill")
                if upstream_cancelled.is_set():
                    raise ConformanceError("upstream cancelled before the client disconnected")
            await upstream_cancelled.wait()
    except TimeoutError as exc:
        raise ConformanceError(
            "disconnect drill timed out awaiting stream or upstream cancellation"
        ) from exc


def verify_flag_off(expected: bytes, flag_off: bytes) -> None:
    """Require byte identity against a known-good recording."""
    if flag_off != expected:
        raise ConformanceError("flag-off output differs from baseline bytes")


async def verify_rollback(
    *,
    active_target: Callable[[], str],
    activate_direct: Callable[[], None],
    replay: Callable[[], Awaitable[SSERecording]],
    proxy_target: str,
    direct_uvicorn_target: str,
    direct: SSERecording,
) -> None:
    """Switch an offline fixture from proxy to direct Uvicorn and replay its stream."""
    if proxy_target == direct_uvicorn_target or active_target() != proxy_target:
        raise ConformanceError("rollback drill did not start on the proxy target")
    activate_direct()
    if active_target() != direct_uvicorn_target:
        raise ConformanceError("rollback did not restore the direct Uvicorn target")
    if not direct.body or (await replay()).body != direct.body:
        raise ConformanceError("rollback replay differs from the direct Uvicorn recording")


def verify_wal_recovery(scratch_dir: Path) -> None:
    """Abruptly exit a fixture writer, then verify committed events and retention."""
    writer = """
import os
import sys
import time
from src.telemetry.wal_sink import WalTelemetrySink

sink = WalTelemetrySink(sys.argv[1], enabled=True)
sink.emit("expired", {"seq": 0}, ts=time.time() - 7200)
sink.emit("recent", {"seq": 1})
if not sink.flush(5) or sink.stats()["written"] != 2:
    os._exit(1)
os._exit(0)
"""
    with TemporaryDirectory(dir=scratch_dir) as directory:
        db_path = Path(directory) / "telemetry.db"
        wal_path = db_path.with_suffix(".db-wal")
        subprocess.run([sys.executable, "-c", writer, str(db_path)], check=True, timeout=10)
        if not wal_path.is_file() or wal_path.stat().st_size == 0:
            raise ConformanceError("abrupt writer exit left no WAL frames to recover")

        # Keep a connection open so closing the last connection cannot mask a missed
        # TRUNCATE checkpoint in the retention reaper.
        with closing(sqlite3.connect(db_path)) as conn:
            query = "SELECT kind, json_extract(payload, '$.seq') FROM events ORDER BY id"
            if conn.execute(query).fetchall() != [("expired", 0), ("recent", 1)]:
                raise ConformanceError("WAL recovery lost or reordered committed events")
            sink = WalTelemetrySink(db_path, enabled=True)
            try:
                if sink.reap_older_than(3600) != 1:
                    raise ConformanceError("WAL reaper did not remove exactly one expired event")
                if conn.execute(query).fetchall() != [("recent", 1)]:
                    raise ConformanceError("WAL reaper changed retained events")
                if wal_path.stat().st_size:
                    raise ConformanceError("WAL checkpoint did not truncate the log")
            finally:
                sink.close()
