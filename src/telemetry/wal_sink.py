"""Non-blocking SQLite-WAL structured telemetry sink (INF-THIN-HOTPROXY-WAL-TELEMETRY-1 Phase 1)."""

from __future__ import annotations

import atexit
import json
import math
import os
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

_FLAG = "ORCHESTRATOR_FEATURE_WAL_TELEMETRY"


def wal_telemetry_enabled() -> bool:
    value = os.environ.get(_FLAG)
    return value not in (None, "0") and value.strip().lower() in ("1", "true", "yes")


class WalTelemetrySink:
    def __init__(
        self,
        db_path: str | Path | None,
        max_queue: int = 10000,
        batch_size: int = 500,
        flush_interval_ms: float = 50,
        busy_timeout_ms: int = 250,
        enabled: bool | None = None,
    ) -> None:
        self.db_path = str(db_path) if db_path is not None else None
        self.enabled = wal_telemetry_enabled() if enabled is None else bool(enabled)
        self.batch_size = batch_size
        self.flush_interval = flush_interval_ms / 1000.0
        self.busy_timeout_ms = busy_timeout_ms
        self._q: deque = deque()
        self._max = max_queue
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._stop = False
        self._written = 0
        self._dropped = 0
        self._last_error: str | None = None
        self._thread: threading.Thread | None = None
        self._worker = os.getpid()
        if self.enabled:
            if self.db_path is not None:
                self._connect().close()
            self._thread = threading.Thread(target=self._run, name="wal-telemetry", daemon=True)
            self._thread.start()

    def _connect(self) -> sqlite3.Connection:
        db_path = self.db_path
        if db_path is None:
            from src.config import get_config

            log_dir = get_config().paths.log_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = db_path = str(log_dir / "telemetry.db")
        c = sqlite3.connect(db_path, timeout=self.busy_timeout_ms / 1000.0)
        c.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)}")
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute(
            "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " ts REAL NOT NULL, kind TEXT NOT NULL, worker INT NOT NULL, payload TEXT NOT NULL)"
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events(kind, ts)")
        c.commit()
        return c

    def emit(self, kind: str, payload: dict, ts: float | None = None) -> None:
        if not self.enabled or self._stop:
            return
        item = (time.time() if ts is None else ts, kind, payload)
        with self._lock:
            if len(self._q) >= self._max:
                self._q.popleft()
                self._dropped += 1
            self._q.append(item)
            self._idle.clear()
        self._wake.set()

    def _run(self) -> None:
        conn = None
        while True:
            self._wake.wait(self.flush_interval)
            self._wake.clear()
            with self._lock:
                n = min(len(self._q), self.batch_size)
                batch = [self._q.popleft() for _ in range(n)]
            if batch:
                try:
                    if conn is None:
                        conn = self._connect()
                    conn.executemany(
                        "INSERT INTO events(ts,kind,worker,payload) VALUES(?,?,?,?)",
                        [(t, k, self._worker, json.dumps(p, default=str)) for t, k, p in batch],
                    )
                    conn.commit()
                    self._written += len(batch)
                except Exception as e:  # noqa: BLE001
                    self._last_error = repr(e)
                    self._dropped += len(batch)
                    try:
                        if conn:
                            conn.rollback()
                    except Exception:  # noqa: BLE001
                        conn = None
            with self._lock:
                if not self._q:
                    self._idle.set()
                    if self._stop:
                        break
                else:
                    self._wake.set()
        if conn:
            conn.close()

    def flush(self, timeout: float = 2.0) -> bool:
        if not self.enabled:
            return True
        self._wake.set()
        return self._idle.wait(timeout)

    def close(self, timeout: float = 2.0) -> None:
        if not self.enabled or self._thread is None:
            return
        self.flush(timeout)
        self._stop = True
        self._wake.set()
        self._thread.join(timeout)
        self._thread = None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            queued = len(self._q)
        return {
            "queued": queued,
            "written": self._written,
            "dropped": self._dropped,
            "last_error": self._last_error,
            "enabled": self.enabled,
        }

    def prune_older_than(self, days: float) -> int:
        return self.reap_older_than(days * 86400)

    def reap_older_than(self, max_age_s: float) -> int:
        """Delete expired persisted events and truncate the WAL when readers permit."""
        if not self.enabled:
            return 0
        if not math.isfinite(max_age_s) or max_age_s < 0:
            raise ValueError("max_age_s must be finite and nonnegative")
        c = self._connect()
        try:
            n = c.execute("DELETE FROM events WHERE ts < ?", (time.time() - max_age_s,)).rowcount
            c.commit()
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            return n
        finally:
            c.close()


_sink: WalTelemetrySink | None = None
_sink_lock = threading.Lock()


def get_wal_sink() -> WalTelemetrySink | None:
    """Return this process's sink when enabled, creating its writer on first use."""
    global _sink
    if not wal_telemetry_enabled():
        return None
    if _sink is None:
        with _sink_lock:
            if _sink is None:
                # The writer resolves the path and opens SQLite on its first batch.
                _sink = WalTelemetrySink(None, enabled=True)
    return _sink


def emit_if_enabled(kind: str, payload: dict[str, Any]) -> None:
    """Queue an event without performing any SQLite or filesystem I/O here."""
    try:
        sink = get_wal_sink()
    except RuntimeError:
        # A writer thread may be unavailable. Keep the primary recorder working.
        return
    if sink is not None:
        sink.emit(kind, payload)


def reap_older_than(max_age_s: float) -> int:
    """Run retention on the configured sink from a maintenance task."""
    sink = get_wal_sink()
    return 0 if sink is None else sink.reap_older_than(max_age_s)


def _reset_after_fork() -> None:
    global _sink, _sink_lock
    _sink = None
    _sink_lock = threading.Lock()


@atexit.register
def _close_process_sink() -> None:
    if _sink is not None:
        _sink.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)
