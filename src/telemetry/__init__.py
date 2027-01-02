"""Non-blocking WAL telemetry and offline SSE conformance checks."""

from __future__ import annotations

from src.telemetry.sse_conformance import (
    ConformanceError,
    SSERecording,
    TTFTParity,
    verify_disconnect,
    verify_flag_off,
    verify_rollback,
    verify_sse,
    verify_wal_recovery,
)
from src.telemetry.wal_sink import (
    WalTelemetrySink,
    emit_if_enabled,
    get_wal_sink,
    reap_older_than,
    wal_telemetry_enabled,
)

__all__ = [
    "ConformanceError",
    "SSERecording",
    "TTFTParity",
    "WalTelemetrySink",
    "emit_if_enabled",
    "get_wal_sink",
    "reap_older_than",
    "verify_disconnect",
    "verify_flag_off",
    "verify_rollback",
    "verify_sse",
    "verify_wal_recovery",
    "wal_telemetry_enabled",
]
