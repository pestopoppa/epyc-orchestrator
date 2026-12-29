"""Non-blocking SQLite WAL telemetry sink (INF-THIN-HOTPROXY-WAL-TELEMETRY-1)."""

from __future__ import annotations

from src.telemetry.wal_sink import WalTelemetrySink, wal_telemetry_enabled

__all__ = ["WalTelemetrySink", "wal_telemetry_enabled"]
