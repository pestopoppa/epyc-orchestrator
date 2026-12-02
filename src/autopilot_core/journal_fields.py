"""Canonical journal field helpers: timestamp, trial-id and float coercion."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Any


def parse_ts(value: Any) -> float | None:
    """Parse a journal timestamp (epoch, datetime/date, ISO string) to Unix seconds.

    Naive datetimes/strings are treated as UTC. Numeric strings are NOT parsed as
    epochs (journal strings are ISO-8601). Returns ``None`` for anything invalid.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    try:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return value.timestamp()
        if isinstance(value, date):
            return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).timestamp()
        if not isinstance(value, str):
            return None
        raw = value.strip()
        if not raw:
            return None
        if raw[-1] in ("Z", "z"):
            raw = f"{raw[:-1]}+00:00"
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def trial_id_of(row: Mapping[str, Any]) -> int | None:
    """Safe ``int(row["trial_id"])``; ``None`` if absent, bool or not int-coercible."""
    value = row.get("trial_id")
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def as_float(value: Any, default: float = 0.0) -> float:
    """Safe finite float conversion; bool/NaN/inf/garbage yield ``default``."""
    if isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default
