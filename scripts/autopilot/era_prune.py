"""Era-scoped pruning of stale critic rejections."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)


def record_ts_epoch(record: Any) -> float | None:
    if not isinstance(record, dict):
        return None
    for key in ("recorded_at", "timestamp", "ts"):
        val = record.get(key)
        if val is None:
            continue
        if isinstance(val, (int, float)):
            return float(val)
        try:
            dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def prune_stale_era_rejections(state: dict[str, Any]) -> bool:
    """Drop pre-era critic rejections / invalid counts. Idempotent; True if state changed."""
    try:
        epoch = float(state.get("pareto_epoch_ts") or 0.0)
    except (TypeError, ValueError):
        return False
    if epoch <= 0.0:
        return False
    changed = False
    rejected = state.get("critic_rejected_signatures")
    if isinstance(rejected, dict):
        stale = [
            sig
            for sig, rec in rejected.items()
            if (ts := record_ts_epoch(rec)) is None or ts < epoch
        ]
        # Untimestamped legacy entries are pre-era by construction (recorded_at is always set).
        for sig in stale:
            rejected.pop(sig, None)
        changed = bool(stale)
    if state.get("invalid_signature_epoch_ts") != epoch:
        if state.get("invalid_signature_counts"):
            state["invalid_signature_counts"] = {}
        state["invalid_signature_epoch_ts"] = epoch
        changed = True
    if changed:
        log.warning("Era prune: cleared stale pre-epoch critic rejections/invalid counts")
    return changed


def deterministic_block_substitute(
    memory_count: int | None,
    threshold: int,
    numeric_finder: Any,
    seed_fallback: dict[str, Any],
) -> dict[str, Any]:
    """numeric_trial substitute when memory is large and a surface exists, else seed_batch."""
    if memory_count is not None and memory_count >= threshold:
        try:
            forced = numeric_finder()
        except Exception:  # noqa: BLE001 - keep the legacy substitute
            forced = None
        if forced is not None:
            return forced
    return seed_fallback
