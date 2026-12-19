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


def prune_stale_code_ref_rejections(state: dict[str, Any], current_code_ref: str | None) -> bool:
    """Drop rejections/invalid counts recorded under a different deployed code ref."""
    ref = str(current_code_ref or "").strip()
    if not ref:
        return False
    if state.get("invalid_signature_code_ref") == ref:
        return False
    cleared = bool(state.get("critic_rejected_signatures") or state.get("invalid_signature_counts"))
    if state.get("critic_rejected_signatures"):
        state["critic_rejected_signatures"] = {}
    if state.get("invalid_signature_counts"):
        state["invalid_signature_counts"] = {}
    state["invalid_signature_code_ref"] = ref
    if cleared:
        log.warning("Code-ref prune: cleared critic rejections/invalid counts for code_ref=%s", ref)
    return True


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


_STALE_PARSER_REASONS = (
    "The parsed rationale is empty",
    "Parsed rationale loses the falsifier",
    "The parsed rationale loses the falsifier",
    "The supplied feature-flag section is truncated",
)


def is_stale_parser_rejection(record: Any) -> bool:
    """Identify rejection records caused by the retired planner parsing bugs."""
    if not isinstance(record, dict):
        return False
    reason = str(record.get("reason", ""))
    if any(marker in reason for marker in _STALE_PARSER_REASONS):
        return True
    action = record.get("action")
    return (
        isinstance(action, dict)
        and action.get("type") == "consult_gate_probe"
        and isinstance(action.get("turns"), dict)
    )


def has_structural_flag(record: Any, flag: str) -> bool:
    """Match a named flag in a structural experiment rejection."""
    if not isinstance(record, dict):
        return False
    action = record.get("action")
    if not isinstance(action, dict) or action.get("type") != "structural_experiment":
        return False
    flags = action.get("flags")
    return isinstance(flags, dict) and flag in flags


def pruned_rejections(
    state: dict[str, Any], *, stale_parser: bool = False, flags: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return a new state with only explicitly selected rejections removed."""
    rejected = state.get("critic_rejected_signatures")
    if not isinstance(rejected, dict):
        return state.copy()
    return {
        **state,
        "critic_rejected_signatures": {
            key: record
            for key, record in rejected.items()
            if not (stale_parser and is_stale_parser_rejection(record))
            and not any(has_structural_flag(record, flag) for flag in flags)
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Preview selected removals, or atomically write them with --apply."""
    import argparse
    import json
    from pathlib import Path

    if __package__:
        from scripts.autopilot.durable_io import atomic_write_json
    else:
        from durable_io import atomic_write_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("state", type=Path, help="Path to autopilot state JSON")
    parser.add_argument("--apply", action="store_true", help="Write changes atomically")
    parser.add_argument("--prune-stale-parser-rejections", action="store_true")
    parser.add_argument("--prune-flag", action="append", default=[], metavar="FLAG")
    args = parser.parse_args(argv)
    state = json.loads(args.state.read_text())
    updated = pruned_rejections(
        state, stale_parser=args.prune_stale_parser_rejections, flags=tuple(args.prune_flag)
    )
    before = state.get("critic_rejected_signatures", {})
    after = updated.get("critic_rejected_signatures", {})
    removed = sorted(set(before) - set(after)) if isinstance(before, dict) else []
    print(json.dumps({"mode": "apply" if args.apply else "dry-run", "removed": removed}))
    if args.apply and removed:
        atomic_write_json(args.state, updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
