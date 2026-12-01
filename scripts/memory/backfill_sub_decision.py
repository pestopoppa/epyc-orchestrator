#!/usr/bin/env python3
"""Backfill the `sub_decision` column on legacy episodic memories (intake-548).

Adds an orchestration sub-decision label to memories that pre-date the schema
migration. The column is added by `EpisodicStore._init_db` if missing, so this
script walks rows where `sub_decision IS NULL` and applies a conservative
heuristic based on `action` + `action_type` substrings.

The polarity is the OPPOSITE of `backfill_assigned_role.py`: a NULL row is the
expected state for most events ("this event is not a sub-decision"), so the
heuristic deliberately leaves rows unlabelled rather than guessing. We only
write a label when the row's action / action_type strongly implies one of the
five sub-decisions.

Heuristic (specific evidence → label, fallthrough → NULL stays NULL):
- `delegate` / `subagent_spawn` / `child_kani_spawn` substrings → DELEGATE
  (covers the moment a parent decides who to delegate to + what)
- `spawn` / `escalation` action_type with no `delegate` substring → SPAWN
  (covers the moment a parent decides to involve a child at all)
- `aggregate` / `merge_results` / `consolidate` / `wait_complete` / `child_return`
  → AGGREGATE
- `terminate` / `final` / `stop_iteration` / `repl_done` → STOP
- `tool_response` / `inter_agent_msg` / `delegate_message` / `communicate`
  → COMMUNICATE
- Otherwise → leave NULL

Usage:
    python scripts/memory/backfill_sub_decision.py --db /path/to/episodic.db [--dry-run]

Idempotent: only writes to rows where `sub_decision IS NULL`. Re-runs are no-ops.

Per `feedback_minimum_imports`: stdlib + local module only, no third-party.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.classifiers.subdecision_taxonomy import (  # noqa: E402
    AGGREGATE_TOKENS,
    COMMUNICATE_TOKENS,
    DELEGATE_TOKENS,
    ESCALATION_ACTION_TYPE,
    SPAWN_TOKENS,
    STOP_TOKENS,
    OrchestrationSubDecision,
    classify_sub_decision,
)

__all__ = [
    "AGGREGATE_TOKENS",
    "COMMUNICATE_TOKENS",
    "DELEGATE_TOKENS",
    "ESCALATION_ACTION_TYPE",
    "SPAWN_TOKENS",
    "STOP_TOKENS",
    "OrchestrationSubDecision",
    "backfill",
    "classify_sub_decision",
    "main",
]


def backfill(db_path: Path, dry_run: bool) -> dict[str, int]:
    """Backfill sub_decision on rows where it is NULL.

    Returns a counts dict with one key per sub-decision plus "scanned",
    "labelled" (rows we'll write to), "skipped" (rows that stay NULL), and
    "updated" (rows actually written to disk; equals "labelled" unless
    dry_run).
    """
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
        if "sub_decision" not in cols:
            raise RuntimeError(
                "sub_decision column missing — initialise EpisodicStore once "
                "first to trigger the schema migration in _init_db()."
            )

        rows = conn.execute(
            "SELECT id, action, action_type FROM memories "
            "WHERE sub_decision IS NULL"
        ).fetchall()

        counts = {
            "scanned": len(rows),
            "spawn": 0,
            "delegate": 0,
            "communicate": 0,
            "aggregate": 0,
            "stop": 0,
            "skipped": 0,
            "labelled": 0,
            "updated": 0,
        }

        if not rows:
            return counts

        updates: list[tuple[str, str]] = []
        for memory_id, action, action_type in rows:
            label = classify_sub_decision(action, action_type)
            if label is None:
                counts["skipped"] += 1
                continue
            counts[label] += 1
            counts["labelled"] += 1
            updates.append((label, memory_id))

        if dry_run or not updates:
            return counts

        conn.executemany(
            "UPDATE memories SET sub_decision = ? WHERE id = ? AND sub_decision IS NULL",
            updates,
        )
        conn.commit()
        counts["updated"] = len(updates)
        return counts
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--db",
        type=Path,
        required=True,
        help="Path to the episodic SQLite database.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print counts without writing.",
    )
    args = parser.parse_args()

    try:
        counts = backfill(args.db, args.dry_run)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    mode = "[dry-run] would update" if args.dry_run else "updated"
    print(f"Scanned: {counts['scanned']} rows with NULL sub_decision")
    print(f"  SPAWN:       {counts['spawn']}")
    print(f"  DELEGATE:    {counts['delegate']}")
    print(f"  COMMUNICATE: {counts['communicate']}")
    print(f"  AGGREGATE:   {counts['aggregate']}")
    print(f"  STOP:        {counts['stop']}")
    print(f"  (skipped, left NULL): {counts['skipped']}")
    written = counts["updated"] if not args.dry_run else counts["labelled"]
    print(f"{mode}: {written} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
