"""Wave Q.1 — Pareto frontier hygiene: passive-action exclusion + rotation-cohort dominance.

Root cause (E23 Waves 4-15): T1540 (``seed_batch``, a passive non-replayable measurement)
was measured on the easy core rotation 77 before Wave N anti-memorization and kept holding
the T1 frontier, so genuine wins on the harder rotation 78+ (T1605 q=1.714, T1607 q=1.680)
were marked ``dominated`` and reverted. Quality is only comparable within one question
instrument, so:

* entries whose action is in :data:`NON_FRONTIER_ACTIONS` are *observational*: kept in
  ``all_entries`` (journal history is never touched) but never enter or dominate a frontier;
* dominance is scoped to a cohort ``(tier, core_rotation_index, eval_anti_memorization)``.
  Each tier's active frontier holds only its newest cohort; older cohorts become
  ``prior_cohort`` soft priors instead of blocking admissions. Entries with both fields
  unset share the legacy ``(None, None)`` cohort, so the old behaviour is unchanged.

Only duck-typed entry/archive access here, so ``pareto_archive`` can import this module
without a cycle.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

NON_FRONTIER_ACTIONS: frozenset[str] = frozenset(
    {
        "seed_batch",
        "deep_eval",
        "distill_knowledge",
        "distill_skillbank",
        "train_routing_models",
        "reset_memories",
        "rollback",
    }
)
PARETO_STATUS_OBSERVATIONAL = "observational"
PARETO_STATUS_PRIOR_COHORT = "prior_cohort"

# Wave N (f56c6d3c, 2026-12-14T20:08:56Z) added the X-Eval-Anti-Memorization header. Rows
# carry no explicit flag, so the regime is dated by the entry timestamp unless stamped.
ANTI_MEM_SINCE_ENV = "AUTOPILOT_ANTI_MEM_SINCE_TS"
DEFAULT_ANTI_MEM_SINCE_TS = "2026-12-14T20:08:56+00:00"

_AM_RANK = {None: -1, False: 0, True: 1}

log = logging.getLogger(__name__)


def _parse_ts(value: Any) -> float | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def anti_mem_since_ts() -> float | None:
    return _parse_ts(os.environ.get(ANTI_MEM_SINCE_ENV) or DEFAULT_ANTI_MEM_SINCE_TS)


def entry_action_type(entry: Any) -> str:
    """Action type from ``config_snapshot['type']`` or the JSON action in ``reasoning``."""
    snapshot = getattr(entry, "config_snapshot", None)
    if isinstance(snapshot, dict) and snapshot.get("type"):
        return str(snapshot["type"])
    reasoning = getattr(entry, "reasoning", "") or ""
    if isinstance(reasoning, str) and reasoning.lstrip().startswith("{"):
        try:
            parsed = json.loads(reasoning)
        except (TypeError, ValueError):
            return ""
        if isinstance(parsed, dict) and parsed.get("type"):
            return str(parsed["type"])
    return ""


def is_observational_entry(entry: Any) -> bool:
    """Passive/non-replayable actions never enter or dominate the frontier."""
    return entry_action_type(entry) in NON_FRONTIER_ACTIONS


def cohort_key(entry: Any) -> tuple[int | None, bool | None]:
    return (
        getattr(entry, "core_rotation_index", None),
        getattr(entry, "eval_anti_memorization", None),
    )


def cohort_order(key: tuple[int | None, bool | None]) -> tuple[int, int]:
    rotation, anti_mem = key
    return (-1 if rotation is None else int(rotation), _AM_RANK.get(anti_mem, -1))


def stamp_entry_cohort(
    entry: Any,
    *,
    rotation_period: int | None,
    anti_mem_since: float | None,
) -> None:
    """Fill unset cohort fields from trial_id / timestamp. Explicit values are kept."""
    if getattr(entry, "core_rotation_index", None) is None and rotation_period:
        try:
            entry.core_rotation_index = max(0, int(entry.trial_id)) // int(rotation_period)
        except (TypeError, ValueError):
            pass
    if getattr(entry, "eval_anti_memorization", None) is None and anti_mem_since is not None:
        ts = _parse_ts(getattr(entry, "timestamp", ""))
        if ts is not None:
            entry.eval_anti_memorization = ts >= anti_mem_since


def configure_cohort_policy(
    archive: Any,
    *,
    rotation_period: int | None,
    current_rotation: int | None = None,
    anti_mem_since: float | None = None,
) -> None:
    """Install the stamping policy + rotation floor on a (mutable) archive instance."""
    archive._cohort_rotation_period = int(rotation_period) if rotation_period else None
    archive._cohort_anti_mem_since = anti_mem_since
    archive._cohort_rotation_floor = None if current_rotation is None else int(current_rotation)


def prune_stale_frontier_entries(
    archive: Any,
    *,
    trial_counter: int | None = None,
    current_rotation: int | None = None,
    rotation_period: int | None = None,
    anti_mem_since: float | None = None,
) -> dict[str, Any]:
    """Idempotent startup cleanup: demote passive and prior-cohort entries off the frontier.

    Stamps cohort fields on every archived entry, installs the rotation floor, and rebuilds
    the per-tier frontiers. ``all_entries`` (and the journal) are never pruned — demoted
    entries stay available as historical priors. Returns a report of what was demoted.
    """
    if rotation_period is None:
        try:
            from eval_tower import EVAL_CORE_ROTATION_TRIALS as rotation_period
        except ImportError:  # pragma: no cover - package-style import
            from scripts.autopilot.eval_tower import EVAL_CORE_ROTATION_TRIALS as rotation_period
    if current_rotation is None and trial_counter is not None and rotation_period:
        current_rotation = max(0, int(trial_counter)) // int(rotation_period)
    if anti_mem_since is None:
        anti_mem_since = anti_mem_since_ts()
    configure_cohort_policy(
        archive,
        rotation_period=rotation_period,
        current_rotation=current_rotation,
        anti_mem_since=anti_mem_since,
    )
    archive._rebuild_frontier()
    on_frontier = {id(e) for t in archive.tiers() for e in archive.frontier(t)}
    observational: list[int] = []
    prior_cohort: list[int] = []
    for entry in archive._all_entries:
        if id(entry) in on_frontier:
            continue
        if is_observational_entry(entry):
            observational.append(entry.trial_id)
        elif archive.entry_pareto_role(entry) == PARETO_STATUS_PRIOR_COHORT:
            prior_cohort.append(entry.trial_id)
    frontier = {t: [e.trial_id for e in archive.frontier(t)] for t in archive.tiers()}
    log.info(
        "Wave Q.1 frontier hygiene: rotation=%s period=%s demoted observational=%d "
        "prior_cohort=%d (all_entries kept) frontier=%s",
        current_rotation, rotation_period, len(observational), len(prior_cohort), frontier,
    )
    return {
        "current_rotation": current_rotation,
        "rotation_period": rotation_period,
        "observational": observational,
        "prior_cohort": prior_cohort,
        "frontier": frontier,
    }
