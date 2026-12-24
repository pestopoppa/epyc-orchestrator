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

Pure SSOT (no scripts/ imports): works on duck-typed entries AND plain dicts.
"""

from __future__ import annotations

import json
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


def _get(entry: Any, name: str, default: Any = None) -> Any:
    if isinstance(entry, dict):
        return entry.get(name, default)
    return getattr(entry, name, default)


def _set(entry: Any, name: str, value: Any) -> None:
    if isinstance(entry, dict):
        entry[name] = value
    else:
        setattr(entry, name, value)


def default_core_rotation_period() -> int:
    """``AUTOPILOT_EVAL_CORE_ROTATION_TRIALS`` (default 20), mirroring eval_tower."""
    try:
        return max(1, int(os.environ.get("AUTOPILOT_EVAL_CORE_ROTATION_TRIALS", "20")))
    except (TypeError, ValueError):
        return 20


def entry_action_type(entry: Any) -> str:
    """Action type from ``config_snapshot['type']`` or the JSON action in ``reasoning``."""
    snapshot = _get(entry, "config_snapshot")
    if isinstance(snapshot, dict) and snapshot.get("type"):
        return str(snapshot["type"])
    reasoning = _get(entry, "reasoning", "") or ""
    if isinstance(reasoning, str) and reasoning.lstrip().startswith("{"):
        try:
            parsed = json.loads(reasoning)
        except (TypeError, ValueError):
            return ""
        if isinstance(parsed, dict) and parsed.get("type"):
            return str(parsed["type"])
    return ""


ROTATING_EVAL_TIERS: frozenset[int] = frozenset({1})
# deep_eval is a replayable fixed-pool measurement on T2/T3/T4 (frontier-eligible there).
FIXED_POOL_DEEP_EVAL_ACTIONS: frozenset[str] = frozenset({"deep_eval"})


def is_fixed_pool_tier(tier: Any) -> bool:
    """Known non-rotating tier >= 2 (T2/T3/T4). Unknown/0/1 -> False."""
    if tier is None:
        return False
    try:
        return int(tier) >= 2 and int(tier) not in ROTATING_EVAL_TIERS
    except (TypeError, ValueError):
        return False


def is_observational_entry(entry: Any) -> bool:
    """Passive/non-replayable actions never enter or dominate the frontier.

    ``deep_eval`` on fixed-pool tiers (T2/T3/T4) is a comparable measurement, so it is
    frontier-eligible there; on rotating/unknown tiers it stays observational (Wave Q.1).
    Always re-derived from action+tier, never from a stored ``pareto_status``.
    """
    action = entry_action_type(entry)
    if action not in NON_FRONTIER_ACTIONS:
        return False
    tier = _get(entry, "eval_tier")
    if tier is None:
        tier = _get(entry, "tier")
    if action in FIXED_POOL_DEEP_EVAL_ACTIONS and is_fixed_pool_tier(tier):
        return False
    return True


def is_rotating_tier(tier: Any) -> bool:
    """Only T1 rotates its question sample; T2/T3 are fixed pools. Unknown tier -> legacy True."""
    if tier is None:
        return True
    try:
        return int(tier) in ROTATING_EVAL_TIERS
    except (TypeError, ValueError):
        return True


def cohort_key(entry: Any) -> tuple[int | None, bool | None]:
    rotating = is_rotating_tier(_get(entry, "eval_tier"))
    return (
        _get(entry, "core_rotation_index") if rotating else None,
        _get(entry, "eval_anti_memorization"),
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
    if (
        _get(entry, "core_rotation_index") is None
        and rotation_period
        and is_rotating_tier(_get(entry, "eval_tier"))
    ):
        try:
            _set(entry, "core_rotation_index", max(0, int(_get(entry, "trial_id"))) // int(rotation_period))
        except (TypeError, ValueError):
            pass
    if _get(entry, "eval_anti_memorization") is None and anti_mem_since is not None:
        ts = _parse_ts(_get(entry, "timestamp", ""))
        if ts is not None:
            _set(entry, "eval_anti_memorization", ts >= anti_mem_since)
