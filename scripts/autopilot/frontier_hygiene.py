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

import logging
from typing import Any

from src.autopilot_core.frontier_hygiene import (  # noqa: F401  (re-exported)
    _AM_RANK,
    _parse_ts,
    ANTI_MEM_SINCE_ENV,
    DEFAULT_ANTI_MEM_SINCE_TS,
    NON_FRONTIER_ACTIONS,
    ROTATING_EVAL_TIERS,
    PARETO_STATUS_OBSERVATIONAL,
    PARETO_STATUS_PRIOR_COHORT,
    anti_mem_since_ts,
    cohort_key,
    cohort_order,
    default_core_rotation_period,
    entry_action_type,
    is_observational_entry,
    is_rotating_tier,
    stamp_entry_cohort,
)

log = logging.getLogger(__name__)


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
