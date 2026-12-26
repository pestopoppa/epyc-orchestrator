"""Reconstruct Pareto archive state from append-only autopilot journal rows."""

from __future__ import annotations

import copy
from typing import Any, Iterable, Sequence

from src.autopilot_core.action_identity import representative_cluster_key
from src.autopilot_core.frontier_hygiene import (
    PARETO_STATUS_OBSERVATIONAL,
    PARETO_STATUS_PRIOR_COHORT,
    cohort_key,
    cohort_order,
    default_core_rotation_period,
    is_observational_entry,
    is_rotating_tier,
    stamp_entry_cohort,
)
from src.autopilot_core.journal_fields import parse_ts, trial_id_of
from src.autopilot_core.learning_exclusions import row_is_representative_member
from src.autopilot_core.pareto_math import dominates, hypervolume, median_objectives
from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    LEGACY_OBJECTIVE_POLICY,
    MIN_FRONTIER_EVAL_TIER,
    OBJECTIVE_AXIS_RATE,
    RATE_3D_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICIES,
    TASK_RATE_OBJECTIVE_POLICY,
    legacy_objectives_from_row,
    objective_axis_index,
    objectives_match_axes,
    rate_3d_objectives_from_row,
    rate_objectives_from_row,
    reference_point_for_policy,
    spec_for,
    task_rate_objectives_from_row,
)


SUPERSESSION_EVENT_TYPE = "supersession"
ROLE_RESTART_BOUNDARY_EVENT_TYPE = "role_restart_boundary"
EXOGENOUS_ROLE_RESTART_EVENT_TYPE = "exogenous_role_restart"
ROLE_RESTART_BOUNDARY_EVENT_TYPES = (
    ROLE_RESTART_BOUNDARY_EVENT_TYPE,
    EXOGENOUS_ROLE_RESTART_EVENT_TYPE,
)


_trial_id_from_row = trial_id_of


def _is_supersession_event(row: dict[str, Any]) -> bool:
    return row.get("type") == SUPERSESSION_EVENT_TYPE and "trial_id" not in row


def _is_role_restart_boundary_event(row: dict[str, Any]) -> bool:
    return row.get("type") in ROLE_RESTART_BOUNDARY_EVENT_TYPES and "trial_id" not in row


def _trial_window_ts(row: dict[str, Any]) -> tuple[float | None, float | None]:
    eval_details = row.get("eval_details")
    if not isinstance(eval_details, dict):
        eval_details = {}
    nested_details = eval_details.get("details")
    if not isinstance(nested_details, dict):
        nested_details = {}
    config_snapshot = row.get("config_snapshot")
    if not isinstance(config_snapshot, dict):
        config_snapshot = {}

    t_end = (
        parse_journal_ts(row.get("finished_at"))
        or parse_journal_ts(eval_details.get("finished_at"))
        or parse_journal_ts(nested_details.get("finished_at"))
        or parse_journal_ts(row.get("timestamp"))
    )
    t_start = (
        parse_journal_ts(row.get("started_at"))
        or parse_journal_ts(eval_details.get("started_at"))
        or parse_journal_ts(nested_details.get("started_at"))
        or parse_journal_ts(config_snapshot.get("started_at"))
    )
    if t_start is None and t_end is not None:
        for container in (row, eval_details, nested_details):
            wall_raw = container.get("eval_wall_s")
            if isinstance(wall_raw, (int, float)) and not isinstance(wall_raw, bool) and wall_raw > 0:
                t_start = t_end - float(wall_raw)
                break
    if t_start is None:
        t_start = t_end
    if t_end is None:
        t_end = t_start
    return t_start, t_end


def _boundary_window_ts(event: dict[str, Any]) -> tuple[float | None, float | None]:
    b_start = parse_journal_ts(event.get("started_at"))
    b_end = parse_journal_ts(event.get("finished_at")) or parse_journal_ts(event.get("timestamp"))
    if b_start is None:
        b_start = b_end
    if b_end is None:
        b_end = b_start
    return b_start, b_end


def trial_spans_restart_boundary(row: dict[str, Any], event: dict[str, Any]) -> bool:
    """Return True when a trial row's execution window crosses a role-restart boundary."""
    if not isinstance(row, dict) or not isinstance(event, dict):
        return False
    if not _is_role_restart_boundary_event(event):
        return False
    if str(event.get("status") or "").strip().lower() == "refused":
        return False
    if str(event.get("command") or "").strip() == "ap3-numa-prewarm":
        return False

    trial_id = _trial_id_from_row(row)
    explicit_ids = event.get("spanning_trial_ids")
    if trial_id is not None and isinstance(explicit_ids, list):
        for item in explicit_ids:
            try:
                if int(item) == trial_id:
                    return True
            except (TypeError, ValueError):
                continue

    t_start, t_end = _trial_window_ts(row)
    b_start, b_end = _boundary_window_ts(event)
    if t_start is None or t_end is None or b_start is None or b_end is None:
        return False
    if t_end < t_start or b_end < b_start:
        return False
    # Point-in-time rows with no duration span only if strictly bounded by a window.
    if t_start == t_end and b_start == b_end:
        return False
    return t_start <= b_end and b_start <= t_end


def find_spanning_restart_trials(
    rows: Iterable[dict[str, Any]],
    boundary_events: Iterable[dict[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Map trial_id -> spanning exclusion metadata for trials crossing restart boundaries."""
    raw_rows = list(rows)
    events = (
        [dict(ev) for ev in boundary_events if isinstance(ev, dict)]
        if boundary_events is not None
        else [row for row in raw_rows if _is_role_restart_boundary_event(row)]
    )
    exclusions: dict[int, dict[str, Any]] = {}
    if not events:
        return exclusions

    for row in raw_rows:
        if _is_role_restart_boundary_event(row) or _is_supersession_event(row):
            continue
        trial_id = _trial_id_from_row(row)
        if trial_id is None:
            continue
        for event in events:
            if trial_spans_restart_boundary(row, event):
                role = str(event.get("role") or "unknown")
                affected = event.get("affected_roles")
                affected_str = (
                    ", ".join(str(r) for r in affected)
                    if isinstance(affected, list) and affected
                    else role
                )
                reason = (
                    f"auto-excluded: trial spanned {event.get('type') or EXOGENOUS_ROLE_RESTART_EVENT_TYPE} "
                    f"boundary for {role} (affected_roles={affected_str})"
                )
                exclusions[trial_id] = {
                    "bug_corrupted_by": EXOGENOUS_ROLE_RESTART_EVENT_TYPE,
                    "bug_corrupted_reason": reason,
                    "event": copy.deepcopy(event),
                }
                break
    return exclusions


def fold_role_restart_boundary_exclusions(
    rows: Iterable[dict[str, Any]],
    boundary_events: Iterable[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mark any trial spanning an exogenous role-restart boundary as auto-excluded."""
    raw_rows = list(rows)
    exclusions = find_spanning_restart_trials(raw_rows, boundary_events=boundary_events)
    if not exclusions:
        return raw_rows, {"events_applied": 0, "excluded_trial_ids": []}

    folded_rows: list[dict[str, Any]] = []
    excluded_ids: list[int] = []
    for row in raw_rows:
        trial_id = _trial_id_from_row(row)
        excl = exclusions.get(trial_id) if trial_id is not None else None
        if excl is None:
            folded_rows.append(row)
            continue
        folded = dict(row)
        if not folded.get("bug_corrupted_by"):
            folded["bug_corrupted_by"] = excl["bug_corrupted_by"]
        if not folded.get("bug_corrupted_reason"):
            folded["bug_corrupted_reason"] = excl["bug_corrupted_reason"]
        if not folded.get("keep_revert_decision"):
            folded["keep_revert_decision"] = "excluded"
        folded_rows.append(folded)
        excluded_ids.append(trial_id)
    return folded_rows, {
        "events_applied": len(excluded_ids),
        "excluded_trial_ids": sorted(set(excluded_ids)),
    }


def _fold_supersession_events(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply append-only supersession events as an in-memory view.

    The journal itself remains immutable: event rows specify field overrides for
    prior trial ids, and reconstruction folds those overrides before building
    Pareto/frontier views.
    """
    raw_rows = list(rows)
    overrides_by_trial: dict[int, dict[str, Any]] = {}
    applied_events = 0
    field_names: set[str] = set()

    for row in raw_rows:
        if not _is_supersession_event(row):
            continue
        fields = row.get("fields")
        targets = row.get("target_trial_ids")
        if not isinstance(fields, dict) or not isinstance(targets, list):
            continue
        event_applied = False
        for target in targets:
            try:
                trial_id = int(target)
            except (TypeError, ValueError):
                continue
            overrides_by_trial.setdefault(trial_id, {}).update(copy.deepcopy(fields))
            event_applied = True
        if event_applied:
            applied_events += 1
            field_names.update(str(field) for field in fields)

    folded_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if _is_supersession_event(row):
            continue
        trial_id = _trial_id_from_row(row)
        if trial_id is None or trial_id not in overrides_by_trial:
            folded_rows.append(row)
            continue
        folded = dict(row)
        folded.update(copy.deepcopy(overrides_by_trial[trial_id]))
        folded_rows.append(folded)

    meta = {
        "events_applied": applied_events,
        "target_trial_ids": sorted(overrides_by_trial),
        "field_names": sorted(field_names),
    }
    return folded_rows, meta


def fold_supersession_events(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Public read-view helper for folding append-only supersession events."""
    return _fold_supersession_events(rows)


def parse_journal_ts(value: Any) -> float | None:
    """Parse a journal timestamp value to Unix seconds."""
    return parse_ts(value)


def _reference_point_for_policy(objective_policy: str) -> tuple[float, ...]:
    # W3e: 3D policies (task_rate_3d_v1 shadow, task_rate_3d_v8_no_cost) get the 3D
    # reference point; every 4D policy keeps the registered tier spec's point.
    return reference_point_for_policy(objective_policy, DEFAULT_FRONTIER_TIER)


def objectives_from_journal_row(
    row: dict[str, Any],
    *,
    objective_policy: str = LEGACY_OBJECTIVE_POLICY,
) -> list[float] | None:
    """Canonical objective tuple for a journal row, as a JSON-ready list."""
    try:
        tier = int(row.get("tier", DEFAULT_FRONTIER_TIER))
    except (TypeError, ValueError):
        tier = DEFAULT_FRONTIER_TIER
    # Each policy pins its OWN builder. `spec_for(...).objectives_from_row` reads the
    # policy stamped on the row, which is right for "replay whatever this row is" but
    # wrong here: an explicit `objective_policy=LEGACY` replay of a post-flip row would
    # have returned the tasks/hour vector labelled as tokens/second. Same 4D shape, so
    # nothing downstream could have caught it.
    if objective_policy == TASK_RATE_OBJECTIVE_POLICY:
        objectives = task_rate_objectives_from_row(row)
    elif objective_policy == RATE_3D_OBJECTIVE_POLICY:
        objectives = rate_3d_objectives_from_row(row)
    elif objective_policy in RATE_4D_OBJECTIVE_POLICIES:
        objectives = rate_objectives_from_row(row)
    elif objective_policy == LEGACY_OBJECTIVE_POLICY:
        objectives = legacy_objectives_from_row(row)
    else:
        objectives = spec_for(tier).objectives_from_row(row)
    if objectives is None:
        return None
    return [float(value) for value in objectives]


def latest_journal_run_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return the latest contiguous journal segment after a trial-id reset."""
    start_idx = 0
    prev_trial_id: int | None = None
    for idx, row in enumerate(rows):
        try:
            trial_id = int(row.get("trial_id"))
        except (TypeError, ValueError):
            continue
        if prev_trial_id is not None and trial_id < prev_trial_id:
            start_idx = idx
        prev_trial_id = trial_id

    selected = rows[start_idx:]
    first_trial = next((row for row in selected if _trial_id_from_row(row) is not None), None)
    meta = {
        "journal_run_start_index": start_idx,
        "journal_run_start_trial_id": first_trial.get("trial_id") if first_trial else None,
        "journal_run_start_ts": first_trial.get("timestamp") if first_trial else None,
    }
    return selected, meta


def fold_frontier_entry(
    frontiers: dict[Any, list[dict[str, Any]]],
    hv_history: dict[Any, list[list[float]]],
    key: Any,
    trial_id: int,
    entry: dict[str, Any],
    ref: Sequence[float],
) -> None:
    """Admit ``entry`` to the ``key`` frontier unless it is dominated, then append that
    frontier's running-max hypervolume (4 dp) to ``hv_history[key]``.

    The one per-entry fold behind full replay and the snapshot rebuild / tail fold; each
    caller keeps its own key type (int or str tier).
    """
    objectives = entry["objectives"]
    frontier = frontiers.setdefault(key, [])
    if not any(dominates(front["objectives"], objectives) for front in frontier):
        frontiers[key] = [
            front for front in frontier if not dominates(objectives, front["objectives"])
        ]
        frontiers[key].append(entry)
    history = hv_history.setdefault(key, [])
    hv = round(hypervolume([front["objectives"] for front in frontiers[key]], ref=ref), 4)
    if history:
        hv = max(history[-1][1], hv)
    history.append([trial_id, hv])


REPLAY_OBJECTIVE_POLICIES = frozenset({
    LEGACY_OBJECTIVE_POLICY,
    TASK_RATE_OBJECTIVE_POLICY,
    *RATE_4D_OBJECTIVE_POLICIES,
    RATE_3D_OBJECTIVE_POLICY,
})

# B5-11: exclusion slot names as they appear in the payload's ``exclusions``.
_EXCLUSION_BUG = "bug_corrupted"
_EXCLUSION_BEFORE_TS = "before_ts"
_EXCLUSION_CAP = "truncated_above_cap"
_EXCLUSION_UNMEASURED = "unmeasured_objectives"


def _bump_slot(slot: dict[str, Any], tid: int) -> None:
    slot["count"] += 1
    if slot["max_trial_id"] is None or tid > slot["max_trial_id"]:
        slot["max_trial_id"] = tid


def _row_tier(row: dict[str, Any]) -> int:
    try:
        return int(row.get("tier", DEFAULT_FRONTIER_TIER))
    except (TypeError, ValueError):
        return DEFAULT_FRONTIER_TIER


def _deinflated_objectives(
    objectives: list[float],
    *,
    tier: int,
    ts: float | None,
    objective_policy: str,
    deinflate_before_ts: float | None,
    deinflate_factor: float,
) -> tuple[list[float], bool]:
    """Legacy speed de-inflation of a pre-cutoff row (W3e: RATE axis by name)."""
    if (
        objective_policy == LEGACY_OBJECTIVE_POLICY
        and deinflate_before_ts is not None
        and deinflate_factor != 1.0
        and ts is not None
        and ts < deinflate_before_ts
        and objectives_match_axes(objectives, tier, objective_policy)
    ):
        objectives = list(objectives)
        rate_index = objective_axis_index(OBJECTIVE_AXIS_RATE, tier, objective_policy)
        objectives[rate_index] = objectives[rate_index] * deinflate_factor
        return objectives, True
    return objectives, False


def _shape_journal_row(
    row: dict[str, Any],
    *,
    session_start_ts: float | None,
    max_trial_id: int | None,
    deinflate_before_ts: float | None,
    deinflate_factor: float,
    exclude_before_ts: float | None,
    objective_policy: str,
) -> tuple[str | None, int | None, dict[str, Any] | None]:
    """Filter and shape one journal row for the archive fold.

    Returns ``(exclusion, trial_id, shaped)``: ``exclusion`` names the counted
    exclusion slot to bump (``trial_id`` set, ``shaped`` None); an uncounted drop
    is ``(None, None, None)``; an admitted row is ``(None, trial_id, shaped)``.
    """
    bug = row.get("bug_corrupted_by") or ""
    if bug and bug != "mad_noise":
        return _EXCLUSION_BUG, _trial_id_from_row(row), None
    tier = _row_tier(row)
    ts = parse_journal_ts(row.get("timestamp"))
    if session_start_ts is not None and (ts is None or ts < session_start_ts):
        return None, None, None
    trial_id = _trial_id_from_row(row)
    if trial_id is None:
        return None, None, None
    if exclude_before_ts is not None and (ts is None or ts < exclude_before_ts):
        return _EXCLUSION_BEFORE_TS, trial_id, None
    if max_trial_id is not None and trial_id > max_trial_id:
        return _EXCLUSION_CAP, trial_id, None
    objectives = objectives_from_journal_row(row, objective_policy=objective_policy)
    if objectives is None:
        return _EXCLUSION_UNMEASURED, trial_id, None
    objectives, deinflated = _deinflated_objectives(
        objectives,
        tier=tier,
        ts=ts,
        objective_policy=objective_policy,
        deinflate_before_ts=deinflate_before_ts,
        deinflate_factor=deinflate_factor,
    )
    return None, trial_id, {
        "trial_id": row.get("trial_id"),
        "objectives": list(objectives),
        "git_tag": row.get("git_tag", ""),
        "species": row.get("species", ""),
        "is_production_best": False,
        "timestamp": row.get("timestamp", ""),
        "reasoning": row.get("reasoning", ""),
        "eval_tier": tier,
        "speed_deinflated": deinflated,
    }


def _representative_entries(
    repr_clusters: dict[tuple[int, str], dict[str, Any]],
) -> list[tuple[int, dict[str, Any]]]:
    """One median representative per (tier, served-config) within-noise cluster."""
    out: list[tuple[int, dict[str, Any]]] = []
    for (_rep_tier, fingerprint), cluster in repr_clusters.items():
        representative = dict(cluster["shaped"])
        representative["objectives"] = list(median_objectives(cluster["objs"]))
        representative["config_fingerprint"] = fingerprint
        representative["n_reproductions"] = len(cluster["objs"])
        representative["is_representative"] = True
        out.append((cluster["last_tid"], representative))
    return out


def reconstruct_archive_from_journal_rows(
    rows: Iterable[dict[str, Any]],
    session_start_ts: float | None,
    *,
    current_run_only: bool = False,
    max_trial_id: int | None = None,
    deinflate_before_ts: float | None = None,
    deinflate_factor: float = 1.0,
    exclude_before_ts: float | None = None,
    objective_policy: str = LEGACY_OBJECTIVE_POLICY,
    apply_frontier_hygiene: bool = False,
    rotation_period: int | None = None,
    current_rotation_floor: int | None = None,
    anti_mem_since: float | None = None,
) -> dict[str, Any] | None:
    """Replay journal rows into the dashboard/offline Pareto archive shape.

    B5-11 pipeline: segment selection -> supersession / restart-boundary folds ->
    :func:`_shape_journal_row` (filter + shape, or a counted exclusion) ->
    representative clustering -> :func:`fold_frontier_entry` -> payload.
    """
    if objective_policy not in REPLAY_OBJECTIVE_POLICIES:
        raise ValueError(f"unknown objective_policy: {objective_policy}")

    selected_rows = list(rows)
    run_meta: dict[str, Any] = {}
    if current_run_only:
        selected_rows, run_meta = latest_journal_run_rows(selected_rows)
    selected_rows, supersession_meta = _fold_supersession_events(selected_rows)
    selected_rows, role_restart_boundary_meta = fold_role_restart_boundary_exclusions(
        selected_rows
    )

    t0_audit: list[dict[str, Any]] = []
    processed: list[tuple[int, dict[str, Any]]] = []
    repr_clusters: dict[tuple[int, str], dict[str, Any]] = {}

    # Exclusion telemetry — so a dashboard can SHOW why trials vanished from the
    # frontier instead of silently truncating: a `bug_corrupted_by` tag (rolled-back /
    # corrupted trials), the epoch fence, the optional `max_trial_id` cap and an
    # unmeasured objective axis. `journal_max_trial_id` is the highest trial id present
    # in the segment regardless of any filter, so callers can detect a stale
    # state counter that lags the journal.
    slots = {
        name: {"count": 0, "max_trial_id": None}
        for name in (_EXCLUSION_BUG, _EXCLUSION_BEFORE_TS, _EXCLUSION_CAP, _EXCLUSION_UNMEASURED)
    }
    journal_max_trial_id: int | None = None
    journal_max_rotation: int | None = None

    for row in selected_rows:
        row_tid = _trial_id_from_row(row)
        if row_tid is not None and (journal_max_trial_id is None or row_tid > journal_max_trial_id):
            journal_max_trial_id = row_tid
        raw_rot = row.get("core_rotation_index")
        if raw_rot is None and isinstance(row.get("eval_details"), dict):
            raw_rot = row["eval_details"].get("core_rotation_index")
        if raw_rot is not None and not isinstance(raw_rot, bool):
            try:
                rot_int = int(raw_rot)
                if journal_max_rotation is None or rot_int > journal_max_rotation:
                    journal_max_rotation = rot_int
            except (TypeError, ValueError):
                pass

        exclusion, trial_id, shaped = _shape_journal_row(
            row,
            session_start_ts=session_start_ts,
            max_trial_id=max_trial_id,
            deinflate_before_ts=deinflate_before_ts,
            deinflate_factor=deinflate_factor,
            exclude_before_ts=exclude_before_ts,
            objective_policy=objective_policy,
        )
        if exclusion is not None:
            if trial_id is not None:
                _bump_slot(slots[exclusion], trial_id)
            continue
        if shaped is None or trial_id is None:
            continue
        if shaped["eval_tier"] < MIN_FRONTIER_EVAL_TIER:
            t0_audit.append(shaped)
            continue
        eval_details = row.get("eval_details")
        for field in ("core_rotation_index", "eval_anti_memorization"):
            val = row.get(field)
            if val is None and isinstance(eval_details, dict):
                val = eval_details.get(field)
            if val is not None:
                shaped[field] = val
        if apply_frontier_hygiene:
            snapshot = row.get("config_snapshot")
            shaped["config_snapshot"] = (
                {"type": snapshot["type"]}
                if isinstance(snapshot, dict) and snapshot.get("type")
                else None
            )
        # Trusted within-noise rows AND stamped clean representatives (decision (c)).
        if row_is_representative_member(row):
            key = (shaped["eval_tier"], representative_cluster_key(row))
            cluster = repr_clusters.setdefault(
                key,
                {"objs": [], "last_tid": -1, "shaped": shaped},
            )
            cluster["objs"].append(shaped["objectives"])
            if trial_id >= cluster["last_tid"]:
                cluster["last_tid"], cluster["shaped"] = trial_id, shaped
            continue
        processed.append((trial_id, shaped))

    processed.extend(_representative_entries(repr_clusters))
    processed.sort(key=lambda item: item[0])

    all_entries: list[dict[str, Any]] = []
    frontiers_by_tier: dict[int, list[dict[str, Any]]] = {}
    hv_history_by_tier: dict[int, list[list[float]]] = {}
    reference_point = _reference_point_for_policy(objective_policy)
    hygiene: dict[str, Any] = {"enabled": False}
    if apply_frontier_hygiene:
        period = int(rotation_period) if rotation_period else default_core_rotation_period()
        if current_rotation_floor is None:
            if journal_max_rotation is not None:
                current_rotation_floor = journal_max_rotation
            elif journal_max_trial_id is not None:
                current_rotation_floor = max(0, journal_max_trial_id) // period
        eligible: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for trial_id, shaped in processed:
            all_entries.append(shaped)
            stamp_entry_cohort(shaped, rotation_period=period, anti_mem_since=anti_mem_since)
            rotation = shaped.get("core_rotation_index")
            if is_observational_entry(shaped):
                shaped["pareto_status"] = PARETO_STATUS_OBSERVATIONAL
            elif (
                current_rotation_floor is not None
                and is_rotating_tier(shaped.get("eval_tier"))
                and rotation is not None
                and int(rotation) < current_rotation_floor
            ):
                shaped["pareto_status"] = PARETO_STATUS_PRIOR_COHORT
            else:
                eligible.setdefault(shaped["eval_tier"], []).append((trial_id, shaped))
        active_by_tier: dict[int, tuple[Any, Any]] = {}
        for tier, items in eligible.items():
            active = max((cohort_key(e) for _, e in items), key=cohort_order)
            active_by_tier[tier] = active
            for trial_id, shaped in items:
                if cohort_key(shaped) != active:
                    shaped["pareto_status"] = PARETO_STATUS_PRIOR_COHORT
                    continue
                fold_frontier_entry(
                    frontiers_by_tier, hv_history_by_tier, tier, trial_id, shaped,
                    reference_point,
                )
        for tier in {e["eval_tier"] for e in all_entries}:
            frontiers_by_tier.setdefault(tier, [])
            hv_history_by_tier.setdefault(tier, [])
        on_frontier = {id(e) for fr in frontiers_by_tier.values() for e in fr}
        for entry in all_entries:
            if "pareto_status" not in entry:
                entry["pareto_status"] = "frontier" if id(entry) in on_frontier else "dominated"
        hygiene = {
            "enabled": True,
            "rotation_period": period,
            "current_rotation": current_rotation_floor,
            "active_cohort_by_tier": {
                str(t): {"rotation": a[0], "anti_mem": a[1]}
                for t, a in sorted(active_by_tier.items())
            },
            "demoted_observational_count": sum(
                1 for e in all_entries if e["pareto_status"] == PARETO_STATUS_OBSERVATIONAL
            ),
            "demoted_prior_cohort_count": sum(
                1 for e in all_entries if e["pareto_status"] == PARETO_STATUS_PRIOR_COHORT
            ),
        }
    else:
        for trial_id, shaped in processed:
            all_entries.append(shaped)
            fold_frontier_entry(
                frontiers_by_tier, hv_history_by_tier, shaped["eval_tier"], trial_id, shaped,
                reference_point,
            )

    if not all_entries and not t0_audit:
        return None

    archive = {
        "frontier": frontiers_by_tier.get(DEFAULT_FRONTIER_TIER, []),
        "frontiers_by_tier": {
            str(tier): frontier for tier, frontier in sorted(frontiers_by_tier.items())
        },
        "all_entries": all_entries,
        "t0_audit": t0_audit,
        "hypervolume_history": hv_history_by_tier.get(DEFAULT_FRONTIER_TIER, []),
        "hv_history_by_tier": {
            str(tier): hist for tier, hist in sorted(hv_history_by_tier.items())
        },
        "session_start_ts": session_start_ts,
        "canonical_tier": DEFAULT_FRONTIER_TIER,
        "objective_policy": objective_policy,
        "journal_max_trial_id": journal_max_trial_id,
        "exclusions": {
            "bug_corrupted": slots[_EXCLUSION_BUG],
            "before_ts": slots[_EXCLUSION_BEFORE_TS],
            "exclude_before_ts": exclude_before_ts,
            "truncated_above_cap": slots[_EXCLUSION_CAP],
            "max_trial_id_cap": max_trial_id,
            "role_restart_boundary": role_restart_boundary_meta,
            "unmeasured_objectives": slots[_EXCLUSION_UNMEASURED],
        },
        "supersessions": supersession_meta,
        "frontier_hygiene": hygiene,
    }
    archive.update(run_meta)
    return archive
