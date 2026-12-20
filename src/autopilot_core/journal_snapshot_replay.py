"""Read-only diagnostics for journal snapshot replay readiness."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.autopilot_core.action_identity import representative_cluster_key
from src.autopilot_core.baseline_ledger import canonical_jsonable
from src.autopilot_core.journal_fields import trial_id_of
from src.autopilot_core.journal_reconstruction import (
    ROLE_RESTART_BOUNDARY_EVENT_TYPES,
    fold_frontier_entry,
    fold_supersession_events,
    parse_journal_ts,
    objectives_from_journal_row,
    reconstruct_archive_from_journal_rows,
)
from src.autopilot_core.learning_exclusions import (
    row_is_representative_member,
)
from src.autopilot_core.pareto_math import median_objectives
from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    LEGACY_OBJECTIVE_POLICY,
    MIN_FRONTIER_EVAL_TIER,
    RATE_4D_OBJECTIVE_POLICY,
    PRE_RESOURCE_LANES_RATE_4D_OBJECTIVE_POLICY,
    RESOURCE_LANES_V2_RATE_4D_OBJECTIVE_POLICY,
    TASK_RATE_OBJECTIVE_POLICY,
    TASK_RATE_REFERENCE_POINT,
    spec_for,
)


JOURNAL_SNAPSHOT_EVENT_TYPE = "journal_snapshot"
REPRESENTATIVE_REPLAY_STATE_VERSION = "representative-replay-state-v1"


@dataclass(frozen=True)
class JournalSnapshotReplayDiagnostic:
    """Structured snapshot-readiness result for operator commands."""

    status: str
    bounded_replay_readiness: str = "not_ready"
    event_count: int = 0
    hash_status: str = "not_applicable"
    latest_event: dict[str, Any] | None = None
    through_trial_id: int | None = None
    policy_version: str = ""
    snapshot_hash: str = ""
    parent_snapshot_hash: str = ""
    tail_trial_count: int = 0
    tail_max_trial_id: int | None = None
    journal_max_trial_id: int | None = None
    post_snapshot_prefix_event_count: int = 0
    warnings: list[str] = field(default_factory=list)


_trial_id_from_row = trial_id_of


def _snapshot_event_indices(events: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [
        (index, event)
        for index, event in enumerate(events)
        if event.get("type") == JOURNAL_SNAPSHOT_EVENT_TYPE
        and "trial_id" not in event
    ]


def _event_targets_prefix(event: dict[str, Any], through_trial_id: int) -> bool:
    targets = event.get("target_trial_ids")
    if not isinstance(targets, list):
        return False
    for target in targets:
        try:
            if int(target) <= through_trial_id:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _expected_snapshot_hash(event: dict[str, Any]) -> str | None:
    try:
        through_trial_id = int(event["through_trial_id"])
    except (KeyError, TypeError, ValueError):
        return None
    snapshot = event.get("snapshot")
    if not isinstance(snapshot, dict):
        return None
    payload = {
        "through_trial_id": through_trial_id,
        "snapshot": snapshot,
        "policy_version": event.get("policy_version", ""),
        "parent_snapshot_hash": event.get("parent_snapshot_hash", ""),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _snapshot_archive_payload(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    archive = snapshot.get("archive")
    if isinstance(archive, dict):
        return archive
    archive_keys = {
        "frontier",
        "frontiers_by_tier",
        "all_entries",
        "hypervolume_history",
        "hv_history_by_tier",
    }
    if any(key in snapshot for key in archive_keys):
        return snapshot
    return None


def representative_replay_state_from_rows(
    rows: Iterable[dict[str, Any]],
    *,
    objective_policy: str = LEGACY_OBJECTIVE_POLICY,
) -> dict[str, Any]:
    """Build compact raw state needed to extend representative clusters.

    Archive snapshots store median representative entries, but a later
    within-noise tail needs the raw objective samples behind each representative
    cluster. This payload is optional and snapshot-scoped; normal archive replay
    remains unchanged.
    """
    folded_rows, _meta = fold_supersession_events(rows)
    clusters: dict[tuple[int, str], dict[str, Any]] = {}
    for row in folded_rows:
        if _trial_id_from_row(row) is None:
            continue
        shaped = _shaped_row_for_archive(row, objective_policy=objective_policy)
        if shaped is None:
            continue
        if int(shaped["eval_tier"]) < MIN_FRONTIER_EVAL_TIER:
            continue
        if not _row_requires_prefix_raw_samples(row):
            continue
        try:
            trial_id = int(row.get("trial_id"))
        except (TypeError, ValueError):
            continue
        key = (int(shaped["eval_tier"]), representative_cluster_key(row))
        cluster = clusters.setdefault(
            key,
            {
                "tier": int(shaped["eval_tier"]),
                "fingerprint": key[1],
                "objs": [],
                "last_tid": -1,
                "shaped": shaped,
            },
        )
        cluster["objs"].append(list(shaped["objectives"]))
        if trial_id >= int(cluster["last_tid"]):
            cluster["last_tid"] = trial_id
            cluster["shaped"] = shaped
    return {
        "version": REPRESENTATIVE_REPLAY_STATE_VERSION,
        "objective_policy": objective_policy,
        "clusters": [
            copy.deepcopy(cluster)
            for _key, cluster in sorted(
                clusters.items(),
                key=lambda item: (item[0][0], item[0][1]),
            )
        ],
    }


def archive_payload_from_current_snapshot(
    rows: Iterable[dict[str, Any]],
    ledger_events: Iterable[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the latest snapshot archive only when it is current and verified.

    This is the first bounded-replay consumption path: it avoids full journal
    replay only when there is no tail to fold and the existing diagnostic proves
    the snapshot archive matches current-policy prefix replay. Tailed snapshots
    still return ``None`` so callers keep using full replay until a tail-fold
    consumer exists.
    """
    return _current_archive_from_diagnostic(build_snapshot_replay_diagnostic(rows, ledger_events))


def _current_archive_from_diagnostic(
    diagnostic: JournalSnapshotReplayDiagnostic,
) -> dict[str, Any] | None:
    if diagnostic.bounded_replay_readiness != "current":
        return None
    event = diagnostic.latest_event or {}
    snapshot = event.get("snapshot")
    if not isinstance(snapshot, dict):
        return None
    archive = _snapshot_archive_payload(snapshot)
    return copy.deepcopy(archive) if isinstance(archive, dict) else None


def _extract_row_rotation_index(row: dict[str, Any]) -> int | None:
    """Authoritative rotation index: top-level field, else ``eval_details``."""
    val = row.get("core_rotation_index")
    if val is None:
        details = row.get("eval_details")
        val = details.get("core_rotation_index") if isinstance(details, dict) else None
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _extract_row_anti_mem(row: dict[str, Any]) -> bool | None:
    val = row.get("eval_anti_memorization")
    if val is None:
        details = row.get("eval_details")
        val = details.get("eval_anti_memorization") if isinstance(details, dict) else None
    return None if val is None else bool(val)


def heal_archive_cohort_from_rows(
    archive: dict[str, Any] | None, rows: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """Overwrite entry cohort fields with the journal row's authoritative values."""
    if not isinstance(archive, dict):
        return archive
    by_tid: dict[int, dict[str, Any]] = {}
    for row in rows:
        tid = _trial_id_from_row(row)
        if tid is not None:
            by_tid[tid] = row
    for entry in archive.get("all_entries") or []:
        if not isinstance(entry, dict):
            continue
        try:
            row = by_tid.get(int(entry.get("trial_id")))
        except (TypeError, ValueError):
            continue
        if row is None:
            continue
        rot = _extract_row_rotation_index(row)
        if rot is not None:
            entry["core_rotation_index"] = rot
        anti = _extract_row_anti_mem(row)
        if anti is not None:
            entry["eval_anti_memorization"] = anti
    return archive


def archive_payload_from_verified_snapshot(
    rows: Iterable[dict[str, Any]],
    ledger_events: Iterable[dict[str, Any]],
    *,
    prefix_verification_cache: dict[Any, str] | None = None,
) -> dict[str, Any] | None:
    """Verified snapshot archive whose cohort stamps self-heal from journal rows."""
    rows_list = list(rows)
    payload = _archive_payload_from_verified_snapshot(
        rows_list, ledger_events, prefix_verification_cache=prefix_verification_cache
    )
    return heal_archive_cohort_from_rows(payload, rows_list)


def _archive_payload_from_verified_snapshot(
    rows: Iterable[dict[str, Any]],
    ledger_events: Iterable[dict[str, Any]],
    *,
    prefix_verification_cache: dict[Any, str] | None = None,
) -> dict[str, Any] | None:
    """Return a verified snapshot archive, folding a safe post-snapshot tail.

    The tail path is deliberately conservative. It only folds ordinary trial
    rows whose objective contribution is self-contained. Rows that participate
    in within-noise representative clustering (for example ``seq_accumulating``)
    need raw prefix samples that a compact snapshot does not retain, so this
    helper returns ``None`` and leaves callers on full replay for those tails.
    ``prefix_verification_cache``: see :func:`build_snapshot_replay_diagnostic`.
    """
    rows_list = list(rows)
    ledger_events_list = [
        event
        for event in ledger_events
        if event.get("type") and "trial_id" not in event
    ]
    # B5-M1: one diagnostic (one prefix replay) serves both the current and the tail path.
    diagnostic = build_snapshot_replay_diagnostic(
        rows_list, ledger_events_list, prefix_verification_cache=prefix_verification_cache
    )
    if diagnostic.bounded_replay_readiness == "current":
        return _current_archive_from_diagnostic(diagnostic)
    if diagnostic.bounded_replay_readiness != "tail_unverified":
        return None
    event = diagnostic.latest_event or {}
    snapshot = event.get("snapshot")
    if not isinstance(snapshot, dict) or diagnostic.through_trial_id is None:
        return None
    snapshot_archive = _snapshot_archive_payload(snapshot)
    if not isinstance(snapshot_archive, dict):
        return None

    snapshot_indices = _snapshot_event_indices(ledger_events_list)
    if not snapshot_indices:
        return None
    latest_snapshot_index, _latest_event = snapshot_indices[-1]
    post_snapshot_events = ledger_events_list[latest_snapshot_index + 1:]
    if any(event.get("type") in ROLE_RESTART_BOUNDARY_EVENT_TYPES for event in post_snapshot_events):
        return None
    tail_events = [
        event
        for event in post_snapshot_events
        if event.get("type") == "supersession"
        and not _event_targets_prefix(event, diagnostic.through_trial_id)
    ]
    tail_rows = [
        row
        for row in rows_list
        if (
            (trial_id := _trial_id_from_row(row)) is not None
            and trial_id > diagnostic.through_trial_id
        )
    ]
    if not tail_rows:
        return None
    policy = str(
        snapshot_archive.get("objective_policy") or LEGACY_OBJECTIVE_POLICY
    )
    if policy not in {
        LEGACY_OBJECTIVE_POLICY,
        TASK_RATE_OBJECTIVE_POLICY,
        RATE_4D_OBJECTIVE_POLICY,
        PRE_RESOURCE_LANES_RATE_4D_OBJECTIVE_POLICY,
        RESOURCE_LANES_V2_RATE_4D_OBJECTIVE_POLICY,
    }:
        return None
    for row in tail_rows:
        if (row.get("bug_corrupted_by") or "") not in ("", "mad_noise"):
            # B5-M1: the tail fold excludes and counts a bug-tagged row exactly as full
            # replay does; it still reaches reconstruct below.
            continue
        if objectives_from_journal_row(row, objective_policy=policy) is None:
            return None

    exclude_before_ts = snapshot_fold_scope(snapshot_archive)["exclude_before_ts"]
    if exclude_before_ts is not None and any(
        (ts := parse_journal_ts(row.get("timestamp"))) is None or ts < exclude_before_ts
        for row in tail_rows
    ):
        # A pre-epoch tail row would need the exclusion bookkeeping of a full fold.
        return None

    if any(_row_requires_prefix_raw_samples(row) for row in tail_rows):
        return _fold_representative_tail_into_snapshot(
            snapshot_archive,
            snapshot.get("replay_state"),
            tail_rows,
            tail_events,
            policy,
        )

    tail_archive = reconstruct_archive_from_journal_rows(
        tail_rows + tail_events,
        None,
        current_run_only=False,
        objective_policy=policy,
        exclude_before_ts=exclude_before_ts,
    )
    if tail_archive is None:
        return None
    return _fold_tail_archive_into_snapshot(snapshot_archive, tail_archive)


def _shaped_row_for_archive(
    row: dict[str, Any],
    *,
    objective_policy: str,
) -> dict[str, Any] | None:
    bug = row.get("bug_corrupted_by") or ""
    if bug and bug != "mad_noise":
        return None
    try:
        tier = int(row.get("tier", DEFAULT_FRONTIER_TIER))
        trial_id = int(row.get("trial_id"))
    except (TypeError, ValueError):
        return None
    objectives = objectives_from_journal_row(row, objective_policy=objective_policy)
    if objectives is None:
        return None
    cohort: dict[str, Any] = {}
    if (rot := _extract_row_rotation_index(row)) is not None:
        cohort["core_rotation_index"] = rot
    if (anti := _extract_row_anti_mem(row)) is not None:
        cohort["eval_anti_memorization"] = anti
    return {
        **cohort,
        "trial_id": trial_id,
        "objectives": list(objectives),
        "git_tag": row.get("git_tag", ""),
        "species": row.get("species", ""),
        "is_production_best": False,
        "timestamp": row.get("timestamp", ""),
        "reasoning": row.get("reasoning", ""),
        "eval_tier": tier,
        "speed_deinflated": False,
    }


def _row_requires_prefix_raw_samples(row: dict[str, Any]) -> bool:
    return row_is_representative_member(row)


def _load_representative_replay_clusters(
    replay_state: object,
    *,
    objective_policy: str,
) -> dict[tuple[int, str], dict[str, Any]] | None:
    if not isinstance(replay_state, dict):
        return None
    if replay_state.get("version") != REPRESENTATIVE_REPLAY_STATE_VERSION:
        return None
    replay_policy = str(
        replay_state.get("objective_policy") or LEGACY_OBJECTIVE_POLICY
    )
    if replay_policy != objective_policy:
        return None
    clusters: dict[tuple[int, str], dict[str, Any]] = {}
    raw_clusters = replay_state.get("clusters")
    if not isinstance(raw_clusters, list):
        return None
    for raw in raw_clusters:
        if not isinstance(raw, dict):
            return None
        try:
            tier = int(raw["tier"])
            fingerprint = str(raw["fingerprint"])
            last_tid = int(raw["last_tid"])
        except (KeyError, TypeError, ValueError):
            return None
        objs = raw.get("objs")
        shaped = raw.get("shaped")
        if not isinstance(objs, list) or not isinstance(shaped, dict):
            return None
        clusters[(tier, fingerprint)] = {
            "tier": tier,
            "fingerprint": fingerprint,
            "objs": copy.deepcopy(objs),
            "last_tid": last_tid,
            "shaped": copy.deepcopy(shaped),
        }
    return clusters


def _fold_representative_tail_into_snapshot(
    snapshot_archive: dict[str, Any],
    replay_state: object,
    tail_rows: list[dict[str, Any]],
    tail_events: list[dict[str, Any]],
    objective_policy: str,
) -> dict[str, Any] | None:
    clusters = _load_representative_replay_clusters(
        replay_state,
        objective_policy=objective_policy,
    )
    if clusters is None:
        return None

    folded_tail_rows, tail_supersessions = fold_supersession_events(
        tail_rows + tail_events
    )
    normal_tail_entries: list[dict[str, Any]] = []
    tail_t0_audit: list[dict[str, Any]] = []
    changed_clusters: set[tuple[int, str]] = set()
    excluded_bug = _empty_exclusion_slot()

    for row in folded_tail_rows:
        if _trial_id_from_row(row) is None:
            continue
        bug = row.get("bug_corrupted_by") or ""
        if bug and bug != "mad_noise":
            trial_id = _trial_id_from_row(row)
            if trial_id is not None:
                _bump_exclusion(excluded_bug, trial_id)
            continue
        shaped = _shaped_row_for_archive(row, objective_policy=objective_policy)
        if shaped is None:
            continue
        tier = int(shaped["eval_tier"])
        if tier < MIN_FRONTIER_EVAL_TIER:
            tail_t0_audit.append(shaped)
            continue
        try:
            trial_id = int(row.get("trial_id"))
        except (TypeError, ValueError):
            continue
        if _row_requires_prefix_raw_samples(row):
            key = (tier, representative_cluster_key(row))
            cluster = clusters.setdefault(
                key,
                {
                    "tier": tier,
                    "fingerprint": key[1],
                    "objs": [],
                    "last_tid": -1,
                    "shaped": shaped,
                },
            )
            cluster["objs"].append(list(shaped["objectives"]))
            if trial_id >= int(cluster["last_tid"]):
                cluster["last_tid"] = trial_id
                cluster["shaped"] = shaped
            changed_clusters.add(key)
            continue
        normal_tail_entries.append(shaped)

    if not changed_clusters:
        return None

    prefix_entries = [
        copy.deepcopy(entry)
        for entry in snapshot_archive.get("all_entries") or []
        if not _entry_matches_representative_cluster(entry, changed_clusters)
    ]
    representative_entries = [
        _representative_entry_from_cluster(clusters[key])
        for key in sorted(changed_clusters)
    ]
    merged_entries = prefix_entries + normal_tail_entries + representative_entries
    merged = _rebuild_archive_from_entries(
        snapshot_archive,
        merged_entries,
        (snapshot_archive.get("t0_audit") or []) + tail_t0_audit,
    )
    merged["journal_max_trial_id"] = _max_trial_id(
        snapshot_archive.get("journal_max_trial_id"),
        *(row.get("trial_id") for row in folded_tail_rows if isinstance(row, dict)),
    )
    merged["exclusions"] = _merge_archive_exclusions(
        snapshot_archive.get("exclusions") or {},
        tail_bug_corrupted=excluded_bug,
    )
    merged["supersessions"] = _merge_supersession_meta(
        snapshot_archive.get("supersessions") or {},
        tail_supersessions,
    )
    return merged


def _entry_matches_representative_cluster(
    entry: object,
    keys: set[tuple[int, str]],
) -> bool:
    if not isinstance(entry, dict) or not entry.get("is_representative"):
        return False
    try:
        tier = int(entry.get("eval_tier", DEFAULT_FRONTIER_TIER))
    except (TypeError, ValueError):
        return False
    return (tier, str(entry.get("config_fingerprint") or "")) in keys


def _representative_entry_from_cluster(cluster: dict[str, Any]) -> dict[str, Any]:
    representative = copy.deepcopy(cluster["shaped"])
    representative["objectives"] = list(median_objectives(cluster["objs"]))
    representative["config_fingerprint"] = str(cluster["fingerprint"])
    representative["n_reproductions"] = len(cluster["objs"])
    representative["is_representative"] = True
    return representative


def _bump_exclusion(slot: dict[str, Any], trial_id: int) -> None:
    slot["count"] = int(slot.get("count") or 0) + 1
    max_trial_id = _max_trial_id(slot.get("max_trial_id"), trial_id)
    slot["max_trial_id"] = max_trial_id


def _empty_exclusion_slot() -> dict[str, Any]:
    return {"count": 0, "max_trial_id": None}


def _reference_point_for_archive_policy(policy: str) -> tuple[float, ...]:
    if policy == TASK_RATE_OBJECTIVE_POLICY:
        return TASK_RATE_REFERENCE_POINT
    return spec_for(DEFAULT_FRONTIER_TIER).reference_point


def _max_trial_id(*values: Any) -> int | None:
    found: list[int] = []
    for value in values:
        try:
            found.append(int(value))
        except (TypeError, ValueError):
            continue
    return max(found) if found else None


def _merge_exclusion_slot(
    prefix: dict[str, Any],
    tail: dict[str, Any],
) -> dict[str, Any]:
    return {
        "count": int(prefix.get("count") or 0) + int(tail.get("count") or 0),
        "max_trial_id": _max_trial_id(
            prefix.get("max_trial_id"),
            tail.get("max_trial_id"),
        ),
    }


def _merge_role_restart_boundary_meta(
    prefix: dict[str, Any],
    tail: dict[str, Any],
) -> dict[str, Any]:
    excluded_ids = {
        int(value)
        for value in list(prefix.get("excluded_trial_ids") or [])
        + list(tail.get("excluded_trial_ids") or [])
        if isinstance(value, int) or str(value).isdigit()
    }
    return {
        "events_applied": int(prefix.get("events_applied") or 0)
        + int(tail.get("events_applied") or 0),
        "excluded_trial_ids": sorted(excluded_ids),
    }


def _merge_archive_exclusions(
    prefix: dict[str, Any],
    tail: dict[str, Any] | None = None,
    *,
    tail_bug_corrupted: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge snapshot/tail exclusion telemetry in the current archive shape."""
    tail = tail or {}
    exclude_before_ts = tail.get("exclude_before_ts")
    if exclude_before_ts is None:
        exclude_before_ts = prefix.get("exclude_before_ts")
    max_trial_id_cap = tail.get("max_trial_id_cap")
    if max_trial_id_cap is None:
        max_trial_id_cap = prefix.get("max_trial_id_cap")
    return {
        "bug_corrupted": _merge_exclusion_slot(
            prefix.get("bug_corrupted") or {},
            tail_bug_corrupted or tail.get("bug_corrupted") or {},
        ),
        "before_ts": _merge_exclusion_slot(
            prefix.get("before_ts") or {},
            tail.get("before_ts") or {},
        ),
        "exclude_before_ts": exclude_before_ts,
        "truncated_above_cap": _merge_exclusion_slot(
            prefix.get("truncated_above_cap") or {},
            tail.get("truncated_above_cap") or {},
        ),
        "max_trial_id_cap": max_trial_id_cap,
        "role_restart_boundary": _merge_role_restart_boundary_meta(
            prefix.get("role_restart_boundary") or {},
            tail.get("role_restart_boundary") or {},
        ),
        # A tail row with an unmeasured axis forces full replay, so only the prefix counts.
        "unmeasured_objectives": _merge_exclusion_slot(
            prefix.get("unmeasured_objectives") or {},
            tail.get("unmeasured_objectives") or {},
        ),
    }


def _merge_supersession_meta(
    prefix: dict[str, Any],
    tail: dict[str, Any],
) -> dict[str, Any]:
    target_ids = {
        int(value)
        for value in (prefix.get("target_trial_ids") or [])
        + (tail.get("target_trial_ids") or [])
        if isinstance(value, int) or str(value).isdigit()
    }
    return {
        "events_applied": int(prefix.get("events_applied") or 0)
        + int(tail.get("events_applied") or 0),
        "target_trial_ids": sorted(target_ids),
        "field_names": sorted({
            str(value)
            for value in (prefix.get("field_names") or [])
            + (tail.get("field_names") or [])
        }),
    }


# Keys every snapshot rebuild / tail fold recomputes from the fold itself.
_FOLD_OWNED_ARCHIVE_KEYS = frozenset({
    "all_entries",
    "t0_audit",
    "frontiers_by_tier",
    "hv_history_by_tier",
    "frontier",
    "hypervolume_history",
})


def _copy_archive_except(archive: dict[str, Any], skip: frozenset[str]) -> dict[str, Any]:
    """Deep copy of ``archive`` with ``skip`` keys left as ``None`` placeholders.

    The placeholders preserve key order; callers must overwrite every skipped key.
    """
    return {
        key: (None if key in skip else copy.deepcopy(value))
        for key, value in archive.items()
    }


def _rebuild_archive_from_entries(
    snapshot_archive: dict[str, Any],
    entries: list[dict[str, Any]],
    t0_audit: list[dict[str, Any]],
) -> dict[str, Any]:
    policy = str(snapshot_archive.get("objective_policy") or LEGACY_OBJECTIVE_POLICY)
    ref = _reference_point_for_archive_policy(policy)
    sorted_entries = sorted(
        (copy.deepcopy(entry) for entry in entries),
        key=lambda entry: int(entry.get("trial_id") or 0),
    )
    frontiers_by_tier: dict[int, list[dict[str, Any]]] = {}
    hv_history_by_tier: dict[int, list[list[float]]] = {}
    for entry in sorted_entries:
        fold_frontier_entry(
            frontiers_by_tier,
            hv_history_by_tier,
            int(entry.get("eval_tier", DEFAULT_FRONTIER_TIER)),
            int(entry.get("trial_id")),
            entry,
            ref,
        )

    canonical_tier = int(snapshot_archive.get("canonical_tier") or DEFAULT_FRONTIER_TIER)
    # B5-11: deep-copy only the keys that survive; the fold-owned keys are replaced
    # below (placeholders keep the snapshot's key order).
    rebuilt = _copy_archive_except(snapshot_archive, _FOLD_OWNED_ARCHIVE_KEYS)
    rebuilt["all_entries"] = sorted_entries
    rebuilt["t0_audit"] = copy.deepcopy(t0_audit)
    rebuilt["frontiers_by_tier"] = {
        str(tier): frontier for tier, frontier in sorted(frontiers_by_tier.items())
    }
    rebuilt["hv_history_by_tier"] = {
        str(tier): history for tier, history in sorted(hv_history_by_tier.items())
    }
    rebuilt["frontier"] = copy.deepcopy(frontiers_by_tier.get(canonical_tier, []))
    rebuilt["hypervolume_history"] = copy.deepcopy(
        hv_history_by_tier.get(canonical_tier, [])
    )
    return rebuilt


def _fold_tail_archive_into_snapshot(
    snapshot_archive: dict[str, Any],
    tail_archive: dict[str, Any],
) -> dict[str, Any] | None:
    policy = str(snapshot_archive.get("objective_policy") or LEGACY_OBJECTIVE_POLICY)
    ref = _reference_point_for_archive_policy(policy)
    tail_entries = copy.deepcopy(tail_archive.get("all_entries") or [])
    if not all(isinstance(entry, dict) for entry in tail_entries):
        return None
    # B5-11: one deep copy per snapshot value. The fold-owned keys used to be copied
    # twice (whole-archive deepcopy, then again per key below).
    merged = _copy_archive_except(snapshot_archive, _FOLD_OWNED_ARCHIVE_KEYS)

    frontiers_by_tier = {
        str(tier): copy.deepcopy(frontier)
        for tier, frontier in (snapshot_archive.get("frontiers_by_tier") or {}).items()
        if isinstance(frontier, list)
    }
    hv_history_by_tier = {
        str(tier): copy.deepcopy(history)
        for tier, history in (snapshot_archive.get("hv_history_by_tier") or {}).items()
        if isinstance(history, list)
    }

    all_entries = copy.deepcopy(snapshot_archive.get("all_entries") or [])
    all_entries.extend(tail_entries)
    for entry in tail_entries:
        try:
            tier = int(entry.get("eval_tier", DEFAULT_FRONTIER_TIER))
            trial_id = int(entry.get("trial_id"))
        except (TypeError, ValueError):
            return None
        if not isinstance(entry.get("objectives"), list):
            return None
        fold_frontier_entry(frontiers_by_tier, hv_history_by_tier, str(tier), trial_id, entry, ref)

    canonical_key = str(merged.get("canonical_tier") or DEFAULT_FRONTIER_TIER)
    merged["frontiers_by_tier"] = {
        key: frontiers_by_tier[key] for key in sorted(frontiers_by_tier, key=int)
    }
    merged["hv_history_by_tier"] = {
        key: hv_history_by_tier[key] for key in sorted(hv_history_by_tier, key=int)
    }
    merged["frontier"] = copy.deepcopy(frontiers_by_tier.get(canonical_key, []))
    merged["hypervolume_history"] = copy.deepcopy(
        hv_history_by_tier.get(canonical_key, [])
    )
    merged["all_entries"] = all_entries
    merged["t0_audit"] = copy.deepcopy(snapshot_archive.get("t0_audit") or [])
    merged["t0_audit"].extend(copy.deepcopy(tail_archive.get("t0_audit") or []))
    merged["journal_max_trial_id"] = _max_trial_id(
        merged.get("journal_max_trial_id"),
        tail_archive.get("journal_max_trial_id"),
    )

    merged["exclusions"] = _merge_archive_exclusions(
        merged.get("exclusions") or {},
        tail_archive.get("exclusions") or {},
    )
    merged["supersessions"] = _merge_supersession_meta(
        merged.get("supersessions") or {},
        tail_archive.get("supersessions") or {},
    )
    return merged


def _journal_trial_stats(
    rows: list[dict[str, Any]], through_trial_id: int,
) -> tuple[int, int | None, int | None]:
    tail_trial_count = 0
    tail_max_trial_id: int | None = None
    journal_max_trial_id: int | None = None
    for row in rows:
        trial_id = _trial_id_from_row(row)
        if trial_id is None:
            continue
        if journal_max_trial_id is None or trial_id > journal_max_trial_id:
            journal_max_trial_id = trial_id
        if trial_id > through_trial_id:
            tail_trial_count += 1
            if tail_max_trial_id is None or trial_id > tail_max_trial_id:
                tail_max_trial_id = trial_id
    return tail_trial_count, tail_max_trial_id, journal_max_trial_id


def _rows_for_prefix_replay(
    rows: list[dict[str, Any]], through_trial_id: int,
) -> list[dict[str, Any]]:
    prefix_rows: list[dict[str, Any]] = []
    for row in rows:
        trial_id = _trial_id_from_row(row)
        if trial_id is None:
            prefix_rows.append(row)
        elif trial_id <= through_trial_id:
            prefix_rows.append(row)
    return prefix_rows


def snapshot_fold_scope(snapshot_archive: dict[str, Any]) -> dict[str, Any]:
    """The replay scope a snapshot archive was folded under, from its own record.

    W3: a snapshot folded under an epoch exclusion or a non-legacy objective
    policy can only be verified — and extended by a tail — under that same scope.
    """
    exclusions = snapshot_archive.get("exclusions")
    exclude_before_ts = (
        exclusions.get("exclude_before_ts") if isinstance(exclusions, dict) else None
    )
    return {
        "objective_policy": str(
            snapshot_archive.get("objective_policy") or LEGACY_OBJECTIVE_POLICY
        ),
        "exclude_before_ts": (
            float(exclude_before_ts) if exclude_before_ts is not None else None
        ),
    }


def verify_snapshot_chain(ledger_events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """W3: verify the append-order ``journal_snapshot`` chain end to end.

    Every snapshot must hash-verify, name the previous snapshot's hash as its
    parent (the first one has no parent), and never move ``through_trial_id``
    backwards. Returns ``status`` ``no_snapshots`` / ``ok`` / ``broken`` with one
    entry per defect in ``breaks``. Read-only.
    """
    events = [
        event for _index, event in _snapshot_event_indices(
            [e for e in ledger_events if isinstance(e, dict)]
        )
    ]
    breaks: list[dict[str, Any]] = []
    previous_hash = ""
    previous_through: int | None = None
    for position, event in enumerate(events):
        recorded = str(event.get("snapshot_hash") or "")
        expected = _expected_snapshot_hash(event)
        if not recorded or recorded != expected:
            breaks.append({"position": position, "defect": "hash_mismatch"})
        parent = str(event.get("parent_snapshot_hash") or "")
        if parent != previous_hash:
            breaks.append({
                "position": position,
                "defect": "parent_mismatch",
                "expected_parent": previous_hash,
                "recorded_parent": parent,
            })
        through = _trial_id_from_row({"trial_id": event.get("through_trial_id")})
        if through is None:
            breaks.append({"position": position, "defect": "missing_through_trial_id"})
        elif previous_through is not None and through < previous_through:
            breaks.append({"position": position, "defect": "through_trial_id_regressed"})
        else:
            previous_through = through
        previous_hash = recorded
    return {
        "status": "no_snapshots" if not events else ("broken" if breaks else "ok"),
        "length": len(events),
        "segments": [
            (event.get("snapshot") or {}).get("segment")
            for event in events
            if isinstance((event.get("snapshot") or {}).get("segment"), dict)
        ],
        "breaks": breaks,
        "head_hash": previous_hash,
        "head_through_trial_id": previous_through,
    }


def _prefix_verification_key(
    recorded_hash: str,
    scope: dict[str, Any],
    prefix_trial_rows: list[dict[str, Any]],
    prefix_ledger_events: list[dict[str, Any]],
) -> tuple[Any, ...]:
    """Identity of one prefix comparison. Sound only for an append-only journal held in
    one process (ExperimentJournal appends entries after their last field write and
    corrects through new supersession events): the prefix can then change only by gaining
    rows or ledger events. A snapshot event enters the digest by its recorded hash."""
    tids = [_trial_id_from_row(row) for row in prefix_trial_rows]
    digest = hashlib.sha256()
    for event in prefix_ledger_events:
        if event.get("type") == JOURNAL_SNAPSHOT_EVENT_TYPE:
            part: Any = event.get("snapshot_hash") or event
        else:
            part = event
        digest.update(json.dumps(part, sort_keys=True, default=str).encode("utf-8"))
    return (
        recorded_hash,
        tuple(sorted(scope.items())),
        len(tids),
        min(tids, default=None),
        max(tids, default=None),
        digest.hexdigest(),
    )


def build_snapshot_replay_diagnostic(
    rows: Iterable[dict[str, Any]],
    ledger_events: Iterable[dict[str, Any]],
    *,
    prefix_verification_cache: dict[Any, str] | None = None,
) -> JournalSnapshotReplayDiagnostic:
    """Check whether the latest snapshot can act as a bounded replay prefix.

    This is diagnostics-only. It does not use a snapshot as replay authority and
    does not mutate archive, baseline, journal, or planner state.

    ``prefix_verification_cache`` (opt-in, journal-scoped; B5-M1) holds the outcome of
    the last prefix comparison, so a repeat call on an unchanged prefix skips the full
    prefix replay. Pass it only for a live append-only journal (see
    :func:`_prefix_verification_key`); one-shot readers pass nothing.
    """
    all_ledger_events = [
        event
        for event in ledger_events
        if event.get("type") and "trial_id" not in event
    ]
    snapshot_indices = _snapshot_event_indices(all_ledger_events)
    if not snapshot_indices:
        return JournalSnapshotReplayDiagnostic(status="no_events")

    latest_snapshot_index, latest_event_raw = snapshot_indices[-1]
    latest_event = copy.deepcopy(latest_event_raw)
    try:
        through_trial_id = int(latest_event["through_trial_id"])
    except (KeyError, TypeError, ValueError):
        return JournalSnapshotReplayDiagnostic(
            status="invalid_latest_event",
            event_count=len(snapshot_indices),
            latest_event=latest_event,
            warnings=["latest snapshot event has no usable through_trial_id"],
        )
    snapshot = latest_event.get("snapshot")
    if not isinstance(snapshot, dict):
        return JournalSnapshotReplayDiagnostic(
            status="invalid_latest_event",
            event_count=len(snapshot_indices),
            latest_event=latest_event,
            through_trial_id=through_trial_id,
            warnings=["latest snapshot event has no usable snapshot payload"],
        )

    rows_list = list(rows)
    tail_count, tail_max, journal_max = _journal_trial_stats(rows_list, through_trial_id)
    warnings: list[str] = []
    if journal_max is not None and through_trial_id > journal_max:
        warnings.append(
            f"snapshot through_trial_id {through_trial_id} exceeds journal max "
            f"trial id {journal_max}"
        )
    post_snapshot_prefix_events = [
        event
        for event in all_ledger_events[latest_snapshot_index + 1:]
        if event.get("type") == "supersession"
        and _event_targets_prefix(event, through_trial_id)
    ]
    if post_snapshot_prefix_events:
        warnings.append(
            "post-snapshot supersession targets the snapshot prefix; bounded replay "
            "must fold tail ledger events or rebuild from journal"
        )

    expected_hash = _expected_snapshot_hash(latest_event)
    recorded_hash = str(latest_event.get("snapshot_hash") or "")
    if not recorded_hash:
        hash_status = "missing"
        warnings.append("latest snapshot event has no snapshot_hash")
    elif expected_hash is None:
        hash_status = "uncheckable"
        warnings.append("latest snapshot event hash cannot be recomputed")
    elif recorded_hash == expected_hash:
        hash_status = "match"
    else:
        hash_status = "mismatch"
        warnings.append("latest snapshot_hash does not match event payload")

    status = "hash_verified" if hash_status == "match" else "hash_unverified"
    snapshot_archive = _snapshot_archive_payload(snapshot)
    if snapshot_archive is None:
        warnings.append("latest snapshot payload has no archive view to verify")
    else:
        # Current-policy replay of the PREFIX: prefix trials, the ledger events that
        # preceded the snapshot, and post-snapshot supersessions that retarget the
        # prefix (those are real prefix drift). A post-snapshot event that only
        # touches tail trials belongs to the tail fold; counting it here reported
        # false prefix drift for every tail supersession (W3).
        prefix_trial_rows = [
            row
            for row in _rows_for_prefix_replay(rows_list, through_trial_id)
            if _trial_id_from_row(row) is not None
        ]
        prefix_ledger_events = all_ledger_events[:latest_snapshot_index] + post_snapshot_prefix_events
        scope = snapshot_fold_scope(snapshot_archive)
        key = (
            _prefix_verification_key(recorded_hash, scope, prefix_trial_rows, prefix_ledger_events)
            if prefix_verification_cache is not None
            else None
        )
        outcome = prefix_verification_cache.get(key) if key is not None else None
        if outcome is None:
            try:
                prefix_archive = reconstruct_archive_from_journal_rows(
                    prefix_trial_rows + prefix_ledger_events,
                    None,
                    current_run_only=False,
                    **scope,
                )
            except ValueError:  # unknown recorded objective policy
                prefix_archive = None
            if prefix_archive is None:
                outcome = "empty"
            elif canonical_jsonable(snapshot_archive) == canonical_jsonable(prefix_archive):
                outcome = "match"
            else:
                outcome = "drift"
            if key is not None:
                prefix_verification_cache.clear()
                prefix_verification_cache[key] = outcome
        if outcome == "empty":
            status = "archive_prefix_empty"
            warnings.append("journal prefix replay produced no archive payload")
        elif outcome == "match":
            status = (
                "archive_prefix_match"
                if hash_status == "match"
                else "archive_prefix_hash_unverified"
            )
        else:
            status = "archive_prefix_drift"
            warnings.append(
                "latest snapshot archive payload differs from current policy prefix replay"
            )

    prefix_invalidated = (
        bool(post_snapshot_prefix_events) or status == "archive_prefix_drift"
    )
    if prefix_invalidated:
        bounded_replay_readiness = "prefix_invalidated"
    elif status == "archive_prefix_match" and hash_status == "match":
        bounded_replay_readiness = (
            "current" if tail_count == 0 else "tail_unverified"
        )
        if tail_count:
            warnings.append(
                "journal has post-snapshot trials; bounded replay must verify tail "
                "folding before using the snapshot as current"
            )
    else:
        bounded_replay_readiness = "not_ready"

    return JournalSnapshotReplayDiagnostic(
        status=status,
        bounded_replay_readiness=bounded_replay_readiness,
        event_count=len(snapshot_indices),
        hash_status=hash_status,
        latest_event=latest_event,
        through_trial_id=through_trial_id,
        policy_version=str(latest_event.get("policy_version") or ""),
        snapshot_hash=recorded_hash,
        parent_snapshot_hash=str(latest_event.get("parent_snapshot_hash") or ""),
        tail_trial_count=tail_count,
        tail_max_trial_id=tail_max,
        journal_max_trial_id=journal_max,
        post_snapshot_prefix_event_count=len(post_snapshot_prefix_events),
        warnings=warnings,
    )


def _short_hash(value: str) -> str:
    return value[:12] if value else "n/a"


def format_snapshot_replay_summary(
    diagnostic: JournalSnapshotReplayDiagnostic,
) -> list[str]:
    """Human-readable snapshot replay diagnostics for status/report output."""
    lines = [f"Journal snapshot events: {diagnostic.event_count}"]
    if diagnostic.status == "no_events":
        lines.append("Journal snapshot replay: no snapshot events")
        return lines

    through = diagnostic.through_trial_id
    tail_max = diagnostic.tail_max_trial_id
    lines.append(
        "Latest journal snapshot: "
        f"trial #{through if through is not None else 'n/a'} "
        f"policy={diagnostic.policy_version or 'n/a'} "
        f"hash={_short_hash(diagnostic.snapshot_hash)} "
        f"parent={_short_hash(diagnostic.parent_snapshot_hash)} "
        f"tail_trials={diagnostic.tail_trial_count} "
        f"tail_max={tail_max if tail_max is not None else 'n/a'}"
    )
    lines.append(f"Journal snapshot hash status: {diagnostic.hash_status}")
    lines.append(f"Journal snapshot replay status: {diagnostic.status}")
    lines.append(
        "Journal snapshot bounded replay readiness: "
        f"{diagnostic.bounded_replay_readiness}"
    )
    for warning in diagnostic.warnings:
        lines.append(f"Journal snapshot warning: {warning}")
    return lines
