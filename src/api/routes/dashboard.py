"""Interactive orchestrator dashboard — server topology, active tasks, live streams.

Routes:
    GET  /dashboard                         — single-page HTML UI
    GET  /dashboard/api/topology            — static topology (roles, ports, services)
    GET  /dashboard/api/snapshot            — current state of all slots + counters
    GET  /dashboard/events/stream           — 1Hz SSE: snapshot + recent decisions
    GET  /dashboard/api/task/{task_id}      — full task detail (prompt + REPL history)
    GET  /dashboard/events/task/{task_id}   — 5Hz SSE: live token stream for one task
    POST /dashboard/api/autopilot_control   — operator pause/resume latch

Mostly read-only observer. Polls existing llama-server /slots endpoints and tails
the progress JSONL log; the only mutating endpoint is the explicit operator
pause/resume latch for AutoPilot dispatch.

SSH access: from your laptop, `ssh -L 8000:localhost:8000 daniele@<host>` then
open http://localhost:8000/dashboard.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal
from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

from src.roles import Role
from src.api.routes.dashboard_machine_frame import project_machine_frame
from src.runtime.live_telemetry import (
    live_batch_activity_summary,
    live_telemetry_frame as live_telemetry_frame,
    live_telemetry_sequence,
)
from src.api.routes.dashboard_snapshot import (
    INFLIGHT_MAX_AGE_DEFAULT_S,
    count_log_events as _count_log_events_impl,
    scan_orchestrator_tasks as _scan_orchestrator_tasks_impl,
    scan_recent_decisions as _scan_recent_decisions_impl,
    todays_progress_log as _todays_progress_log_impl,
)
import sys as _sys
from src.api.routes.dashboard_insight_graph import (
    _INSIGHT_GRAPH_DEFAULT_DEPTH,
    _INSIGHT_GRAPH_DEFAULT_LIMIT,
    _INSIGHT_GRAPH_MAX_LIMIT as _INSIGHT_GRAPH_MAX_LIMIT,
    build_insight_graph,
)
from src.api.routes.dashboard_paths import (
    PATHS,
    nonempty_log_mtime,
    DashboardPaths as DashboardPaths,
)
from src.api.routes.dashboard_region_locks import (
    build_region_locks_payload as _build_region_locks_payload,
)
from src.api.routes.dashboard_autopilot import (
    apply_autopilot_control_action as _apply_autopilot_control_action_impl,
    build_autopilot_progress_payload as _build_autopilot_progress_payload,
    build_gepa_status_payload as _build_gepa_status_payload,
    build_pareto_response as _build_pareto_response,
)
from src.api.routes.dashboard_live import (
    annotate_live_observability_frame as _annotate_live_observability_frame_impl,
    build_snapshot_frame as _build_snapshot_frame,
    build_topology_activity_payload as _build_topology_activity_payload,
    build_topology_nodes as _build_topology_nodes_impl,
    poll_all_slots as _poll_all_slots_impl,
)
from src.api.routes.dashboard_freshness import (
    Source as _FreshnessSource,
    attach_degraded_errors as _attach_degraded_errors,
    degraded as _degraded,
    envelope as _freshness_envelope,
    record_degraded as _record_degraded,
    value_consistency as _value_consistency,
)
from src.api.routes.dashboard_panels import (
    PANELS as _PANELS,
    PANELS_BY_KEY as _PANELS_BY_KEY,
    _latest_tap_events_mtime,
)
from src.api.routes.dashboard_tap import (
    _INFERENCE_TAP_EVENTS_PATH,
    _INFERENCE_TAP_PATH,
    _REPL_TAP_PATH,
    _TAP_SENTINEL_PATH,
    _dashboard_tmp_dir,
    _parse_inference_sections,
    _parse_structured_tap_requests,
    _parse_trial_state as _parse_trial_state,
    _read_tail,
    _read_tap_events_tail,
)
from src.api.routes.dashboard_tasks import (
    _find_section_by_objective,
    _find_structured_request_by_id,
    _find_structured_request_by_task_id,
    _image_reference_for_task,
    _objective_for_task,
    _task_events,
    _task_text_snapshot,
    _terminal_answer_for_task,
)
from src.api.routes.dashboard_topology import (
    active_stack_numa_mode,
    active_stack_numa_mode_resolution,
    role_aliases,
    _clean_model_name as _clean_model_name,
    _discover_llama_models as _discover_llama_models,
    _discover_llama_ports,
    _discover_llama_processes as _discover_llama_processes,
    _port_hint,
    _process_info_by_match,
    _role_color,
    base_role,
    expected_stack_services as expected_stack_services,
    manifest_declared_substrate as manifest_declared_substrate,
)
from src.api.routes.dashboard_topology import _load_state_services as _load_state_services_impl
from src.autopilot_core.action_identity import (
    EPHEMERAL_ACTION_KEYS,
    config_fingerprint_from_row as core_config_fingerprint_from_row,
)
from src.autopilot_core.journal_reconstruction import (
    fold_supersession_events as core_fold_supersession_events,
    latest_journal_run_rows as core_latest_journal_run_rows,
    objectives_from_journal_row as core_objectives_from_journal_row,
    parse_journal_ts as core_parse_journal_ts,
    reconstruct_archive_from_journal_rows,
)
from src.autopilot_core.journal_fields import parse_ts as core_parse_era_epoch
from src.autopilot_core.instrument_era_guard import (
    instrument_eras_path,
    load_scoped_era_rows,
)
from src.autopilot_core.learning_exclusions import (
    WITHIN_NOISE_EXCLUSIONS,
)
from src.autopilot_core.pareto_math import (
    dominates as core_pareto_dominates,
    hypervolume as _pareto_hypervolume_impl,
)
from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    LEGACY_OBJECTIVE_POLICY,
    PRE_RESOURCE_LANES_RATE_4D_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICY,
    RESOURCE_LANES_V2_RATE_4D_OBJECTIVE_POLICY,
    TASK_RATE_OBJECTIVE_POLICY,
    quality_from_row,
    seq_task_rate_qph_from_row,
)

# The replay tool owns the canonical counterfactual archive pass and the
# tokens-per-solved derivation. Reuse it for the historical policy comparison
# and companion telemetry rather than reimplementing either calculation.
from src.autopilot_core.task_rate import (
    frontier_for as _task_rate_replay_frontier,
    replay_archive as _task_rate_replay_archive,
    tokens_per_solved_task as _task_rate_tokens_per_solved,
)
from scripts.autopilot.phase_status import (
    build_phase_health_report,
)
from scripts.autopilot.autopilot_restart_advisor import (
    build_restart_advice as _build_autopilot_restart_advice,
)
from scripts.autopilot.state_lock import state_write_lock as state_write_lock

_REPO_ROOT = Path(__file__).resolve().parents[3]

logger = logging.getLogger(__name__)
router = APIRouter()

ORCHESTRATOR_LOG_DIR = _REPO_ROOT / "logs"
PROGRESS_LOG_DIR = ORCHESTRATOR_LOG_DIR / "progress"
AUTOPILOT_LOG = PATHS.autopilot_log
AUTOPILOT_PHASE_PATH = _dashboard_tmp_dir() / "autopilot_phase.json"
ORCHESTRATOR_STATE_PATH = ORCHESTRATOR_LOG_DIR / "orchestrator_state.json"
REPO_READINESS_DIR = Path("/mnt/raid0/llm/epyc-root/data/repo_readiness")
REPO_READINESS_PROGRESS_DIR = Path("/mnt/raid0/llm/epyc-root/progress")


def _load_state_services() -> list[dict[str, Any]]:
    """Wrapper supplying ORCHESTRATOR_STATE_PATH to dashboard_topology helper."""
    return _load_state_services_impl(ORCHESTRATOR_STATE_PATH)


def _stamp(
    payload: dict[str, Any],
    key: str,
    *,
    now: float | None = None,
    errors: Iterable[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Attach a uniform ``_freshness`` envelope to a panel payload, in place.

    Additive and non-breaking — existing keys are untouched, so current frontend
    code keeps working while new code reads ``payload["_freshness"]``. Sources
    and thresholds come from the central ``dashboard_panels`` registry keyed by
    ``key``; an unregistered key (guarded against by ``test_dashboard_panels``)
    degrades to a minimal live envelope rather than crashing the endpoint.
    """
    now = time.time() if now is None else now
    prior_errors = (
        list(payload["_freshness"].get("errors") or [])
        if isinstance(payload.get("_freshness"), dict)
        else []
    )
    spec = _PANELS_BY_KEY.get(key)
    sources = spec.live_sources() if spec is not None else []
    payload["_freshness"] = _freshness_envelope(
        sources, now=now, generated_at=payload.get("generated_at", now)
    )
    if prior_errors:
        _attach_degraded_errors(payload, prior_errors)
    if errors:
        _attach_degraded_errors(payload, errors)
    return payload


def _canonical_role_name(role: Any) -> str:
    raw = str(role or "unknown").split(":", 1)[0]
    return str(Role.from_string(raw) or raw)


def _read_autopilot_phase() -> dict[str, Any]:
    try:
        data = json.loads(AUTOPILOT_PHASE_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _autopilot_phase_health() -> dict[str, Any]:
    try:
        return build_phase_health_report(path=AUTOPILOT_PHASE_PATH)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": "unavailable",
            "path": str(AUTOPILOT_PHASE_PATH),
            "blockers": [f"phase health unavailable: {exc}"],
        }


def _port_role_shape(role_label: Any, port: int | None = None) -> tuple[str, str]:
    """Return the physical topology role and shape serving ``port``.

    Discovery labels are logical names and still contain retired ``.qN``
    suffixes.  NUMA_CONFIG owns physical placement, including auxiliary lanes
    such as unsuffixed ``eval_batch_frontdoor`` on a real half-machine shape.
    """
    label = str(role_label or "")
    if not label:
        return "", ""
    if port is not None:
        try:
            from src.runtime.instance_topology import (
                get_instance_regions,
                topology_instance_for_port,
            )

            owner = topology_instance_for_port(int(port))
            if owner is not None:
                role, idx = owner
                regions = get_instance_regions().get((role, idx), frozenset())
                if regions:
                    return base_role(role), _shape_for_regions(regions)
        except Exception:  # noqa: BLE001 — topology enrichment must fail open
            pass
    raw = label.split(":", 1)[0]
    match = re.match(r"^(.+?)\.(q\d+|half\d+|full)$", raw)
    if match:
        return base_role(match.group(1)), match.group(2)
    match = re.match(r"^(.+?)_(\d+)$", raw)
    if match and match.group(1) == "embedder":
        return base_role(match.group(1)), f"_{match.group(2)}"
    return base_role(raw), ""


def _alias_to_topology_roles(port_roles: dict[int, str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for role_label in set(port_roles.values()):
        role, _shape = _port_role_shape(role_label)
        if not role:
            continue
        try:
            for alias in role_aliases(role):
                alias_base = base_role(str(alias))
                if alias_base:
                    aliases[alias_base] = role
        except Exception:
            continue
    return aliases


def _instance_for_tap_request(
    role_info: dict[str, Any] | None,
    *,
    instance_idx: Any = None,
    instance_shape: Any = None,
) -> dict[str, Any] | None:
    instances = role_info.get("instances") if isinstance(role_info, dict) else None
    if not isinstance(instances, list) or not instances:
        return None
    try:
        idx = int(instance_idx) if instance_idx not in (None, "") else None
    except (TypeError, ValueError):
        idx = None
    if idx is not None:
        for inst in instances:
            try:
                if int(inst.get("idx")) == idx:
                    return inst
            except (AttributeError, TypeError, ValueError):
                continue
    shape = str(instance_shape or "")
    if shape:
        for inst in instances:
            if str(inst.get("shape") or "") == shape:
                return inst
    return instances[0] if isinstance(instances[0], dict) else None


def _enrich_structured_tap_requests(
    requests: list[dict[str, Any]],
    *,
    port_roles: dict[int, str] | None = None,
    region_locks: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fill missing topology/lock metadata for dashboard display.

    Older tap events can carry only the logical role and backend port. The live
    tap panel can still show them, but the CPU-region grid needs the physical
    lock role, instance shape, and regions to reconcile with /proc locks.
    """
    if not requests:
        return requests
    # Fail open: the enrichment pulls from the locks/topology domain, and the
    # tap panel's CONTENT must keep rendering even when that domain is broken —
    # tap requests without lock metadata beat an empty tap panel.
    try:
        port_roles = port_roles if port_roles is not None else _port_roles_cached()
        region_locks = region_locks if region_locks is not None else _region_locks_cached()
        by_role = region_locks.get("by_role") if isinstance(region_locks, dict) else {}
        by_role = by_role if isinstance(by_role, dict) else {}
        alias_to_topology = _alias_to_topology_roles(port_roles)
        enriched: list[dict[str, Any]] = []
        for req in requests:
            out = dict(req)
            try:
                port = int(out.get("port")) if out.get("port") not in (None, "") else None
            except (TypeError, ValueError):
                port = None
            port_role, port_shape = (
                _port_role_shape(port_roles.get(port, ""), port) if port is not None else ("", "")
            )
            logical_role = base_role(str(out.get("role") or ""))
            topology_role = (
                str(out.get("topology_role") or "")
                or alias_to_topology.get(logical_role, "")
                or port_role
                or logical_role
            )
            lock_role = str(out.get("lock_role") or "") or topology_role
            if topology_role and not out.get("topology_role"):
                out["topology_role"] = topology_role
            if lock_role and not out.get("lock_role"):
                out["lock_role"] = lock_role

            role_info = by_role.get(lock_role) or by_role.get(topology_role)
            inst = _instance_for_tap_request(
                role_info,
                instance_idx=out.get("instance_idx"),
                instance_shape=out.get("instance_shape") or port_shape,
            )
            if inst is not None:
                if out.get("instance_idx") in (None, "") and inst.get("idx") is not None:
                    out["instance_idx"] = inst.get("idx")
                if not out.get("instance_shape") and inst.get("shape"):
                    out["instance_shape"] = inst.get("shape")
                if not out.get("instance_regions") and inst.get("regions"):
                    out["instance_regions"] = list(inst.get("regions") or [])
            enriched.append(out)
        return enriched
    except Exception:
        return requests


def _latest_matching_file(root: Path, pattern: str) -> Path | None:
    try:
        candidates = [path for path in root.glob(pattern) if path.is_file()]
    except OSError:
        return None
    if not candidates:
        return None
    # Tie-break on name: dated report names sort chronologically, and files
    # written within one filesystem timestamp tick would otherwise tie on mtime
    # and resolve by glob order (nondeterministic).
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _latest_matching_file_by_name(root: Path, pattern: str) -> Path | None:
    """Pick the newest dated report by filename (tie-broken on mtime)."""
    try:
        candidates = [path for path in root.glob(pattern) if path.is_file()]
    except OSError:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.name, path.stat().st_mtime_ns))


def _load_json_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _repo_readiness_summary(
    *,
    data_dir: Path | None = None,
    progress_dir: Path | None = None,
    top_n: int = 12,
) -> dict[str, Any]:
    data_dir = data_dir or REPO_READINESS_DIR
    progress_dir = progress_dir or REPO_READINESS_PROGRESS_DIR
    report_path = _latest_matching_file(data_dir, "repo_readiness_[0-9]*.json")
    queue_path = _latest_matching_file(data_dir, "repo_readiness_remediation_queue_*.json")
    report = _load_json_file(report_path)
    queue = _load_json_file(queue_path)
    queue_items = [item for item in queue.get("items", []) if isinstance(item, dict)]
    priority_counts: dict[str, int] = {}
    for item in queue_items:
        priority = str(item.get("priority") or "unknown")
        priority_counts[priority] = priority_counts.get(priority, 0) + 1
    top_items = sorted(
        queue_items,
        key=lambda item: (
            str(item.get("priority") or "P9"),
            str(item.get("repo") or ""),
            str(item.get("criterion_id") or ""),
        ),
    )[:top_n]
    markdown_path = _latest_matching_file_by_name(
        progress_dir,
        "*/repo-readiness-remediation-*.md",
    ) or _latest_matching_file_by_name(
        progress_dir,
        "repo-readiness-remediation-*.md",
    )
    repos = report.get("repos") if isinstance(report.get("repos"), dict) else {}
    return {
        "available": bool(report or queue),
        "authority": "advisory",
        "autopilot_gate": False,
        "report_path": str(report_path) if report_path else None,
        "queue_path": str(queue_path) if queue_path else None,
        "markdown_path": str(markdown_path) if markdown_path else None,
        "generated_at": queue.get("generated_at") or report.get("generated_at"),
        "portfolio_level": (report.get("portfolio") or {}).get("maturity")
        if isinstance(report.get("portfolio"), dict)
        else None,
        "repo_levels": {
            repo: data.get("maturity")
            for repo, data in sorted(repos.items())
            if isinstance(data, dict)
        },
        "queue_version": queue.get("version"),
        "item_count": queue.get("item_count", len(queue_items) if queue_items else 0),
        "priority_counts": priority_counts,
        "top_items": top_items,
    }


def _structured_tap_active(structured_requests: list[dict[str, Any]]) -> bool:
    """True only when structured tap evidence shows current live inference.

    The sentinel file can outlive the request that created it, and tailed
    structured records intentionally retain quiet/stalled history for diagnosis.
    Treat only non-quiet running records as active so the dashboard does not
    present old planner/eval requests as live work after AutoPilot stops.
    """
    for req in structured_requests:
        if str(req.get("status") or "").lower() != "running":
            continue
        quiet_s = req.get("quiet_s")
        try:
            if quiet_s is not None and float(quiet_s) >= 15.0:
                continue
        except (TypeError, ValueError):
            pass
        return True
    return False


# Widen the tail read only for lock-holder recovery (below). The live panel
# parses a fixed ~1 MB tail; under autopilot-eval load inference_tap_events.jsonl
# rotates at 512 MB every day or two, so 1 MB spans only seconds. A request that
# holds a CPU-region lock but is briefly between visible tap events (a long
# prompt-prefill emitting no chunks yet, while concurrent cross-role chunk
# traffic pushes its `start` event past the tail) is genuinely live yet absent
# from the parsed set, and the dashboard mis-renders it as an "off-tap holder".
_OFFWINDOW_RECOVERY_BYTES = 8 * 1024 * 1024


def _tap_request_role_keys(req: dict[str, Any]) -> set[str]:
    """Role identifiers a parsed tap request can match a lock holder on.

    Mirrors the client's `structuredTapMatchesLockHolder`: a holder role matches
    if it equals the request's lock_role, topology_role, role, or base_role(role).
    """
    keys: set[str] = set()
    for key in (req.get("lock_role"), req.get("topology_role"), req.get("role")):
        if key:
            keys.add(str(key))
    role = req.get("role")
    if role:
        keys.add(base_role(str(role)))
    return keys


def _lock_holder_identities(
    region_locks: dict[str, Any] | None,
) -> list[tuple[str, int, tuple[str, ...]]]:
    """(role, instance_idx, holder_pids) for every instance currently holding a
    CPU-region lock, read from the /proc-derived region_locks payload.

    Region locks are fcntl.flock locks surfaced via /proc/locks (see
    src.runtime.cpu_region_lock), so the kernel drops them the instant the owning
    process exits — a holder here is ALWAYS a live dispatch, never an orphan.
    """
    by_role = region_locks.get("by_role") if isinstance(region_locks, dict) else None
    if not isinstance(by_role, dict):
        return []
    out: list[tuple[str, int, tuple[str, ...]]] = []
    for role, bucket in by_role.items():
        if not isinstance(bucket, dict):
            continue
        pids_by_idx: dict[int, set[str]] = {}
        for region in bucket.get("regions", []) or []:
            if not isinstance(region, dict) or not region.get("held"):
                continue
            pids = [str(p) for p in (region.get("holder_pids") or [])]
            for idx in region.get("holder_instance_idxs") or []:
                if str(idx).lstrip("-").isdigit():
                    pids_by_idx.setdefault(int(idx), set()).update(pids)
        for idx, pids in pids_by_idx.items():
            out.append((str(role), idx, tuple(sorted(pids))))
    return out


def _recover_offwindow_lock_holder_requests(
    parsed_requests: list[dict[str, Any]],
    region_locks: dict[str, Any] | None,
    *,
    max_requests: int,
    now_epoch: float,
) -> list[dict[str, Any]]:
    """Fold genuinely-running lock holders that aged out of the live tail back in.

    Matches the client's holder↔request rule (role AND (instance_idx OR pid)):
    for any active region-lock holder with no matching parsed request, read a
    wider reverse window (`_OFFWINDOW_RECOVERY_BYTES`) once and merge its newest
    still-running request. This is what stops the false "off-tap CPU-region
    holder" cards for autopilot eval / numeric_trial traffic — which IS tapped,
    but whose `start` event scrolls out of the 1 MB window during a long prefill
    (tap events stamp os.getpid(), the same process that holds the flock, so the
    holder pid and the tap pid are the same worker).

    Bounded on purpose: the wider read runs only when a holder is otherwise
    invisible (rare — a streaming holder stays in the 1 MB window via its chunk
    events), so the common path pays nothing beyond a couple of set builds.
    """
    holders = _lock_holder_identities(region_locks)
    if not holders:
        return parsed_requests

    represented: set[tuple[str, int]] = set()
    represented_role_pids: set[tuple[str, str]] = set()
    for req in parsed_requests:
        pid = req.get("pid")
        role_keys = _tap_request_role_keys(req)
        if pid not in (None, ""):
            represented_role_pids.update((role_key, str(pid)) for role_key in role_keys)
        idx_raw = req.get("instance_idx")
        if not str(idx_raw if idx_raw is not None else "").lstrip("-").isdigit():
            continue
        idx = int(idx_raw)
        for role_key in role_keys:
            represented.add((role_key, idx))

    unmatched = {
        (role, idx)
        for role, idx, pids in holders
        if (role, idx) not in represented
        and not any((role, str(pid)) in represented_role_pids for pid in pids)
    }
    if not unmatched:
        return parsed_requests

    wide_tail = _read_tap_events_tail(
        _INFERENCE_TAP_EVENTS_PATH, max_bytes=_OFFWINDOW_RECOVERY_BYTES
    )
    if not wide_tail:
        return parsed_requests

    seen_ids = {str(r.get("request_id") or "") for r in parsed_requests}
    recovered: list[dict[str, Any]] = []
    # _parse_structured_tap_requests returns most-recent-updated first, so the
    # first running match for a holder is its newest request.
    for req in _parse_structured_tap_requests(
        wide_tail, max_requests=max_requests, now_epoch=now_epoch
    ):
        if not unmatched:
            break
        if req.get("status") == "complete":
            continue
        rid = str(req.get("request_id") or "")
        if rid in seen_ids:
            continue
        idx_raw = req.get("instance_idx")
        if not str(idx_raw if idx_raw is not None else "").lstrip("-").isdigit():
            continue
        idx = int(idx_raw)
        matched = next(
            (
                (role_key, idx)
                for role_key in _tap_request_role_keys(req)
                if (role_key, idx) in unmatched
            ),
            None,
        )
        if matched is None:
            continue
        recovered.append(req)
        seen_ids.add(rid)
        unmatched.discard(matched)
    return recovered + parsed_requests if recovered else parsed_requests


def _structured_tap_requests_for_dashboard(
    *,
    max_requests: int,
    now_epoch: float | None = None,
    region_locks: dict[str, Any] | None = None,
    port_roles: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Read, parse, and enrich structured tap rows for live dashboard panels."""
    structured_tail = _read_tap_events_tail(_INFERENCE_TAP_EVENTS_PATH, max_bytes=1024 * 1024)
    now = time.time() if now_epoch is None else now_epoch
    structured_requests = _parse_structured_tap_requests(
        structured_tail,
        max_requests=max_requests,
        now_epoch=now,
    )
    # Resolve the region-lock frame once, then reconcile it against the parsed
    # window: recover live holders whose tap events aged out of the fixed tail
    # (else they surface as false "off-tap holder" cards) before enriching with
    # lock metadata off that same frame.
    resolved_locks = region_locks if region_locks is not None else _region_locks_cached()
    structured_requests = _recover_offwindow_lock_holder_requests(
        structured_requests,
        resolved_locks,
        max_requests=max_requests,
        now_epoch=now,
    )
    enriched = _enrich_structured_tap_requests(
        structured_requests,
        port_roles=port_roles,
        region_locks=resolved_locks,
    )
    # Live prefill/decode progress from the last /slots sample (RTG-47): the
    # tap is silent through a long prefill, but the slot knows how many prompt
    # tokens it has ingested. Attach-only-from-fresh-evidence; see the helper.
    return _attach_slot_progress(enriched, now=now)


# ---------------------------------------------------------------------------
# Inference taps — live prompt + response stream written by autopilot's
# seeding harness to /mnt/raid0/llm/tmp/*. These are the same files the
# autopilot --tui tails. Reading them is cheap (just stat + seek-to-end)
# and gives us the full token stream + REPL history for free.
# ---------------------------------------------------------------------------


@router.get("/dashboard/api/live_lineup")
async def dashboard_live_lineup(refresh: bool = False) -> dict[str, Any]:
    """Live model lineup derived from /props + /proc, with registry drift."""
    from src.runtime.live_lineup import load_live_lineup, publish_live_lineup_and_log_drift

    data = (
        await asyncio.to_thread(publish_live_lineup_and_log_drift, None, min_refresh_interval_s=0.0)
        if refresh
        else load_live_lineup()
    )
    return data or {"status": "absent", "drift": [], "drift_count": 0, "ports": {}, "roles": {}}


@router.get("/dashboard/api/inference_tap")
async def inference_tap_snapshot(max_sections: int = 20) -> JSONResponse:
    """Return parsed inference sections + current prompt + REPL tail.

    Source: /mnt/raid0/llm/tmp/{inference_tap.log, autopilot_prompt_tap.txt,
    repl_tap.log} — the same files autopilot_tui.py tails.
    """
    inference_tail = _read_tail(_INFERENCE_TAP_PATH, max_bytes=512 * 1024)
    sections = _parse_inference_sections(inference_tail, max_sections=max_sections)
    now_epoch = time.time()
    structured_requests = _structured_tap_requests_for_dashboard(
        max_requests=max_sections,
        now_epoch=now_epoch,
    )
    tap_active = _structured_tap_active(structured_requests)
    repl_tail = _read_tail(_REPL_TAP_PATH, max_bytes=64 * 1024)
    # Just take the last ~3000 chars of REPL for compactness
    repl_tail = repl_tail[-3000:] if repl_tail else ""

    # File mtimes — surface staleness
    def mtime(p: Path) -> float | None:
        try:
            return p.stat().st_mtime
        except Exception:
            return None

    return JSONResponse(
        _stamp(
            {
                "tap_active": tap_active,
                "tap_sentinel_active": _TAP_SENTINEL_PATH.exists(),
                "inference_sections": sections,
                "structured_requests": structured_requests,
                "inference_tap_mtime": mtime(_INFERENCE_TAP_PATH),
                # Shard-aware: right after a 512MB rotation the base file is missing
                # until the next append; the newest shard's mtime is the truth.
                "structured_tap_mtime": _latest_tap_events_mtime(),
                "repl_tail": repl_tail,
                "repl_tap_mtime": mtime(_REPL_TAP_PATH),
                "now": now_epoch,
            },
            "inference_tap",
            now=now_epoch,
        )
    )


@router.get("/dashboard/api/contention")
async def contention_gate_snapshot(request: Request) -> JSONResponse:
    """Cross-role admission-gate metrics + per-role scheduling state.

    2026-05-24 cross-role-bw-aware-routing. Returns:
      - matrix_status: "ok"|"missing"|"stale"|"invalid"
      - active_decodes_by_role: {role: count} from region-lock holders
      - contention_blocked_count: {"roleA+roleB": int}
      - contention_wait_seconds: cumulative
      - contention_timeout_count, contention_admitted_count, etc.
      - per_role_scheduling: {role: {quarter_preference_order, migrations_started,
            migration_failures, kv_migration: {enabled, dispatch_path, ...}}}
          for every role backed by ConcurrencyAwareBackend
      - generated_at: time.time() for client cache-busting
    """
    import time as _time

    try:
        from src.scheduling.contention_gate import get_gate

        snap = get_gate().metrics_snapshot()
    except Exception as exc:  # noqa: BLE001
        snap = {"error": str(exc), "matrix_status": "unavailable"}
    try:
        from src.metrics import migration_counters

        snap["migration_counters"] = migration_counters.snapshot()
    except Exception as exc:  # noqa: BLE001
        snap["migration_counters"] = {"error": str(exc)}
    try:
        from src.metrics import stream_degeneration

        snap["stream_degeneration"] = stream_degeneration.snapshot()
    except Exception as exc:  # noqa: BLE001
        snap["stream_degeneration"] = {"error": str(exc)}
    try:
        from src.metrics import tool_call_parse_retry

        snap["tool_call_parse_retry"] = tool_call_parse_retry.snapshot()
    except Exception as exc:  # noqa: BLE001
        snap["tool_call_parse_retry"] = {"error": str(exc)}

    # Per-role scheduling state (quarter preference + migration counts).
    # Fetched here because it lives on app.state.llm_primitives._backends,
    # which is per-request-injectable but not module-singleton.
    per_role: dict[str, Any] = {}
    try:
        # The ConcurrencyAwareBackend (which holds migration counters / placement state) lives on
        # the REAL-inference primitives (state._real_primitives, lazily built by _init_primitives
        # with the full:-prefixed server_urls), NOT the startup state.llm_primitives (constructed
        # without server_urls → no backends). Prefer the real one so per_role_scheduling actually
        # reflects live CAB placement/migrations (J2/J3 observability fix, 2026-05-27).
        primitives = getattr(request.app.state, "_real_primitives", None) or getattr(
            request.app.state, "llm_primitives", None
        )
        if primitives is None:
            from src.api.state import get_state

            api_state = get_state()
            primitives = getattr(api_state, "_real_primitives", None) or getattr(
                api_state, "llm_primitives", None
            )
        if primitives is not None:
            for role, backend in getattr(primitives, "_backends", {}).items():
                if not hasattr(backend, "_quarter_preference_order"):
                    continue
                per_role[role] = {
                    "quarter_preference_order": list(
                        getattr(backend, "_quarter_preference_order", [])
                    ),
                    "migrations_started": int(getattr(backend, "_migrations", 0)),
                    "migration_failures": int(getattr(backend, "_migration_failures", 0)),
                    # WP-4 reverse migration (quarter→full on load drop) — surfaced for J2/J3
                    # observation (forward = migrations_started above; this is the reverse leg).
                    "reverse_migrations": int(
                        sum((getattr(backend, "_reverse_migration_counts", {}) or {}).values())
                    ),
                    "kv_migration": (
                        backend.kv_migration_status()
                        if hasattr(backend, "kv_migration_status")
                        else {}
                    ),
                }
    except Exception as exc:  # noqa: BLE001
        per_role = {"_error": str(exc)}
    snap["per_role_scheduling"] = per_role
    snap["generated_at"] = _time.time()
    return JSONResponse(_stamp(snap, "contention", now=snap["generated_at"]))


# ── region_locks helpers (module-scope so tests can import) ─────────────


def _shape_for_regions(regs: "frozenset[str] | set[str] | list[str]") -> str:
    """Canonical column-bucket name for an instance covering `regs`.

    Returns one of: "full" (all 4 quarters), "half0" (q0+q1), "half1"
    (q2+q3), "q0".."q3" (single quarter), or "+".join(sorted(regs)) as
    a fallback for exotic shapes not yet in NUMA_CONFIG.
    """
    rs = set(regs)
    if rs == {"q0", "q1", "q2", "q3"}:
        return "full"
    if rs == {"q0", "q1"}:
        return "half0"
    if rs == {"q2", "q3"}:
        return "half1"
    if len(rs) == 1:
        return next(iter(rs))
    return "+".join(sorted(rs))


def _panel_shapes_from_matrix(sr, primary_shape: str) -> set[str]:
    """Within-role shapes the contention matrix marks CO-PLACEABLE for a role.

    NOTE: as of the 2026-07-10 region-locks-grid fix this no longer gates the
    panel's visible shapes — the grid shows every configured instance so live
    heavy-role quarters (no co-placement pairs) still appear. Retained as the
    canonical reader of `same_role` co-placement semantics for future use.

    Strict interpretation:
      - sr is None                       → empty set (role not in matrix → hide)
      - sr has no instance_pairs         → {primary_shape} (single-instance or
                                            'primary only' roles like ingest)
      - sr has instance_pairs            → union of all a/b labels, with the
                                            matrix's "full" alias translated to
                                            the role's primary shape

    `primary_shape` is the canonical shape of the role's idx=0 NUMA_CONFIG
    instance ("full", "half0", "half1", or "qN") — i.e. what the matrix means
    when it says "full" for that specific role.
    """
    if sr is None:
        return set()
    if not sr.instance_pairs:
        return {primary_shape}
    out: set[str] = set()
    for ip in sr.instance_pairs:
        for label in (ip.a, ip.b):
            out.add(primary_shape if label == "full" else label)
    return out


def _resolve_pid_to_instance_idx(
    role_pid_regions: dict[str, dict[str, set[str]]],
    role_instances_by_regions: dict[str, dict["frozenset[str]", int]],
) -> dict[tuple[str, str], int]:
    """Map each (role, pid) to its NUMA_CONFIG instance idx by matching the
    set of regions the PID currently holds against the role's instance
    region-sets.

    Each NUMA_CONFIG instance has a unique region set within a role, so
    holding {q0,q1} unambiguously identifies the half0 instance, etc.
    Locks are acquired by orchestrator uvicorn workers (not llama-server
    processes), so this region-set-based lookup is the only reliable
    way to attribute holders to instances.
    """
    out: dict[tuple[str, str], int] = {}
    for role, pid_regs in role_pid_regions.items():
        region_map = role_instances_by_regions.get(role) or {}
        for pid, regs in pid_regs.items():
            idx = region_map.get(frozenset(regs))
            if idx is not None:
                out[(role, pid)] = idx
    return out


def _region_lock_blocked_by_roles(
    row_role: str,
    active_roles: set[str],
    matrix: Any | None,
) -> list[str]:
    """Roles whose active locks should render as wait/blocking for row_role.

    Same-role overlaps are always real lock waits because the lock files are
    keyed by (role, region). Cross-role overlaps follow the contention matrix:
    allow means concurrent dispatch is expected, queue/block means the row role
    would wait behind that holder for background/autopilot traffic.
    """
    blocked: set[str] = set()
    for holder_role in active_roles:
        if not holder_role:
            continue
        if holder_role == row_role:
            blocked.add(holder_role)
            continue
        if matrix is None:
            blocked.add(holder_role)
            continue
        try:
            from src.scheduling.contention import PairDecision, TrafficClass, pair_policy

            decision = pair_policy(
                row_role,
                holder_role,
                TrafficClass.BACKGROUND,
                matrix=matrix,
            )
        except Exception:
            blocked.add(holder_role)
            continue
        if decision != PairDecision.ALLOW:
            blocked.add(holder_role)
    return sorted(blocked)


def _occupancy_tokens(occupancy: dict[str, Any] | None) -> tuple[str, ...]:
    """Stable identity for one occupancy-ledger observation."""
    entries = occupancy.get("entries") if isinstance(occupancy, dict) else []
    if not isinstance(entries, list):
        return ()
    return tuple(
        sorted(
            str(entry.get("token") or "")
            for entry in entries
            if isinstance(entry, dict) and entry.get("token")
        )
    )


def _occupancy_instance_pairs(
    occupancy: dict[str, Any] | None,
    *,
    shared_only: bool = False,
) -> set[tuple[str, int]]:
    """Return exact ``(role, instance_idx)`` leases from the occupancy ledger."""
    entries = occupancy.get("entries") if isinstance(occupancy, dict) else []
    if not isinstance(entries, list):
        return set()
    pairs: set[tuple[str, int]] = set()
    for entry in entries:
        if not isinstance(entry, dict) or (shared_only and not entry.get("shared")):
            continue
        role = str(entry.get("role") or "")
        idx = entry.get("instance_idx")
        if role and str(idx if idx is not None else "").lstrip("-").isdigit():
            pairs.add((role, int(idx)))
    return pairs


def _proc_instance_pairs(by_role: dict[str, Any]) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for role, bucket in by_role.items():
        if not isinstance(bucket, dict):
            continue
        for idx in bucket.get("proc_active_instance_idxs", bucket.get("active_instance_idxs", [])):
            if str(idx).lstrip("-").isdigit():
                pairs.add((str(role), int(idx)))
    return pairs


def _lock_root_provenance(tmp_dir: Path) -> dict[str, Any]:
    """Describe whether region-lock telemetry is rooted in a test sandbox."""
    path = str(tmp_dir)
    normalized = path.replace("\\", "/").lower()
    suspicious_test_root = any(
        marker in normalized
        for marker in ("/pytest-of-", "/pytest-", "/.pytest_tmp/", "/pytest_tmp/")
    )
    if os.environ.get("ORCHESTRATOR_TMP_DIR"):
        source = "ORCHESTRATOR_TMP_DIR"
    elif os.environ.get("ORCHESTRATOR_PATHS_TMP_DIR"):
        source = "ORCHESTRATOR_PATHS_TMP_DIR"
    else:
        source = "default"
    issue = ""
    if suspicious_test_root:
        issue = (
            "region-lock root points into a pytest temporary directory; "
            "serving-process placement telemetry has invalid production provenance"
        )
    return {
        "path": path,
        "source": source,
        "suspicious_test_root": suspicious_test_root,
        "valid_for_production": not suspicious_test_root,
        "issue": issue,
    }


def _placement_telemetry_status(
    *,
    activity: dict[int, dict[str, Any]],
    port_roles: dict[int, str],
    region_locks: dict[str, Any],
) -> dict[str, Any]:
    """Compare live CPU `/slots` roles with the canonical placement lease.

    The sources are sampled sequentially, so disagreement is telemetry to
    surface, not permission to rewrite either fact. A stable disagreement is
    exactly the placement-vs-dashboard failure class operators need to see.
    """
    by_role = region_locks.get("by_role") if isinstance(region_locks, dict) else {}
    lock_roles = set(by_role) if isinstance(by_role, dict) else set()
    busy_roles: set[str] = set()
    busy_ports: dict[str, list[int]] = {}
    capacity_observations: list[dict[str, Any]] = []
    matrix = region_locks.get("display_matrix") if isinstance(region_locks, dict) else {}
    matrix_rows = matrix.get("rows") if isinstance(matrix, dict) else []
    configured_capacity: dict[tuple[str, str], int] = {}
    if isinstance(matrix_rows, list):
        for row in matrix_rows:
            if not isinstance(row, dict):
                continue
            row_role = _canonical_role_name(row.get("role"))
            cells = row.get("cells")
            if not row_role or not isinstance(cells, list):
                continue
            for cell in cells:
                if not isinstance(cell, dict) or cell.get("capacity") is None:
                    continue
                shape = str(cell.get("shape") or "")
                if shape:
                    configured_capacity[(row_role, shape)] = max(1, int(cell.get("capacity") or 1))
    for raw_port, slot_state in activity.items():
        if not isinstance(slot_state, dict):
            continue
        try:
            port = int(raw_port)
        except (TypeError, ValueError):
            continue
        role, shape = _port_role_shape(port_roles.get(port, ""), port)
        role = _canonical_role_name(role)
        if role and role in lock_roles and int(slot_state.get("n_active") or 0) > 0:
            busy_roles.add(role)
            busy_ports.setdefault(role, []).append(port)
        observed_capacity = max(0, int(slot_state.get("n_total") or 0))
        expected_capacity = configured_capacity.get((role, shape or "full"))
        if role and expected_capacity is not None and observed_capacity > 0:
            capacity_observations.append(
                {
                    "role": role,
                    "shape": shape or "full",
                    "port": port,
                    "configured": expected_capacity,
                    "observed": observed_capacity,
                    "matches": observed_capacity == expected_capacity,
                }
            )

    occupancy = region_locks.get("occupancy") if isinstance(region_locks, dict) else {}
    lease_roles = {role for role, _idx in _occupancy_instance_pairs(occupancy)}
    coherence = region_locks.get("coherence") if isinstance(region_locks, dict) else {}
    region_status = str((coherence or {}).get("status") or "unknown")
    lock_root = region_locks.get("lock_root") if isinstance(region_locks, dict) else {}
    provenance_invalid = bool(isinstance(lock_root, dict) and lock_root.get("suspicious_test_root"))
    capacity_conflicts = [item for item in capacity_observations if not item["matches"]]
    conflict = bool(busy_roles and lease_roles and busy_roles != lease_roles)
    if provenance_invalid:
        status = "invalid_provenance"
    elif conflict:
        status = "conflict"
    elif capacity_conflicts:
        status = "capacity_conflict"
    elif region_status == "transition":
        status = "transition"
    elif busy_roles == lease_roles or (not busy_roles and not lease_roles):
        status = "coherent"
    else:
        status = "uncorroborated"
    return {
        "status": status,
        "conflict": conflict,
        "provenance_invalid": provenance_invalid,
        "lock_root": lock_root if isinstance(lock_root, dict) else {},
        "capacity_observations": capacity_observations,
        "capacity_conflicts": capacity_conflicts,
        "busy_roles": sorted(busy_roles),
        "busy_ports": {role: sorted(ports) for role, ports in sorted(busy_ports.items())},
        "lease_roles": sorted(lease_roles),
        "region_lock_status": region_status,
        "observed_at": time.time(),
    }


def _placement_frame_signature(region_locks: dict[str, Any]) -> tuple[Any, ...]:
    """Identity of placement ownership at one side of a `/slots` sample."""
    occupancy = region_locks.get("occupancy") if isinstance(region_locks, dict) else {}
    entries = occupancy.get("entries") if isinstance(occupancy, dict) else []
    leases = tuple(
        sorted(
            (
                str(entry.get("token") or ""),
                str(entry.get("role") or ""),
                int(entry.get("instance_idx") or 0),
                int(entry.get("capacity") or 1),
                bool(entry.get("shared")),
            )
            for entry in (entries if isinstance(entries, list) else [])
            if isinstance(entry, dict)
        )
    )
    global_lock = region_locks.get("global_lock") if isinstance(region_locks, dict) else {}
    global_pids = tuple(sorted(str(pid) for pid in ((global_lock or {}).get("holder_pids") or [])))
    return leases, global_pids


async def _sample_slots_with_placement_window(
    active_mode: str,
    *,
    max_attempts: int = 2,
    ports: list[int] | None = None,
) -> dict[str, Any]:
    """Bracket `/slots` with placement reads and retry one torn window.

    The raw signals are never coerced. A stable bracket certifies that any
    lease-vs-backend count difference is a real lifecycle-stage difference;
    an unstable bracket remains explicitly torn after the bounded retry.
    """
    attempts = max(1, int(max_attempts))
    result: dict[str, Any] = {}
    for attempt in range(1, attempts + 1):
        frame_started_at = time.time()
        placement_before = await asyncio.to_thread(_region_locks_payload, active_mode)
        placement_before_at = time.time()
        slots_started_at = time.time()
        if ports is not None:
            try:
                slots_by_port, slots_poll_meta = await _poll_all_slots(ports=ports)
            except TypeError:
                slots_by_port, slots_poll_meta = await _poll_all_slots()
        else:
            slots_by_port, slots_poll_meta = await _poll_all_slots()
        slots_completed_at = time.time()
        placement_after = await asyncio.to_thread(_region_locks_payload, active_mode)
        placement_after_at = time.time()
        stable = _placement_frame_signature(placement_before) == _placement_frame_signature(
            placement_after
        )
        result = {
            "attempt": attempt,
            "max_attempts": attempts,
            "frame_started_at": frame_started_at,
            "placement_before": placement_before,
            "placement_before_at": placement_before_at,
            "slots_by_port": slots_by_port,
            "slots_poll_meta": slots_poll_meta,
            "slots_started_at": slots_started_at,
            "slots_completed_at": slots_completed_at,
            "placement_after": placement_after,
            "placement_after_at": placement_after_at,
            "placement_stable": stable,
        }
        # Retrying unavailable slots would turn an explicit unknown into delay,
        # not knowledge. Retry only a genuinely torn ownership window.
        if stable or attempt >= attempts:
            break
    return result


def _annotate_live_observability_frame(
    *,
    region_locks: dict[str, Any],
    activity: dict[int, dict[str, Any]],
    port_roles: dict[int, str],
    structured_requests: list[dict[str, Any]],
    placement_telemetry: dict[str, Any],
    sample: dict[str, Any],
    tap_observed_at: float,
    event_frame: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _annotate_live_observability_frame_impl(_sys.modules[__name__], region_locks=region_locks, activity=activity, port_roles=port_roles, structured_requests=structured_requests, placement_telemetry=placement_telemetry, sample=sample, tap_observed_at=tap_observed_at, event_frame=event_frame)


def _filter_instance_regions_for_mode(
    topology: dict[tuple[str, int], frozenset[str]],
    numa_mode: str,
) -> dict[tuple[str, int], frozenset[str]]:
    """Mirror stack_manifest._filter_by_numa_mode for region-lock rendering."""
    if numa_mode == "both":
        return topology
    try:
        from scripts.server.stack_numa import NUMA_CONFIG
    except Exception:
        return topology

    out: dict[tuple[str, int], frozenset[str]] = {}
    for (role, idx), regs in topology.items():
        cfg = NUMA_CONFIG.get(role) if isinstance(NUMA_CONFIG, dict) else None
        full_idx = cfg.get("full_instance_idx") if isinstance(cfg, dict) else None
        instances = cfg.get("instances") if isinstance(cfg, dict) else None
        if not isinstance(full_idx, int) or not isinstance(instances, list) or len(instances) <= 1:
            out[(role, idx)] = regs
            continue
        if numa_mode == "full" and idx == full_idx:
            out[(role, idx)] = regs
        elif numa_mode == "quarter" and idx != full_idx:
            out[(role, idx)] = regs
    return out


# Degraded fallback only when orchestration/derived/stack_priors.yaml is unavailable.
# Live GPU residency is derived from generated stack priors (serving.launch.runtime.flags.device
# / gpu_host_lane) via `_gpu_resident_roles()`.
_FALLBACK_GPU_RESIDENT_ROLES = frozenset(
    {
        "architect_critic",
        "coder_escalation",
        "ingest_long_context",
    }
)
_GPU_RESIDENT_ROLES_CACHE: tuple[str, int | None, frozenset[str]] | None = None


def _gpu_resident_roles(stack_priors_path: Path | None = None) -> frozenset[str]:
    """Derive GPU-resident serving roles from generated stack priors.

    Falls back to ``_FALLBACK_GPU_RESIDENT_ROLES`` only when the generated
    stack-priors artifact is unavailable or yields no live role records.
    """
    global _GPU_RESIDENT_ROLES_CACHE
    from src.registry.stack_priors import (
        DEFAULT_OUTPUT as DEFAULT_STACK_PRIORS_PATH,
        live_stack_role_records,
        stack_prior_launch_entries,
        stack_prior_serving,
    )

    path = stack_priors_path or DEFAULT_STACK_PRIORS_PATH
    try:
        mtime_ns: int | None = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = None

    cache = _GPU_RESIDENT_ROLES_CACHE
    if cache is not None and cache[0] == str(path) and cache[1] == mtime_ns:
        return cache[2]

    roles = live_stack_role_records(path)
    if not roles:
        result = _FALLBACK_GPU_RESIDENT_ROLES
    else:
        gpu_roles: set[str] = set()
        for role, record in roles.items():
            serving = stack_prior_serving(record)
            launch = serving.get("launch")
            runtime = launch.get("runtime") if isinstance(launch, dict) else None
            flags = runtime.get("flags") if isinstance(runtime, dict) else None
            device = flags.get("device") if isinstance(flags, dict) else None
            if isinstance(device, str) and device.strip().lower() not in {"", "none", "cpu"}:
                gpu_roles.add(role)
                continue
            if any(
                entry.get("cpu_shape_class") == "gpu_host_lane"
                for entry in stack_prior_launch_entries(record)
            ):
                gpu_roles.add(role)
        result = frozenset(gpu_roles)

    _GPU_RESIDENT_ROLES_CACHE = (str(path), mtime_ns, result)
    return result


_GPU_RESIDENT_ROLES = _gpu_resident_roles()
_SPEECH_ROLES = frozenset({"whisper", "tts"})


def _region_locks_payload(
    numa_mode: str | None = None,
    *,
    _coherence_retries: int = 1,
    _coherence_attempt: int = 0,
) -> dict[str, Any]:
    """Return the current per-region lock snapshot as plain JSON data (A1-07)."""
    return _build_region_locks_payload(
        _sys.modules[__name__],
        numa_mode=numa_mode,
        _coherence_retries=_coherence_retries,
        _coherence_attempt=_coherence_attempt,
    )


@router.get("/dashboard/api/region_locks")
async def region_locks_snapshot() -> JSONResponse:
    """Per-CPU-region placement state and its `/proc` lock corroboration.

    Shared cohorts are attributed by the atomic occupancy ledger; a
    `/proc/locks` scan corroborates flock liveness. Static topology from
    `instance_topology.get_instance_regions()` lets the panel surface
    ALL roles that *have* quartered instances — not just the ones whose
    dispatch path created a lock file. Roles with quarter instances but no
    lock files are tagged
    ``wired=False`` so the dashboard can render them greyed out with
    an explanatory badge (they were quartered at launch but their
    backend never acquires `cpu_region_lock`, so cross-process
    concurrency isn't actually enforced for them yet).
    """
    payload = _region_locks_payload()
    payload["live_frame"] = {
        "frame_id": None,
        "status": "unknown",
        "window_certified": False,
        "reason": (
            "standalone region-lock sample is uncoupled from /slots and tap; "
            "use /dashboard/api/snapshot for live cross-panel claims"
        ),
        "observed_at": {"placement_after": payload.get("now")},
    }
    return JSONResponse(_stamp(payload, "region_locks"))


# Severity ranking for folding many panels into one dashboard-data health verdict.
_HEALTH_SEVERITY = {"fresh": 0, "aging": 1, "stale": 2, "dead": 3}
_HEALTH_STATUS = {"fresh": "ok", "aging": "ok", "stale": "degraded", "dead": "degraded"}


def _serve_path_health(now: float) -> dict[str, Any]:
    """Classify the snapshot serve path from this worker's build vitals.

    Stale when a build attempt is outstanding past the stall threshold (hang)
    or the newest attempt errored (crash loop). A worker with no recent demand
    (no open tab / SSE) has last_attempt == last_success and stays fresh —
    idle is not degraded. Per-worker stats: with 6 uvicorn workers one health
    call samples one worker; repeat curls sample the pool.
    """
    s = dict(_SNAPSHOT_BUILD_STATS)
    s["pid"] = os.getpid()
    attempt, success, err_ts = s["last_attempt_ts"], s["last_success_ts"], s["last_error_ts"]
    cls = "fresh"
    reason = ""
    if err_ts is not None and (success is None or err_ts > success):
        cls = "stale"
        reason = f"snapshot serve path erroring (worker {s['pid']}): {s['last_error']}"
    elif (
        attempt is not None
        and (success is None or attempt > success)
        and now - attempt > _SNAPSHOT_SERVE_PATH_STALL_S
    ):
        cls = "stale"
        reason = (
            f"snapshot serve path stalled (worker {s['pid']}): build started "
            f"{round(now - attempt)}s ago, no result"
        )
    s["staleness_class"] = cls
    s["reason"] = reason
    return s


@router.get("/dashboard/api/health")
async def dashboard_health(probe: str | None = None) -> JSONResponse:
    """Fold every registered panel's freshness into one dashboard-data health view.

    This is the anti-whack-a-mole guard. Each prior "dashboard panel stale"
    incident was a different producer dying silently; here, if ANY file-backed
    producer stops advancing, this endpoint reports ``degraded`` naming the
    offending panel + source, so breakage is caught loudly by curl/monitor
    instead of by eyeballing a panel. Live panels (recomputed per request) are
    fresh by construction and never drag the verdict down on their own — their
    failure mode is the SERVE PATH, covered by the serve_path block below and
    the on-demand ``?probe=snapshot`` real-build check (the one probe a hang
    cannot hide from).
    """
    now = time.time()
    panels_out: list[dict[str, Any]] = []
    worst = "fresh"
    for spec in _PANELS:
        env = _freshness_envelope(spec.live_sources(), now=now)
        cls = env["staleness_class"]
        if _HEALTH_SEVERITY[cls] > _HEALTH_SEVERITY[worst]:
            worst = cls
        panels_out.append(
            {
                "key": spec.key,
                "title": spec.title,
                "endpoint": spec.endpoint,
                "mechanism": spec.mechanism,
                "live": spec.live,
                "staleness_class": cls,
                "worst_age_s": env["worst_age_s"],
                "reason": env["reason"],
                "sources": env["sources"],
            }
        )

    serve_path = _serve_path_health(now)
    if _HEALTH_SEVERITY[serve_path["staleness_class"]] > _HEALTH_SEVERITY[worst]:
        worst = serve_path["staleness_class"]

    probe_result: dict[str, Any] | None = None
    if probe == "snapshot":
        t0 = time.time()
        try:
            await asyncio.wait_for(snapshot(), timeout=10.0)
            probe_result = {"ok": True, "duration_s": round(time.time() - t0, 3)}
        except asyncio.TimeoutError:
            probe_result = {"ok": False, "timeout_s": 10.0}
        except Exception as exc:
            probe_result = {
                "ok": False,
                "error": str(exc),
                "duration_s": round(time.time() - t0, 3),
            }
        if not probe_result.get("ok") and _HEALTH_SEVERITY["stale"] > _HEALTH_SEVERITY[worst]:
            worst = "stale"

    body: dict[str, Any] = {
        "status": _HEALTH_STATUS[worst],
        "worst_class": worst,
        "generated_at": now,
        "panel_count": len(panels_out),
        "degraded_panels": [
            p["key"] for p in panels_out if p["staleness_class"] in ("stale", "dead")
        ],
        "serve_path": serve_path,
        "panels": panels_out,
    }
    if probe_result is not None:
        body["probe"] = probe_result
    return JSONResponse(body)


@router.get("/dashboard/events/raw_tap")
async def raw_tap_stream(request: Request, tail_bytes: int = 8192) -> StreamingResponse:
    """True byte-level streaming SSE — mirrors what autopilot's TUI does.

    Tails inference_tap.log at 10Hz, pushing any new bytes since the last
    read directly to the client. The tap writer in eval_tower flushes
    per-token during generation, so this is genuine real-time streaming
    (same source the TUI uses).

    Anti-buffering headers ensure intermediate proxies and uvicorn itself
    don't batch small chunks — required for per-token feel in the browser.
    """

    async def event_gen():
        try:
            fh = open(_INFERENCE_TAP_PATH, "rb")
            fh.seek(0, 2)
            size = fh.tell()
            start = max(0, size - tail_bytes)
            fh.seek(start)
            initial = fh.read().decode("utf-8", errors="replace")
            yield "data: " + json.dumps({"chunk": initial, "initial": True}) + "\n\n"
            heartbeat_counter = 0
            while True:
                if await request.is_disconnected():
                    fh.close()
                    return
                pos = fh.tell()
                fh.seek(pos)
                raw = fh.read(8192)
                if raw:
                    chunk = raw.decode("utf-8", errors="replace")
                    yield "data: " + json.dumps({"chunk": chunk, "initial": False}) + "\n\n"
                    heartbeat_counter = 0
                else:
                    heartbeat_counter += 1
                    # Send an SSE comment every ~3s to keep the connection
                    # warm + flush any TCP buffer (Nagle / browser-side).
                    if heartbeat_counter >= 30:
                        yield ": heartbeat\n\n"
                        heartbeat_counter = 0
                    await asyncio.sleep(0.1)
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}) + "\n\n"
            try:
                fh.close()  # type: ignore[has-type]
            except Exception:
                pass

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",  # disable nginx / reverse-proxy buffering
            "Connection": "keep-alive",
        },
    )


@router.get("/dashboard/events/structured_tap")
async def structured_tap_stream(request: Request) -> StreamingResponse:
    """SSE stream of request-grouped structured tap snapshots."""

    async def event_gen():
        last_mtime = -1.0
        last_emit = 0.0
        while True:
            if await request.is_disconnected():
                return
            try:
                mtime = (
                    _INFERENCE_TAP_EVENTS_PATH.stat().st_mtime
                    if _INFERENCE_TAP_EVENTS_PATH.exists()
                    else 0.0
                )
            except Exception:
                mtime = 0.0
            now_epoch = time.time()
            # Also repaint open requests as they age into "quiet"; waiting
            # only for mtime changes leaves a silent running request looking
            # green forever until another tap event arrives.
            if mtime != last_mtime or (now_epoch - last_emit) >= 2.0:
                last_mtime = mtime
                last_emit = now_epoch
                tail = _read_tap_events_tail(_INFERENCE_TAP_EVENTS_PATH, max_bytes=1024 * 1024)
                structured_requests = _parse_structured_tap_requests(
                    tail,
                    max_requests=40,
                    now_epoch=now_epoch,
                )
                enriched_requests = _enrich_structured_tap_requests(structured_requests)
                payload = json.dumps(
                    {
                        "tap_active": _structured_tap_active(enriched_requests),
                        "tap_sentinel_active": _TAP_SENTINEL_PATH.exists(),
                        "structured_requests": enriched_requests,
                        "structured_tap_mtime": mtime or None,
                        "now": now_epoch,
                    }
                )
                yield f"data: {payload}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/dashboard/events/autopilot_log")
async def autopilot_log_stream(request: Request, tail_bytes: int = 16384) -> StreamingResponse:
    """Byte-level SSE tail of autopilot.log — surfaces every phase autopilot
    is in (eval / seed_batch / meta-planning via `claude -p` / rollback /
    safety violation / etc.).

    The inference_tap.log only sees /chat traffic. seed_specialist_routing,
    meta-planning, eval scoring, and rollback decisions all log to
    autopilot.log without ever hitting /chat. This panel is the single
    "what is autopilot doing right now" view.

    Initial payload: last `tail_bytes` of the log. Subsequent: incremental
    appends, pushed within ~100ms of being written.
    """
    log_path = _resolved_autopilot_log()

    async def event_gen():
        try:
            if not log_path.exists():
                yield "data: " + json.dumps({"error": f"{log_path} does not exist"}) + "\n\n"
                return
            fh = open(log_path, "rb")
            fh.seek(0, 2)
            size = fh.tell()
            start = max(0, size - tail_bytes)
            fh.seek(start)
            initial = fh.read().decode("utf-8", errors="replace")
            yield "data: " + json.dumps({"chunk": initial, "initial": True}) + "\n\n"
            heartbeat_counter = 0
            while True:
                if await request.is_disconnected():
                    fh.close()
                    return
                pos = fh.tell()
                fh.seek(pos)
                raw = fh.read(8192)
                if raw:
                    chunk = raw.decode("utf-8", errors="replace")
                    yield "data: " + json.dumps({"chunk": chunk, "initial": False}) + "\n\n"
                    heartbeat_counter = 0
                else:
                    heartbeat_counter += 1
                    if heartbeat_counter >= 30:
                        yield ": heartbeat\n\n"
                        heartbeat_counter = 0
                    await asyncio.sleep(0.1)
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}) + "\n\n"
            try:
                fh.close()  # type: ignore[has-type]
            except Exception:
                pass

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/dashboard/events/planner_tap")
async def planner_tap_stream(request: Request, tail_bytes: int = 16384) -> StreamingResponse:
    """Byte-level SSE tail of the planner tap file written by
    controller_io.invoke_controller. Streams each `claude -p` event
    (system init / assistant thinking / tool_use / tool_result / result)
    summarized as it's emitted — no more 60-120s black-box waits during
    meta-planning.

    The tap is APPENDED across planner sessions with section separators,
    so the panel shows recent planner history at a glance.
    """
    planner_tap_path = _PLANNER_TAP_PATH

    async def event_gen():
        try:
            if not planner_tap_path.exists():
                # Create empty file so the SSE doesn't error before the
                # first planner session writes anything.
                planner_tap_path.parent.mkdir(parents=True, exist_ok=True)
                planner_tap_path.touch()
            fh = open(planner_tap_path, "rb")
            fh.seek(0, 2)
            size = fh.tell()
            start = max(0, size - tail_bytes)
            fh.seek(start)
            initial = fh.read().decode("utf-8", errors="replace")
            yield "data: " + json.dumps({"chunk": initial, "initial": True}) + "\n\n"
            heartbeat_counter = 0
            while True:
                if await request.is_disconnected():
                    fh.close()
                    return
                pos = fh.tell()
                fh.seek(pos)
                raw = fh.read(8192)
                if raw:
                    chunk = raw.decode("utf-8", errors="replace")
                    yield "data: " + json.dumps({"chunk": chunk, "initial": False}) + "\n\n"
                    heartbeat_counter = 0
                else:
                    heartbeat_counter += 1
                    if heartbeat_counter >= 30:
                        yield ": heartbeat\n\n"
                        heartbeat_counter = 0
                    await asyncio.sleep(0.1)
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}) + "\n\n"
            try:
                fh.close()  # type: ignore[has-type]
            except Exception:
                pass

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/dashboard/events/inference_tap")
async def inference_tap_stream(request: Request) -> StreamingResponse:
    """SSE stream — emit a new payload whenever any tap file mtime advances.

    Polls mtimes at 2Hz; pushes a full snapshot when any tap file has changed
    since the last push.
    """

    async def event_gen():
        last_mtimes = {"inference": 0.0, "structured": 0.0, "repl": 0.0}
        while True:
            if await request.is_disconnected():
                return
            try:
                inf_m = _INFERENCE_TAP_PATH.stat().st_mtime if _INFERENCE_TAP_PATH.exists() else 0.0
                structured_m = (
                    _INFERENCE_TAP_EVENTS_PATH.stat().st_mtime
                    if _INFERENCE_TAP_EVENTS_PATH.exists()
                    else 0.0
                )
                rpl_m = _REPL_TAP_PATH.stat().st_mtime if _REPL_TAP_PATH.exists() else 0.0
            except Exception:
                inf_m = structured_m = rpl_m = 0.0
            changed = (
                inf_m > last_mtimes["inference"]
                or structured_m > last_mtimes["structured"]
                or rpl_m > last_mtimes["repl"]
            )
            if changed:
                last_mtimes = {
                    "inference": inf_m,
                    "structured": structured_m,
                    "repl": rpl_m,
                }
                # Build the payload — same shape as the snapshot endpoint
                inference_tail = _read_tail(_INFERENCE_TAP_PATH, max_bytes=256 * 1024)
                sections = _parse_inference_sections(inference_tail, max_sections=10)
                now_epoch = time.time()
                # ONE assembly path with the poll endpoint (RTG-47): this
                # stream used to run its own parse+enrich, which silently
                # lacked everything the funnel adds — offwindow lock-holder
                # recovery and live slot_progress. The page renders from THIS
                # stream, so a 33k-token prefill showed no ↑ counter while the
                # poll endpoint (which nobody watches) carried it.
                enriched_requests = _structured_tap_requests_for_dashboard(
                    max_requests=10,
                    now_epoch=now_epoch,
                )
                payload = json.dumps(
                    {
                        "tap_active": _structured_tap_active(enriched_requests),
                        "tap_sentinel_active": _TAP_SENTINEL_PATH.exists(),
                        "inference_sections": sections,
                        "structured_requests": enriched_requests,
                        "inference_tap_mtime": inf_m,
                        "structured_tap_mtime": structured_m,
                        "repl_tap_mtime": rpl_m,
                        # Server epoch, matching the poll payload: slot_progress
                        # sampled_at is a server clock, and the page differences
                        # it — give it the same clock instead of the browser's.
                        "now": now_epoch,
                    }
                )
                yield f"data: {payload}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Process status — autopilot alive/dead + orchestrator uptime
# ---------------------------------------------------------------------------


def _read_process_table() -> list[tuple[int, int, str]]:
    """Return ``[(pid, ppid, cmd), ...]`` from ``ps -eo pid,ppid,args``."""
    import subprocess

    proc = subprocess.run(
        ["ps", "-eo", "pid,ppid,args"],
        capture_output=True,
        text=True,
        timeout=2,
        check=True,
    )
    rows: list[tuple[int, int, str]] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
        except ValueError:
            continue
    return rows


def _count_descendant_spawn_workers(
    root_pid: int | None,
    *,
    process_table: list[tuple[int, int, str]] | None = None,
) -> int | None:
    """Count ``spawn_main`` worker descendants of ``root_pid`` (A1-21).

    Scoped strictly to descendants of the AutoPilot PID rather than a
    host-wide ``pgrep -cf spawn_main`` so unrelated sessions (pytest-xdist,
    AutoKernel, other workers) cannot inflate the count. Returns ``None`` on
    probe failure rather than collapsing to ``0``.
    """
    if root_pid is None:
        return 0
    try:
        rows = process_table if process_table is not None else _read_process_table()
    except Exception as exc:
        _record_degraded("gepa_worker_count", exc, logger=logger)
        return None
    children_by_ppid: dict[int, list[tuple[int, str]]] = {}
    for pid, ppid, cmd in rows:
        children_by_ppid.setdefault(ppid, []).append((pid, cmd))
    visited: set[int] = {int(root_pid)}
    queue: list[int] = [int(root_pid)]
    count = 0
    while queue:
        parent = queue.pop()
        for child_pid, cmd in children_by_ppid.get(parent, ()):
            if child_pid in visited:
                continue
            visited.add(child_pid)
            if "spawn_main" in cmd:
                count += 1
            queue.append(child_pid)
    return count


def _process_status_payload() -> dict[str, Any]:
    """Build the process_status payload synchronously (invoked via asyncio.to_thread)."""
    autopilot = _process_info_by_match("autopilot.py start")
    autopilot_pid = (
        int(autopilot["pid"])
        if isinstance(autopilot, dict) and autopilot.get("running") and autopilot.get("pid")
        else None
    )
    n_workers = _count_descendant_spawn_workers(autopilot_pid)
    # Recent autopilot log tail (last 5 substantive lines)
    recent_lines: list[str] = []
    last_log_age_s: float | None = None
    log_tail_exc: Exception | None = None
    log_path = _resolved_autopilot_log()
    if log_path.exists():
        try:
            info = log_path.stat()
            last_log_age_s = time.time() - info.st_mtime
            size = info.st_size
            with open(log_path, "rb") as f:
                if size > 16 * 1024:
                    f.seek(-16 * 1024, 2)
                tail = f.read().decode("utf-8", errors="ignore")
            recent_lines = [line for line in tail.splitlines() if line.strip()][-5:]
        except Exception as exc:
            log_tail_exc = exc

    # Stream-source mtimes — drive the live-dot activity-state badges in the
    # left-column panels. The browser computes its own age from the timestamp
    # plus a freshness threshold; we just report mtimes (None when missing).
    def _age_s(p: Path) -> float | None:
        try:
            return time.time() - p.stat().st_mtime
        except OSError:
            return None

    phase = _read_autopilot_phase()
    phase_health = _autopilot_phase_health()
    outcome_progress = (
        phase_health.get("outcome_progress") if isinstance(phase_health, dict) else None
    )
    if not isinstance(outcome_progress, dict):
        outcome_progress = {}
    phase_age_s = phase_health.get("heartbeat_age_s")
    if phase_age_s is None:
        phase_age_s = _age_s(AUTOPILOT_PHASE_PATH)
    if phase and not (autopilot or {}).get("running"):
        phase = dict(phase)
        phase.setdefault("idle_reason", "autopilot process not running")

    planner_tap_path = _PLANNER_TAP_PATH
    planner_tap_mtime_s: float | None = None
    planner_tap_precedes_process = False
    try:
        planner_tap_mtime_s = planner_tap_path.stat().st_mtime
        phase_health_dict = phase_health if isinstance(phase_health, dict) else {}
        process_started_at_s = phase_health_dict.get("process_started_at_s")
        if isinstance(process_started_at_s, (int, float)):
            planner_tap_precedes_process = planner_tap_mtime_s < float(process_started_at_s)
    except OSError:
        pass

    payload = _stamp(
        {
            "autopilot": autopilot,
            "gepa_worker_count": n_workers,
            "last_autopilot_log_age_s": last_log_age_s,
            "autopilot_recent_lines": recent_lines,
            "autopilot_phase": phase,
            "autopilot_phase_health": phase_health,
            "autopilot_outcome_progress": outcome_progress,
            "autopilot_state": _autopilot_state_summary(),
            # H2: shared autopilot-plane epoch so a client can cross-check
            # this panel against the other three and discard a torn set.
            "state_generation": _autopilot_state_generation(),
            "autopilot_phase_age_s": phase_age_s,
            "inference_tap_age_s": _age_s(_INFERENCE_TAP_PATH),
            "planner_tap_age_s": _age_s(planner_tap_path),
            "planner_tap_mtime_s": planner_tap_mtime_s,
            "planner_tap_precedes_autopilot_start": planner_tap_precedes_process,
        },
        "process_status",
    )
    if log_tail_exc is not None:
        _degraded(payload, "autopilot_log", log_tail_exc, logger=logger)
    if autopilot_pid is not None and n_workers is None:
        _degraded(
            payload,
            "gepa_worker_count",
            RuntimeError("process table probe failed"),
            logger=logger,
        )
    return payload


@router.get("/dashboard/api/process_status")
async def process_status() -> JSONResponse:
    """Aliveness check for autopilot + count of GEPA worker subprocesses."""
    payload = await asyncio.to_thread(_process_status_payload)
    return JSONResponse(payload, headers=_NO_STORE_HEADERS)


@router.post("/dashboard/api/autopilot_control")
async def autopilot_control(request: Request) -> JSONResponse:
    """Operator-owned AutoPilot pause/resume latch.

    This endpoint writes only the existing ``autopilot_state.json`` control
    fields consumed by ``scripts/autopilot/autopilot.py``. It does not kill
    processes, rewrite journals, or apply measurement decisions.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        result = _apply_autopilot_control_action(
            action=str(body.get("action") or ""),
            note=str(body.get("note") or ""),
        )
    except ValueError as exc:
        return JSONResponse({"status": "error", "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        logger.exception("dashboard autopilot control failed")
        return JSONResponse({"status": "error", "error": str(exc)}, status_code=500)
    return JSONResponse(result, headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/repo_readiness")
async def repo_readiness() -> JSONResponse:
    """Passive repo-readiness queue summary for dashboard pickup.

    This intentionally exposes the root scorer's latest report as advisory
    planning input only. It is not an AutoPilot authority gate and does not
    mutate queue state.
    """
    return JSONResponse(
        _stamp(_repo_readiness_summary(), "repo_readiness"),
        headers=_NO_STORE_HEADERS,
    )



_OPTIMIZATION_BRIEF_CACHE_TTL_S = 30.0
_OPTIMIZATION_BRIEF_CACHE: dict[str, Any] = {
    "created_monotonic": 0.0,
    "generated_at": None,
    "payload": None,
}
_OPTIMIZATION_BRIEF_LOCK = asyncio.Lock()


def _optimization_brief_cache_view(
    payload: dict[str, Any],
    *,
    generated_at: float,
    stale: bool = False,
    warning: str = "",
) -> dict[str, Any]:
    """Attach freshness without mutating the cached synthesis payload."""
    view = dict(payload)
    view["synthesis"] = {
        "generated_at": generated_at,
        "age_s": max(0.0, time.time() - generated_at),
        "stale": stale,
        "warning": warning,
    }
    return view


async def _optimization_brief_payload() -> dict[str, Any]:
    """Build the synthesis off the API event loop and cache reconnects."""
    now = time.monotonic()
    cached = _OPTIMIZATION_BRIEF_CACHE.get("payload")
    created = float(_OPTIMIZATION_BRIEF_CACHE.get("created_monotonic") or 0.0)
    generated_at = float(_OPTIMIZATION_BRIEF_CACHE.get("generated_at") or 0.0)
    if isinstance(cached, dict) and now - created < _OPTIMIZATION_BRIEF_CACHE_TTL_S:
        return _optimization_brief_cache_view(cached, generated_at=generated_at)

    async with _OPTIMIZATION_BRIEF_LOCK:
        now = time.monotonic()
        cached = _OPTIMIZATION_BRIEF_CACHE.get("payload")
        created = float(_OPTIMIZATION_BRIEF_CACHE.get("created_monotonic") or 0.0)
        generated_at = float(_OPTIMIZATION_BRIEF_CACHE.get("generated_at") or 0.0)
        if isinstance(cached, dict) and now - created < _OPTIMIZATION_BRIEF_CACHE_TTL_S:
            return _optimization_brief_cache_view(cached, generated_at=generated_at)

        from scripts.autopilot.optimization_brief import build_optimization_brief

        def build() -> dict[str, Any]:
            return build_optimization_brief(
                state_path=_AUTOPILOT_STATE_PATH,
                journal_paths=_autopilot_journal_shards() or [_AUTOPILOT_JOURNAL_PATH],
                strategy_db=_STRATEGY_STORE_PATH / "strategies.db",
            )

        try:
            payload = await asyncio.to_thread(build)
        except Exception as exc:
            if isinstance(cached, dict) and generated_at > 0:
                return _optimization_brief_cache_view(
                    cached,
                    generated_at=generated_at,
                    stale=True,
                    warning=str(exc),
                )
            raise
        generated_at = time.time()
        _OPTIMIZATION_BRIEF_CACHE.update(
            {
                "created_monotonic": time.monotonic(),
                "generated_at": generated_at,
                "payload": payload,
            }
        )
        return _optimization_brief_cache_view(payload, generated_at=generated_at)


@router.get("/dashboard/api/insight_graph")
async def insight_graph(
    focus: str | None = None,
    depth: int = _INSIGHT_GRAPH_DEFAULT_DEPTH,
    limit: int = _INSIGHT_GRAPH_DEFAULT_LIMIT,
) -> JSONResponse:
    """Return a bounded, read-only graph of StrategyStore and journal insights."""
    def _build() -> dict[str, Any]:
        payload = _insight_graph_payload(focus=focus, depth=depth, limit=limit)
        # H2: shared autopilot-plane epoch (cross-panel coherence cross-check).
        payload["state_generation"] = _autopilot_state_generation()
        return _stamp(payload, "insight_graph")

    return JSONResponse(await asyncio.to_thread(_build), headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/optimization_brief")
async def optimization_brief() -> JSONResponse:
    """Read-only operator synthesis: what optimizes orchestrator performance.

    Aggregates the planner's assessments into a templated narrative, the
    incumbent best config, a lever ledger ranked by fANOVA importance +
    cluster-best value, and the explored boundary (ruled-out guardrails /
    queued hypotheses) — with a decision-grade vs observation trust banner.
    Never promotes or mutates; fails soft so the dashboard cannot 500 on it.
    """
    try:
        payload = await _optimization_brief_payload()
    except Exception as exc:  # noqa: BLE001 — synthesis must not break the page
        payload = {"read_only": True, "error": str(exc)}
    return JSONResponse(_stamp(payload, "optimization_brief"), headers=_NO_STORE_HEADERS)


# AP-50 decision cockpit. Computed per request from every journal shard + the
# Optuna study + state (cached briefly per era/status view), never from the
# generated digest. Read-only; the page lives on the hub (:8100/cockpit).
_DECISION_COCKPIT_CACHE_TTL_S = 30.0
_DECISION_COCKPIT_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_DECISION_COCKPIT_LOCK = asyncio.Lock()
_DECISION_COCKPIT_CACHE_MAX = 16


async def _decision_cockpit_payload(era: str | None, status: str | None) -> dict[str, Any]:
    key = (str(era or "current"), str(status or ""))
    now = time.monotonic()
    hit = _DECISION_COCKPIT_CACHE.get(key)
    if hit is not None and now - hit[0] < _DECISION_COCKPIT_CACHE_TTL_S:
        return hit[1]
    async with _DECISION_COCKPIT_LOCK:
        hit = _DECISION_COCKPIT_CACHE.get(key)
        if hit is not None and time.monotonic() - hit[0] < _DECISION_COCKPIT_CACHE_TTL_S:
            return hit[1]
        from scripts.autopilot.decision_cockpit import build_decision_cockpit

        orch = _AUTOPILOT_STATE_PATH.parent
        payload = await asyncio.to_thread(
            build_decision_cockpit,
            journal_dir=_AUTOPILOT_JOURNAL_PATH.parent,
            state_path=_AUTOPILOT_STATE_PATH,
            eras_path=orch / "instrument_eras.yaml",
            study_db=orch / "optuna_study.db",
            checkpoints_dir=orch / "autopilot_checkpoints",
            era=era,
            status_filter=status,
        )
        if len(_DECISION_COCKPIT_CACHE) >= _DECISION_COCKPIT_CACHE_MAX:
            _DECISION_COCKPIT_CACHE.clear()
        _DECISION_COCKPIT_CACHE[key] = (time.monotonic(), payload)
        return payload


@router.get("/dashboard/api/decision_cockpit")
async def decision_cockpit(era: str | None = None, status: str | None = None) -> JSONResponse:
    """AP-50: proposed/executed/valid/kept/promoted/live funnel, deltas, levers, provenance.

    Fails closed: a builder exception is reported as ``health.status=degraded`` with
    every section absent, never as an empty (clean-looking) cockpit.
    """
    try:
        payload = dict(await _decision_cockpit_payload(era, status))
    except Exception as exc:  # noqa: BLE001 — the page must render the failure, not 500
        payload = {
            "schema": "epyc.autopilot.decision_cockpit.v1",
            "read_only": True,
            "error": str(exc)[:300],
            "health": {"status": "degraded", "reasons": [f"builder failed: {exc}"[:300]]},
        }
    return JSONResponse(_stamp(payload, "decision_cockpit"), headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/decision_cockpit/health")
async def decision_cockpit_health() -> JSONResponse:
    """Data probe for the cockpit: HTTP 200 only for ``ok``; 503 for absent/degraded."""
    try:
        payload = await _decision_cockpit_payload(None, None)
        health = dict(payload.get("health") or {"status": "degraded", "reasons": ["no health fold"]})
        health["evidence_freshness"] = payload.get("evidence_freshness")
    except Exception as exc:  # noqa: BLE001
        health = {"status": "degraded", "reasons": [f"builder failed: {exc}"[:300]]}
    code = 200 if health.get("status") == "ok" else 503
    return JSONResponse(health, status_code=code, headers=_NO_STORE_HEADERS)


# ---------------------------------------------------------------------------
# MI210 window (G1 executor) — data plane for the hub's window panel
# ---------------------------------------------------------------------------


def _gpu_window_payload(now: float | None = None) -> dict[str, Any]:
    """Executor status + the live window file, folded to ok / window_open / alarm."""
    from src.api.routes.dashboard_panels import GPU_WINDOW_STATUS_PATH
    from src.runtime import gpu_window

    now = time.time() if now is None else now
    window_file = gpu_window.window_path()
    status_path = (window_file.with_name(window_file.name + ".executor-status.json")
                   if window_file is not None else GPU_WINDOW_STATUS_PATH)
    reasons: list[str] = []
    try:
        status = json.loads(status_path.read_text())
    except FileNotFoundError:
        status = None
        reasons.append("watchdog not running (no executor status file)")
    except (OSError, ValueError) as exc:
        status = None
        reasons.append(f"executor status unreadable: {exc}"[:200])
    window = gpu_window.status()
    age = None
    if isinstance(status, dict):
        age = now - float(status.get("generated_at_epoch") or 0)
        if age > float(status.get("fresh_for_s") or 180):
            reasons.append(f"watchdog stale ({age:.0f}s since last tick)")
        if status.get("verdict") == "alarm":
            reasons.append(f"window alarm: {status.get('last_action')} {status.get('detail')}"[:300])
    if reasons:
        health = "absent" if status is None else "degraded"
    else:
        health = "ok"
    return {
        "schema": "epyc.orchestrator.gpu_window_panel.v1",
        "generated_at": now,
        "executor": status,
        "window": window,
        "watchdog_age_s": age,
        "health": {"status": health, "reasons": reasons},
    }


@router.get("/dashboard/api/gpu_window")
async def gpu_window_panel() -> JSONResponse:
    """MI210 window state: holder, grant_state, lease, watchdog freshness."""
    try:
        payload = _gpu_window_payload()
    except Exception as exc:  # noqa: BLE001 — render the failure, not a 500
        payload = {"error": str(exc)[:300],
                   "health": {"status": "degraded", "reasons": [f"builder failed: {exc}"[:300]]}}
    return JSONResponse(_stamp(payload, "gpu_window"), headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/gpu_window/health")
async def gpu_window_health() -> JSONResponse:
    """Data probe: 200 only when the watchdog is fresh and no window is in alarm."""
    try:
        health = dict(_gpu_window_payload()["health"])
    except Exception as exc:  # noqa: BLE001
        health = {"status": "degraded", "reasons": [f"builder failed: {exc}"[:300]]}
    return JSONResponse(health, status_code=200 if health.get("status") == "ok" else 503,
                        headers=_NO_STORE_HEADERS)


# ---------------------------------------------------------------------------
# Per-node detail (for topology click)
# ---------------------------------------------------------------------------


@router.get("/dashboard/api/node/{port}")
async def node_detail(port: int) -> JSONResponse:
    """Full detail for one topology node: health, slots, recent decisions routed to it."""
    label = _port_hint(port)
    numa_resolution = active_stack_numa_mode_resolution()
    # PID + cmd from ps
    proc_info: dict[str, Any] = {}
    try:
        import subprocess

        out = subprocess.run(
            ["ps", "-eo", "pid,etime,pcpu,pmem,rss,cmd"],
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
        port_arg = f"--port {port}"
        for line in out.splitlines()[1:]:
            if port_arg in line and "grep" not in line:
                parts = line.split(None, 5)
                if len(parts) >= 6:
                    proc_info = {
                        "pid": int(parts[0]),
                        "etime": parts[1],
                        "pcpu_cumulative": float(parts[2]),
                        "pmem": float(parts[3]),
                        "rss_kb": int(parts[4]),
                        "cmd": parts[5][:400],
                    }
                    break
    except Exception:
        pass

    # Live /slots state
    slots_data: list[dict[str, Any]] = []
    health_status: str | None = None
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            try:
                resp = await client.get(f"http://127.0.0.1:{port}/slots")
                if resp.status_code == 200:
                    raw = resp.json()
                    if isinstance(raw, list):
                        for s in raw:
                            prompt = s.get("prompt", "") or ""
                            if isinstance(prompt, list):
                                prompt = " ".join(str(x) for x in prompt)
                            content = s.get("content", "") or ""
                            if isinstance(content, list):
                                content = " ".join(str(x) for x in content)
                            slots_data.append(
                                {
                                    "id": s.get("id"),
                                    "id_task": s.get("id_task"),
                                    "is_processing": s.get("is_processing"),
                                    "n_decoded": s.get("n_decoded"),
                                    "n_prompt_tokens": s.get("n_prompt_tokens"),
                                    "prompt_preview": prompt[:180],
                                    "content_preview": content[:200],
                                    "content_len": len(content),
                                }
                            )
                    health_status = "ok"
                else:
                    health_status = f"http {resp.status_code}"
            except httpx.ConnectError:
                health_status = "connection_refused"
            except httpx.TimeoutException:
                health_status = "timeout"
            except Exception as exc:
                health_status = f"error: {type(exc).__name__}"
    except Exception:
        pass

    # Recent decisions routed to this node's role (from progress JSONL)
    role_base = label.split(".")[0]
    log_path = _todays_progress_log()
    recent_routed: list[dict[str, Any]] = []
    if log_path.exists():
        try:
            with open(log_path) as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if e.get("event_type") != "routing_decision":
                        continue
                    data = e.get("data", {})
                    if data.get("chosen_action") == role_base:
                        recent_routed.append(
                            {
                                "task_id": e.get("task_id"),
                                "timestamp": e.get("timestamp", ""),
                                "decision_source": data.get("decision_source"),
                                "classifier_confidence": data.get("classifier_confidence"),
                                "verifier_p_success": data.get("verifier_p_success"),
                            }
                        )
            recent_routed = recent_routed[-15:]
        except Exception as exc:
            _record_degraded("node_recent_routed", exc, logger=logger)

    return JSONResponse(
        {
            "port": port,
            "label": label,
            "role": role_base,
            "stack_numa_mode": numa_resolution["mode"],
            "stack_numa_mode_provenance": numa_resolution,
            "color": _role_color(label),
            "process": proc_info,
            "health_status": health_status,
            "slots": slots_data,
            "n_slots": len(slots_data),
            "n_processing": sum(1 for s in slots_data if s.get("is_processing")),
            "recent_routed_count": len(recent_routed),
            "recent_routed": recent_routed,
        }
    )


# ---------------------------------------------------------------------------
# Topology endpoint
# ---------------------------------------------------------------------------


# Dashboard source path used by the /version endpoint below to surface build
# state to the hub page. The page itself now lives on the hub (:8100/machine).
_DASHBOARD_PY_FOR_VERSION = Path(__file__)
_REPO_ROOT_FOR_VERSION = Path(__file__).resolve().parents[3]
_NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
}

# Fleet startup timestamp — read from the marker file written by
# scripts/server/orchestrator_stack.start_orchestrator() before uvicorn launches.
# Live measurement (2026-05-23) confirmed uvicorn forks workers BEFORE importing
# the app, so each worker imports dashboard.py independently. The per-worker
# `time.time()` fallback would produce different timestamps across workers
# (observed: ~15ms drift among the 6 workers), which would cause the autopilot
# watcher to detect spurious restarts when consecutive requests hit different
# workers. Reading the atomic-write marker file gives every worker the same
# value as long as the marker exists before uvicorn's Popen — which the launch
# script guarantees.
try:
    from scripts.server.fleet_markers import (
        read_orchestrator_marker_metadata as _read_orch_marker_metadata,
    )

    _marker_meta = _read_orch_marker_metadata()
    _SERVER_STARTED_AT = _marker_meta["started_at"] if _marker_meta is not None else time.time()
    _SERVER_LAUNCH_GIT_SHA = _marker_meta.get("git_sha") if _marker_meta is not None else None
except Exception:
    _SERVER_STARTED_AT = time.time()
    _SERVER_LAUNCH_GIT_SHA = None


def _read_git_short_sha() -> str | None:
    """Read current HEAD short SHA from .git/ — no subprocess.

    Handles both branch checkouts (.git/HEAD = "ref: refs/heads/main\n") and
    detached HEAD (.git/HEAD = "<sha>\n"). Returns None on any error.
    """
    try:
        head_file = _REPO_ROOT_FOR_VERSION / ".git" / "HEAD"
        head = head_file.read_text().strip()
        if head.startswith("ref: "):
            ref_path = _REPO_ROOT_FOR_VERSION / ".git" / head.split(" ", 1)[1].strip()
            if ref_path.exists():
                return ref_path.read_text().strip()[:7]
            # Fall back to packed-refs
            packed = _REPO_ROOT_FOR_VERSION / ".git" / "packed-refs"
            if packed.exists():
                target_ref = head.split(" ", 1)[1].strip()
                for line in packed.read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2 and parts[1] == target_ref:
                        return parts[0][:7]
            return None
        # Detached HEAD: file directly contains the SHA
        return head[:7] if len(head) >= 7 else None
    except Exception as exc:
        _record_degraded("git_head", exc, logger=logger)
        return None


_AUTOPILOT_STATE_PATH = PATHS.autopilot_state
_AUTOPILOT_JOURNAL_PATH = PATHS.autopilot_journal
_STRATEGY_STORE_PATH = PATHS.strategy_store_dir
_PLANNER_HINT_SEEDS_PATH = PATHS.planner_hint_seed
_AUTOPILOT_LOG_DIR = PATHS.logs_dir
_AUTOPILOT_TMP_LOG_DIR = _dashboard_tmp_dir()
_AUTOPILOT_CONTROL_AUDIT_PATH = _AUTOPILOT_LOG_DIR / "autopilot_operator_control.jsonl"
_EPHEMERAL_ACTION_KEYS = EPHEMERAL_ACTION_KEYS
_WITHIN_NOISE_EXCL = WITHIN_NOISE_EXCLUSIONS
_BASELINE_PROMOTION_EVENT_TYPE = "baseline_promotion"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not contain a JSON object")
    return loaded


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _autopilot_state_summary(
    *,
    state_path: Path = _AUTOPILOT_STATE_PATH,
) -> dict[str, Any]:
    try:
        state = _read_json_object(state_path)
    except Exception as exc:
        return {
            "exists": state_path.exists(),
            "error": str(exc),
            "paused": None,
        }
    return {
        "exists": state_path.exists(),
        "paused": bool(state.get("paused", False)),
        "pause_reason": state.get("pause_reason"),
        # Who holds the pause, and whether an automated pauser was superseded —
        # a collision that is detected but not shown is still a silent collision.
        "pause_owner": state.get("pause_owner"),
        "pause_collision": state.get("pause_collision"),
        "dispatch_deficiency": state.get("_dispatch_deficiency"),
        "trial_counter": state.get("trial_counter"),
        # RTG-55 MHS-3 operability: fail-closed leakage-guard status (vocabulary
        # availability, consecutive rejections, alarm state). None before the first
        # autopilot start that carries the monitor.
        "eval_leakage_guard": state.get("eval_leakage_guard"),
    }


def _apply_autopilot_control_action(
    *,
    action: str,
    note: str = "",
    state_path: Path = _AUTOPILOT_STATE_PATH,
    audit_path: Path = _AUTOPILOT_CONTROL_AUDIT_PATH,
) -> dict[str, Any]:
    return _apply_autopilot_control_action_impl(_sys.modules[__name__], action=action, note=note, state_path=state_path, audit_path=audit_path)


def _parse_journal_ts(value: Any) -> float | None:
    return core_parse_journal_ts(value)


def _pareto_objectives_from_journal(entry: dict[str, Any]) -> list[float] | None:
    return core_objectives_from_journal_row(entry)


def _config_fingerprint_from_row(row: dict[str, Any]) -> str:
    return core_config_fingerprint_from_row(row)


def _pareto_dominates(a: list[float], b: list[float]) -> bool:
    return core_pareto_dominates(a, b)


def _latest_journal_run_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return core_latest_journal_run_rows(rows)


def _effective_journal_trial_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    folded_rows, _ = core_fold_supersession_events(rows)
    return [row for row in folded_rows if row.get("trial_id") is not None]


def _pareto_hypervolume(points: list[list[float]]) -> float:
    """Compatibility wrapper for tests; implementation lives in autopilot_core."""
    return _pareto_hypervolume_impl(points)


def _suite_metric_for_dashboard(
    entry: dict[str, Any],
    suite: str,
) -> dict[str, Any] | None:
    """Return compact suite-specific eval metrics for dashboard display."""
    details = entry.get("eval_details")
    if not isinstance(details, dict):
        return None
    nested_details = details.get("details")
    if not isinstance(nested_details, dict):
        nested_details = {}

    per_suite_quality = details.get("per_suite_quality")
    if not isinstance(per_suite_quality, dict):
        per_suite_quality = nested_details.get("per_suite_quality")
    if not isinstance(per_suite_quality, dict):
        per_suite_quality = {}

    per_suite_counts = details.get("per_suite_counts")
    if not isinstance(per_suite_counts, dict):
        per_suite_counts = nested_details.get("per_suite_counts")
    if not isinstance(per_suite_counts, dict):
        per_suite_counts = {}

    question_results = details.get("question_results")
    if not isinstance(question_results, list):
        question_results = []

    suite_rows = [
        row
        for row in question_results
        if isinstance(row, dict) and str(row.get("suite") or "") == suite
    ]
    quality = per_suite_quality.get(suite)
    count = per_suite_counts.get(suite)
    correct = sum(1 for row in suite_rows if row.get("correct") is True)
    if count is None and suite_rows:
        count = len(suite_rows)
    if quality is None and suite_rows:
        quality = 3.0 * correct / max(1, len(suite_rows))
    if quality is None and count is None:
        return None
    try:
        quality_value = float(quality) if quality is not None else None
    except (TypeError, ValueError):
        quality_value = None
    try:
        count_value = int(count) if count is not None else None
    except (TypeError, ValueError):
        count_value = None
    return {
        "suite": suite,
        "quality": quality_value,
        "count": count_value,
        "correct": correct if suite_rows else None,
    }


def _shape_pareto_entry(entry: dict[str, Any]) -> dict[str, Any]:
    # Strip heavy config_snapshot for transport — plotted points only need
    # objectives + identity metadata. Caller can drill via trial_id if needed.
    obj = entry.get("objectives") or [0.0, 0.0, 0.0, 0.0]
    if len(obj) < 4:
        obj = list(obj) + [0.0] * (4 - len(obj))
    real_suite = _suite_metric_for_dashboard(entry, "real_suite_v1")
    return {
        "trial_id": entry.get("trial_id"),
        "objectives": list(obj[:4]),
        "git_tag": entry.get("git_tag", ""),
        "species": entry.get("species", ""),
        "is_production_best": bool(entry.get("is_production_best", False)),
        "timestamp": entry.get("timestamp", ""),
        "reasoning": (entry.get("reasoning") or "")[:200],
        "eval_tier": entry.get("eval_tier", entry.get("tier", DEFAULT_FRONTIER_TIER)),
        "speed_deinflated": bool(entry.get("speed_deinflated", False)),
        "real_suite_v1": real_suite,
        **{
            k: entry[k]
            for k in ("pareto_status", "core_rotation_index", "eval_anti_memorization")
            if entry.get(k) is not None
        },
    }


# ── Pareto companion telemetry (display-only) ───────────────────────────────
# W3 was flipped on 2026-08-04: the archive policy, not this telemetry helper,
# owns live dominance. These fields let the dashboard compare rate/goodput and
# offered load without feeding the archive, safety gate, or keep/revert logic.

_CERTIFIED_RATE_OBJECTIVE_POLICIES = {
    PRE_RESOURCE_LANES_RATE_4D_OBJECTIVE_POLICY,
    RESOURCE_LANES_V2_RATE_4D_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICY,
}
_TASK_RATE_NULL_FIELDS: dict[str, Any] = {
    "task_rate_qph": None,
    "goodput_qph": None,
    "tokens_per_solved": None,
    "offered_load": None,
    "task_rate_status": "unavailable",
    "task_rate_policy": None,
}


def _offered_load_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Offered-load descriptor for one journal row, or None when not recorded.

    W5 future-proofing (objective-task-rate-goodput.md): the next instrument era
    plans multi-profile evals (sparse-1 / steady-3 / burst-N offered load), and
    `task_rate` is only meaningful AT a given offered load — the same config can
    win closed-loop concurrency-3 while losing sparse single-request traffic.
    Shipping the descriptor per entry now means historical points remain
    attributable to their operating point once profiles diverge, instead of
    silently mixing task_rate numbers measured under different arrival patterns.
    """
    eval_details = row.get("eval_details")
    if not isinstance(eval_details, dict):
        return None
    details = eval_details.get("details")
    if not isinstance(details, dict):
        details = {}
    out: dict[str, Any] = {}
    concurrency = eval_details.get("eval_concurrency", details.get("eval_concurrency"))
    try:
        if concurrency is not None:
            out["eval_concurrency"] = int(concurrency)
    except (TypeError, ValueError):
        pass
    profile = details.get("test_profile")
    if isinstance(profile, str) and profile:
        out["profile"] = profile
    return out or None


def _task_rate_fields_from_row(row: dict[str, Any] | None) -> dict[str, Any]:
    """Certified task-rate telemetry fields for one folded journal row.

    Legacy/unstamped rows did not run under a task-rate objective instrument,
    so deriving q/h from whatever historical ``total`` and ``eval_wall_s``
    happen to exist is a counterfactual reconstruction, not measured evidence.
    Fail closed for those rows. Certified rate-policy rows use the same paired
    sequential rate helper as the live objective; aborted/implausibly short
    measurements therefore return ``None`` rather than giant fake rates.
    """
    if not isinstance(row, dict):
        return dict(_TASK_RATE_NULL_FIELDS)
    eval_details = row.get("eval_details")
    if not isinstance(eval_details, dict):
        eval_details = {}
    policy = str(eval_details.get("objective_policy_live") or row.get("objective_policy_live") or "")
    if policy not in _CERTIFIED_RATE_OBJECTIVE_POLICIES:
        return {
            **_TASK_RATE_NULL_FIELDS,
            "tokens_per_solved": _task_rate_tokens_per_solved(row),
            "offered_load": _offered_load_from_row(row),
            "task_rate_status": "legacy_or_unstamped_policy",
            "task_rate_policy": policy or None,
        }
    try:
        task_rate = seq_task_rate_qph_from_row(row)
    except Exception:
        task_rate = None
    if task_rate is None:
        return {
            **_TASK_RATE_NULL_FIELDS,
            "tokens_per_solved": _task_rate_tokens_per_solved(row),
            "offered_load": _offered_load_from_row(row),
            "task_rate_status": "invalid_measurement",
            "task_rate_policy": policy,
        }
    # RTG-23: `float(row.get("quality") or 0.0)` could not distinguish a MEASURED
    # zero from a row whose eval never ran, so an unmeasured trial rendered as a
    # real 0.00 goodput. Absence is now reported as absence.
    quality = quality_from_row(row)
    if quality is None:
        return {
            **_TASK_RATE_NULL_FIELDS,
            "task_rate_qph": round(task_rate, 2),
            "tokens_per_solved": _task_rate_tokens_per_solved(row),
            "offered_load": _offered_load_from_row(row),
            "task_rate_status": "quality_unmeasured",
            "task_rate_policy": policy,
        }
    return {
        "task_rate_qph": round(task_rate, 2),
        "goodput_qph": round((quality / 3.0) * task_rate, 2),
        "tokens_per_solved": _task_rate_tokens_per_solved(row),
        "offered_load": _offered_load_from_row(row),
        "task_rate_status": "measured",
        "task_rate_policy": policy,
    }


def _decision_question_mix_from_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the inner decision-question difficulty mix for one eval row.

    ``row["tier"]`` is the OUTER EvalTower lane (T1/T2/T3). The T1 decision
    core independently samples question difficulty tiers, currently under the
    equal-thirds policy. Keeping these concepts separate prevents a ``T1``
    lane glyph from falsely implying T1-only questions.
    """
    if not isinstance(row, dict):
        return None
    eval_details = row.get("eval_details")
    if not isinstance(eval_details, dict):
        return None
    details = eval_details.get("details")
    if not isinstance(details, dict):
        return None
    profile = details.get("test_profile")
    if not isinstance(profile, dict):
        profile = {}
    provenance = details.get("tier_mix_provenance")
    if not isinstance(provenance, dict):
        provenance = profile.get("tier_mix_provenance")
    if not isinstance(provenance, dict):
        provenance = {}
    raw_targets = provenance.get("tier_mix_targets")
    if not isinstance(raw_targets, dict):
        raw_targets = details.get("question_tier_mix")
    if not isinstance(raw_targets, dict):
        return None

    targets: dict[str, int] = {}
    for raw_tier, raw_count in raw_targets.items():
        try:
            tier = int(raw_tier)
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if tier >= 0 and count >= 0:
            targets[str(tier)] = count
    if not targets:
        return None

    def _int_or_none(value: Any) -> int | None:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    partition_counts = details.get("partition_counts")
    if not isinstance(partition_counts, dict):
        partition_counts = {}
    decision_filter = details.get("decision_partition_filter")
    if not isinstance(decision_filter, dict):
        decision_filter = {}
    target_n = _int_or_none(provenance.get("drawn_n"))
    if target_n is None:
        target_n = _int_or_none(profile.get("n_questions"))
    if target_n is None:
        target_n = _int_or_none(decision_filter.get("decision_n_questions"))
    if target_n is None:
        target_n = sum(targets.values())
    scored_n = _int_or_none(details.get("n_scored"))
    if scored_n is None:
        scored_n = _int_or_none(partition_counts.get("core"))
    return {
        "policy": str(provenance.get("tier_mix_policy") or "") or None,
        "targets": dict(sorted(targets.items(), key=lambda item: int(item[0]))),
        "target_n": target_n,
        "scored_n": scored_n,
        "core_id": str(details.get("core_id") or profile.get("core_id") or "") or None,
        "rotation_index": _int_or_none(provenance.get("core_rotation_index")),
    }


def _attach_task_rate_telemetry(
    entry_lists: Iterable[list[dict[str, Any]]],
    rows_by_tid: dict[int, dict[str, Any]],
) -> None:
    """Stamp shaped Pareto entries with W3b-C task-rate telemetry, in place.

    Shaped journal-reconstruction entries carry only objectives + identity, so
    the rate fields are re-joined from the SAME folded journal rows the panel
    already reconstructs from, keyed by trial_id (exactly how the replay tool
    joins its report tables).
    """
    for entries in entry_lists:
        for entry in entries:
            try:
                tid = int(entry.get("trial_id"))
            except (TypeError, ValueError):
                tid = None
            entry.update(
                _task_rate_fields_from_row(rows_by_tid.get(tid) if tid is not None else None)
            )


def _attach_decision_question_mix(
    entry_lists: Iterable[list[dict[str, Any]]],
    rows_by_tid: dict[int, dict[str, Any]],
) -> None:
    """Attach outer-lane-independent decision-question mix context."""
    for entries in entry_lists:
        for entry in entries:
            try:
                tid = int(entry.get("trial_id"))
            except (TypeError, ValueError):
                tid = None
            entry["decision_question_mix"] = _decision_question_mix_from_row(
                rows_by_tid.get(tid) if tid is not None else None
            )


_DASHBOARD_OBJECTIVE_POLICIES = {
    LEGACY_OBJECTIVE_POLICY,
    TASK_RATE_OBJECTIVE_POLICY,
    PRE_RESOURCE_LANES_RATE_4D_OBJECTIVE_POLICY,
    RESOURCE_LANES_V2_RATE_4D_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICY,
}


def _active_pareto_objective_policy(state: dict[str, Any]) -> tuple[str, str | None]:
    """Return the state-declared live policy, failing visibly to legacy replay."""
    raw = str(state.get("pareto_objective_policy") or LEGACY_OBJECTIVE_POLICY)
    if raw in _DASHBOARD_OBJECTIVE_POLICIES:
        return raw, None
    return (
        LEGACY_OBJECTIVE_POLICY,
        f"unknown pareto_objective_policy={raw!r}; showing legacy comparator",
    )


def _objective_policy_comparison_summary(
    rows: list[dict[str, Any]] | None,
    state: dict[str, Any],
    active_policy: str,
) -> dict[str, Any]:
    """Compare the historical t/s frontier with the already-live objective.

    This is descriptive telemetry, not a flip gate: W3 was ratified on
    2026-08-04. The active policy comes from ``autopilot_state.json`` so the
    dashboard never compares legacy t/s against the obsolete 3D shadow policy
    while AutoPilot is actually ranking a newer 4D task-rate instrument.
    """
    out: dict[str, Any] = {
        "legacy_policy": LEGACY_OBJECTIVE_POLICY,
        "active_policy": active_policy,
        "canonical_tier": DEFAULT_FRONTIER_TIER,
        "legacy_frontier_trial_ids": [],
        "active_frontier_trial_ids": [],
        "dropped_legacy_count": 0,
        "added_active_count": 0,
        "frontiers_differ": False,
        "error": None,
    }
    if active_policy == LEGACY_OBJECTIVE_POLICY:
        return out
    if not rows:
        out["error"] = "no journal rows available"
        return out
    try:
        legacy = _task_rate_replay_archive(
            rows,
            state,
            objective_policy=LEGACY_OBJECTIVE_POLICY,
            current_run_only=True,
        )
        active = _task_rate_replay_archive(
            rows,
            state,
            objective_policy=active_policy,
            current_run_only=True,
        )
    except Exception as exc:  # replay raises ValueError on empty archive
        out["error"] = f"divergence replay failed: {exc}"
        return out

    def _frontier_ids(archive: dict[str, Any]) -> list[int]:
        ids: set[int] = set()
        for entry in _task_rate_replay_frontier(archive):
            try:
                ids.add(int(entry.get("trial_id")))
            except (TypeError, ValueError):
                continue
        return sorted(ids)

    legacy_ids = _frontier_ids(legacy)
    active_ids = _frontier_ids(active)
    dropped = sorted(set(legacy_ids) - set(active_ids))
    added = sorted(set(active_ids) - set(legacy_ids))
    out.update(
        {
            "legacy_frontier_trial_ids": legacy_ids,
            "active_frontier_trial_ids": active_ids,
            "dropped_legacy_trial_ids": dropped,
            "dropped_legacy_count": len(dropped),
            "added_active_trial_ids": added,
            "added_active_count": len(added),
            "frontiers_differ": legacy_ids != active_ids,
        }
    )
    return out


# ── Instrument-era display regions (all-era Pareto view) ────────────────────
# The append-only era registry (orchestration/instrument_eras.yaml, human-owned)
# is the source of truth for metric-comparability boundaries. The all-era Pareto
# view labels every point with the era region it falls in, so the operator sees
# the full performance progression without silently mixing instruments: the one
# codified read-time rescale (pre-E2 speed deinflation) is applied; every later
# boundary (e.g. the E5 v6+iqk kernel cutover) is labeled, never rescaled.
_PARETO_ERA_SCOPES = {"autopilot_speed", "autopilot_quality"}
# The only era boundary with a codified read-time rescale: speeds journaled
# before E2 (2026-06-01 double-count fix) multiply by
# `pareto_pre_epoch_speed_factor` (state knob, default 0.5).
_PARETO_SPEED_DEINFLATE_ERA_ID = "E2"


def _era_short_label(era_id: str) -> str:
    """Compact chart label for a registry era id: 'E5-autopilot-speed' → 'E5'."""
    m = re.match(r"(E\d+[a-z]?)", str(era_id))
    return m.group(1) if m else str(era_id)


def _autopilot_era_regions() -> tuple[list[dict[str, Any]], str | None]:
    """Chronological era regions for the autopilot Pareto plots.

    Reads the instrument-era registry and slices time at every autopilot-scoped
    `from` boundary. Region 0 is a synthetic 'pre-<first era>' interval so rows
    older than the earliest registered boundary still get a label. Returns
    (regions, error); on any registry problem the regions are empty and the
    error string is surfaced to the client instead of guessing boundaries.
    """
    loaded = load_scoped_era_rows(_PARETO_ERA_SCOPES, {}, instrument_eras_path(), now=None)
    if isinstance(loaded, dict):
        return [], str(loaded.get("reason", "instrument-era registry unavailable"))
    scoped_rows, _ = loaded

    boundaries: dict[float, list[str]] = {}
    for row in scoped_rows:
        if row.get("from") is None:
            continue
        from_ts = core_parse_era_epoch(row.get("from"))
        if from_ts is None:
            continue
        boundaries.setdefault(from_ts, []).append(str(row.get("id", "")))
    if not boundaries:
        return [], "no autopilot-scoped era rows with a from boundary in registry"

    ordered = sorted(boundaries.items())
    first_label = "+".join(sorted({_era_short_label(i) for i in ordered[0][1]}))
    regions: list[dict[str, Any]] = [
        {
            "index": 0,
            "id": f"pre-{first_label}",
            "era_ids": [],
            "from_ts": None,
            "until_ts": ordered[0][0],
        }
    ]
    for i, (ts, ids) in enumerate(ordered):
        regions.append(
            {
                "index": i + 1,
                "id": "+".join(sorted({_era_short_label(era_id) for era_id in ids})),
                "era_ids": ids,
                "from_ts": ts,
                "until_ts": ordered[i + 1][0] if i + 1 < len(ordered) else None,
            }
        )
    return regions, None


def _era_region_index_for_ts(regions: list[dict[str, Any]], ts: float | None) -> int | None:
    if ts is None:
        return None
    for region in regions:
        start, end = region.get("from_ts"), region.get("until_ts")
        if (start is None or ts >= start) and (end is None or ts < end):
            return region["index"]
    return None


def _label_pareto_entries_with_eras(
    entries: list[dict[str, Any]], regions: list[dict[str, Any]]
) -> None:
    """Stamp each shaped entry with the era region its timestamp falls in.

    Era honesty (quality axis, 2026-07-26): entries from any region OTHER than
    the latest one additionally carry ``historical_instrument: True`` — they
    were measured under an earlier instrument era and are historical priors,
    not comparable to current-era points. Label ONLY — values are NEVER
    rescaled here (the sole rescale is the codified pre-E2 speed deinflation
    applied upstream). Entries with no parsable timestamp get ``None`` (era
    unknown), never ``False``, so the client cannot mistake them for
    current-instrument points.
    """
    latest_index = max((r["index"] for r in regions), default=None)
    for entry in entries:
        idx = _era_region_index_for_ts(regions, _parse_journal_ts(entry.get("timestamp")))
        entry["era_index"] = idx
        entry["era"] = regions[idx]["id"] if idx is not None else None
        entry["historical_instrument"] = (
            (idx != latest_index) if idx is not None and latest_index is not None else None
        )


def _autopilot_journal_shards() -> list[Path]:
    """All autopilot journal shards, oldest→newest.

    The autopilot rotates its journal on restart — trial 999 ended
    ``autopilot_journal.jsonl`` and the live run continued into
    ``autopilot_journal_1.jsonl`` at trial 1000+ — matching the multi-path
    convention already used by ``optimization_brief.DEFAULT_JOURNAL_PATHS``. The
    dashboard must read the base file PLUS every ``autopilot_journal_<n>.jsonl``
    rotation, or its journal-derived panels (gepa, pareto frontier, trial
    progress) silently freeze at the last trial in the base file. That is exactly
    how the gepa/frontier panels sat at trial 999 for days while the live run
    advanced past 1073 in ``_1`` — a stale-panel bug the freshness health check
    surfaced. Sorted by numeric rotation suffix so the merge preserves trial
    order even past ``_9`` → ``_10``; the un-suffixed base file sorts first. Only
    pure numeric suffixes are included — snapshot/backup files with other
    suffixes are ignored.
    """
    base = _AUTOPILOT_JOURNAL_PATH
    stem = base.stem  # "autopilot_journal"
    shard_re = re.compile(rf"{re.escape(stem)}_(\d+)\.jsonl$")
    ordered: list[tuple[int, Path]] = []
    try:
        candidates = list(base.parent.glob(f"{stem}*.jsonl"))
    except OSError:
        candidates = []
    for p in candidates:
        if p.name == base.name:
            ordered.append((-1, p))
            continue
        m = shard_re.match(p.name)
        if m:
            ordered.append((int(m.group(1)), p))
    return [p for _, p in sorted(ordered, key=lambda t: t[0])]


_AUTOPILOT_JOURNAL_CACHE_LOCK = threading.Lock()
_AUTOPILOT_JOURNAL_CACHE: dict[tuple[tuple[str, int, int], ...], tuple[dict[str, Any], ...]] = {}
_AUTOPILOT_JOURNAL_CACHE_MAX = 8


def _read_autopilot_journal_rows(path: Path | None = None) -> list[dict[str, Any]] | None:
    # With no explicit path, read ALL journal shards (base + rotations) in trial
    # order so journal-derived panels follow the live run across a rotation
    # instead of freezing at the last trial in the base file. An explicit path
    # keeps single-file behaviour for callers that want exactly one shard.
    # Memoized on (resolved_path, st_size, st_mtime_ns) across shards (A1-08):
    # stat calls are cheap; full JSONL reparsing across 1k+ trials is not.
    paths = [path] if path is not None else _autopilot_journal_shards()
    existing: list[tuple[Path, str, int, int]] = []
    for p in paths:
        if not p:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        existing.append((p, str(p.resolve()), st.st_size, st.st_mtime_ns))
    if not existing:
        return None
    cache_key = tuple((resolved, size, mtime_ns) for _, resolved, size, mtime_ns in existing)
    with _AUTOPILOT_JOURNAL_CACHE_LOCK:
        cached = _AUTOPILOT_JOURNAL_CACHE.get(cache_key)
    if cached is not None:
        return [dict(row) for row in cached]

    rows: list[dict[str, Any]] = []
    any_read = False
    for p, _, _, _ in existing:
        try:
            with open(p) as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
            any_read = True
        except Exception:
            continue
    if not any_read:
        return None
    frozen = tuple(rows)
    with _AUTOPILOT_JOURNAL_CACHE_LOCK:
        if len(_AUTOPILOT_JOURNAL_CACHE) >= _AUTOPILOT_JOURNAL_CACHE_MAX:
            _AUTOPILOT_JOURNAL_CACHE.clear()
        _AUTOPILOT_JOURNAL_CACHE[cache_key] = frozen
    return [dict(row) for row in frozen]


# ── H2: shared snapshot epoch for the autopilot-state plane ──────────────────
# The pareto / autopilot_progress / process_status / insight_graph panels each
# INDEPENDENTLY re-read autopilot_state.json + the rotating journal at their OWN
# request instant, with no shared generation token — so panel A (trial N) can
# render beside panel B (trial N-1): a cross-panel tear. The prior "coherent
# snapshot" fix (_snapshot_impl) covered only the LIVE-INFERENCE plane. These
# helpers give the autopilot plane a single, cheap, stat-based generation token
# so the four panels can be cross-checked / assembled into one coherent frame.


def _newest_journal_shard_stat() -> tuple[Path, int, int] | None:
    """``(path, st_size, st_mtime_ns)`` of the newest journal shard, or ``None``.

    Picks the shard with the newest mtime across the base file + every
    ``autopilot_journal_<n>.jsonl`` rotation (the live run appends to the
    highest-suffix shard, but choosing by mtime is robust to a base file touched
    after a rotation). Pure ``stat()`` — no file-content read.
    """
    best: tuple[Path, int, int] | None = None
    for p in _autopilot_journal_shards():
        try:
            st = p.stat()
        except OSError:
            continue
        if best is None or st.st_mtime_ns > best[2]:
            best = (p, st.st_size, st.st_mtime_ns)
    return best


def _autopilot_state_generation(*, state_path: Path | None = None) -> str:
    """Shared coherence token for the autopilot-state plane (H2).

    Combines ``autopilot_state.json``'s ``(st_mtime_ns, st_size)`` with the
    NEWEST journal shard's ``(name, size, st_mtime_ns)`` into one opaque string.
    Any write to state.json OR any append/rotation of the journal changes the
    token, so the four autopilot panels — which each re-read these files
    independently — can be cross-checked: a client holding two panels whose
    ``state_generation`` tokens DIFFER knows it has a TORN set (panel A at trial
    N beside panel B at trial N-1) and must discard/refetch. Cheap: pure
    ``stat()``, never reads the file bodies. ``state_path`` resolves the module
    global at CALL time so tests (and any future path override) take effect.
    """
    state_path = state_path if state_path is not None else _AUTOPILOT_STATE_PATH
    try:
        st = state_path.stat()
        state_tok = f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        state_tok = "absent"
    shard = _newest_journal_shard_stat()
    if shard is None:
        journal_tok = "absent"
    else:
        p, size, mtime_ns = shard
        journal_tok = f"{p.name}:{size}:{mtime_ns}"
    return f"state={state_tok}|journal={journal_tok}"


def _journal_max_trial_id(rows: list[dict[str, Any]] | None) -> int | None:
    """Highest integer ``trial_id`` across ``rows`` (the append-only journal)."""
    best: int | None = None
    for row in rows or []:
        try:
            tid = int(row.get("trial_id"))
        except (TypeError, ValueError):
            continue
        if best is None or tid > best:
            best = tid
    return best


def _state_trial_counter(*, state_path: Path | None = None) -> int | None:
    """``trial_counter`` from autopilot_state.json as an int, or ``None``.

    Resolves the module global at CALL time so a monkeypatched path takes effect.
    """
    state_path = state_path if state_path is not None else _AUTOPILOT_STATE_PATH
    try:
        state = _read_json_object(state_path)
    except Exception as exc:
        _record_degraded("autopilot_state", exc, logger=logger)
        return None
    try:
        return int(state.get("trial_counter"))
    except (TypeError, ValueError):
        return None


def _autopilot_snapshot_sources() -> list["_FreshnessSource"]:
    """Freshness sources for the combined autopilot frame: state + journal.

    Thresholds mirror the ``autopilot_progress`` / ``gepa`` panel specs so the
    combined frame's staleness badge agrees with the per-panel ones.
    """
    try:
        state_m: float | None = _AUTOPILOT_STATE_PATH.stat().st_mtime
    except OSError:
        state_m = None
    shard = _newest_journal_shard_stat()
    journal_m = (shard[2] / 1e9) if shard is not None else None
    return [
        _FreshnessSource("autopilot_state", state_m, 300, 1800),
        _FreshnessSource("autopilot_journal", journal_m, 600, 3600),
    ]


def _read_strategy_store_rows(
    path: Path | None = None,
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Read StrategyStore rows from the on-disk SQLite mirror in read-only mode."""
    store_dir = path or _STRATEGY_STORE_PATH
    db_path = store_dir / "strategies.db"
    if not db_path.exists():
        return None

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.5)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = 1")
        except sqlite3.Error as exc:
            logger.debug("strategy_store PRAGMA query_only failed: %s", exc)
        rows: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT id, description, insight, source_trial_id, species, created_at, "
            "metadata_json, entry_type, evidence_trial_ids "
            "FROM strategies ORDER BY created_at ASC"
        ):
            try:
                metadata = json.loads(row["metadata_json"] or "{}")
            except Exception:
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            try:
                evidence_trial_ids_raw = json.loads(row["evidence_trial_ids"] or "[]")
            except Exception:
                evidence_trial_ids_raw = []
            evidence_trial_ids: list[int] = []
            if isinstance(evidence_trial_ids_raw, list):
                for item in evidence_trial_ids_raw:
                    try:
                        evidence_trial_ids.append(int(item))
                    except (TypeError, ValueError):
                        continue
            rows.append(
                {
                    "id": row["id"],
                    "description": row["description"],
                    "insight": row["insight"],
                    "source_trial_id": row["source_trial_id"],
                    "species": row["species"],
                    "created_at": row["created_at"],
                    "metadata": metadata,
                    "entry_type": row["entry_type"] or "raw",
                    "evidence_trial_ids": evidence_trial_ids,
                }
            )
        return rows
    except Exception as exc:
        _record_degraded("strategy_store", exc, errors=errors, logger=logger)
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _read_planner_hint_seed_rows(
    path: Path | None = None,
    *,
    errors: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Read planner-hint seed rows from the curated YAML source."""
    seed_path = path or _PLANNER_HINT_SEEDS_PATH
    if not seed_path.exists():
        return None
    try:
        import yaml
    except Exception as exc:
        _record_degraded("planner_hint_seeds", exc, errors=errors, logger=logger)
        return None

    try:
        loaded = yaml.safe_load(seed_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _record_degraded("planner_hint_seeds", exc, errors=errors, logger=logger)
        return None
    if not isinstance(loaded, list):
        return None

    rows: list[dict[str, Any]] = []
    for item in loaded:
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        title = str(item.get("title") or "").strip()
        description = str(item.get("description") or "").strip()
        insight = str(item.get("insight") or "").strip()
        source_handoff = str(item.get("source_handoff") or "").strip()
        if not slug or not title or not description or not insight or not source_handoff:
            continue
        evidence_trial_ids: list[int] = []
        evidence_raw = item.get("evidence_trial_ids")
        if isinstance(evidence_raw, list):
            for evidence_id in evidence_raw:
                try:
                    evidence_trial_ids.append(int(evidence_id))
                except (TypeError, ValueError):
                    continue
        bind_identifiers_raw = item.get("bind_identifiers")
        bind_identifiers = (
            [str(value).strip() for value in bind_identifiers_raw if str(value).strip()]
            if isinstance(bind_identifiers_raw, list)
            else []
        )
        rows.append(
            {
                "id": f"seed:{slug}",
                "description": description,
                "insight": insight,
                "source_trial_id": None,
                "species": str(item.get("species") or "").strip(),
                "created_at": "",
                "metadata": {
                    "tranche": str(item.get("tranche") or "").strip(),
                    "confidence": str(item.get("confidence") or "").strip(),
                    "bind_status": str(item.get("bind_status") or "").strip().lower(),
                    "bind_identifiers": bind_identifiers,
                    "seed_campaign": slug,
                    "source_handoff": source_handoff,
                    "seeded_reason": str(item.get("seeded_reason") or "").strip(),
                    "seeded_from": str(seed_path.name),
                },
                "entry_type": str(item.get("entry_type") or "pattern").strip() or "pattern",
                "evidence_trial_ids": evidence_trial_ids,
                "planner_hint": True,
                "slug": slug,
                "title": title,
            }
        )
    return rows


def _insight_graph_payload(
    *,
    focus: str | None = None,
    depth: int = _INSIGHT_GRAPH_DEFAULT_DEPTH,
    limit: int = _INSIGHT_GRAPH_DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Build a bounded, read-only graph over journal rows and StrategyStore data (A1-07)."""
    degraded_errors: list[dict[str, str]] = []
    journal_rows = _read_autopilot_journal_rows() or []
    journal_rows, journal_meta = _latest_journal_run_rows(
        _effective_journal_trial_rows(journal_rows)
    )
    try:
        strategy_rows = _read_strategy_store_rows(errors=degraded_errors) or []
    except TypeError:
        strategy_rows = _read_strategy_store_rows() or []
    try:
        planner_hint_rows = _read_planner_hint_seed_rows(errors=degraded_errors) or []
    except TypeError:
        planner_hint_rows = _read_planner_hint_seed_rows() or []
    return build_insight_graph(
        journal_rows,
        strategy_rows,
        planner_hint_rows,
        focus=focus,
        depth=depth,
        limit=limit,
        journal_meta=journal_meta,
        degraded_errors=degraded_errors,
        source_paths={
            "journal_path": str(_AUTOPILOT_JOURNAL_PATH),
            "strategy_store_path": str(_STRATEGY_STORE_PATH / "strategies.db"),
            "planner_hint_seed_path": str(_PLANNER_HINT_SEEDS_PATH),
        },
    )


def _shape_baseline_promotion_event(event: dict[str, Any]) -> dict[str, Any]:
    proof = event.get("proof") if isinstance(event.get("proof"), dict) else {}
    result_metrics = (
        event.get("result_metrics") if isinstance(event.get("result_metrics"), dict) else {}
    )
    previous_quality = event.get("previous_quality")
    new_quality = event.get("new_quality")
    try:
        quality_delta = (
            float(new_quality) - float(previous_quality)
            if previous_quality is not None and new_quality is not None
            else None
        )
    except (TypeError, ValueError):
        quality_delta = None
    return {
        "source_trial_id": event.get("source_trial_id"),
        "tier": event.get("tier"),
        "previous_quality": previous_quality,
        "new_quality": new_quality,
        "quality_delta": quality_delta,
        "timestamp": event.get("timestamp", ""),
        "reason": event.get("reason", ""),
        "policy_version": event.get("policy_version", ""),
        "actor": event.get("actor", ""),
        "matrix_status": proof.get("matrix_status"),
        "speed_metric_mode": proof.get("speed_metric_mode"),
        "result_quality": result_metrics.get("quality"),
        "result_speed": result_metrics.get("speed"),
        "pareto_status": result_metrics.get("pareto_status"),
    }


def _baseline_promotion_summary(
    rows: list[dict[str, Any]] | None,
    *,
    current_run_only: bool = True,
    limit: int = 20,
) -> dict[str, Any]:
    selected_rows = list(rows or [])
    if current_run_only:
        selected_rows, _meta = _latest_journal_run_rows(selected_rows)
    latest_trial_id = None
    for row in selected_rows:
        try:
            trial_id = int(row.get("trial_id"))
        except (TypeError, ValueError):
            continue
        if latest_trial_id is None or trial_id > latest_trial_id:
            latest_trial_id = trial_id
    events = [row for row in selected_rows if row.get("type") == _BASELINE_PROMOTION_EVENT_TYPE]
    events.sort(key=lambda row: _parse_journal_ts(row.get("timestamp")) or 0)
    recent = [_shape_baseline_promotion_event(row) for row in events[-limit:]]
    latest_promotion_trial_id = recent[-1].get("source_trial_id") if recent else None
    trials_since_promotion = None
    try:
        if latest_trial_id is not None and latest_promotion_trial_id is not None:
            trials_since_promotion = max(0, int(latest_trial_id) - int(latest_promotion_trial_id))
    except (TypeError, ValueError):
        trials_since_promotion = None
    return {
        "count": len(events),
        "recent": recent,
        "latest_trial_id": latest_trial_id,
        "latest_promotion_trial_id": latest_promotion_trial_id,
        "trials_since_promotion": trials_since_promotion,
    }


def _trial_outcome_summary(
    rows: list[dict[str, Any]] | None,
    *,
    current_run_only: bool = True,
) -> dict[str, Any]:
    """Summarize keep/revert and learning-exclusion outcomes from journal rows.

    The dashboard only reports rates that can be derived from existing journal
    fields. If a category is absent, its rate stays ``None`` rather than being
    inferred from another bucket.
    """
    selected_rows = list(rows or [])
    if current_run_only:
        selected_rows, _meta = _latest_journal_run_rows(selected_rows)
    promotion_trial_ids = [
        int(row["source_trial_id"])
        for row in selected_rows
        if row.get("type") == _BASELINE_PROMOTION_EVENT_TYPE
        if str(row.get("source_trial_id") or "").isdigit()
    ]
    selected_rows = _effective_journal_trial_rows(selected_rows)

    keep_revert_total = 0
    keepable_count = 0
    wasted_eval_count = 0
    learning_excluded_count = 0
    active_trial_count = 0
    regression_count = 0

    for row in selected_rows:
        bug = str(row.get("bug_corrupted_by") or "").strip()
        outcome_rate_eligible = not bug or bug == "mad_noise"
        outcome_status = str(row.get("outcome_status") or "ok").strip().lower()
        action_type = str(row.get("action_type") or "").strip()
        is_active_trial = (
            outcome_rate_eligible
            and outcome_status not in {"invalid", "skipped"}
            and action_type not in {"distill_knowledge", "reset_memories"}
        )
        if is_active_trial:
            active_trial_count += 1
            deficiency = str(row.get("deficiency_category") or "").strip().lower()
            failure_analysis = str(row.get("failure_analysis") or "").lower()
            if deficiency in {"regression", "per_suite_regression"} or (
                "regression" in failure_analysis
            ):
                regression_count += 1
        if bug and bug != "mad_noise":
            continue
        decision = str(row.get("keep_revert_decision") or "").strip()
        eval_details = row.get("eval_details")
        learning_exclusion_by = ""
        if isinstance(eval_details, dict):
            learning_exclusion = eval_details.get("learning_exclusion")
            if isinstance(learning_exclusion, dict):
                learning_exclusion_by = str(learning_exclusion.get("by") or "").strip()
        is_learning_excluded = bool(learning_exclusion_by) or decision == "excluded"
        if decision in {"keep", "revert", "excluded", "unchanged"}:
            keep_revert_total += 1
            if decision == "keep":
                keepable_count += 1
            elif decision == "revert":
                wasted_eval_count += 1
        if is_learning_excluded:
            learning_excluded_count += 1

    def _rate(count: int, total: int) -> float | None:
        if total <= 0:
            return None
        return round(count / total, 3)

    def _per_100(count: int, total: int) -> float | None:
        if total <= 0:
            return None
        return round((count / total) * 100.0, 3)

    return {
        "keepable_rate": {
            "count": keepable_count,
            "total": keep_revert_total,
            "rate": _rate(keepable_count, keep_revert_total),
        },
        "wasted_eval_rate": {
            "count": wasted_eval_count,
            "total": keep_revert_total,
            "rate": _rate(wasted_eval_count, keep_revert_total),
        },
        "learning_excluded_rate": {
            "count": learning_excluded_count,
            "total": keep_revert_total,
            "rate": _rate(learning_excluded_count, keep_revert_total),
        },
        "active_trial_count": active_trial_count,
        "regression_per_active_trial": {
            "count": regression_count,
            "total": active_trial_count,
            "rate": _rate(regression_count, active_trial_count),
        },
        "promotions_per_100_active_trials": {
            "count": len(promotion_trial_ids),
            "total": active_trial_count,
            "per_100": _per_100(len(promotion_trial_ids), active_trial_count),
        },
    }


def _autopilot_current_code_health(
    *,
    errors: list[dict[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Return the current-code health report when the phase snapshot exists."""
    try:
        report = build_phase_health_report(
            path=AUTOPILOT_PHASE_PATH,
            require_current_code=True,
        )
        if str(report.get("status") or "") in {"missing", "unavailable"}:
            return None
        report = dict(report)
        try:
            report["restart_advice"] = _build_autopilot_restart_advice(
                report,
                max_trials=int(os.environ.get("AUTOPILOT_DASHBOARD_RESTART_MAX_TRIALS", "3000")),
            )
        except Exception as exc:  # noqa: BLE001
            report["restart_advice"] = {
                "advisor_version": "autopilot_restart_advisor.v1",
                "ok": False,
                "status": "manual_attention",
                "restart_needed": False,
                "safe_to_restart_now": False,
                "reason": f"restart advice unavailable: {exc}",
                "blockers": [f"restart advice unavailable: {exc}"],
            }
        return report
    except Exception as exc:
        _record_degraded("autopilot_code_health", exc, errors=errors, logger=logger)
        return None


def _pareto_from_journal(
    session_start_ts: float | None,
    *,
    current_run_only: bool = False,
    max_trial_id: int | None = None,
    deinflate_before_ts: float | None = None,
    deinflate_factor: float = 1.0,
    exclude_before_ts: float | None = None,
    objective_policy: str = LEGACY_OBJECTIVE_POLICY,
    rows: list[dict[str, Any]] | None = None,
    **hygiene_kwargs: Any,
) -> dict[str, Any] | None:
    """Reconstruct Pareto data from the append-only journal.

    ``hygiene_kwargs`` forwards Wave Q.1 ``apply_frontier_hygiene`` / ``rotation_period`` /
    ``current_rotation_floor`` / ``anti_mem_since`` to the reconstruction.
    """
    if rows is None:
        rows = _read_autopilot_journal_rows()
    if rows is None:
        return None

    return reconstruct_archive_from_journal_rows(
        rows,
        session_start_ts,
        current_run_only=current_run_only,
        max_trial_id=max_trial_id,
        deinflate_before_ts=deinflate_before_ts,
        deinflate_factor=deinflate_factor,
        exclude_before_ts=exclude_before_ts,
        objective_policy=objective_policy,
        **hygiene_kwargs,
    )


def _resolved_autopilot_log() -> Path:
    if AUTOPILOT_LOG != PATHS.autopilot_log:
        return AUTOPILOT_LOG
    return PATHS.resolve_autopilot_log()


def _newest_autopilot_log() -> Path | None:
    """Return the most-recently-modified autopilot stdout log, if any."""
    try:
        primary = _resolved_autopilot_log()
        if PATHS.log_override is not None:
            return primary
        if (PATHS.runtime_dir is not None or primary != AUTOPILOT_LOG) and (
            nonempty_log_mtime(primary) is not None
        ):
            return primary
        candidates = [
            primary,
            *_AUTOPILOT_LOG_DIR.glob("autopilot_restart_*.log"),
            *_AUTOPILOT_TMP_LOG_DIR.glob("autopilot_restart_*.log"),
            *_AUTOPILOT_TMP_LOG_DIR.glob("autopilot_authority_*.log"),
        ]
        newest = max(
            (
                (modified, path)
                for path in candidates
                if (modified := nonempty_log_mtime(path)) is not None
            ),
            default=None,
            key=lambda item: item[0],
        )
        return newest[1] if newest else None
    except Exception as exc:
        _record_degraded("autopilot_stdout_log", exc, logger=logger)
        return None


def _tail_deep_eval_progress(log_path: Path) -> dict[str, int | str] | None:
    """Scan the autopilot log for the most-recent `T<n> progress: X/Y` line.

    The eval tower emits these lines as each question completes, so this gives
    the *true* completion fraction for a deep_eval trial — far more accurate
    than the historical-median estimate. Returns a dict with `eval_label`,
    `completed`, and `total`, or None.

    Matches any tier digit (`T0`..`T3` and future tiers) — the label tracks the
    eval tier, so a hardcoded `T[12]` silently dropped the T3 expert/hard lane back
    to the p90 estimate. `\\d+` keeps this generic as new tiers land, and the
    matched tier label is surfaced so the dashboard can display `T3 400/500`
    instead of a generic tower fraction.
    """
    if not log_path.exists():
        return None
    pat = re.compile(r"(T\d+) progress: (\d+)/(\d+)")
    try:
        # Tail-read: tier-2 evals can run hours and the log can be large; read
        # only the last 64 KB to find the most recent progress marker.
        with open(log_path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            chunk = fh.read().decode("utf-8", errors="replace")
        last_match = None
        for m in pat.finditer(chunk):
            last_match = m
        if last_match:
            return {
                "eval_label": last_match.group(1),
                "completed": int(last_match.group(2)),
                "total": int(last_match.group(3)),
            }
    except Exception as exc:
        _record_degraded("deep_eval_progress", exc, logger=logger)
    return None


def _autopilot_progress_payload() -> dict[str, Any]:
    return _build_autopilot_progress_payload(_sys.modules[__name__])


@router.get("/dashboard/api/autopilot_progress")
async def autopilot_progress() -> JSONResponse:
    """Live progress estimate for the autopilot's currently-running trial."""
    return JSONResponse(await asyncio.to_thread(_autopilot_progress_payload), headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/pareto")
async def pareto(max_dominated: int = 600, scope: str = "current") -> JSONResponse:
    return await _build_pareto_response(_sys.modules[__name__], max_dominated, scope)


_AUTOPILOT_SNAPSHOT_MAX_COHERENCE_ATTEMPTS = 2


@router.get("/dashboard/api/autopilot_snapshot")
async def autopilot_snapshot(scope: str = "current") -> JSONResponse:
    """One coherent frame of the four autopilot-state panels (H2).

    The pareto / autopilot_progress / process_status / insight_graph panels each
    re-read autopilot_state.json + the rotating journal at their OWN request
    instant, so a client polling them separately can splice panel A (trial N)
    beside panel B (trial N-1). This endpoint builds all four inside ONE call,
    stamps them with ONE shared ``state_generation`` token, and re-checks the
    token after the build: if the underlying state advanced mid-build the frame
    is rebuilt (bounded retries) so the returned set is coherent
    (``coherent: true``). A client should prefer this endpoint; if it still
    polls the four panels individually it cross-checks their ``state_generation``
    and discards any set whose tokens disagree. Also carries the H5
    ``value_consistency`` verdict (state ``trial_counter`` vs journal max trial).
    """
    return await _autopilot_snapshot_impl(scope=scope)


async def _autopilot_snapshot_impl(scope: str = "current") -> JSONResponse:
    now = time.time()
    frame: dict[str, Any] = {}
    attempts = 0
    while attempts < _AUTOPILOT_SNAPSHOT_MAX_COHERENCE_ATTEMPTS:
        attempts += 1
        gen_before = await asyncio.to_thread(_autopilot_state_generation)
        # ONE shared read of the journal shards for the frame-level summary
        # (reusing the existing rotation-aware reader); the per-panel logic is
        # reused unchanged via the endpoint calls below rather than duplicated.
        journal_rows = (await asyncio.to_thread(_read_autopilot_journal_rows)) or []
        journal_max_trial = _journal_max_trial_id(journal_rows)
        state_trial_counter = _state_trial_counter()
        process = json.loads((await process_status()).body)
        progress = json.loads((await autopilot_progress()).body)
        pareto_body = json.loads((await pareto(scope=scope)).body)
        insight = json.loads((await insight_graph()).body)
        gen_after = _autopilot_state_generation()
        frame = {
            "gen_before": gen_before,
            "gen_after": gen_after,
            "journal_rows_available": len(journal_rows),
            "journal_max_trial": journal_max_trial,
            "state_trial_counter": state_trial_counter,
            "panels": {
                "process_status": process,
                "autopilot_progress": progress,
                "pareto": pareto_body,
                "insight_graph": insight,
            },
        }
        # gen_before == gen_after ⇒ nothing wrote state.json / the journal while
        # the four panels were built ⇒ they reflect ONE instant. A mismatch is a
        # detected tear; rebuild once more before giving up.
        if gen_before == gen_after:
            break

    gen = frame["gen_before"]
    coherent = frame["gen_before"] == frame["gen_after"]
    panels = frame["panels"]
    # Normalize every panel to the frame's single token so the assembled set is
    # self-consistent even in the (flagged) incoherent case.
    for panel in panels.values():
        if isinstance(panel, dict):
            panel["state_generation"] = gen
    consistency = _value_consistency(frame["state_trial_counter"], frame["journal_max_trial"])
    body: dict[str, Any] = {
        "generated_at": now,
        "state_generation": gen,
        "coherent": coherent,
        "coherence_attempts": attempts,
        "state_trial_counter": frame["state_trial_counter"],
        "journal_max_trial_id": frame["journal_max_trial"],
        "journal_rows_available": frame["journal_rows_available"],
        "value_consistency": consistency,
        "panels": panels,
    }
    # Freshness envelope built inline from the autopilot-plane sources (state +
    # journal) with the H5 value-consistency verdict attached — no dashboard_panels
    # registry key required, so this stays additive.
    body["_freshness"] = _freshness_envelope(
        _autopilot_snapshot_sources(),
        now=now,
        generated_at=now,
        consistency=consistency,
    )
    return JSONResponse(body, headers=_NO_STORE_HEADERS)


@router.get("/dashboard/api/version")
async def version() -> JSONResponse:
    """Return current build state for the hard-reload-needed indicator.

    The browser polls this every ~30s. If the returned `dashboard_py_mtime`
    or `git_sha` differs from what was captured at page load, the dashboard
    shows a "new build — hard-reload" badge.

    Returns:
        git_sha: short SHA of the orchestrator repo HEAD (or None if read fails)
        dashboard_py_mtime: float epoch seconds; bumps when route handlers
            change (would require an orchestrator API reload to take effect,
            but useful to surface in case the file changed without restart)
        server_started_at: float epoch seconds; bumps on orchestrator restart
        server_launch_git_sha: short SHA stamped by the launcher at restart
    """

    def mtime(p: Path) -> float | None:
        try:
            return p.stat().st_mtime
        except Exception:
            return None

    return JSONResponse(
        _stamp(
            {
                "git_sha": _read_git_short_sha(),
                "dashboard_py_mtime": mtime(_DASHBOARD_PY_FOR_VERSION),
                "server_started_at": _SERVER_STARTED_AT,
                "server_launch_git_sha": _SERVER_LAUNCH_GIT_SHA,
            },
            "build_rev",
        )
    )


@router.get("/dashboard/api/llama_fleet_ids")
async def llama_fleet_ids() -> JSONResponse:
    """Aggregate per-port llama-server fleet-startup markers.

    Used by the autopilot's OrchestratorWatcher to:
      1. Resolve role→port lookups (each marker carries the canonical
         role list served by that llama-server process).
      2. Detect operator-initiated reloads (when a stored `started_at`
         differs from a fresh poll, that port restarted).
      3. Distinguish operator-initiated reloads (`source=stack_commands`)
         from external restarts (any other source value).

    See scripts/server/fleet_markers.py for the marker file format and
    handoffs/active/autopilot-exogenous-restart-resilience.md sections
    5.1 + 5.2 for the design.

    Returns:
        per_port: {port: {started_at: float, source: str, roles: list[str]}}
        now: float epoch seconds (for the client's freshness math)
    """
    try:
        from scripts.server.fleet_markers import discover_llama_markers

        per_port = discover_llama_markers()
    except Exception as exc:
        return JSONResponse({"error": str(exc), "per_port": {}, "now": time.time()})
    # JSON keys must be strings; convert int ports to strings for transport.
    return JSONResponse(
        {
            "per_port": {str(p): m for p, m in per_port.items()},
            "now": time.time(),
        }
    )


def _topology_activity_payload(
    window_s: float = 600.0,
    *,
    now: float | None = None,
    structured_requests: list[dict[str, Any]] | None = None,
    slots_by_port: dict[int, list[dict[str, Any]]] | None = None,
    port_roles: dict[int, str] | None = None,
    recent_completed_tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _build_topology_activity_payload(_sys.modules[__name__], window_s, now=now, structured_requests=structured_requests, slots_by_port=slots_by_port, port_roles=port_roles, recent_completed_tasks=recent_completed_tasks)


@router.get("/dashboard/api/topology_activity")
async def topology_activity(window_s: float = 600.0) -> JSONResponse:
    # Poll llama-server /slots here so the STANDALONE panel carries the same
    # ground-truth occupancy as the coherent snapshot. Without this the panel
    # can only ever report reachability, which is what made a saturated role
    # render as "idle · servers up".
    try:
        slots_by_port, _meta = await _poll_all_slots()
    except Exception:
        slots_by_port = None  # unknown, NOT zero — renders as "activity unknown"
    return JSONResponse(_topology_activity_payload(window_s=window_s, slots_by_port=slots_by_port))


def _build_topology_nodes(numa_mode: str | None = None) -> list[dict[str, Any]]:
    return _build_topology_nodes_impl(_sys.modules[__name__], numa_mode)


_TOPOLOGY_NODES_CACHE: dict[str, Any] = {"ts": 0.0, "nodes": None}
_TOPOLOGY_NODES_TTL_S = 3.0

# Region locks + port discovery feed BOTH the 2 Hz snapshot tick and the
# structured-tap producers (per SSE connection, per worker). Recomputing them
# per call means one slow /proc pass or ps(1) scan stalls the topology,
# region-locks AND live-tap panels together — the exact trio-staleness failure
# domain. TTLs sit far below the client's 12s/30s badge escalation thresholds.
_REGION_LOCKS_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None}
_REGION_LOCKS_TTL_S = 1.0
_PORT_ROLES_CACHE: dict[str, Any] = {"ts": 0.0, "ports": None}
_PORT_ROLES_TTL_S = 2.0


def _region_locks_cached(numa_mode: str | None = None) -> dict[str, Any]:
    """TTL-cached `_region_locks_payload()` that fails open to the last good
    payload (marked `stale_cache` + `error`) instead of raising into the
    serve path."""
    active_mode = numa_mode or active_stack_numa_mode()
    now = time.time()
    c = _REGION_LOCKS_CACHE
    payload = c.get("payload")
    if (
        payload is not None
        and c.get("numa_mode") == active_mode
        and (now - c["ts"]) < _REGION_LOCKS_TTL_S
    ):
        return payload
    try:
        payload = _region_locks_payload(active_mode)
    except Exception as exc:
        stale = c.get("payload")
        if stale is None:
            return {"error": str(exc), "entries": [], "by_role": {}}
        return {**stale, "error": str(exc), "stale_cache": True}
    c["ts"] = now
    c["numa_mode"] = active_mode
    c["payload"] = payload
    return payload


def _port_roles_cached() -> dict[int, str]:
    """TTL-cached `_discover_llama_ports()` (a ps(1) subprocess per call)."""
    now = time.time()
    c = _PORT_ROLES_CACHE
    ports = c.get("ports")
    if ports is not None and (now - c["ts"]) < _PORT_ROLES_TTL_S:
        return ports
    ports = _discover_llama_ports()
    c["ts"] = now
    c["ports"] = ports
    return ports


def _topology_nodes_cached(numa_mode: str | None = None) -> list[dict[str, Any]]:
    """Topology nodes with a short TTL.

    Topology STRUCTURE (which roles/ports exist) changes only on stack
    changes/reboots, so rebuilding it (~90ms of /proc scanning) on every 2 Hz
    snapshot tick — across 6 uvicorn workers — would burn real CPU on the
    inference host for no benefit. A 3s TTL keeps the snapshot cheap while still
    reflecting a stack change within 3s. The live overlays (region locks, slot
    activity) are still rebuilt every tick, so per-role liveness stays
    real-time; only the node scaffold is cached. Per-worker cache (separate
    processes) is fine — the structure is identical across workers.
    """
    active_mode = numa_mode or active_stack_numa_mode()
    now = time.time()
    c = _TOPOLOGY_NODES_CACHE
    nodes = c.get("nodes")
    if (
        nodes is not None
        and c.get("numa_mode") == active_mode
        and (now - c["ts"]) < _TOPOLOGY_NODES_TTL_S
    ):
        return nodes
    nodes = _build_topology_nodes(active_mode)
    c["ts"] = now
    c["numa_mode"] = active_mode
    c["nodes"] = nodes
    return nodes


@router.get("/dashboard/api/topology")
async def topology() -> JSONResponse:
    """Return the live topology: nodes with role + display color + port.

    Uncached: the standalone endpoint is polled only every 5s, so its ~90ms
    rebuild is cheap here, and staying uncached keeps it deterministic w.r.t.
    injected inputs (the 2 Hz snapshot is the path that needs the TTL cache).
    """
    _topo_now = time.time()
    resolution = active_stack_numa_mode_resolution()
    active_mode = resolution["mode"]
    return JSONResponse(
        _stamp(
            {
                "nodes": _build_topology_nodes(active_mode),
                "generated_at": _topo_now,
                "stack_numa_mode": active_mode,
                # Provenance so the operator sees which source won and whether a
                # lower-precedence source (env/manifest) contradicts the realized
                # fleet — the C1 defense against a lying env silently inverting
                # the fleet-health picture.
                "stack_numa_mode_provenance": resolution,
            },
            "topology",
            now=_topo_now,
        )
    )


# ---------------------------------------------------------------------------
# Snapshot endpoint — point-in-time state of all slots + counters
# ---------------------------------------------------------------------------


def _classify_slot_poll_failure(exc: BaseException) -> str:
    """Map a /slots poll exception to refused|timeout|malformed|other."""
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, (httpx.ConnectError, ConnectionRefusedError)):
        return "refused"
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return "malformed"
    return "other"


# Per-fan-out failure-reason sink; set inside each poll task (tasks copy the
# context at creation, so overlapping fan-outs do not share a dict).
_SLOT_REASONS: contextvars.ContextVar[dict[int, str] | None] = contextvars.ContextVar(
    "_SLOT_REASONS", default=None)


async def _poll_slot(client: httpx.AsyncClient, port: int) -> list[dict[str, Any]] | None:
    """Fetch /slots from a single llama-server.

    A failure's class (refused, timeout, http_<code>, malformed, other) is
    recorded in the active ``_SLOT_REASONS`` sink when one is set; the return
    value is unchanged.

    Returns None on ANY failure (timeout, non-200, malformed body) — NOT [].
    The distinction is load-bearing: [] means "this server answered and has no
    slots", None means "we could not measure it". Collapsing the two made a
    timing-out server indistinguishable from an idle one, and a llama-server
    that is busy DECODING is precisely the one most likely to miss this
    deadline — so the old behaviour dropped busy servers out of the occupancy
    count and reported the remainder as if it were the whole fleet.
    (Observed 2026-08-04: port 8182 timed out on nearly every poll while
    generating, and `slots_poll_meta` still reported answered=18, timed_out=0.)
    """
    reasons = _SLOT_REASONS.get()
    try:
        # Split connect budget out of the 1.5s total: a SYN-blackholed port
        # must not consume the whole per-request budget before first byte.
        resp = await client.get(
            f"http://127.0.0.1:{port}/slots",
            # 2026-08-04: raised 1.5s -> 8s. llama-server answers /slots on the SAME
            # event loop that runs the batch, so a server inside a long prefill cannot
            # reply. Measured: port 8182 at n_prompt_tokens=45057 timed out at 10s and
            # answered in 0.9s once given 25s. At 1.5s the BUSIEST server was the one
            # most likely to vanish from the occupancy count — the dashboard got more
            # idle-looking the harder the fleet worked.
            #
            # 8s is a deliberate compromise, not a cure: no timeout reliably catches a
            # server mid-45k-token prefill, and this endpoint is polled on a UI cadence
            # so it cannot be unbounded. Ports still missed are now reported as
            # `unanswered_ports` and the count is labelled a lower bound, so the blind
            # spot is visible rather than silently folded into "idle".
            timeout=httpx.Timeout(8.0, connect=0.5),
        )
        if resp.status_code != 200:
            if reasons is not None:
                reasons[port] = f"http_{resp.status_code}"
            return None
        data = resp.json()
        if not isinstance(data, list):
            if reasons is not None:
                reasons[port] = "malformed"
            return None
        return data
    except Exception as exc:
        if reasons is not None:
            reasons[port] = _classify_slot_poll_failure(exc)
        return None


# Overall wall-clock budget for the ~29-port fan-out. Per-request timeouts do
# not bound the aggregate under load; snapshot() sits on the serve path of the
# topology / region-locks / live-tap panels, so an unbounded fan-out stales all
# three at once. Ports that miss the deadline report [] and are counted in
# slots_poll_meta rather than dropped silently.
_SLOTS_FANOUT_DEADLINE_S = 10.0

# Last successful /slots sample, shared with the (synchronous) tap funnel so it
# can attach live prefill/decode progress WITHOUT triggering its own fan-out —
# the 2 Hz snapshot stream keeps this warm whenever anyone is watching. RTG-47:
# `slot_progress` is how the machine page shows "tokens ingested so far" during
# a long prefill (the tap itself is silent until the first token).
_LAST_SLOTS: dict[str, Any] = {"ts": 0.0, "by_port": {}}
_SLOT_PROGRESS_FRESH_S = 15.0
# Cross-worker copy of the last good sample: uvicorn runs several workers and
# each has its own _LAST_SLOTS, so a worker that never polled would miss.
_SLOTS_CACHE_PATH = ORCHESTRATOR_LOG_DIR / "dashboard_slots_last.json"


def _write_slots_cache(ts: float, by_port: dict[int, list[dict[str, Any]]]) -> None:
    """Atomically persist the last good sample (tmp + rename); best effort."""
    try:
        _SLOTS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _SLOTS_CACHE_PATH.with_name(
            f"{_SLOTS_CACHE_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(
            {"ts": ts, "by_port": {str(p): v for p, v in by_port.items()}}))
        os.replace(tmp, _SLOTS_CACHE_PATH)
    except Exception:
        logger.debug("slots cache write failed", exc_info=True)


def _read_slots_cache() -> tuple[float, dict[int, list[dict[str, Any]]]]:
    """Read the cross-worker sample; (0.0, {}) when absent or unreadable."""
    try:
        raw = json.loads(_SLOTS_CACHE_PATH.read_text())
        ts = float(raw.get("ts") or 0.0)
        by_port = {int(p): v for p, v in (raw.get("by_port") or {}).items()
                   if isinstance(v, list)}
        return ts, by_port
    except Exception:
        return 0.0, {}


def _attach_slot_progress(
    requests: list[dict[str, Any]],
    *,
    slots_by_port: dict[int, list[dict[str, Any]]] | None = None,
    sampled_at: float | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Attach live ``slot_progress`` to tap requests from the last /slots sample.

    Attach-only-from-evidence rules:
    * the sample must be FRESH (≤ ``_SLOT_PROGRESS_FRESH_S``) — a stale sample
      attaches nothing rather than asserting yesterday's prefill;
    * only ``is_processing`` slots count — a finished slot retains its counters
      and attributing it to a request would revive a dead task's numbers;
    * a ``complete`` request never attaches — the busy slot on its port belongs
      to whichever request is still running there, not to it;
    * exactly one processing slot AND one live candidate request on the port ⇒
      unambiguous; several of either ⇒ port-level AGGREGATE with
      ``ambiguous: true`` (the tap does not know llama's internal task ids, so
      per-slot attribution would be a guess); none ⇒ no field at all.
    """
    now = time.time() if now is None else now
    if slots_by_port is None:
        sampled_at = float(_LAST_SLOTS.get("ts") or 0.0)
        slots_by_port = _LAST_SLOTS.get("by_port") or {}
        if (now - sampled_at) > _SLOT_PROGRESS_FRESH_S:
            file_ts, file_by_port = _read_slots_cache()
            if file_ts > sampled_at:
                sampled_at, slots_by_port = file_ts, file_by_port
    else:
        sampled_at = now if sampled_at is None else sampled_at
    if not slots_by_port or (now - sampled_at) > _SLOT_PROGRESS_FRESH_S:
        return requests

    def _req_port(req: dict[str, Any]) -> int | None:
        try:
            return int(req.get("port")) if req.get("port") not in (None, "") else None
        except (TypeError, ValueError):
            return None

    live_on_port: dict[int, int] = {}
    for req in requests:
        port = _req_port(req)
        if port is not None and str(req.get("status") or "") != "complete":
            live_on_port[port] = live_on_port.get(port, 0) + 1

    out_reqs: list[dict[str, Any]] = []
    for req in requests:
        out = req
        port = _req_port(req)
        terminal = str(req.get("status") or "") == "complete"
        busy = [
            s for s in (slots_by_port.get(port) or [])
            if isinstance(s, dict) and s.get("is_processing")
        ] if port is not None and not terminal else []
        if busy:
            def _decoded(slot: dict[str, Any]) -> int | None:
                nxt = slot.get("next_token")
                if isinstance(nxt, list) and nxt and isinstance(nxt[0], dict):
                    val = nxt[0].get("n_decoded")
                    return int(val) if isinstance(val, (int, float)) else None
                return None
            decoded = [d for d in (_decoded(s) for s in busy) if d is not None]
            out = dict(req)
            out["slot_progress"] = {
                "is_processing": True,
                "n_prompt_tokens": sum(int(s.get("n_prompt_tokens") or 0) for s in busy),
                "n_prompt_tokens_processed": sum(
                    int(s.get("n_prompt_tokens_processed") or 0) for s in busy),
                "n_decoded": sum(decoded) if decoded else None,
                "sampled_at": round(sampled_at, 3),
                "ambiguous": len(busy) > 1 or live_on_port.get(port, 0) > 1,
            }
        out_reqs.append(out)
    return out_reqs


def _count_values(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return dict(sorted(counts.items()))


async def _poll_all_slots(
    *,
    ports: list[int] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    return await _poll_all_slots_impl(_sys.modules[__name__], ports=ports)


# Snapshot scanners moved to dashboard_snapshot.py — wrappers preserve in-file API
# (route handlers below call _todays_progress_log() / _scan_recent_decisions() / etc.).


def _todays_progress_log() -> Path:
    return _todays_progress_log_impl(PROGRESS_LOG_DIR)


def _scan_recent_decisions(
    path: Path,
    window_s: float = 600.0,
    max_items: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    # 2026-05-25: window widened 50 → 200 — at typical chat traffic the
    # last-50 cut was overwhelmingly frontdoor (~93% of all chat hits today),
    # making the panel look like routing was frontdoor-only when in reality
    # 6+ distinct base roles get hit per day. 200 gives a more honest mix
    # without paying the cost of scanning the whole day's JSONL.
    return _scan_recent_decisions_impl(path, window_s=window_s, max_items=max_items)


def _scan_orchestrator_tasks(
    path: Path,
    in_flight_max_age_s: float = INFLIGHT_MAX_AGE_DEFAULT_S,
    completed_window_s: float = 600.0,
    max_items: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _scan_orchestrator_tasks_impl(
        path,
        in_flight_max_age_s=in_flight_max_age_s,
        completed_window_s=completed_window_s,
        max_items=max_items,
    )


# Always-show window for in-flight tasks (Fix 3). A task younger than this is
# kept regardless of live slot state: its llama-server slot may not have flipped
# to is_processing yet (the /slots poll is 2 Hz), or the poll briefly missed the
# server. Older tasks must be corroborated by a busy slot on their role's
# server, which is what drops restart-orphans.
_FRESH_INFLIGHT_S = 20.0


def _gate_inflight_by_live_slots(
    tasks: list[dict[str, Any]],
    role_busy: dict[str, int],
    alias_to_topology_role: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Reconcile JSONL-derived in-flight tasks with live slot occupancy.

    The progress JSONL alone cannot tell a genuinely-running task from a
    restart-orphan (a `task_started` whose terminal event was lost when the API
    restarted). The live `/slots` poll can: if a role's server reports zero
    busy slots, nothing for that role is actually in flight. So per base role we
    keep at most ``max(busy_slots, fresh_tasks)`` of the newest started-but-
    unterminated tasks. This makes the in-flight list, the active badge, and the
    slot dots agree, hides stale orphans, and keeps long-running tasks visible
    for as long as their slot stays busy.
    """
    alias_to_topology_role = alias_to_topology_role or {}

    by_role: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        logical_role = _canonical_role_name(t.get("role") or "unknown")
        topology_role = alias_to_topology_role.get(logical_role, logical_role)
        by_role.setdefault(topology_role, []).append(t)
    gated: list[dict[str, Any]] = []
    for role, group in by_role.items():
        group.sort(key=lambda x: x.get("age_s", 0.0))  # newest first
        busy = role_busy.get(role, 0)
        n_fresh = sum(1 for t in group if t.get("age_s", 0.0) <= _FRESH_INFLIGHT_S)
        for idx, task in enumerate(group[: max(busy, n_fresh)]):
            annotated = dict(task)
            raw_role = annotated.get("role") or "unknown"
            logical_role = _canonical_role_name(raw_role)
            topology_role = alias_to_topology_role.get(logical_role, logical_role)
            if topology_role != str(raw_role):
                annotated["topology_role"] = topology_role
            if idx < busy:
                annotated["live_state"] = "decoding"
                annotated["live_state_reason"] = "live slot busy for topology role"
            else:
                annotated["live_state"] = "pending"
                annotated["live_state_reason"] = (
                    "fresh task_started with no busy slot yet; likely queued, "
                    "pre-inference, or local post-processing"
                )
            gated.append(annotated)
    gated.sort(key=lambda x: x.get("age_s", 0.0))
    return gated


def _coherent_display_activity(
    activity: dict[int, dict[str, Any]],
    *,
    structured_requests: list[dict[str, Any]],
    region_locks: dict[str, Any],
    port_roles: dict[int, str],
    topology_nodes: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Return activity suitable for live dashboard painting.

    Raw llama-server `/slots` is useful diagnostic telemetry, but it is not an
    authoritative CPU-holder signal: slots can remain busy/ambiguous while the
    structured tap and `/proc` lock scan have already moved on. The dashboard's
    visible active topology state must therefore be corroborated by either a
    current structured tap request or a current CPU-region lock. Device/direct
    access servers are kept as raw slot occupancy because they intentionally
    bypass the orchestrator tap/lock path.
    """
    active_ports: set[int] = set()
    for req in structured_requests:
        if str(req.get("status") or "").lower() != "running":
            continue
        try:
            quiet_s = float(req.get("quiet_s") or 0.0)
        except (TypeError, ValueError):
            quiet_s = 0.0
        if quiet_s >= 15.0:
            continue
        try:
            active_ports.add(int(req.get("port")))
        except (TypeError, ValueError):
            pass

    locks_by_role = region_locks.get("by_role") if isinstance(region_locks, dict) else {}
    locks_by_role = locks_by_role if isinstance(locks_by_role, dict) else {}
    for port, role_label in port_roles.items():
        role, shape = _port_role_shape(role_label, port)
        if not role:
            continue
        info = locks_by_role.get(role) or {}
        active_idxs = {
            int(i) for i in info.get("active_instance_idxs", []) if str(i).lstrip("-").isdigit()
        }
        if not active_idxs:
            continue
        instances = info.get("instances") if isinstance(info.get("instances"), list) else []
        for inst in instances:
            try:
                idx = int(inst.get("idx"))
            except (AttributeError, TypeError, ValueError):
                continue
            if idx not in active_idxs:
                continue
            inst_shape = str(inst.get("shape") or "")
            if shape and inst_shape != shape:
                continue
            # A shape-less base port represents the primary/full endpoint; do
            # not let a quarter holder make the base row look active.
            if not shape and inst_shape not in {"", "full", "half0"}:
                continue
            active_ports.add(int(port))

    node_kind_by_port = {
        int(n["port"]): str(n.get("kind") or "")
        for n in topology_nodes
        if isinstance(n, dict) and isinstance(n.get("port"), int)
    }
    display: dict[int, dict[str, Any]] = {}
    for port, entry in activity.items():
        item = dict(entry)
        kind = node_kind_by_port.get(int(port), "")
        is_cpu_llama = kind == "llama-server"
        if is_cpu_llama and int(port) not in active_ports:
            item["n_active"] = 0
            item["active_slots"] = []
        display[int(port)] = item
    return display


def _count_log_events(
    path: Path,
    patterns: dict[str, str],
    window_s: float = 600.0,
) -> dict[str, int]:
    return _count_log_events_impl(path, patterns, window_s=window_s)


# Per-worker serve-path vitals for /dashboard/api/health. The health endpoint
# otherwise only stats producer FILES, so a hang or exception inside the
# snapshot serve path (the topology/region-locks/live-tap failure domain) was
# invisible to it — panels froze while health stayed green.
_SNAPSHOT_BUILD_STATS: dict[str, Any] = {
    "last_attempt_ts": None,
    "last_success_ts": None,
    "last_duration_s": None,
    "last_error": None,
    "last_error_ts": None,
    "build_count": 0,
}
_SNAPSHOT_SERVE_PATH_STALL_S = 30.0


_SNAPSHOT_FRAME_CACHE_TTL_S = 0.5
_SNAPSHOT_FRAME_CACHE: dict[str, Any] = {
    "monotonic": 0.0,
    "frame": None,
}
_SNAPSHOT_FRAME_LOCK = asyncio.Lock()


async def _shared_snapshot_frame(
    *,
    max_age_s: float = _SNAPSHOT_FRAME_CACHE_TTL_S,
    now_mono: float | None = None,
) -> dict[str, Any]:
    """Coalesce concurrent / rapid SSE client snapshot builds on this worker (A1-04)."""
    ts_mono = time.monotonic() if now_mono is None else now_mono
    cached = _SNAPSHOT_FRAME_CACHE.get("frame")
    if isinstance(cached, dict) and (ts_mono - float(_SNAPSHOT_FRAME_CACHE.get("monotonic") or 0.0)) < max_age_s:
        return cached
    async with _SNAPSHOT_FRAME_LOCK:
        cached = _SNAPSHOT_FRAME_CACHE.get("frame")
        if isinstance(cached, dict) and (ts_mono - float(_SNAPSHOT_FRAME_CACHE.get("monotonic") or 0.0)) < max_age_s:
            return cached
        frame = await _build_tracked_snapshot_frame()
        _SNAPSHOT_FRAME_CACHE["monotonic"] = ts_mono
        _SNAPSHOT_FRAME_CACHE["frame"] = frame
        return frame


async def _build_tracked_snapshot_frame() -> dict[str, Any]:
    """Build one snapshot frame and update `_SNAPSHOT_BUILD_STATS`."""
    stats = _SNAPSHOT_BUILD_STATS
    started = time.time()
    stats["last_attempt_ts"] = started
    try:
        if _snapshot_impl is _DEFAULT_SNAPSHOT_IMPL:
            frame = await _snapshot_frame()
        else:
            resp = await _snapshot_impl()
            frame = json.loads(resp.body)
    except Exception as exc:
        stats["last_error"] = str(exc)
        stats["last_error_ts"] = time.time()
        raise
    done = time.time()
    stats["last_success_ts"] = done
    stats["last_duration_s"] = round(done - started, 3)
    stats["build_count"] += 1
    return frame


@router.get("/dashboard/api/snapshot")
async def snapshot(view: Literal["full", "machine"] = "full") -> JSONResponse:
    """Point-in-time state; machine view omits only an equal live-frame alias."""
    if _snapshot_impl is not _DEFAULT_SNAPSHOT_IMPL:
        stats = _SNAPSHOT_BUILD_STATS
        started = time.time()
        stats["last_attempt_ts"] = started
        try:
            resp = await _snapshot_impl()
        except Exception as exc:
            stats["last_error"] = str(exc)
            stats["last_error_ts"] = time.time()
            raise
        done = time.time()
        stats["last_success_ts"] = done
        stats["last_duration_s"] = round(done - started, 3)
        stats["build_count"] += 1
        if view == "machine":
            return JSONResponse(
                project_machine_frame(json.loads(resp.body)),
                status_code=resp.status_code,
                headers={
                    key: value for key, value in resp.headers.items() if key != "content-length"
                },
            )
        return resp
    frame = await _build_tracked_snapshot_frame()
    if view == "machine":
        return JSONResponse(project_machine_frame(frame))
    return JSONResponse(frame)


_DEFAULT_SNAPSHOT = snapshot


@router.get("/dashboard/api/live_activity")
async def live_activity() -> JSONResponse:
    """Read-only API request lifecycle counts for safe batch drain checks."""
    return JSONResponse(live_batch_activity_summary())


async def _snapshot_frame() -> dict[str, Any]:
    return await _build_snapshot_frame(_sys.modules[__name__])


async def _snapshot_impl() -> JSONResponse:
    return JSONResponse(await _snapshot_frame())


_DEFAULT_SNAPSHOT_IMPL = _snapshot_impl


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------


@router.get("/dashboard/events/stream")
async def stream(request: Request, view: Literal["full", "machine"] = "full") -> StreamingResponse:
    """Push-first Server-Sent Events stream of authoritative live frames."""

    async def event_gen():
        async for payload in _snapshot_payloads(view=view):
            if await request.is_disconnected():
                return
            yield f"data: {payload}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Multiplexed event stream
#
# A browser caps HTTP/1.1 at ~6 concurrent connections per host. The dashboard
# opened FIVE always-on EventSources (snapshot, structured_tap, raw_tap,
# autopilot_log, planner_tap), leaving almost no room for fetch() polling and
# fully starving a second tab (2 x 5 = 10 > 6). This endpoint fans every
# always-on source into ONE SSE connection, tagging each with a named SSE event
# so the client dispatches by name. One tab now holds one connection.
#
# The standalone /dashboard/events/{stream,structured_tap,raw_tap,autopilot_log,
# planner_tap} endpoints are retained: they still back the client's one-shot
# initial-payload fetch fallback, per-stream curl debugging, and the legacy
# multi-connection path (client kill-switch sseMultiplex=0).
# ---------------------------------------------------------------------------

_PLANNER_TAP_PATH = _dashboard_tmp_dir() / "planner_tap.log"


async def _snapshot_payloads(*, view: Literal["full", "machine"] = "full"):
    """Yield transition-driven snapshots, coalesced to at most 2 Hz.

    Runs until cancelled — the multiplex main loop is the SOLE reader of the
    request's disconnect channel; concurrent is_disconnected() reads across
    producers would race the ASGI receive channel.  A two-second watchdog frame
    independently re-polls ``/slots`` even when no lifecycle transition lands.
    """
    last_event_sequence: tuple[tuple[str, int], ...] = ()
    last_emit_monotonic = 0.0
    while True:
        now_monotonic = time.monotonic()
        event_sequence = live_telemetry_sequence()
        transition_due = event_sequence != last_event_sequence
        watchdog_due = now_monotonic - last_emit_monotonic >= 2.0
        coalesce_ready = now_monotonic - last_emit_monotonic >= 0.5
        if watchdog_due or (transition_due and coalesce_ready):
            try:
                if snapshot is _DEFAULT_SNAPSHOT:
                    payload_frame = await _shared_snapshot_frame(now_mono=now_monotonic)
                    out_frame = (
                        project_machine_frame(payload_frame)
                        if view == "machine"
                        else payload_frame
                    )
                    payload = JSONResponse(out_frame).body.decode("utf-8")
                else:
                    resp = await snapshot()
                    payload = resp.body.decode("utf-8")  # type: ignore[union-attr]
                    payload_frame = json.loads(payload)
                    if view == "machine":
                        payload = JSONResponse(project_machine_frame(payload_frame)).body.decode(
                            "utf-8"
                        )
                lifecycle = (payload_frame.get("live_frame") or {}).get("lifecycle") or {}
                emitted_event_sequence = tuple(
                    sorted(
                        (str(pid), int(sequence or 0))
                        for pid, sequence in (lifecycle.get("source_sequences") or {}).items()
                    )
                )
            except Exception as exc:
                payload = json.dumps({"error": str(exc)})
                emitted_event_sequence = last_event_sequence
            # A transition may land while the independent /slots watchdog is
            # building this payload. Acknowledge only the sequence actually
            # present in the emitted frame so that transition triggers the
            # next coalesced push instead of waiting for the watchdog tick.
            last_event_sequence = emitted_event_sequence
            last_emit_monotonic = time.monotonic()
            yield payload
        await asyncio.sleep(0.1)


async def _structured_tap_payloads():
    """Yield request-grouped structured tap JSON (mirrors /events/structured_tap)."""
    last_mtime = -1.0
    last_emit = 0.0
    while True:
        try:
            # Shard-aware: the base file is missing between rotation and the
            # next append; tracking it alone would stall change detection.
            mtime = _latest_tap_events_mtime() or 0.0
        except Exception:
            mtime = 0.0
        now_epoch = time.time()
        if mtime != last_mtime or (now_epoch - last_emit) >= 2.0:
            last_mtime = mtime
            last_emit = now_epoch
            # Shared helper: parses the live tail, recovers off-window lock
            # holders (so this stream stops flagging tapped autopilot-eval
            # traffic as "off-tap"), and enriches — same frame as the snapshot.
            enriched_requests = await asyncio.to_thread(
                _structured_tap_requests_for_dashboard,
                max_requests=40,
                now_epoch=now_epoch,
            )
            yield json.dumps(
                {
                    "tap_active": _structured_tap_active(enriched_requests),
                    "tap_sentinel_active": _TAP_SENTINEL_PATH.exists(),
                    "structured_requests": enriched_requests,
                    "structured_tap_mtime": mtime or None,
                    "now": now_epoch,
                }
            )
        await asyncio.sleep(0.5)


async def _tail_file_payloads(
    path: Path,
    tail_bytes: int,
    *,
    create: bool = False,
):
    """Yield byte-tail JSON payloads ({chunk, initial}) for a growing text file.

    Shared body for the raw_tap / autopilot_log / planner_tap byte streams.
    Runs until cancelled (see _snapshot_payloads on disconnect handling).
    """
    fh = None
    try:
        if not path.exists():
            if create:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            else:
                yield json.dumps({"error": f"{path} does not exist"})
                return
        fh = open(path, "rb")
        fh.seek(0, 2)
        size = fh.tell()
        start = max(0, size - tail_bytes)
        fh.seek(start)
        initial = fh.read().decode("utf-8", errors="replace")
        yield json.dumps({"chunk": initial, "initial": True})
        while True:
            raw = fh.read(8192)
            if raw:
                yield json.dumps(
                    {
                        "chunk": raw.decode("utf-8", errors="replace"),
                        "initial": False,
                    }
                )
            else:
                await asyncio.sleep(0.1)
    except Exception as exc:
        yield json.dumps({"error": str(exc)})
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


@router.get("/dashboard/events/multiplex")
async def multiplex_stream(request: Request) -> StreamingResponse:
    """All always-on dashboard streams over a single SSE connection.

    Each source is emitted as ``event: <name>`` (snapshot, structured_tap,
    raw_tap, autopilot_log, planner_tap) so the browser dispatches by name via
    addEventListener. Collapses five persistent connections into one — see the
    section header above for the connection-limit rationale.
    """

    async def event_gen():
        producers = {
            "snapshot": _snapshot_payloads(),
            "structured_tap": _structured_tap_payloads(),
            "raw_tap": _tail_file_payloads(_INFERENCE_TAP_PATH, 8192),
            "autopilot_log": _tail_file_payloads(_resolved_autopilot_log(), 16384),
            "planner_tap": _tail_file_payloads(
                _PLANNER_TAP_PATH,
                16384,
                create=True,
            ),
        }
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)

        async def pump(name: str, gen):
            try:
                async for payload in gen:
                    await queue.put((name, payload))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    await queue.put((name, json.dumps({"error": str(exc)})))
                except Exception:
                    pass

        tasks = [asyncio.create_task(pump(n, g)) for n, g in producers.items()]
        try:
            yield ": multiplex open\n\n"
            while True:
                if await request.is_disconnected():
                    return
                try:
                    name, payload = await asyncio.wait_for(queue.get(), timeout=3.0)
                except asyncio.TimeoutError:
                    # Keep the single connection warm during idle windows.
                    yield ": heartbeat\n\n"
                    continue
                yield f"event: {name}\ndata: {payload}\n\n"
        finally:
            for t in tasks:
                t.cancel()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Task detail
# ---------------------------------------------------------------------------


_TASK_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def _task_image_metadata(task_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe whether a task's input image can be rendered by the dashboard."""
    ref = _image_reference_for_task(events)
    metadata: dict[str, Any] = {
        "has_image": ref["has_image"],
        "source": ref["source"],
        "available": False,
        "url": None,
        "filename": "",
        "reason": "",
    }
    if not ref["has_image"]:
        return metadata
    if ref["source"] != "path" or not ref["path"]:
        metadata["reason"] = "Image bytes were not retained in task telemetry."
        return metadata

    from src.api.routes.path_validation import validate_api_path

    try:
        image_path = validate_api_path(ref["path"])
    except HTTPException:
        metadata["reason"] = "The recorded image path is outside the dashboard allowlist."
        return metadata
    metadata["filename"] = image_path.name
    if image_path.suffix.lower() not in _TASK_IMAGE_MEDIA_TYPES:
        metadata["reason"] = "The recorded image format is not browser-renderable."
        return metadata
    if not image_path.is_file():
        metadata["reason"] = "The recorded image file is no longer available."
        return metadata
    metadata["available"] = True
    metadata["url"] = f"/dashboard/api/task/{quote(task_id, safe='')}/image"
    return metadata


@router.get("/dashboard/api/task/{task_id}/image")
async def task_image(task_id: str) -> FileResponse:
    """Serve the path-backed input image recorded for a vision task."""
    events = _task_events(task_id, _todays_progress_log())
    ref = _image_reference_for_task(events)
    if ref["source"] != "path" or not ref["path"]:
        raise HTTPException(status_code=404, detail="Task has no path-backed image")

    from src.api.routes.path_validation import validate_api_path

    image_path = validate_api_path(ref["path"])
    media_type = _TASK_IMAGE_MEDIA_TYPES.get(image_path.suffix.lower())
    if media_type is None:
        raise HTTPException(status_code=415, detail="Unsupported dashboard image format")
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Task image is no longer available")
    return FileResponse(
        image_path,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/dashboard/api/task/{task_id}.txt")
async def task_text(task_id: str) -> Any:
    """Return a plain-text snapshot of a task — for clipboard, curl, downstream LLMs.

    Mirrors the source-priority logic of /dashboard/api/task/{task_id}
    (live slot → tap_section → empty) so the .txt output stays
    consistent with what the dashboard panel displays.
    """
    log_path = _todays_progress_log()
    events = _task_events(task_id, log_path)
    structured_tap = _find_structured_request_by_id(task_id)
    if structured_tap is not None and task_id.startswith("tap_"):
        text = _task_text_snapshot(task_id, events, None, tap_section=structured_tap)
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse(text)

    slots_by_port, _slots_meta = await _poll_all_slots()
    found_slot = None
    for port, slots in slots_by_port.items():
        for s in slots:
            if str(s.get("id_task")) == task_id:
                found_slot = s
                break
        if found_slot:
            break

    # Tap-section fallback when no live slot. Prefer the structured event
    # stream by task_id (deterministic mapping) over the plaintext substring
    # matcher (vulnerable to interleaved per-append writes producing
    # syntactically-valid but cross-contaminated records — see 2026-05-30
    # chat-83123001/chat-c7bf9580 incident).
    tap_section = None
    if found_slot is None:
        if not task_id.startswith("tap_"):
            tap_section = _find_structured_request_by_task_id(task_id)
        if tap_section is None:
            objective = _objective_for_task(events)
            producer_role = None
            for ev in reversed(events):
                if ev.get("event_type") == "task_completed":
                    producer_role = (ev.get("data") or {}).get("producer_role")
                    break
            if not producer_role:
                for ev in events:
                    if ev.get("event_type") == "routing_decision":
                        producer_role = (ev.get("data") or {}).get("chosen_action")
                        break
            tap_section = _find_section_by_objective(objective, expected_role=producer_role)

    text = _task_text_snapshot(task_id, events, found_slot, tap_section=tap_section)
    from fastapi.responses import PlainTextResponse

    return PlainTextResponse(text)


@router.get("/dashboard/api/task/{task_id}")
async def task_detail(task_id: str) -> JSONResponse:
    """Return all events for a task_id + tap section with the response text.

    Task text comes exclusively from the structured tap: v6 /slots carries no
    prompt/content, so the old match-a-live-slot-by-prompt-substring path
    (_find_slot_by_objective) could never match again and was removed. The
    slot fields are kept as nulls for response-shape compatibility.
    """
    log_path = _todays_progress_log()
    events = _task_events(task_id, log_path)
    structured_tap = _find_structured_request_by_id(task_id)
    if structured_tap is not None and task_id.startswith("tap_"):
        return JSONResponse(
            {
                "task_id": task_id,
                "objective": structured_tap.get("prompt") or "",
                "events": events,
                "active_slot_port": None,
                "active_slot_id": None,
                "slot": None,
                "tap_section": structured_tap,
                "terminal_answer": _terminal_answer_for_task(events),
                "image": _task_image_metadata(task_id, events),
            }
        )

    objective = _objective_for_task(events)

    # Prefer the structured event stream by task_id (deterministic mapping by
    # request metadata) over the plaintext substring matcher, which is
    # vulnerable to interleaved per-append writes (chat-83123001/chat-c7bf9580
    # cross-contamination, 2026-05-30). If the structured stream has nothing
    # for this task id, fall back to plaintext; producer_role from
    # task_completed constrains the role-filtered pass and also blocks the
    # unsafe global fallback in _find_section_by_objective.
    tap_section = None
    if not task_id.startswith("tap_"):
        tap_section = _find_structured_request_by_task_id(task_id)
    if tap_section is None:
        producer_role = None
        for ev in reversed(events):  # task_completed is usually near the end
            if ev.get("event_type") == "task_completed":
                producer_role = (ev.get("data") or {}).get("producer_role")
                break
        if not producer_role:
            for ev in events:
                if ev.get("event_type") == "routing_decision":
                    producer_role = (ev.get("data") or {}).get("chosen_action")
                    break
        tap_section = _find_section_by_objective(objective, expected_role=producer_role)

    return JSONResponse(
        {
            "task_id": task_id,
            "objective": objective,
            "events": events,
            "active_slot_port": None,
            "active_slot_id": None,
            "slot": None,
            "tap_section": tap_section,
            "terminal_answer": _terminal_answer_for_task(events),
            "image": _task_image_metadata(task_id, events),
        }
    )


@router.get("/dashboard/events/task/{task_id}")
async def task_stream(task_id: str, request: Request) -> StreamingResponse:
    """SSE stream of a task's live inference output, sourced from the structured
    tap event stream (inference_tap_events.jsonl).

    History: this used to poll llama-server ``/slots`` and correlate a slot to
    the task by substring-matching the objective against the slot's ``prompt``
    field, reading generated text from the slot's ``content`` field. As of the
    2026-06-26 v6 llama.cpp cutover, ``/slots`` no longer exposes per-slot
    ``prompt`` or ``content`` (upstream privacy change), so the matcher could
    neither locate the serving slot nor read any tokens — the live token feed
    went permanently silent. The structured tap already emits per-token
    ``chunk`` events keyed by ``task_id`` and is the concurrency-safe attribution
    source, so we tail it directly instead.

    The first content frame carries ``reset: true`` so the client discards
    whatever ``/dashboard/api/task`` rendered as the initial (response-so-far)
    body and lets this stream become the single source of truth for the
    streamed text — avoiding a double-render of the prefix. Tolerant of brief
    gaps before the task appears in the tap; gives up after `IDLE_GIVEUP` idle
    samples with no matching tap request.
    """

    async def event_gen():
        emitted = 0  # chars of response already streamed to the client
        first_content_frame = True
        log_path = _todays_progress_log()
        events = _task_events(task_id, log_path)
        # Quick exit: if the task already terminated, the initial GET already
        # rendered its full captured response — don't re-stream (would duplicate).
        terminal_seen = any(
            e.get("event_type") in ("task_completed", "task_failed", "escalation_triggered")
            for e in events
        )
        if terminal_seen:
            yield (
                "data: "
                + json.dumps({"delta": "", "done": True, "reason": "task_completed_already"})
                + "\n\n"
            )
            return

        idle_ticks = 0
        IDLE_GIVEUP = 60  # 60 ticks * 0.25s = 15s with no tap request before giving up
        # Live-tap popup rows key by `tap_<request_id>` (no orchestrator task_id).
        # Resolve those by request_id (reverse-grep recovers the full, growing
        # response from anywhere in the multi-GB tap); chat-* ids keep resolving
        # by their task_id field.
        is_tap = task_id.startswith("tap_")
        while True:
            if await request.is_disconnected():
                return
            req = (
                _find_structured_request_by_id(task_id)
                if is_tap
                else _find_structured_request_by_task_id(task_id)
            )
            if req is not None:
                idle_ticks = 0
                response = str(req.get("response") or "")
                if len(response) > emitted:
                    delta = response[emitted:]
                    emitted = len(response)
                    payload = json.dumps(
                        {
                            "delta": delta,
                            "content_len": len(response),
                            "tokens_decoded": (req.get("timings_raw") or {}).get("tokens"),
                            "matched_port": req.get("port"),
                            "reset": first_content_frame,
                            "done": False,
                        }
                    )
                    first_content_frame = False
                    yield f"data: {payload}\n\n"
                # A completed structured request (end/timings event) is authoritative.
                if req.get("status") == "complete":
                    yield (
                        "data: "
                        + json.dumps({"delta": "", "done": True, "reason": "tap_complete"})
                        + "\n\n"
                    )
                    return
            else:
                idle_ticks += 1
                # Re-check terminal state every few ticks
                if idle_ticks % 20 == 0:
                    fresh_events = _task_events(task_id, log_path)
                    if any(
                        e.get("event_type")
                        in ("task_completed", "task_failed", "escalation_triggered")
                        for e in fresh_events
                    ):
                        yield (
                            "data: "
                            + json.dumps({"delta": "", "done": True, "reason": "task_completed"})
                            + "\n\n"
                        )
                        return
                if idle_ticks >= IDLE_GIVEUP:
                    yield (
                        "data: "
                        + json.dumps({"delta": "", "done": True, "reason": "idle_timeout"})
                        + "\n\n"
                    )
                    return
                # Heartbeat so the client knows we're still searching
                if idle_ticks % 5 == 0:
                    yield (
                        "data: "
                        + json.dumps({"delta": "", "searching": True, "idle_ticks": idle_ticks})
                        + "\n\n"
                    )
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# GEPA progress
# ---------------------------------------------------------------------------


def _gepa_status_payload() -> dict[str, Any]:
    return _build_gepa_status_payload(_sys.modules[__name__])


@router.get("/dashboard/api/gepa")
async def gepa_status() -> JSONResponse:
    """Recent GEPA progress lines + parsed trial state + sentinel completion count."""
    return JSONResponse(await asyncio.to_thread(_gepa_status_payload))


# ---------------------------------------------------------------------------
# Dashboard page moved to the hub (:8100/machine). This route only redirects;
# the /dashboard/api/* and /dashboard/events/* data surfaces stay here.
# ---------------------------------------------------------------------------

_HUB_PORT = 8100


@router.get("/dashboard")
async def dashboard_page(request: Request) -> RedirectResponse:
    """Redirect to the hub machine page on the same host the client used."""
    host = request.url.hostname or "127.0.0.1"
    if ":" in host and not host.startswith("["):  # bare IPv6 literal
        host = f"[{host}]"
    return RedirectResponse(
        f"http://{host}:{_HUB_PORT}/machine",
        status_code=307,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
