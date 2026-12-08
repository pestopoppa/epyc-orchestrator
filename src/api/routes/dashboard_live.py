"""Live-observability & topology plane builders extracted from ``dashboard.py`` (LOOP-83 / A1-07)."""

from __future__ import annotations

import asyncio
import os
import re
import time
from typing import Any

import httpx


def annotate_live_observability_frame(dash_mod: Any,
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
    """Attach faithful lease/backend/tap lifecycle signals to one frame."""
    _canonical_role_name = dash_mod._canonical_role_name
    _port_role_shape = dash_mod._port_role_shape
    event_frame = dict(event_frame or {})
    frame_sequence = int(event_frame.get("frame_sequence") or 0)
    event_sequence = int(event_frame.get("event_sequence") or 0)
    frame_id = (
        f"live-p{os.getpid()}-f{frame_sequence}-e{event_sequence}"
        f"-a{int(sample.get('attempt') or 1)}"
    )
    meta = sample.get("slots_poll_meta") if isinstance(sample, dict) else {}
    meta = meta if isinstance(meta, dict) else {}
    unanswered_ports = {
        int(port) for port in (meta.get("unanswered_ports") or []) if str(port).isdigit()
    }
    slots_complete = bool(
        int(meta.get("ports") or 0) > 0
        and int(meta.get("answered") or 0) == int(meta.get("ports") or 0)
        and int(meta.get("timed_out") or 0) == 0
    )

    role_signals: dict[str, dict[str, Any]] = {}

    def role_bucket(role: str) -> dict[str, Any]:
        return role_signals.setdefault(
            role,
            {
                "role": role,
                "lock_domain": "cpu" if role in (region_locks.get("by_role") or {}) else "none",
                "placement": {"active": 0, "capacity": None, "tokens": [], "request_tags": []},
                "backend": {
                    "active": 0,
                    "capacity": 0,
                    "ports": [],
                    "task_ids": [],
                    "by_shape": {},
                },
                "tap": {
                    "live": 0,
                    "decoding": 0,
                    "quiet": 0,
                    "request_ids": [],
                    "by_shape": {},
                },
            },
        )

    occupancy = region_locks.get("occupancy") if isinstance(region_locks, dict) else {}
    occupancy_entries = occupancy.get("entries") if isinstance(occupancy, dict) else []
    for entry in occupancy_entries if isinstance(occupancy_entries, list) else []:
        if not isinstance(entry, dict):
            continue
        role = _canonical_role_name(entry.get("role"))
        if not role:
            continue
        placement = role_bucket(role)["placement"]
        placement["active"] += 1
        placement["capacity"] = max(
            int(placement.get("capacity") or 0), int(entry.get("capacity") or 1)
        )
        placement["tokens"].append(str(entry.get("token") or ""))
        request_tag = str(entry.get("request_tag") or "")
        if request_tag and request_tag not in placement["request_tags"]:
            placement["request_tags"].append(request_tag)

    for raw_port, state in activity.items():
        if not isinstance(state, dict):
            continue
        try:
            port = int(raw_port)
        except (TypeError, ValueError):
            continue
        role, shape = _port_role_shape(port_roles.get(port, ""), port)
        role = _canonical_role_name(role)
        if not role:
            continue
        backend = role_bucket(role)["backend"]
        backend["ports"].append(port)
        shape = shape or "full"
        shape_backend = backend["by_shape"].setdefault(
            shape, {"active": 0, "capacity": 0, "ports": [], "task_ids": []}
        )
        shape_backend["ports"].append(port)
        if port in unanswered_ports or int(state.get("n_total") or 0) <= 0:
            backend["unknown"] = True
            shape_backend["unknown"] = True
            continue
        observed_active = max(0, int(state.get("n_active") or 0))
        observed_capacity = max(0, int(state.get("n_total") or 0))
        task_ids = [
            slot.get("task_id")
            for slot in (state.get("active_slots") or [])
            if isinstance(slot, dict) and slot.get("task_id") is not None
        ]
        backend["active"] += observed_active
        backend["capacity"] += observed_capacity
        backend["task_ids"].extend(task_ids)
        shape_backend["active"] += observed_active
        shape_backend["capacity"] += observed_capacity
        shape_backend["task_ids"].extend(task_ids)

    causal_observations: list[dict[str, Any]] = []
    for request in structured_requests:
        if not isinstance(request, dict):
            continue
        role = _canonical_role_name(
            request.get("topology_role") or request.get("lock_role") or request.get("role")
        )
        status = str(request.get("status") or "").lower()
        is_live = bool(request.get("is_live")) or status in {"running", "quiet"}
        if request.get("request_id"):
            causal_observations.append(
                {
                    "request_id": str(request.get("request_id")),
                    "parent_request_id": request.get("parent_request_id"),
                    "role": role,
                    "status": status or "unknown",
                    "event_count": int(request.get("event_count") or 0),
                    "updated_at_epoch": request.get("updated_at_epoch"),
                }
            )
        if not role or not is_live:
            continue
        tap = role_bucket(role)["tap"]
        request_shape = str(request.get("instance_shape") or "full")
        shape_tap = tap["by_shape"].setdefault(
            request_shape, {"live": 0, "decoding": 0, "quiet": 0, "request_ids": []}
        )
        tap["live"] += 1
        shape_tap["live"] += 1
        if status == "running" and int(request.get("chunk_count") or 0) > 0:
            tap["decoding"] += 1
            shape_tap["decoding"] += 1
        elif status == "quiet":
            tap["quiet"] += 1
            shape_tap["quiet"] += 1
        request_id = str(request.get("request_id") or "")
        if request_id:
            tap["request_ids"].append(request_id)
            shape_tap["request_ids"].append(request_id)

    count_disagreements: list[dict[str, Any]] = []
    for role, signals in sorted(role_signals.items()):
        placement = signals["placement"]
        backend = signals["backend"]
        tap = signals["tap"]
        lease_active = int(placement.get("active") or 0)
        backend_active = int(backend.get("active") or 0)
        backend_unknown = bool(backend.get("unknown"))
        if (
            signals["lock_domain"] == "cpu"
            and not backend_unknown
            and lease_active != backend_active
        ):
            count_disagreements.append(
                {
                    "role": role,
                    "placement_active": lease_active,
                    "backend_active": backend_active,
                    "meaning": "lifecycle_stage_difference_or_torn_sample",
                }
            )
        if tap["live"] and lease_active == 0 and signals["lock_domain"] == "cpu":
            lifecycle = "waiting_for_placement"
        elif lease_active and backend_unknown:
            lifecycle = "lease_admitted_backend_unknown"
        elif lease_active > backend_active:
            lifecycle = "lease_admitted_backend_queued"
        elif backend_active and tap["decoding"]:
            lifecycle = "decoding_observed"
        elif backend_active:
            lifecycle = "backend_processing_tap_quiet"
        elif lease_active:
            lifecycle = "lease_admitted"
        elif tap["quiet"]:
            lifecycle = "post_model_or_quiet"
        elif tap["live"]:
            lifecycle = "routed_waiting_signal"
        else:
            lifecycle = "idle_or_released"
        signals["lifecycle"] = lifecycle
        signals["identity_join"] = "role/cohort; per-request backend join unavailable"
        signals["observed_at"] = {
            "placement": sample.get("placement_after_at"),
            "backend_window_start": sample.get("slots_started_at"),
            "backend_window_end": sample.get("slots_completed_at"),
            "tap": tap_observed_at,
        }

    event_backend_by_role: dict[str, int] = {}
    for request_state in event_frame.get("requests") or []:
        if not isinstance(request_state, dict) or request_state.get("terminal"):
            continue
        if request_state.get("stage") not in {"backend_dispatched", "first_output"}:
            continue
        event_role = _canonical_role_name(
            request_state.get("topology_role") or request_state.get("role")
        )
        if event_role:
            event_backend_by_role[event_role] = event_backend_by_role.get(event_role, 0) + 1
    watchdog_backend_by_role = {
        role: int(signals.get("backend", {}).get("active") or 0)
        for role, signals in role_signals.items()
        if not signals.get("backend", {}).get("unknown")
    }
    reconciliation_differences = [
        {
            "role": role,
            "event_backend_active": event_backend_by_role.get(role, 0),
            "watchdog_backend_active": watchdog_backend_by_role.get(role, 0),
        }
        for role in sorted(set(event_backend_by_role) | set(watchdog_backend_by_role))
        if event_backend_by_role.get(role, 0) != watchdog_backend_by_role.get(role, 0)
    ]

    placement_stable = bool(sample.get("placement_stable"))
    newest_active_event_ts = max(
        (
            float(state.get("source_ts") or 0.0)
            for state in event_frame.get("requests") or []
            if isinstance(state, dict) and not state.get("terminal")
        ),
        default=0.0,
    )
    event_age_s = (
        max(0.0, tap_observed_at - newest_active_event_ts) if newest_active_event_ts else None
    )
    if not placement_stable:
        reconciliation_status = "torn"
        reconciliation_reason = "placement changed across the watchdog window"
    elif not slots_complete:
        reconciliation_status = "unknown"
        reconciliation_reason = "backend watchdog is incomplete"
    elif event_frame.get("degraded"):
        reconciliation_status = "degraded"
        reconciliation_reason = "lifecycle queue/history overflow is surfaced"
    elif reconciliation_differences and event_age_s is not None and event_age_s > 10.0:
        reconciliation_status = "stale"
        reconciliation_reason = "active lifecycle state has not advanced for over 10 seconds"
    elif reconciliation_differences:
        reconciliation_status = "drift"
        reconciliation_reason = "event lifecycle and /slots watchdog counts disagree"
    else:
        reconciliation_status = "agreement"
        reconciliation_reason = "event lifecycle agrees with the independent /slots watchdog"

    if not placement_stable:
        status = "torn"
        reason = "placement ownership changed across the /slots sampling window"
    elif not slots_complete:
        status = "unknown"
        reason = "one or more /slots sources were unavailable"
    elif placement_telemetry.get("conflict") or placement_telemetry.get("capacity_conflicts"):
        status = "conflict"
        reason = "placement role/capacity conflicts with backend telemetry"
    elif event_frame.get("degraded"):
        status = "degraded"
        reason = "lifecycle reducer overflow/eviction is explicitly degraded"
    elif count_disagreements:
        status = "stage_divergence"
        reason = "lease admission and backend processing counts differ"
    else:
        status = "certified"
        reason = "placement was stable across a complete /slots sample"

    live_frame = {
        "frame_id": frame_id,
        "frame_sequence": frame_sequence,
        "event_sequence": event_sequence,
        "status": status,
        "window_certified": placement_stable and slots_complete,
        "reason": reason,
        "attempt": int(sample.get("attempt") or 1),
        "max_attempts": int(sample.get("max_attempts") or 1),
        "placement_stable": placement_stable,
        "slots_complete": slots_complete,
        "unanswered_ports": sorted(unanswered_ports),
        "count_disagreements": count_disagreements,
        "observed_at": {
            "frame_started": sample.get("frame_started_at"),
            "placement_before": sample.get("placement_before_at"),
            "slots_started": sample.get("slots_started_at"),
            "slots_completed": sample.get("slots_completed_at"),
            "placement_after": sample.get("placement_after_at"),
            "tap": tap_observed_at,
        },
        "roles": role_signals,
        "lifecycle": event_frame,
        "reconciliation": {
            "status": reconciliation_status,
            "reason": reconciliation_reason,
            "event_age_s": event_age_s,
            "event_backend_by_role": event_backend_by_role,
            "watchdog_backend_by_role": watchdog_backend_by_role,
            "differences": reconciliation_differences,
            "history_overwritten": False,
        },
        "source_contract": {
            "placement": "cpu_region occupancy ledger",
            "backend": "llama-server /slots reconciliation watchdog",
            "tap": "structured inference tap request observations",
            "lifecycle": "bounded in-process sequenced lifecycle reducer",
        },
        "push_bridge": {
            "transition_source": "orchestrator lifecycle reducer",
            "coalescing": "SSE frame emission at no more than 2 Hz",
            "token_events_excluded": True,
            "delivery": "existing multiplex SSE triggers coupled snapshot reduction",
            "reconciliation": "/slots remains independent and never overwrites transitions",
            "gap_status": (
                "degraded_overflow_surfaced"
                if event_frame.get("degraded")
                else "sequenced_in_process"
            ),
        },
        "causal_observations": sorted(
            causal_observations,
            key=lambda item: (
                float(item.get("updated_at_epoch") or 0.0),
                str(item.get("request_id") or ""),
            ),
        )[-40:],
    }

    # Annotate, never replace, the raw placement matrix. Its numerator remains
    # a lease-reference count; backend and tap signals stay independently named.
    rows = (region_locks.get("display_matrix") or {}).get("rows") or []
    for row in rows if isinstance(rows, list) else []:
        role = _canonical_role_name(row.get("role")) if isinstance(row, dict) else ""
        signals = role_signals.get(role)
        if not signals:
            continue
        for cell in row.get("cells") or []:
            if not isinstance(cell, dict) or cell.get("state") != "active":
                continue
            lease_active = int(cell.get("active") or 0)
            capacity = max(1, int(cell.get("capacity") or 1))
            shape = str(cell.get("shape") or "full")
            backend = signals["backend"].get("by_shape", {}).get(shape, {})
            shape_tap = signals["tap"].get("by_shape", {}).get(shape, {})
            backend_text = "?" if backend.get("unknown") else str(backend.get("active") or 0)
            tap_decoding = int(shape_tap.get("decoding") or 0)
            cell["lease_active"] = lease_active
            cell["backend_active"] = (
                None if backend.get("unknown") else int(backend.get("active") or 0)
            )
            cell["backend_capacity"] = int(backend.get("capacity") or 0) or None
            cell["tap_decoding"] = tap_decoding
            cell["lifecycle"] = signals["lifecycle"]
            cell["label"] = (
                f"🔒 {lease_active}/{capacity} lease · "
                f"⚙ {backend_text}/{capacity} slots · ✦ {tap_decoding} tap"
            )
            cell["title"] = (
                f"{role}.{cell.get('shape') or 'instance'} — placement lease refs "
                f"{lease_active}/{capacity}; backend /slots processing "
                f"{backend_text}/{capacity}; tap decoding observed {tap_decoding}; "
                f"lifecycle={signals['lifecycle']}; frame={frame_id} ({status})"
            )

    placement_telemetry["status"] = status
    placement_telemetry["count_disagreements"] = count_disagreements
    placement_telemetry["frame_id"] = frame_id
    region_locks["live_frame"] = live_frame
    region_locks["frame_id"] = frame_id
    return live_frame


def build_topology_activity_payload(dash_mod: Any,
    window_s: float = 600.0,
    *,
    now: float | None = None,
    structured_requests: list[dict[str, Any]] | None = None,
    slots_by_port: dict[int, list[dict[str, Any]]] | None = None,
    port_roles: dict[int, str] | None = None,
    recent_completed_tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Per-role recent activity stats for the topology strip.

    TWO INDEPENDENT SIGNALS, never folded into each other (2026-08-04):

      - REACHABILITY (`running`, `running_instance_count`, `running_ports`):
        the listener exists in the ps(1) scan. This proves the server is UP.
        It proves NOTHING about whether it is working. Rendering it as "idle"
        was the defect this contract exists to prevent — a health probe cannot
        carry an activity claim.
      - OCCUPANCY (`slots_busy`, `slots_total`, `busy_ports`, `busy`,
        `occupancy_observed`): llama-server `/slots` `is_processing` counted
        across the role's instances. This is the ONLY field that may be
        rendered as busy/idle, and only when `occupancy_observed` is true.
        When `slots_by_port` is absent or every port failed to answer,
        `occupancy_observed` is False and the state is UNKNOWN, not idle —
        a failed probe must not read as "nothing is running".

    Aggregates from these sources:
      - llama-server /slots (via `slots_by_port`) — ground-truth occupancy.
        Unlike the tap/journal sources below it sees ALL traffic, including
        requests that never went through the orchestrator (direct benchmark
        or eval hits), which are exactly the ones the old panel called "idle".
      - inference_tap_events.jsonl request groups — provides concurrency-safe
        request count, last activity timestamp, and TIMINGS (t/s).
      - recent_completed_tasks (last 10 min, from progress JSONL) —
        provides per-role per-task durations.

    Returns:
        {
          "<role>": {
            "n_recent": int,                  # tap sections matching role in window
            "n_completed": int,               # JSONL chat tasks matching role in window
            "last_activity_age_s": float,     # seconds since last tap section
            "avg_tps_recent": float | None,   # mean of TIMINGS t/s across recent sections
            "avg_duration_s": float | None,   # mean chat-task duration
          },
          ...
        }

    Cheap: structured tap parse is already what the live tap polling uses; we
    just aggregate it here. Do not use legacy inference_tap.log sections for
    this panel: plaintext tap writes are not cross-process atomic and can
    interleave prompt/response sections during concurrent eval traffic.
    """
    _INFERENCE_TAP_EVENTS_PATH = dash_mod._INFERENCE_TAP_EVENTS_PATH
    _discover_llama_ports = dash_mod._discover_llama_ports
    _parse_structured_tap_requests = dash_mod._parse_structured_tap_requests
    _read_tap_events_tail = dash_mod._read_tap_events_tail
    _scan_orchestrator_tasks = dash_mod._scan_orchestrator_tasks
    _stamp = dash_mod._stamp
    _todays_progress_log = dash_mod._todays_progress_log
    base_role = dash_mod.base_role
    expected_stack_services = dash_mod.expected_stack_services
    numa_resolution = dash_mod.active_stack_numa_mode_resolution()
    now = now or time.time()
    if structured_requests is None:
        structured_tail = _read_tap_events_tail(_INFERENCE_TAP_EVENTS_PATH, max_bytes=1024 * 1024)
        structured_requests = _parse_structured_tap_requests(
            structured_tail,
            max_requests=160,
            now_epoch=now,
            quiet_after_s=max(15.0, min(window_s, 60.0)),
        )

    per_role: dict[str, dict[str, Any]] = {}
    live_ports = port_roles if port_roles is not None else _discover_llama_ports()
    for svc in expected_stack_services():
        role = base_role(svc.get("role") or "")
        if not role:
            continue
        port = svc.get("port")
        bucket = per_role.setdefault(
            role,
            {
                "n_recent": 0,
                "n_completed": 0,
                "last_activity_age_s": None,
                "_tps_samples": [],
                "_live_tps_samples": [],
                "_duration_samples": [],
                "expected": True,
                "expected_ports": [],
                "running_ports": [],
                "running": False,
            },
        )
        if isinstance(port, int):
            if port not in bucket["expected_ports"]:
                bucket["expected_ports"].append(port)
            if port in live_ports and port not in bucket["running_ports"]:
                bucket["running_ports"].append(port)
                bucket["running"] = True

    # Seed a bucket for every role the ps(1) scan actually sees serving. The
    # topology strip builds its rows from that same scan, so without this a
    # rendered row can have NO stats object at all and fall through to "—",
    # which reads as "nothing happening" rather than "no data for this row".
    for _port, _label in live_ports.items():
        _role = base_role(_label)
        if not _role:
            continue
        _b = per_role.setdefault(
            _role,
            {
                "n_recent": 0,
                "n_completed": 0,
                "last_activity_age_s": None,
                "_tps_samples": [],
                "_live_tps_samples": [],
                "_duration_samples": [],
                "expected": False,
                "expected_ports": [],
                "running_ports": [],
                "running": False,
            },
        )
        if _port not in _b["running_ports"]:
            _b["running_ports"].append(_port)
            _b["running"] = True

    for req in structured_requests:
        role = base_role(req.get("topology_role") or req.get("role") or "")
        if not role:
            continue
        bucket = per_role.setdefault(
            role,
            {
                "n_recent": 0,
                "n_completed": 0,
                "last_activity_age_s": None,
                "_tps_samples": [],
                "_live_tps_samples": [],
                "_duration_samples": [],
                "expected_ports": [],
                "running_ports": [],
                "running": False,
            },
        )
        try:
            updated_epoch = float(req.get("updated_at_epoch") or req.get("started_at_epoch") or 0.0)
        except (TypeError, ValueError):
            updated_epoch = 0.0
        age = max(0.0, now - updated_epoch) if updated_epoch else None
        if age is not None and age <= window_s:
            bucket["n_recent"] += 1
            if bucket["last_activity_age_s"] is None or age < bucket["last_activity_age_s"]:
                bucket["last_activity_age_s"] = age
        timings_raw = req.get("timings_raw")
        if isinstance(timings_raw, dict):
            try:
                tps = float(timings_raw.get("tps") or 0.0)
            except (TypeError, ValueError):
                tps = 0.0
            if tps > 0:
                bucket["_tps_samples"].append(tps)
        elif req.get("timings"):
            m = re.search(r"([\d.]+)\s*t/s", str(req.get("timings") or ""))
            if m:
                try:
                    bucket["_tps_samples"].append(float(m.group(1)))
                except ValueError:
                    pass
        port = req.get("port")
        if isinstance(port, int) and port in live_ports and port not in bucket["running_ports"]:
            bucket["running_ports"].append(port)
            bucket["running"] = True
        elif isinstance(port, str):
            try:
                port_int = int(port)
            except ValueError:
                pass
            else:
                if port_int in live_ports and port_int not in bucket["running_ports"]:
                    bucket["running_ports"].append(port_int)
                    bucket["running"] = True
        # Live decode rate for an in-flight request (from chunk-timestamp span).
        # An open tap request proves the role is actively serving, so mark it
        # running even when its dispatched port didn't intersect the /proc scan.
        tps_live = req.get("tps_live")
        if isinstance(tps_live, (int, float)) and tps_live > 0 and req.get("status") == "running":
            bucket["_live_tps_samples"].append(float(tps_live))
            bucket["running"] = True

    # Augment from recent_completed_tasks (gives chat-XXX-tracked durations).
    # Reuse the caller's scan when provided (A1-04) so _snapshot_impl does not
    # re-read the entire day's progress JSONL inside _topology_activity_payload.
    if recent_completed_tasks is None:
        log_path = _todays_progress_log()
        _, recent_completed = _scan_orchestrator_tasks(
            log_path,
            in_flight_max_age_s=90.0,
            completed_window_s=window_s,
            max_items=80,
        )
    else:
        recent_completed = recent_completed_tasks
    for t in recent_completed:
        role = base_role(t.get("final_role") or t.get("chosen_action") or "")
        if not role:
            continue
        bucket = per_role.setdefault(
            role,
            {
                "n_recent": 0,
                "n_completed": 0,
                "last_activity_age_s": None,
                "_tps_samples": [],
                "_live_tps_samples": [],
                "_duration_samples": [],
                "expected_ports": [],
                "running_ports": [],
                "running": False,
            },
        )
        bucket["n_completed"] += 1
        dur = t.get("duration_s")
        if isinstance(dur, (int, float)) and dur > 0:
            bucket["_duration_samples"].append(float(dur))
        # Per-task decode t/s (from progress-JSONL completion telemetry) so the
        # completed-request per-role average has data even when the structured
        # tap window held no `timings` event for the role.
        tps = t.get("tps")
        if isinstance(tps, (int, float)) and tps > 0:
            bucket["_tps_samples"].append(float(tps))

    # Ground-truth occupancy from llama-server /slots, folded per BASE ROLE.
    # `slots_by_port` maps port -> list of slot dicts; a port that failed the
    # poll maps to [] and is recorded as unreachable rather than as 0 busy —
    # "we could not ask" and "we asked and it said idle" are different states
    # and must not collapse into the same rendering.
    # Keyed by PORT first. A role's occupancy is then the union over the ports
    # it is served by — which is what makes ALIAS roles correct: worker_explore
    # / toolrunner are served by worker_general's llama-servers, so they must
    # report that server's real occupancy rather than "unknown". Keying by the
    # port's primary ps(1) label instead would leave every alias role blank.
    occ_by_port: dict[int, dict[str, Any]] = {}
    if slots_by_port is not None:
        for port, slots in slots_by_port.items():
            if not slots:
                # Empty list == port did not answer (or has no slots array).
                # NOT the same as "answered: zero busy" — kept distinguishable.
                occ_by_port[port] = {"answered": False, "busy": 0, "total": 0}
                continue
            n_busy = sum(1 for s in slots if s.get("is_processing"))
            occ_by_port[port] = {"answered": True, "busy": n_busy, "total": len(slots)}

    # Ports grouped by the ps(1) SERVING label. This is the key the topology
    # strip uses for its row ids (`activity_<base>`), so occupancy MUST be
    # reachable under it. The stack manifest disagrees with the ps scan about
    # role naming — the manifest files 8072 under `toolrunner` and 8082/8182
    # under `worker_explore`, while ps reports all three as `worker_general*`.
    # Keying on the manifest alone therefore left the `worker_general` strip
    # row with expected_ports=[] and no occupancy at all, which is one of the
    # reasons that row could read "idle" while its server was working.
    ps_ports_by_role: dict[str, list[int]] = {}
    for _port, _label in live_ports.items():
        _r = base_role(_label)
        if _r:
            ps_ports_by_role.setdefault(_r, []).append(_port)

    def _role_occupancy(role: str, ports: list[int]) -> dict[str, Any] | None:
        """Fold measured per-port occupancy over one role's ports.

        Union of (a) ports whose ps serving label maps to this role and
        (b) the role's manifest/observed ports, so both naming schemes
        resolve. Aliases legitimately overlap; the fleet roll-up is summed
        per port, never per role, so overlap cannot double-count.
        """
        if slots_by_port is None:
            return None
        candidates = set(ports) | set(ps_ports_by_role.get(role, []))
        seen = [p for p in sorted(candidates) if p in occ_by_port]
        if not seen:
            return None
        acc = {
            "slots_busy": 0,
            "slots_total": 0,
            "busy_ports": [],
            "unreachable_ports": [],
            "answered_ports": [],
            "busy_by_port": {},
        }
        for p in seen:
            o = occ_by_port[p]
            if not o["answered"]:
                acc["unreachable_ports"].append(p)
                continue
            acc["answered_ports"].append(p)
            acc["slots_busy"] += o["busy"]
            acc["slots_total"] += o["total"]
            acc["busy_by_port"][str(p)] = {"busy": o["busy"], "total": o["total"]}
            if o["busy"]:
                acc["busy_ports"].append(p)
        return acc

    # Collapse internal sample lists to aggregates.
    out: dict[str, dict[str, Any]] = {}
    for role, b in per_role.items():
        tps_samples = b.pop("_tps_samples")
        live_tps_samples = b.pop("_live_tps_samples", [])
        dur_samples = b.pop("_duration_samples")
        b["expected_ports"] = sorted(b.get("expected_ports") or [])
        b["running_ports"] = sorted(b.get("running_ports") or [])
        b["expected_instance_count"] = len(b["expected_ports"])
        b["running_instance_count"] = len(b["running_ports"])
        # `running*` above is REACHABILITY ONLY (ps scan). Occupancy below is
        # the separate, stronger claim and is the only one the UI may render
        # as busy/idle.
        # Prefer the role's own expected ports (covers alias roles and roles
        # whose listener is momentarily absent from the ps scan); fall back to
        # the ports actually seen running for it.
        occ = _role_occupancy(role, list(b["expected_ports"]) + list(b["running_ports"]))
        if occ is None:
            b["slots_busy"] = None
            b["slots_total"] = None
            b["busy_ports"] = []
            b["busy_by_port"] = {}
            b["unreachable_ports"] = []
            b["occupancy_observed"] = False
            b["busy"] = None
        else:
            b["slots_busy"] = occ["slots_busy"]
            b["slots_total"] = occ["slots_total"]
            b["busy_ports"] = sorted(occ["busy_ports"])
            b["busy_by_port"] = occ["busy_by_port"]
            b["unreachable_ports"] = sorted(occ["unreachable_ports"])
            # Observed only if at least one instance actually answered /slots.
            b["occupancy_observed"] = bool(occ["answered_ports"])
            b["busy"] = (occ["slots_busy"] > 0) if occ["answered_ports"] else None
        b["avg_tps_recent"] = (sum(tps_samples) / len(tps_samples)) if tps_samples else None
        # Live in-flight decode rate (mean of running instances' estimates),
        # kept distinct from avg_tps_recent (completed-request average) so the
        # strip can show a real-time number mid-generation instead of blank.
        b["live_tps"] = (
            (sum(live_tps_samples) / len(live_tps_samples)) if live_tps_samples else None
        )
        b["live_tps_n"] = len(live_tps_samples)
        b["avg_duration_s"] = (sum(dur_samples) / len(dur_samples)) if dur_samples else None
        out[role] = b
    # Fleet-level occupancy roll-up, so a consumer never has to re-derive it
    # (and so the strip header and the load panel cannot disagree about it).
    # Summed over PORTS, not over roles: alias roles share their host's ports,
    # so folding the per-role numbers here would double-count them.
    fleet_busy = sum(o["busy"] for o in occ_by_port.values() if o["answered"])
    fleet_total = sum(o["total"] for o in occ_by_port.values() if o["answered"])
    any_observed = any(o["answered"] for o in occ_by_port.values())
    return _stamp(
        {
            "per_role": out,
            "stack_numa_mode": numa_resolution["mode"],
            "stack_numa_mode_provenance": numa_resolution,
            "window_s": window_s,
            "now": now,
            # Names the SOURCE of the busy/idle claim so the operator can tell
            # a real measurement from an absent one at a glance.
            "occupancy_source": "llama_server_slots"
            if slots_by_port is not None
            else "unavailable",
            "occupancy_observed": any_observed,
            "fleet_slots_busy": fleet_busy if any_observed else None,
            "fleet_slots_total": fleet_total if any_observed else None,
        },
        "topology_activity",
        now=now,
    )


def build_topology_nodes(dash_mod: Any, numa_mode: str | None = None) -> list[dict[str, Any]]:
    """Build the topology node list (roles, ports, colors, backing models).

    Factored out of ``/dashboard/api/topology`` so the snapshot endpoint can
    embed the SAME structure under one ``generated_at``. The topology strip and
    the lock/activity overlays that decorate it then derive from one coherent
    object and cannot disagree about which roles exist — this is what closes the
    post-reboot 'frozen strip' class of dashboard staleness, where the strip was
    fetched on a different cadence than the overlays keyed to it.
    """
    _clean_model_name = dash_mod._clean_model_name
    _discover_llama_models = dash_mod._discover_llama_models
    _discover_llama_ports = dash_mod._discover_llama_ports
    _discover_llama_processes = dash_mod._discover_llama_processes
    _load_state_services = dash_mod._load_state_services
    _role_color = dash_mod._role_color
    active_stack_numa_mode = dash_mod.active_stack_numa_mode
    expected_stack_services = dash_mod.expected_stack_services
    manifest_declared_substrate = dash_mod.manifest_declared_substrate
    role_aliases = dash_mod.role_aliases
    active_mode = numa_mode or active_stack_numa_mode()
    llama_ports = _discover_llama_ports()
    llama_models = _discover_llama_models()
    # M3 attribution metadata (fleet-marker / launch-contract / unmanaged /
    # …) per discovered listener. Kept as a SEPARATE lookup so tests that
    # monkeypatch `_discover_llama_ports` keep working unchanged — ports absent
    # from this map simply render without attribution fields, exactly the
    # pre-M3 node shape.
    try:
        llama_procs = _discover_llama_processes()
    except Exception:
        llama_procs = {}
    services = _load_state_services()
    expected_services = expected_stack_services(active_mode)
    expected_by_port = {
        svc["port"]: svc for svc in expected_services if isinstance(svc.get("port"), int)
    }
    seen_ports: set[int] = set()
    nodes: list[dict[str, Any]] = []

    # Orchestrator at the center.
    nodes.append(
        {
            "id": "orchestrator",
            "label": "orchestrator",
            "role": "orchestrator",
            "port": 8000,
            "color": _role_color("orchestrator"),
            "kind": "orchestrator",
        }
    )
    seen_ports.add(8000)

    # Llama-servers from /proc scan.
    for port, role in sorted(llama_ports.items()):
        if port in seen_ports:
            continue
        expected = expected_by_port.get(port, {})
        seen_ports.add(port)
        if role.startswith("mi210_"):
            # Direct-access GPU testbed: first-class node ahead of stack
            # integration (operator-decided 2026-07-05). Its traffic bypasses
            # the orchestrator pipeline, so slot activity is visible but the
            # structured tap won't carry its tokens until it's stack-routed.
            node_kind = "gpu-llama-server"
        elif role.startswith("extern_"):
            node_kind = "external-llama-server"
        else:
            node_kind = "llama-server"
        node = {
            "id": f"port_{port}",
            "label": role,
            "role": role,
            "port": port,
            "color": _role_color(role),
            "kind": node_kind,
            # Model actually loaded by this llama-server (-m GGUF basename,
            # vendor-prefix + shard-suffix stripped). Surfaced so the topology
            # strip can label each role with its backing model + quant.
            "model": llama_models.get(port, ""),
            # Alias roles served by the same process (e.g. frontdoor port 8070
            # also serves coder_escalation + worker_summarize). Surfaced so the
            # dashboard can render them under the primary role label.
            "aliases": role_aliases(role),
            "expected": bool(expected),
            "running": True,
            "manifest_roles": expected.get("roles", []),
        }
        # M3: how the stack vouches for this listener (fleet-marker /
        # launch-contract / service-hint / unmanaged / unverified). A demoted
        # extern node additionally carries `lane_hint` — the configured lane
        # label it would have (mis)inherited — and `marker_stale` when a
        # left-behind marker for a previous process exists on its port.
        proc = llama_procs.get(port) or {}
        if proc.get("attribution"):
            node["attribution"] = proc["attribution"]
        if proc.get("lane_hint"):
            node["lane_hint"] = proc["lane_hint"]
        if proc.get("marker_stale"):
            node["marker_stale"] = True
        # Substrate (gpu/cpu) from the process's binary path — role names carry
        # no substrate (architect_general was a GPU role until the 2026-09-27
        # ARCHITECT SWAP made it the CPU :8074 process, and nothing in its name
        # says so), so the page must not be left to guess from role lists.
        # `substrate_source` says WHICH evidence produced the value: "process"
        # (binary path / /proc), "role-kind" (the mi210 testbed kind), or —
        # for expected-but-not-running nodes below — "manifest" (declared, not
        # observed). A declared substrate must never read as an observed one.
        if proc.get("substrate"):
            node["substrate"] = proc["substrate"]
            node["substrate_source"] = "process"
        elif node_kind == "gpu-llama-server":
            node["substrate"] = "gpu"
            node["substrate_source"] = "role-kind"
        nodes.append(node)

    # Auxiliary services not already covered.
    for svc in services:
        port = svc.get("port")
        if not port or port in seen_ports:
            continue
        expected = expected_by_port.get(port, {})
        seen_ports.add(port)
        svc_node = {
            "id": svc["name"],
            "label": svc["name"],
            "role": svc["role"],
            "port": port,
            "color": _role_color(svc["role"]),
            "kind": "service",
            "model": _clean_model_name(svc.get("model", "")),
            "expected": bool(expected),
            "running": bool(svc.get("running")),
            "manifest_roles": expected.get("roles", []),
        }
        if svc.get("substrate"):
            svc_node["substrate"] = svc["substrate"]
            svc_node["substrate_source"] = "process"
        nodes.append(svc_node)

    # Expected stack servers that are not currently visible via /proc or the
    # state file still get topology rows so the activity panel can show them as
    # expected/down/no recent activity instead of silently omitting them.
    for svc in expected_services:
        port = svc.get("port")
        role = str(svc.get("role") or "")
        if not port or port in seen_ports or not role:
            continue
        seen_ports.add(port)
        expected_node: dict[str, Any] = {
            "id": f"expected_{port}",
            "label": svc.get("name") or role,
            "role": role,
            "port": port,
            "color": _role_color(role),
            "kind": "expected-stack-server",
            "model": "",
            "aliases": [r for r in svc.get("roles", [])[1:] if isinstance(r, str)],
            "expected": True,
            "running": False,
            "manifest_roles": svc.get("roles", []),
            "embedding": bool(svc.get("embedding")),
            "vision": bool(svc.get("vision")),
            "worker_pool": bool(svc.get("worker_pool")),
        }
        # No process exists for this node, so no process evidence can. Take the
        # substrate from the manifest DECLARATION and say so — the page must not
        # fall to its port/name heuristic, and the value must not read as
        # observed (RTG-47 data plane).
        declared = manifest_declared_substrate(svc.get("roles") or [role])
        if declared:
            expected_node["substrate"] = declared["substrate"]
            expected_node["substrate_source"] = declared["source"]
            expected_node["substrate_declared_by"] = declared["declared_by"]
        nodes.append(expected_node)

    return nodes


async def poll_all_slots(dash_mod: Any,
    *,
    ports: list[int] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Concurrently poll /slots on every discovered llama-server port.

    Returns (slots_by_port, slots_poll_meta). Every discovered port is present
    in slots_by_port; ports that errored or missed the fan-out deadline map to
    [] and are tallied in the meta.

    `answered` counts ports that RETURNED SLOT DATA, not ports whose coroutine
    completed. Previously a per-request timeout was swallowed inside
    `_poll_slot` (which returned []), so its task completed normally and was
    counted as answered — the meta reported a clean fan-out while a port
    contributed nothing. `unanswered_ports` names them explicitly so a caller
    can mark the affected roles' occupancy as a LOWER BOUND instead of
    silently shrinking the denominator.
    """
    _LAST_SLOTS = dash_mod._LAST_SLOTS
    _SLOTS_FANOUT_DEADLINE_S = dash_mod._SLOTS_FANOUT_DEADLINE_S
    _SLOT_REASONS = dash_mod._SLOT_REASONS
    _count_values = dash_mod._count_values
    _discover_llama_ports = dash_mod._discover_llama_ports
    _poll_slot = dash_mod._poll_slot
    _write_slots_cache = dash_mod._write_slots_cache
    ports = list(ports) if ports is not None else list(_discover_llama_ports().keys())
    out: dict[int, list[dict[str, Any]]] = {}
    started = time.time()
    if not ports:
        return out, {
            "ports": 0,
            "answered": 0,
            "timed_out": 0,
            "duration_s": 0.0,
            "unanswered_ports": [],
            "unanswered_reasons": {},
            "unanswered_reason_counts": {},
        }
    unanswered: list[int] = []
    reasons: dict[int, str] = {}
    async with httpx.AsyncClient() as client:
        async def _poll_with_reasons(port: int) -> list[dict[str, Any]] | None:
            _SLOT_REASONS.set(reasons)
            return await _poll_slot(client, port)

        tasks = {port: asyncio.ensure_future(_poll_with_reasons(port)) for port in ports}
        await asyncio.wait(tasks.values(), timeout=_SLOTS_FANOUT_DEADLINE_S)
        answered = 0
        for port, task in tasks.items():
            result = None
            if task.done() and not task.cancelled() and task.exception() is None:
                result = task.result()
            else:
                task.cancel()
                reasons.setdefault(port, "timeout")
            if result is None:
                reasons.setdefault(port, "other")
                # Could not measure: deadline miss, per-request timeout,
                # non-200, or malformed body. NOT "answered with 0 slots".
                out[port] = []
                unanswered.append(port)
            else:
                out[port] = result
                answered += 1
    meta = {
        "ports": len(ports),
        "answered": answered,
        "timed_out": len(ports) - answered,
        "duration_s": round(time.time() - started, 3),
        "unanswered_ports": sorted(unanswered),
        "unanswered_reasons": {str(p): reasons[p] for p in sorted(unanswered)},
        "unanswered_reason_counts": _count_values([reasons[p] for p in unanswered]),
    }
    # Keep the last sample warm for the synchronous tap funnel (slot_progress).
    # Updated even on a poor fan-out: unanswered ports carry [], which attaches
    # nothing — equivalent to stale, without pinning yesterday's numbers.
    if answered:
        ts_now = time.time()
        _LAST_SLOTS.update({"ts": ts_now, "by_port": out})
        _write_slots_cache(ts_now, out)
    return out, meta


async def build_snapshot_frame(dash_mod: Any) -> dict[str, Any]:
    ORCHESTRATOR_LOG_DIR = dash_mod.ORCHESTRATOR_LOG_DIR
    _annotate_live_observability_frame = dash_mod._annotate_live_observability_frame
    _canonical_role_name = dash_mod._canonical_role_name
    _coherent_display_activity = dash_mod._coherent_display_activity
    _count_log_events = dash_mod._count_log_events
    _discover_llama_ports = dash_mod._discover_llama_ports
    _gate_inflight_by_live_slots = dash_mod._gate_inflight_by_live_slots
    _latest_tap_events_mtime = dash_mod._latest_tap_events_mtime
    _placement_telemetry_status = dash_mod._placement_telemetry_status
    _sample_slots_with_placement_window = dash_mod._sample_slots_with_placement_window
    _scan_orchestrator_tasks = dash_mod._scan_orchestrator_tasks
    _scan_recent_decisions = dash_mod._scan_recent_decisions
    _stamp = dash_mod._stamp
    _structured_tap_active = dash_mod._structured_tap_active
    _structured_tap_requests_for_dashboard = dash_mod._structured_tap_requests_for_dashboard
    _todays_progress_log = dash_mod._todays_progress_log
    _topology_activity_payload = dash_mod._topology_activity_payload
    _topology_nodes_cached = dash_mod._topology_nodes_cached
    active_stack_numa_mode_resolution = dash_mod.active_stack_numa_mode_resolution
    live_telemetry_frame = dash_mod.live_telemetry_frame
    role_aliases = dash_mod.role_aliases
    numa_resolution = await asyncio.to_thread(active_stack_numa_mode_resolution)
    active_mode = numa_resolution["mode"]
    progress_log = _todays_progress_log()
    recent, rolling, cumulative = await asyncio.to_thread(_scan_recent_decisions, progress_log)
    orch_log = ORCHESTRATOR_LOG_DIR / "orchestrator.log"
    log_counts = await asyncio.to_thread(
        _count_log_events,
        orch_log,
        {
            "inference_aborted": r"Inference aborted",
            "inference_lock_timeout": r"Inference lock timeout",
            "slot_erase": r"erasing slots on holder port",
            "watchdog_force_release": r"Lock hold watchdog: force-releasing",
        },
    )

    # Discover llama ports ONCE per tick and thread them through both
    # /slots fan-out and _topology_activity_payload (A1-04).
    port_roles = await asyncio.to_thread(_discover_llama_ports)

    # Live-plane coherence bracket. Placement is sampled on both sides of the
    # independently polled backend watchdog, with one bounded retry if the
    # owner changes during that window. Raw disagreements survive into the
    # frame; this only determines whether their timing is certifiable.
    live_sample = await _sample_slots_with_placement_window(
        active_mode,
        ports=list(port_roles.keys()),
    )
    slots_by_port = live_sample["slots_by_port"]
    slots_poll_meta = live_sample["slots_poll_meta"]

    # Derive per-node activity from slot states + live busy slots per base role.
    role_busy: dict[str, int] = {}
    alias_to_topology_role: dict[str, str] = {}
    for role_label in set(port_roles.values()):
        role = _canonical_role_name(role_label)
        if not role:
            continue
        try:
            for alias in role_aliases(role):
                alias_base = _canonical_role_name(alias)
                if alias_base:
                    alias_to_topology_role[alias_base] = role
        except Exception:
            continue
    activity: dict[int, dict[str, Any]] = {}
    for port, slots in slots_by_port.items():
        n_total = len(slots)
        n_active = sum(1 for s in slots if s.get("is_processing"))
        role = _canonical_role_name(port_roles.get(port, ""))
        if role:
            role_busy[role] = role_busy.get(role, 0) + n_active
        active_slots: list[dict[str, Any]] = []
        for s in slots:
            if not s.get("is_processing"):
                continue
            # v6 /slots dropped prompt/content — those fields are permanently
            # empty. Token text lives in the structured tap; slots carry only
            # occupancy + token counts.
            active_slots.append(
                {
                    "slot_id": s.get("id"),
                    "task_id": s.get("id_task") if s.get("id_task", -1) >= 0 else None,
                    "tokens_decoded": s.get("n_decoded"),
                    "prompt_tokens": s.get("n_prompt_tokens"),
                    "next_token": s.get("next_token"),
                }
            )
        activity[port] = {
            "n_total": n_total,
            "n_active": n_active,
            "active_slots": active_slots,
        }

    in_flight_tasks, recent_completed_tasks = await asyncio.to_thread(
        _scan_orchestrator_tasks, progress_log
    )
    # Gate in-flight tasks on live slot occupancy so the task list, the active
    # badge, and the slot dots can't disagree (drops restart-orphans).
    in_flight_tasks = _gate_inflight_by_live_slots(
        in_flight_tasks,
        role_busy,
        alias_to_topology_role=alias_to_topology_role,
    )

    _snap_now = time.time()
    region_locks = live_sample["placement_after"]
    placement_telemetry = _placement_telemetry_status(
        activity=activity,
        port_roles=port_roles,
        region_locks=region_locks,
    )
    region_locks["placement_telemetry"] = placement_telemetry
    structured_requests = await asyncio.to_thread(
        _structured_tap_requests_for_dashboard,
        max_requests=80,
        now_epoch=_snap_now,
        region_locks=region_locks,
        port_roles=port_roles,
    )
    tap_observed_at = time.time()
    reducer_frame = live_telemetry_frame()
    live_frame = _annotate_live_observability_frame(
        region_locks=region_locks,
        activity=activity,
        port_roles=port_roles,
        structured_requests=structured_requests,
        placement_telemetry=placement_telemetry,
        sample=live_sample,
        tap_observed_at=tap_observed_at,
        event_frame=reducer_frame,
    )
    topology_nodes = await asyncio.to_thread(_topology_nodes_cached, active_mode)
    display_activity = _coherent_display_activity(
        activity,
        structured_requests=structured_requests,
        region_locks=region_locks,
        port_roles=port_roles,
        topology_nodes=topology_nodes,
    )
    topology_activity_payload = await asyncio.to_thread(
        _topology_activity_payload,
        window_s=600.0,
        now=_snap_now,
        structured_requests=structured_requests,
        # Reuse THIS tick's fan-out, port discovery, and completed-task scan
        # so the strip's busy/idle claim and `activity` derive from one read.
        slots_by_port=slots_by_port,
        port_roles=port_roles,
        recent_completed_tasks=recent_completed_tasks,
    )
    return _stamp(
        {
            "generated_at": _snap_now,
            "frame_id": live_frame["frame_id"],
            "live_frame": live_frame,
            "api_lifecycle": reducer_frame.get("batch_activity") or {},
            # Coherent live correlation: topology + region locks + activity are all
            # built within THIS single snapshot() call and stamped with one
            # generated_at, so the strip, the region-lock grid, and the slot/activity
            # dots the frontend renders from this one object can never reflect
            # different instants. This is the keystone that kills the "tap shows
            # active inference beside a 'no locks held' grid" inconsistency.
            "stack_numa_mode": active_mode,
            "stack_numa_mode_provenance": numa_resolution,
            "topology": {
                "nodes": topology_nodes,
                "stack_numa_mode": active_mode,
                "stack_numa_mode_provenance": numa_resolution,
            },
            "activity": activity,
            "display_activity": display_activity,
            "placement_telemetry": placement_telemetry,
            # Fan-out degradation is data, not a silent gap: timed_out > 0 means
            # some ports' slots are missing from `activity` this frame.
            "slots_poll_meta": slots_poll_meta,
            "in_flight_tasks": in_flight_tasks,
            "recent_completed_tasks": recent_completed_tasks,
            "structured_requests": structured_requests,
            "tap_active": _structured_tap_active(structured_requests),
            "structured_tap_mtime": _latest_tap_events_mtime(),
            "topology_activity": topology_activity_payload,
            "live_busy_by_role": role_busy,
            "region_locks": region_locks,
            "recent_decisions": recent,
            "source_counts_rolling": rolling,
            "source_counts_cumulative": cumulative,
            "log_counts": log_counts,
        },
        "snapshot",
        now=_snap_now,
    )

