"""Decomposed ``_region_locks_payload`` (A1-07 Stage 2 prep, LOOP-83).

Every helper that the original monolith pulled from ``dashboard.py`` is looked
up dynamically through the ``dash_mod`` argument (the
``src.api.routes.dashboard`` module), so runtime/test monkeypatches applied to
``dashboard.<helper>`` keep working once ``dashboard._region_locks_payload``
delegates here via ``build_region_locks_payload(sys.modules[__name__], ...)``.

Passes (in order):
  1a ``_scan_region_lock_files``   raw lock-holder PIDs per (role, region)
  1b ``_resolve_holders``          held-region SET per PID -> instance idx
  2  ``_synthesize_panel_rows``    complete rows + by_role + lock-domain cells
     ``_display_only_rows``        no-lock-domain (GPU/aux/embedder) rows
     ``_coherence_block``          proc-vs-ledger coherence metadata
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_NO_LOCK_STATE = "n/a (no lock domain)"

DISPLAY_COLUMNS: tuple[dict[str, str], ...] = (
    {"key": "full", "label": "Full"},
    {"key": "half0", "label": "Half0"},
    {"key": "half1", "label": "Half1"},
)


def _payload_instance_idx(
    payload: dict[str, Any] | None,
    *,
    role: str,
    region: str,
    holders: list[str],
) -> int | None:
    """Direct instance attribution from a lock-file JSON payload, if trustworthy."""
    if not payload:
        return None
    if str(payload.get("role") or "") != role:
        return None
    if str(payload.get("region") or "") != region:
        return None
    pid = payload.get("pid")
    if holders and str(pid) not in {str(holder) for holder in holders}:
        return None
    try:
        idx = int(payload.get("instance_idx"))
    except (TypeError, ValueError):
        return None
    return idx if idx >= 0 else None


def _panel_topology(
    dash_mod: Any,
    topology: dict[Any, Any],
    occupancy_entries: list[Any],
    matrix: Any,
    launch_selected_instances: set[Any],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    set[str],
    dict[str, list[dict[str, Any]]],
    dict[str, dict[frozenset[str], int]],
]:
    """Return ``(instance_topology_all, panel_roles, instance_topology, role_instances_by_regions)``."""
    instance_topology_all: dict[str, list[dict[str, Any]]] = {}
    for (role, idx), regs in topology.items():
        if not regs:
            continue
        instance_topology_all.setdefault(role, []).append(
            {
                "idx": idx,
                "regions": sorted(regs),
                "span": len(regs),
                "shape": dash_mod._shape_for_regions(regs),
                "is_full": len(regs) >= 2,  # deprecated
                "launch_selected": (role, idx) in launch_selected_instances,
            }
        )
    for role in instance_topology_all:
        instance_topology_all[role].sort(key=lambda x: (-x["span"], x["regions"]))

    panel_roles: set[str] = set()
    role_allowed_shapes: dict[str, set[str]] = {}
    if matrix is not None:
        try:
            from src.scheduling.contention import matrix_measured_roles

            measured_roles = matrix_measured_roles(matrix)
        except (AttributeError, TypeError):
            measured_roles = set(getattr(matrix, "same_role", {}))
        for role in measured_roles:
            insts = instance_topology_all.get(role) or []
            if not insts:
                continue
            role_allowed_shapes[role] = {i["shape"] for i in insts}
            panel_roles.add(role)
    if matrix is None:
        for role, insts in instance_topology_all.items():
            if len(insts) >= 2:
                panel_roles.add(role)
                role_allowed_shapes[role] = {i["shape"] for i in insts}
    for entry in occupancy_entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "")
        insts = instance_topology_all.get(role) or []
        if not insts:
            continue
        panel_roles.add(role)
        role_allowed_shapes[role] = {i["shape"] for i in insts}

    instance_topology: dict[str, list[dict[str, Any]]] = {}
    for role in panel_roles:
        allowed = role_allowed_shapes[role]
        instance_topology[role] = [
            i for i in (instance_topology_all.get(role) or []) if i["shape"] in allowed
        ]

    role_instances_by_regions: dict[str, dict[frozenset[str], int]] = {
        role: {
            frozenset(inst["regions"]): inst["idx"]
            for inst in (instance_topology_all.get(role) or [])
        }
        for role in panel_roles
    }
    return instance_topology_all, panel_roles, instance_topology, role_instances_by_regions


def _scan_region_lock_files(
    tmp_dir: Path,
    panel_roles: set[str],
    *,
    owner_pids_fn: Any,
    read_payload_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, set[str]]]]:
    """Pass 1a: scan ``cpu_region.*.lock`` files.

    Returns ``(entries, global_lock_regions, role_pid_regions)``. ``role_pid_regions``
    only contains holders lacking a direct payload attribution (role -> pid -> regions).
    Raises on filesystem/scan errors; the caller converts that to an error payload.
    """
    out: list[dict[str, Any]] = []
    global_lock_regions: list[dict[str, Any]] = []
    role_pid_regions: dict[str, dict[str, set[str]]] = {}
    for p in sorted(tmp_dir.glob("cpu_region.*.lock")):
        parts = p.stem.split(".", 2)  # "cpu_region.<role>.<region>"
        if len(parts) < 3:
            continue
        role, region = parts[1], parts[2]
        if role == "GLOBAL":
            g_holders = owner_pids_fn(p)
            g_payload = read_payload_fn(p) if g_holders else None
            global_lock_regions.append(
                {
                    "region": region,
                    "lock_path": str(p),
                    "holder_pids": g_holders,
                    "held": bool(g_holders),
                    "lock_payload": g_payload,
                }
            )
            continue
        if role not in panel_roles:
            continue
        holders = owner_pids_fn(p)
        payload = read_payload_fn(p) if holders else None
        payload_idx = _payload_instance_idx(payload, role=role, region=region, holders=holders)
        out.append(
            {
                "role": role,
                "region": region,
                "lock_path": str(p),
                "holder_pids": holders,
                "holder_instance_idxs": [payload_idx] if payload_idx is not None else [],
                "lock_payload": payload if payload_idx is not None else None,
                "held": bool(holders),
                "wired": True,
            }
        )
        if holders and payload_idx is None:
            role_pid_regions.setdefault(role, {})
            for pid in holders:
                role_pid_regions[role].setdefault(pid, set()).add(region)
    return out, global_lock_regions, role_pid_regions


def _resolve_holders(
    dash_mod: Any,
    out: list[dict[str, Any]],
    role_pid_regions: dict[str, dict[str, set[str]]],
    role_instances_by_regions: dict[str, dict[frozenset[str], int]],
    instance_topology: dict[str, list[dict[str, Any]]],
    instance_topology_all: dict[str, list[dict[str, Any]]],
) -> tuple[dict[tuple[str, str], int], dict[str, list[dict[str, Any]]]]:
    """Pass 1b: attribute PID holders to instances; mutates ``out`` entries in place.

    Returns ``(pid_to_instance, visible_instances)``.
    """
    pid_to_instance = dash_mod._resolve_pid_to_instance_idx(
        role_pid_regions, role_instances_by_regions
    )
    for entry in out:
        if not entry["holder_pids"] or entry["holder_instance_idxs"]:
            continue
        idxs = {
            pid_to_instance[(entry["role"], pid)]
            for pid in entry["holder_pids"]
            if (entry["role"], pid) in pid_to_instance
        }
        entry["holder_instance_idxs"] = sorted(idxs)

    visible_instances: dict[str, list[dict[str, Any]]] = {
        role: list(insts) for role, insts in instance_topology.items()
    }
    for (role, _pid), idx in pid_to_instance.items():
        insts = visible_instances.setdefault(role, [])
        if any(inst["idx"] == idx for inst in insts):
            continue
        runtime_inst = next(
            (inst for inst in (instance_topology_all.get(role) or []) if inst["idx"] == idx),
            None,
        )
        if runtime_inst is not None:
            insts.append({**runtime_inst, "runtime_only": True})
    for insts in visible_instances.values():
        insts.sort(key=lambda x: (-x["span"], x["regions"]))
    return pid_to_instance, visible_instances


def _configured_serving_capacity(role: str, instance_idx: int) -> tuple[int, str]:
    """Declared llama-server slots for this serving instance (same source as ``-np``)."""
    try:
        from scripts.server.stack_manifest import resolve_instance_slots

        decision = resolve_instance_slots(role, numa_instance=instance_idx)
        return max(1, int(decision.slots)), str(decision.source)
    except Exception as exc:
        return 1, f"fallback:error:{type(exc).__name__}"


def _synthesize_panel_rows(
    dash_mod: Any,
    out: list[dict[str, Any]],
    *,
    panel_roles: set[str],
    all_regions: list[str],
    tmp_dir: Path,
    visible_instances: dict[str, list[dict[str, Any]]],
    occupancy: Any,
    occupancy_entries: list[Any],
    instance_topology_all: dict[str, list[dict[str, Any]]],
    matrix: Any,
    active_mode: str | None,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    """Pass 2: fill missing (role, region) rows, group by role, attach active/blocked/ready cells.

    Mutates ``out`` (appends synthesized free entries). Returns
    ``(by_role, display_rows, display_columns, held_by_region)``.
    """
    seen_role_regions = {(e["role"], e["region"]) for e in out}
    for role in sorted(panel_roles):
        for region in all_regions:
            if (role, region) in seen_role_regions:
                continue
            out.append(
                {
                    "role": role,
                    "region": region,
                    "lock_path": str(tmp_dir / f"cpu_region.{role}.{region}.lock"),
                    "holder_pids": [],
                    "holder_instance_idxs": [],
                    "lock_payload": None,
                    "held": False,
                    "wired": True,
                }
            )

    by_role: dict[str, dict[str, Any]] = {}
    for entry in out:
        bucket = by_role.setdefault(
            entry["role"],
            {
                "wired": True,
                "regions": [],
                "instances": visible_instances.get(entry["role"], []),
                "active_instance_idxs": set(),
                "blocked_by_roles": [],
            },
        )
        region_item = {
            "region": entry["region"],
            "held": entry["held"],
            "holder_pids": entry["holder_pids"],
            "holder_instance_idxs": entry["holder_instance_idxs"],
        }
        if entry.get("lock_payload"):
            region_item["lock_payload"] = entry["lock_payload"]
        bucket["regions"].append(region_item)
        for idx in entry["holder_instance_idxs"]:
            bucket["active_instance_idxs"].add(idx)

    occupancy_pairs = dash_mod._occupancy_instance_pairs(occupancy)
    shared_occupancy_pairs = dash_mod._occupancy_instance_pairs(occupancy, shared_only=True)
    shared_regions = {
        str(region)
        for entry in (occupancy.get("entries", []) if isinstance(occupancy, dict) else [])
        if isinstance(entry, dict) and entry.get("shared")
        for region in (entry.get("regions") or [])
    }
    for role, bucket in by_role.items():
        proc_idxs = {int(idx) for idx in bucket["active_instance_idxs"]}
        bucket["proc_active_instance_idxs"] = sorted(proc_idxs)
        canonical_idxs = set(proc_idxs)
        if shared_occupancy_pairs:
            for idx in tuple(canonical_idxs):
                inst = next(
                    (
                        item
                        for item in bucket.get("instances", [])
                        if str(item.get("idx", "")).lstrip("-").isdigit()
                        and int(item["idx"]) == idx
                    ),
                    None,
                )
                if (
                    inst is not None
                    and shared_regions.intersection(
                        str(region) for region in inst.get("regions", [])
                    )
                    and (role, idx) not in shared_occupancy_pairs
                ):
                    canonical_idxs.discard(idx)
        canonical_idxs.update(idx for pair_role, idx in occupancy_pairs if pair_role == role)
        bucket["active_instance_idxs"] = sorted(canonical_idxs)

    active_lock_roles = {role for role, bucket in by_role.items() if bucket["active_instance_idxs"]}
    for role, bucket in by_role.items():
        bucket["blocked_by_roles"] = dash_mod._region_lock_blocked_by_roles(
            role, active_lock_roles, matrix
        )

    display_columns = [dict(c) for c in DISPLAY_COLUMNS]
    held_by_region: dict[str, list[dict[str, Any]]] = {}
    held_region_identities: set[tuple[str, int, str]] = set()

    def _record_held_region(role: str, idx: int, shape: str, region: str) -> None:
        identity = (role, idx, region)
        if identity in held_region_identities:
            return
        held_region_identities.add(identity)
        held_by_region.setdefault(region, []).append({"role": role, "idx": idx, "shape": shape})

    # Occupancy ledger = admission authority; seed physical occupancy from it first.
    for entry in occupancy_entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "unknown")
        try:
            idx = int(entry.get("instance_idx"))
        except (TypeError, ValueError):
            idx = -1
        inst = next(
            (
                item
                for item in (instance_topology_all.get(role) or [])
                if int(item.get("idx", -2)) == idx
            ),
            None,
        )
        shape = str((inst or {}).get("shape") or f"idx{idx}")
        regions = entry.get("regions") if isinstance(entry.get("regions"), list) else []
        for region in regions:
            _record_held_region(role, idx, shape, str(region))
    for role, bucket in by_role.items():
        inst_by_idx = {
            int(inst["idx"]): inst
            for inst in bucket.get("instances", [])
            if str(inst.get("idx", "")).lstrip("-").isdigit()
        }
        for idx in bucket.get("active_instance_idxs", []):
            inst = inst_by_idx.get(int(idx))
            if inst is None:
                continue
            for region in inst.get("regions", []):
                _record_held_region(
                    role, int(idx), str(inst.get("shape", f"idx{idx}")), str(region)
                )

    display_rows: list[dict[str, Any]] = []
    for role in sorted(by_role):
        bucket = by_role[role]
        insts = list(bucket.get("instances", []))
        active_idxs = {int(idx) for idx in bucket.get("active_instance_idxs", [])}
        cells: list[dict[str, Any]] = []
        for col in display_columns:
            inst = next((i for i in insts if i.get("shape") == col["key"]), None)
            if inst is None:
                cells.append(
                    {"state": "na", "label": "—", "title": f"{role} has no {col['label']} shape"}
                )
                continue
            idx = int(inst["idx"])
            regions = [str(r) for r in inst.get("regions", [])]
            configured_capacity, configured_capacity_source = _configured_serving_capacity(
                role, idx
            )
            instance_load = [
                entry
                for entry in occupancy_entries
                if str(entry.get("role") or "") == role and entry.get("instance_idx") == idx
            ]
            active = len(instance_load)
            lease_capacity = max(
                [int(entry.get("capacity") or 1) for entry in instance_load] or [1]
            )
            capacity = max(lease_capacity, configured_capacity)
            if idx in active_idxs:
                cells.append(
                    {
                        "state": "active",
                        "shape": col["key"],
                        "label": f"⚡ {active}/{capacity}" if active else "⚡",
                        "active": active,
                        "capacity": capacity,
                        "lease_capacity": lease_capacity,
                        "configured_capacity": configured_capacity,
                        "configured_capacity_source": configured_capacity_source,
                        "load": min(1.0, active / capacity) if active else 1.0,
                        "title": (
                            f"{role}.{col['label']} ACTIVE — {active or 'unknown'} of "
                            f"{capacity} configured serving slot(s); placement lease "
                            f"admission capacity={lease_capacity}; instance idx={idx} "
                            f"holding {{{','.join(regions)}}}"
                        ),
                    }
                )
                continue
            blocking: list[str] = []
            for region in regions:
                blockers = [f"{h['role']}.{h['shape']}" for h in held_by_region.get(region, [])]
                if blockers:
                    blocking.append(f"{region}←{','.join(blockers)}")
            if blocking:
                cells.append(
                    {
                        "state": "blocked",
                        "shape": col["key"],
                        "label": "×",
                        "title": (
                            f"{role}.{col['label']} LOCKED — physical cores "
                            f"{','.join(regions)} overlap active placement leases: "
                            f"{' · '.join(blocking)}"
                        ),
                    }
                )
            else:
                selected = bool(inst.get("launch_selected", True))
                mode_note = (
                    ""
                    if selected
                    else f" — configured but not selected by stack_numa_mode={active_mode}"
                )
                cells.append(
                    {
                        "state": "ready",
                        "label": "✅",
                        "title": (
                            f"{role}.{col['label']} FREE — regions "
                            f"{{{','.join(regions)}}}{mode_note}"
                        ),
                    }
                )
        display_rows.append({"role": role, "cells": cells})
    return by_role, display_rows, display_columns, held_by_region


def _hidden_from_region_panel(name: str) -> bool:
    return name.startswith("embedder") or name.startswith("eval_batch")


def _display_only_rows(
    dash_mod: Any,
    by_role: dict[str, dict[str, Any]],
    instance_topology_all: dict[str, list[dict[str, Any]]],
    display_columns: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Rows for serving roles with NO cpu_region lock domain (fail-open on discovery).

    Returns ``(non_lock_roles, rows)``; hidden roles stay in ``non_lock_roles`` but
    produce no row.
    """
    non_lock_roles: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    try:
        live_port_roles = dash_mod._port_roles_cached()
    except Exception:
        live_port_roles = {}
    role_ports: dict[str, list[int]] = {}
    for port, port_role in (live_port_roles or {}).items():
        base_role = str(port_role).split(".", 1)[0]
        try:
            role_ports.setdefault(base_role, []).append(int(port))
        except (TypeError, ValueError):
            continue

    speech_roles = dash_mod._SPEECH_ROLES
    try:
        from scripts.server.stack_manifest import AUX_SERVICES

        for _svc in AUX_SERVICES.values():
            _name = str(getattr(_svc, "name", ""))
            if _name in speech_roles and isinstance(getattr(_svc, "port", None), int):
                role_ports.setdefault(_name, []).append(int(_svc.port))
    except Exception:  # noqa: BLE001 — fail open, never break the panel
        pass

    for role in sorted(set(role_ports) | set(instance_topology_all)):
        if role in by_role:
            continue
        insts = list(instance_topology_all.get(role) or [])
        ports = sorted(role_ports.get(role, []))
        non_lock_roles[role] = {"ports": ports, "instances": insts, "lock_state": _NO_LOCK_STATE}
        if _hidden_from_region_panel(role):
            continue
        ports_note = f" · ports {','.join(str(p) for p in ports)}" if ports else ""
        inst_by_shape = {str(i.get("shape")): i for i in insts}
        cells: list[dict[str, Any]] = []
        for col in display_columns:
            inst = inst_by_shape.get(col["key"])
            if inst is not None:
                regions = [str(r) for r in inst.get("regions", [])]
                cells.append(
                    {
                        "state": "nolock",
                        "label": "n/a",
                        "title": (
                            f"{role}.{col['label']} — regions {{{','.join(regions)}}}"
                            f"{ports_note} · {_NO_LOCK_STATE}"
                        ),
                    }
                )
            elif inst_by_shape or col["key"] != "full":
                cells.append(
                    {"state": "na", "label": "—", "title": f"{role} has no {col['label']} shape"}
                )
            else:
                if role in dash_mod._gpu_resident_roles():
                    where, mark = "GPU (MI210)", "▣"
                elif role in speech_roles:
                    where, mark = "GPU (MI210) · speech", "▣"
                else:
                    where, mark = "no CPU region", "·"
                cells.append(
                    {
                        "state": "nolock",
                        "label": f"{mark} {where}",
                        "title": (
                            f"{role} — resident on {where}{ports_note}; holds no CPU "
                            f"region lock, so no Full/Half shape applies"
                        ),
                    }
                )
        rows.append(
            {
                "role": role,
                "label": f"{role}{ports_note.replace(' · ports ', ' :')}",
                "cells": cells,
                "no_lock_domain": True,
                "lock_state": _NO_LOCK_STATE,
                "ports": ports,
            }
        )
    return non_lock_roles, rows


def _coherence_block(
    dash_mod: Any,
    by_role: dict[str, dict[str, Any]],
    occupancy: Any,
    *,
    occupancy_changed_during_scan: bool,
    coherence_retries: int,
    coherence_attempt: int,
    tokens_before: Any,
    tokens_after: Any,
    occupancy_before_observed_at: float,
    proc_observed_at: float,
    occupancy_after_observed_at: float,
) -> dict[str, Any]:
    """Compare /proc-derived instance pairs with the ledger and assemble metadata."""
    proc_pairs = dash_mod._proc_instance_pairs(by_role)
    ledger_pairs = dash_mod._occupancy_instance_pairs(occupancy)
    shared_occupancy_pairs = dash_mod._occupancy_instance_pairs(occupancy, shared_only=True)
    if occupancy_changed_during_scan:
        status = "transition"
    elif proc_pairs == ledger_pairs:
        status = "coherent"
    else:
        status = "mismatch"
    return {
        "status": status,
        "retries": coherence_attempt,
        "occupancy_changed_during_scan": occupancy_changed_during_scan,
        "retry_exhausted": occupancy_changed_during_scan and coherence_retries <= 0,
        "proc_pairs": [list(pair) for pair in sorted(proc_pairs)],
        "occupancy_pairs": [list(pair) for pair in sorted(ledger_pairs)],
        "shared_occupancy_pairs": [list(pair) for pair in sorted(shared_occupancy_pairs)],
        "tokens_before": list(tokens_before),
        "tokens_after": list(tokens_after),
        "occupancy_before_observed_at": occupancy_before_observed_at,
        "proc_observed_at": proc_observed_at,
        "occupancy_after_observed_at": occupancy_after_observed_at,
    }


def build_region_locks_payload(
    dash_mod: Any,
    numa_mode: str | None = None,
    *,
    _coherence_retries: int = 1,
    _coherence_attempt: int = 0,
) -> dict[str, Any]:
    """Return the current per-region lock snapshot as plain JSON data.

    ``dash_mod`` is ``src.api.routes.dashboard``; all helpers resolve via it.
    """
    time = dash_mod.time
    resolution = dash_mod.active_stack_numa_mode_resolution()
    active_mode = numa_mode or resolution["mode"]
    try:
        from src.runtime.cpu_region_lock import (
            _current_lock_owner_pids,
            _tmp_dir,
            read_region_lock_payload,
            read_region_occupancy,
        )

        tmp_dir = _tmp_dir()
        occupancy_before_observed_at = time.time()
        occupancy = read_region_occupancy()
    except Exception:
        tmp_dir = dash_mod._dashboard_tmp_dir()
        occupancy = {"entries": [], "per_region": {}}
        occupancy_before_observed_at = time.time()
        from src.runtime.cpu_region_lock import _current_lock_owner_pids

        def read_region_lock_payload(_path: Path) -> None:  # type: ignore[no-redef]
            return None

        def read_region_occupancy() -> Any:  # type: ignore[no-redef]
            return occupancy

    try:
        from src.runtime.instance_topology import ATOMIC_REGIONS, get_instance_regions

        topology = get_instance_regions()
        launch_topology = dash_mod._filter_instance_regions_for_mode(topology, active_mode)
        launch_selected_instances = set(launch_topology)
        all_regions = list(ATOMIC_REGIONS)
    except Exception:
        topology = {}
        launch_selected_instances = set()
        all_regions = ["q0", "q1", "q2", "q3"]

    matrix = None
    try:
        from src.scheduling.contention import load_contention_matrix

        matrix = load_contention_matrix()
    except Exception:
        matrix = None

    raw_entries = occupancy.get("entries") if isinstance(occupancy, dict) else []
    occupancy_entries = raw_entries if isinstance(raw_entries, list) else []

    (
        instance_topology_all,
        panel_roles,
        instance_topology,
        role_instances_by_regions,
    ) = _panel_topology(dash_mod, topology, occupancy_entries, matrix, launch_selected_instances)

    try:
        out, global_lock_regions, role_pid_regions = _scan_region_lock_files(
            tmp_dir,
            panel_roles,
            owner_pids_fn=_current_lock_owner_pids,
            read_payload_fn=read_region_lock_payload,
        )
    except Exception as exc:
        return {"error": str(exc), "entries": []}

    proc_observed_at = time.time()
    try:
        occupancy_after_observed_at = time.time()
        occupancy_after = read_region_occupancy()
    except Exception:
        occupancy_after_observed_at = time.time()
        occupancy_after = occupancy
    tokens_before = dash_mod._occupancy_tokens(occupancy)
    tokens_after = dash_mod._occupancy_tokens(occupancy_after)
    occupancy_changed_during_scan = tokens_before != tokens_after
    if occupancy_changed_during_scan and _coherence_retries > 0:
        return build_region_locks_payload(
            dash_mod,
            active_mode,
            _coherence_retries=_coherence_retries - 1,
            _coherence_attempt=_coherence_attempt + 1,
        )
    if occupancy_changed_during_scan:
        occupancy = occupancy_after

    _pid_to_instance, visible_instances = _resolve_holders(
        dash_mod,
        out,
        role_pid_regions,
        role_instances_by_regions,
        instance_topology,
        instance_topology_all,
    )

    by_role, display_rows, display_columns, held_by_region = _synthesize_panel_rows(
        dash_mod,
        out,
        panel_roles=panel_roles,
        all_regions=all_regions,
        tmp_dir=tmp_dir,
        visible_instances=visible_instances,
        occupancy=occupancy,
        occupancy_entries=occupancy_entries,
        instance_topology_all=instance_topology_all,
        matrix=matrix,
        active_mode=active_mode,
    )

    non_lock_roles, extra_rows = _display_only_rows(
        dash_mod, by_role, instance_topology_all, display_columns
    )
    display_rows.extend(extra_rows)

    coherence = _coherence_block(
        dash_mod,
        by_role,
        occupancy,
        occupancy_changed_during_scan=occupancy_changed_during_scan,
        coherence_retries=_coherence_retries,
        coherence_attempt=_coherence_attempt,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        occupancy_before_observed_at=occupancy_before_observed_at,
        proc_observed_at=proc_observed_at,
        occupancy_after_observed_at=occupancy_after_observed_at,
    )

    feature_flag = os.environ.get("ORCHESTRATOR_PER_REGION_LOCKS", "0").strip()
    return {
        "per_region_locks_enabled": feature_flag in {"1", "true", "yes", "on"},
        "stack_numa_mode": active_mode,
        "stack_numa_mode_provenance": resolution,
        "matrix_loaded": matrix is not None,
        "tmp_dir": str(tmp_dir),
        "lock_root": dash_mod._lock_root_provenance(tmp_dir),
        "entries": out,
        "by_role": by_role,
        "global_lock": {
            "regions": sorted(global_lock_regions, key=lambda r: str(r.get("region"))),
            "held": any(r["held"] for r in global_lock_regions),
            "holder_pids": sorted(
                {pid for r in global_lock_regions for pid in (r.get("holder_pids") or [])}
            ),
            "held_region_count": sum(1 for r in global_lock_regions if r["held"]),
        },
        "occupancy": occupancy,
        "coherence": coherence,
        "non_lock_roles": non_lock_roles,
        "display_matrix": {
            "columns": display_columns,
            "rows": display_rows,
            "row_kind": "role",
            "role_count": len(by_role),
            "instance_count": sum(len(bucket.get("instances", [])) for bucket in by_role.values()),
            "launch_mode": active_mode,
            "topology_mode": "all_configured",
            "active_holder_count": sum(
                len(bucket.get("active_instance_idxs", [])) for bucket in by_role.values()
            ),
            "held_regions": sorted(held_by_region),
        },
        "topology_quartered_roles": sorted(panel_roles),
        "now": time.time(),
    }
