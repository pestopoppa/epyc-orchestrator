"""Plane-split verification for dashboard_autopilot & dashboard_live (LOOP-83 / A1-07)."""

from __future__ import annotations

from types import SimpleNamespace

import src.api.routes.dashboard as dash
from src.api.routes import dashboard_autopilot, dashboard_live

EXPECTED_ROUTES = sorted(
    [
        "/dashboard",
        "/dashboard/api/autopilot_control",
        "/dashboard/api/autopilot_progress",
        "/dashboard/api/autopilot_snapshot",
        "/dashboard/api/contention",
        "/dashboard/api/decision_cockpit",
        "/dashboard/api/decision_cockpit/health",
        "/dashboard/api/gepa",
        "/dashboard/api/gpu_window",
        "/dashboard/api/gpu_window/health",
        "/dashboard/api/health",
        "/dashboard/api/inference_tap",
        "/dashboard/api/insight_graph",
        "/dashboard/api/live_activity",
        "/dashboard/api/llama_fleet_ids",
        "/dashboard/api/node/{port}",
        "/dashboard/api/optimization_brief",
        "/dashboard/api/pareto",
        "/dashboard/api/process_status",
        "/dashboard/api/region_locks",
        "/dashboard/api/repo_readiness",
        "/dashboard/api/snapshot",
        "/dashboard/api/task/{task_id}",
        "/dashboard/api/task/{task_id}.txt",
        "/dashboard/api/task/{task_id}/image",
        "/dashboard/api/topology",
        "/dashboard/api/topology_activity",
        "/dashboard/api/version",
        "/dashboard/events/autopilot_log",
        "/dashboard/events/inference_tap",
        "/dashboard/events/multiplex",
        "/dashboard/events/planner_tap",
        "/dashboard/events/raw_tap",
        "/dashboard/events/stream",
        "/dashboard/events/structured_tap",
        "/dashboard/events/task/{task_id}",
    ]
)


def test_dashboard_router_routes_unchanged_after_plane_split() -> None:
    actual = sorted(r.path for r in dash.router.routes)
    assert actual == EXPECTED_ROUTES


def test_dashboard_autopilot_and_live_exports_present() -> None:
    for name in (
        "apply_autopilot_control_action",
        "build_autopilot_progress_payload",
        "build_pareto_response",
        "build_gepa_status_payload",
    ):
        assert callable(getattr(dashboard_autopilot, name))
    for name in (
        "annotate_live_observability_frame",
        "build_topology_activity_payload",
        "build_topology_nodes",
        "poll_all_slots",
        "build_snapshot_frame",
    ):
        assert callable(getattr(dashboard_live, name))


def test_build_topology_nodes_empty_stub() -> None:
    stub = SimpleNamespace(
        active_stack_numa_mode=lambda: "both",
        expected_stack_services=lambda numa_mode=None: {},
        manifest_declared_substrate=lambda numa_mode=None: {},
        _load_state_services=lambda: {},
        _discover_llama_ports=lambda: {},
        _discover_llama_processes=lambda: {},
        _discover_llama_models=lambda: {},
        _clean_model_name=lambda m: m,
        _role_color=lambda r: "#64748b",
        role_aliases=lambda: {},
    )
    nodes = dashboard_live.build_topology_nodes(stub, numa_mode="both")
    assert isinstance(nodes, list)
