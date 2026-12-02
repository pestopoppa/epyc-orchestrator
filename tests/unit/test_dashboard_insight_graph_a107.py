"""Golden JSON & IO-free tests for dashboard_insight_graph & dashboard_paths (LOOP-83 / A1-07)."""

from __future__ import annotations

import json
from pathlib import Path

import src.api.routes.dashboard as dash
from src.api.routes.dashboard_insight_graph import build_insight_graph
from src.api.routes.dashboard_paths import PATHS, DashboardPaths


def test_dashboard_paths_default_layout(tmp_path: Path) -> None:
    p = DashboardPaths.default(tmp_path)
    assert p.autopilot_journal == tmp_path / "orchestration" / "autopilot_journal.jsonl"
    assert p.autopilot_state == tmp_path / "orchestration" / "autopilot_state.json"
    assert p.strategy_store_dir == tmp_path / "orchestration" / "repl_memory" / "strategies"
    assert p.logs_dir == tmp_path / "logs"
    assert PATHS.autopilot_journal.name == "autopilot_journal.jsonl"


def test_build_insight_graph_pure_golden_deterministic() -> None:
    journal_rows = [
        {
            "trial_id": 1,
            "tier": 1,
            "action_type": "numeric_trial",
            "species": "numeric_swarm",
            "status": "completed",
            "frontier": True,
            "quality": 0.85,
            "speed": 42.0,
            "timestamp": "2026-12-01T10:00:00Z",
        },
        {
            "trial_id": 2,
            "tier": 1,
            "action_type": "prompt_mutation",
            "species": "prompt_forge",
            "status": "completed",
            "frontier": False,
            "quality": 0.80,
            "speed": 41.0,
            "timestamp": "2026-12-01T10:05:00Z",
        },
    ]
    strategy_rows = [
        {
            "id": "strat-1",
            "species": "numeric_swarm",
            "action_type": "numeric_trial",
            "insight": "raise keep_ratio",
            "description": "keep_ratio=0.75 improved quality",
            "outcome": "promoted",
            "trial_id": 1,
            "source_trial": 1,
        }
    ]
    a = build_insight_graph(
        journal_rows,
        strategy_rows,
        [],
        focus=None,
        depth=2,
        limit=80,
        journal_meta={"journal_run_start_index": 0, "journal_run_start_trial_id": 1},
        source_paths={"journal_path": "j.jsonl", "strategy_store_path": "s.db", "planner_hint_seed_path": "h.yaml"},
    )
    b = build_insight_graph(
        journal_rows,
        strategy_rows,
        [],
        focus=None,
        depth=2,
        limit=80,
        journal_meta={"journal_run_start_index": 0, "journal_run_start_trial_id": 1},
        source_paths={"journal_path": "j.jsonl", "strategy_store_path": "s.db", "planner_hint_seed_path": "h.yaml"},
    )
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["available"] is True
    assert a["read_only"] is True
    assert a["source"]["graph_source"] == "strategy_store"
    assert a["summary"]["journal_rows"] == 2
    assert a["summary"]["strategy_rows"] == 1
    assert a["summary"]["node_count"] == len(a["nodes"]) > 0
    assert a["summary"]["edge_count"] == len(a["edges"])


def test_dashboard_insight_graph_payload_delegates_to_pure_builder(monkeypatch) -> None:
    monkeypatch.setattr(dash, "_read_autopilot_journal_rows", lambda: [])
    monkeypatch.setattr(dash, "_read_strategy_store_rows", lambda **kw: [])
    monkeypatch.setattr(dash, "_read_planner_hint_seed_rows", lambda **kw: [])
    payload = dash._insight_graph_payload(focus=None, depth=1, limit=40)
    assert payload["available"] is False
    assert payload["source"]["graph_source"] == "empty"
    assert payload["nodes"] == []
    assert payload["edges"] == []
