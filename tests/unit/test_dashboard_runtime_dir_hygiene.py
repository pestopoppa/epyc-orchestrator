"""Fresh deploy checkouts use the configured AutoPilot artifacts."""

import importlib.util
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from src.api.routes import dashboard_paths
from src.api.routes.dashboard_paths import DashboardPaths


@pytest.fixture(autouse=True)
def isolated_log_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPILOT_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("AUTOPILOT_LOG_PATH", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_TMP_DIR", str(tmp_path))
    monkeypatch.setattr(dashboard_paths, "_dashboard_tmp_dir", lambda: tmp_path)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def load_routes(name, monkeypatch):
    module_name = f"src.api.routes._deploy_test_{name}"
    spec = importlib.util.spec_from_file_location(
        module_name, Path(dashboard_paths.__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)

    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


async def test_clean_deploy_dashboard_routes(tmp_path, monkeypatch):
    deploy = tmp_path / "deploy"
    runtime = tmp_path / "runtime"
    write(deploy / "logs/autopilot.log", "")
    runtime.mkdir()
    monkeypatch.setenv("AUTOPILOT_RUNTIME_DIR", str(runtime))
    paths = DashboardPaths.default(deploy)
    monkeypatch.setattr(dashboard_paths, "PATHS", paths)
    dash = load_routes("dashboard", monkeypatch)
    panels = load_routes("dashboard_panels", monkeypatch)
    monkeypatch.setattr(dash, "_process_info_by_match", lambda _: {"running": False})
    monkeypatch.setattr(dash, "_read_autopilot_phase", lambda: {})
    monkeypatch.setattr(dash, "_autopilot_phase_health", lambda: {})
    monkeypatch.setenv("ORCHESTRATOR_PARETO_DISK_CACHE_DIR", str(tmp_path / "cache"))

    orch = runtime / "orchestration"
    write(
        orch / "autopilot_state.json",
        json.dumps(
            {
                "trial_counter": 41,
                "in_flight_trial": {
                    "trial_id": 42,
                    "started_at": time.time() - 10,
                    "action": {"type": "deep_eval", "tier": 3},
                },
            }
        ),
    )
    write(
        orch / "autopilot_journal_1.jsonl",
        json.dumps(
            {
                "trial_id": 41,
                "timestamp": "2026-12-01T10:00:00Z",
                "tier": 3,
                "action_type": "deep_eval",
                "quality": 0.8,
                "speed": 42,
                "cost": 1,
            }
        )
        + "\n",
    )
    memory = write(orch / "autopilot_short_term_memory.md", "Runtime memory")
    assert paths.autopilot_short_term_memory == memory
    log = write(runtime / "logs/autopilot.log", "Trial 42: deep_eval\nT3 progress: 5/10\n")
    db = orch / "repl_memory/strategies/strategies.db"
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE strategies (id TEXT, description TEXT, insight TEXT, "
            "source_trial_id INT, species TEXT, created_at TEXT, metadata_json TEXT, "
            "entry_type TEXT, evidence_trial_ids TEXT)"
        )
        conn.execute(
            "INSERT INTO strategies VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "runtime-strategy",
                "Runtime strategy",
                "Runtime insight",
                41,
                "numeric_swarm",
                "2026-12-01T10:00:00Z",
                "{}",
                "pattern",
                "[41]",
            ),
        )

    process = json.loads((await dash.process_status()).body)
    assert process["autopilot_state"]["trial_counter"] == 41
    assert "Trial 42: deep_eval" in process["autopilot_recent_lines"]
    pareto = json.loads((await dash.pareto()).body)
    assert pareto["state_trial_counter"] == 41
    assert pareto["archive_authority"]["journal_rows_available"] == 1
    progress = json.loads((await dash.autopilot_progress()).body)
    assert progress["trial_id"] == 42
    assert progress["log_tail_progress"] == {"completed": 5, "total": 10}
    gepa = json.loads((await dash.gepa_status()).body)
    assert "Trial 42: deep_eval" in gepa["lines"]
    assert [row["trial_id"] for row in gepa["recent_trials"]] == [41]
    graph = json.loads((await dash.insight_graph()).body)
    assert graph["source"]["strategy_store_path"] == str(db)
    assert graph["summary"]["strategy_rows"] == graph["summary"]["journal_rows"] == 1
    brief = json.loads((await dash.optimization_brief()).body)
    assert brief["checkpoint"]["trial_counter"] == 41
    assert brief["best_config"]["trial_id"] == 41
    assert brief["exploring"][0]["id"] == "runtime-strategy"
    assert panels.AUTOPILOT_STATE_PATH == orch / "autopilot_state.json"
    assert panels._latest_journal_mtime() == (orch / "autopilot_journal_1.jsonl").stat().st_mtime
    sources = {source.label: source for source in panels.panel("process_status").live_sources()}
    assert sources["autopilot_log"].mtime == log.stat().st_mtime


def test_explicit_log_overrides_empty_deploy_and_live_runtime_log(tmp_path, monkeypatch):
    deploy = tmp_path / "deploy"
    write(deploy / "logs/autopilot.log", "")
    runtime = tmp_path / "runtime"
    write(runtime / "logs/autopilot.log", "runtime")
    explicit = write(tmp_path / "selected.log", "explicit")
    monkeypatch.setenv("AUTOPILOT_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("AUTOPILOT_LOG_PATH", str(explicit))
    assert DashboardPaths.default(deploy).resolve_autopilot_log() == explicit


@pytest.mark.parametrize("invalid_runtime", [None, "missing", "a-file"])
def test_repo_local_nonempty_paths(tmp_path, monkeypatch, invalid_runtime):
    deploy = tmp_path / "deploy"
    log = write(deploy / "logs/autopilot.log", "local")
    write(tmp_path / "autopilot_authority_other.log", "other")
    write(tmp_path / "a-file", "")
    if invalid_runtime:
        monkeypatch.setenv("AUTOPILOT_RUNTIME_DIR", str(tmp_path / invalid_runtime))
    paths = DashboardPaths.default(deploy)
    assert paths.resolve_autopilot_log() == log
    assert paths.autopilot_state == deploy / "orchestration/autopilot_state.json"
    assert paths.autopilot_journal == deploy / "orchestration/autopilot_journal.jsonl"
    assert paths.strategy_store_dir == deploy / "orchestration/repl_memory/strategies"


@pytest.mark.parametrize("empty_repo_log", [False, True])
def test_log_fallback_tracks_nonempty_authority_logs(tmp_path, empty_repo_log):
    deploy = tmp_path / "deploy"
    if empty_repo_log:
        write(deploy / "logs/autopilot.log", "")
    paths = DashboardPaths.default(deploy)
    assert paths.resolve_autopilot_log() == deploy / "logs/autopilot.log"
    shared = write(tmp_path / "autopilot.log", "shared")
    assert paths.resolve_autopilot_log() == shared
    older = write(tmp_path / "autopilot_authority_old.log", "old")
    newest = write(tmp_path / "autopilot_authority_new.log", "new")
    empty = write(tmp_path / "autopilot_authority_empty.log", "")
    for path, timestamp in [(older, 10), (newest, 20), (empty, 30)]:
        os.utime(path, (timestamp, timestamp))
    assert paths.resolve_autopilot_log() == newest
