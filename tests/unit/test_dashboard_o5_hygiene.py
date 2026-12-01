"""Unit tests for LOOP-73 / O5: dashboard request-path cost and silent-empty panels.

Covers:
  - A1-04: single-pass port discovery / progress JSONL scan per snapshot,
           per-worker coalesced snapshot frame cache, contention matrix mtime cache.
  - A1-08: stat-keyed memoization of autopilot journal shards (mutation-safe,
           invalidates on append) and asyncio.to_thread offloading.
  - A1-13: degraded() rate-limited WARNING logging + _freshness.errors surfacing
           for strategy_store, autopilot_log, and gepa_worker_count failures.
  - A1-11: repo-readiness progress glob across month subdirs + _dashboard_tmp_dir().
  - A1-21: AutoPilot-descendant-scoped spawn_main worker count + explicit None on
           probe failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.api.routes import dashboard, dashboard_freshness, dashboard_tap
from src.scheduling import contention


# ---------------------------------------------------------------------------
# A1-04: Snapshot cost, single-pass scans, coalescing, contention cache
# ---------------------------------------------------------------------------


def test_a1_04_snapshot_calls_port_discovery_and_progress_scans_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = {"discover": 0, "decisions": 0, "tasks": 0}

    def fake_discover() -> dict[int, str]:
        counts["discover"] += 1
        return {8080: "frontdoor"}

    def fake_decisions(_path: Path, **_kw: Any):
        counts["decisions"] += 1
        return ([], {}, {})

    def fake_tasks(_path: Path, **_kw: Any):
        counts["tasks"] += 1
        return ([], [{"final_role": "frontdoor", "duration_s": 1.2, "tps": 42.0}])

    async def fake_poll_all_slots(*, ports: list[int] | None = None):
        assert ports == [8080]
        return ({8080: [{"id": 0, "is_processing": False}]}, {"ports": 1, "answered": 1, "timed_out": 0})

    monkeypatch.setattr(dashboard, "_discover_llama_ports", fake_discover)
    monkeypatch.setattr(dashboard, "_scan_recent_decisions", fake_decisions)
    monkeypatch.setattr(dashboard, "_scan_orchestrator_tasks", fake_tasks)
    monkeypatch.setattr(dashboard, "_poll_all_slots", fake_poll_all_slots)
    monkeypatch.setattr(
        dashboard,
        "_region_locks_payload",
        lambda _mode: {"occupancy": {"entries": []}, "global_lock": {"holder_pids": []}, "by_role": {}},
    )
    monkeypatch.setattr(dashboard, "_structured_tap_requests_for_dashboard", lambda **_kw: [])
    monkeypatch.setattr(dashboard, "_topology_nodes_cached", lambda _mode: [])
    monkeypatch.setattr(dashboard, "_todays_progress_log", lambda: tmp_path / "progress.jsonl")
    monkeypatch.setattr(dashboard, "_count_log_events", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        dashboard,
        "active_stack_numa_mode_resolution",
        lambda: {"mode": "full", "source": "test"},
    )

    frame = asyncio.run(dashboard._snapshot_frame())
    assert counts == {"discover": 1, "decisions": 1, "tasks": 1}
    assert "topology_activity" in frame
    assert frame["live_busy_by_role"] == {"frontdoor": 0}


def test_a1_04_shared_snapshot_frame_coalesces_within_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builds = 0

    async def fake_build() -> dict[str, Any]:
        nonlocal builds
        builds += 1
        return {"build": builds}

    monkeypatch.setattr(dashboard, "_build_tracked_snapshot_frame", fake_build)
    monkeypatch.setitem(dashboard._SNAPSHOT_FRAME_CACHE, "monotonic", 0.0)
    monkeypatch.setitem(dashboard._SNAPSHOT_FRAME_CACHE, "frame", None)

    async def run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        f1 = await dashboard._shared_snapshot_frame(max_age_s=0.5, now_mono=10.0)
        f2 = await dashboard._shared_snapshot_frame(max_age_s=0.5, now_mono=10.2)
        f3 = await dashboard._shared_snapshot_frame(max_age_s=0.5, now_mono=10.6)
        return f1, f2, f3

    f1, f2, f3 = asyncio.run(run())
    assert f1 == {"build": 1}
    assert f2 == {"build": 1}
    assert f3 == {"build": 2}
    assert builds == 2


def test_a1_04_load_contention_matrix_caches_on_stat_and_reloads_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    matrix_path = tmp_path / "contention_matrix.yaml"
    matrix_path.write_text(
        "version: 1\nmeasured_at: '2026-12-01'\nhost: test\ntopology_hash: abc\npairs: []\n",
        encoding="utf-8",
    )

    parse_calls = 0
    real_load = yaml.load

    def counting_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(yaml, "load", counting_load)
    with contention._MATRIX_CACHE_LOCK:
        contention._MATRIX_CACHE.clear()

    m1 = contention.load_contention_matrix(matrix_path)
    m2 = contention.load_contention_matrix(matrix_path)
    assert m1 is m2
    assert parse_calls == 1

    # Modify file (size + mtime change) -> must reload.
    matrix_path.write_text(
        "version: 2\nmeasured_at: '2026-12-01'\nhost: test-updated\ntopology_hash: def\npairs: []\n",
        encoding="utf-8",
    )
    st = matrix_path.stat()
    os.utime(matrix_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))

    m3 = contention.load_contention_matrix(matrix_path)
    assert m3.version == 2
    assert m3.host == "test-updated"
    assert parse_calls == 2


# ---------------------------------------------------------------------------
# A1-08: Autopilot journal shard memoization + to_thread offloading
# ---------------------------------------------------------------------------


def test_a1_08_autopilot_journal_rows_memoized_by_stat_and_invalidates_on_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = tmp_path / "autopilot_journal.jsonl"
    journal.write_text(
        json.dumps({"trial_id": 1, "quality": 0.5}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dashboard, "_AUTOPILOT_JOURNAL_PATH", journal)
    with dashboard._AUTOPILOT_JOURNAL_CACHE_LOCK:
        dashboard._AUTOPILOT_JOURNAL_CACHE.clear()

    loads_calls = 0
    real_loads = dashboard.json.loads

    def counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        loads_calls += 1
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(dashboard.json, "loads", counting_loads)

    rows1 = dashboard._read_autopilot_journal_rows()
    assert rows1 == [{"trial_id": 1, "quality": 0.5}]
    assert loads_calls == 1

    # Caller mutation must not poison cached rows.
    rows1[0]["quality"] = 999.0

    rows2 = dashboard._read_autopilot_journal_rows()
    assert rows2 == [{"trial_id": 1, "quality": 0.5}]
    assert loads_calls == 1  # cache hit, no re-parse

    # Appending one line invalidates the stat key and triggers a re-read.
    with open(journal, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"trial_id": 2, "quality": 0.7}) + "\n")

    rows3 = dashboard._read_autopilot_journal_rows()
    assert rows3 == [
        {"trial_id": 1, "quality": 0.5},
        {"trial_id": 2, "quality": 0.7},
    ]
    assert loads_calls == 3  # 1 from first read + 2 from fresh 2-line read


def test_a1_08_autopilot_panels_offload_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    to_thread_targets: list[str] = []
    real_to_thread = asyncio.to_thread

    async def tracking_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        to_thread_targets.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    def fake_progress() -> dict[str, Any]:
        return {"in_flight": False}

    def fake_gepa() -> dict[str, Any]:
        return {"active": False}

    def fake_proc() -> dict[str, Any]:
        return {"gepa_worker_count": 0}

    monkeypatch.setattr(dashboard.asyncio, "to_thread", tracking_to_thread)
    monkeypatch.setattr(dashboard, "_insight_graph_payload", lambda **_kw: {"available": False})
    monkeypatch.setattr(dashboard, "_autopilot_state_generation", lambda: "gen-1")
    monkeypatch.setattr(dashboard, "_autopilot_progress_payload", fake_progress)
    monkeypatch.setattr(dashboard, "_gepa_status_payload", fake_gepa)
    monkeypatch.setattr(dashboard, "_process_status_payload", fake_proc)

    async def run() -> None:
        await dashboard.insight_graph()
        await dashboard.autopilot_progress()
        await dashboard.gepa_status()
        await dashboard.process_status()

    asyncio.run(run())
    assert "fake_progress" in to_thread_targets
    assert "fake_gepa" in to_thread_targets
    assert "fake_proc" in to_thread_targets
    assert len(to_thread_targets) == 4


# ---------------------------------------------------------------------------
# A1-13: Degraded error surfacing (no silent-empty panels)
# ---------------------------------------------------------------------------


def test_a1_13_degraded_logs_once_and_populates_freshness_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dashboard_freshness.reset_degraded_log_cache()
    payload: dict[str, Any] = {"_freshness": {"staleness_class": "fresh", "reason": ""}}

    with caplog.at_level(logging.WARNING, logger="src.api.routes.dashboard"):
        dashboard_freshness.degraded(payload, "strategy_store", sqlite3.OperationalError("no such column"))
        dashboard_freshness.degraded(payload, "strategy_store", sqlite3.OperationalError("no such column"))

    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "strategy_store" in warnings[0].getMessage()
    errors = payload["_freshness"]["errors"]
    assert errors == [{"source": "strategy_store", "error": "OperationalError: no such column"}]
    assert "strategy_store" in payload["_freshness"]["reason"]


def test_a1_13_strategy_store_failure_surfaces_in_insight_graph_freshness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dashboard_freshness.reset_degraded_log_cache()
    store_dir = tmp_path / "strategy_store"
    store_dir.mkdir()
    # Create a SQLite DB with a broken schema (missing strategies table).
    conn = sqlite3.connect(store_dir / "strategies.db")
    conn.execute("CREATE TABLE unrelated (id INTEGER)")
    conn.commit()
    conn.close()

    monkeypatch.setattr(dashboard, "_STRATEGY_STORE_PATH", store_dir)
    monkeypatch.setattr(dashboard, "_PLANNER_HINT_SEEDS_PATH", tmp_path / "missing_seeds.yaml")
    monkeypatch.setattr(dashboard, "_AUTOPILOT_JOURNAL_PATH", tmp_path / "missing_journal.jsonl")

    with caplog.at_level(logging.WARNING, logger="src.api.routes.dashboard"):
        resp = asyncio.run(dashboard.insight_graph())

    body = json.loads(resp.body)
    errors = body.get("_freshness", {}).get("errors", [])
    assert any(err.get("source") == "strategy_store" for err in errors)
    assert any(
        rec.levelno == logging.WARNING and "strategy_store" in rec.getMessage()
        for rec in caplog.records
    )


def test_a1_13_gepa_log_read_failure_surfaces_degraded_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dashboard_freshness.reset_degraded_log_cache()
    # Point AUTOPILOT_LOG to a directory so .exists() is True but open() fails.
    bad_log = tmp_path / "autopilot_log_dir"
    bad_log.mkdir()
    monkeypatch.setattr(dashboard, "AUTOPILOT_LOG", bad_log)

    with caplog.at_level(logging.WARNING, logger="src.api.routes.dashboard"):
        resp = asyncio.run(dashboard.gepa_status())

    body = json.loads(resp.body)
    errors = body.get("_freshness", {}).get("errors", [])
    assert any(err.get("source") == "autopilot_log" for err in errors)
    assert any(
        rec.levelno == logging.WARNING and "autopilot_log" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# A1-11: Repo-readiness progress glob + single tmp_dir source of truth
# ---------------------------------------------------------------------------


def test_a1_11_repo_readiness_picks_newest_dated_report_across_month_dirs(
    tmp_path: Path,
) -> None:
    progress_root = tmp_path / "progress"
    jun = progress_root / "2026-06" / "repo-readiness-remediation-2026-06-20.md"
    jul = progress_root / "2026-07" / "repo-readiness-remediation-2026-07-06.md"
    aug = progress_root / "2026-08" / "repo-readiness-remediation-2026-08-25.md"
    for p in (jun, jul, aug):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# report\n", encoding="utf-8")

    # Even if the older June file has a newer mtime, the newest dated report wins.
    st = aug.stat()
    os.utime(jun, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    summary = dashboard._repo_readiness_summary(
        data_dir=tmp_path / "missing-data",
        progress_dir=progress_root,
    )
    assert summary["markdown_path"] == str(aug)


def test_a1_11_dashboard_tmp_dir_honours_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORCHESTRATOR_TMP_DIR", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path))
    assert dashboard_tap._dashboard_tmp_dir() == tmp_path


# ---------------------------------------------------------------------------
# A1-21: Scoped GEPA worker counting + explicit None on probe failure
# ---------------------------------------------------------------------------


def test_a1_21_count_descendant_spawn_workers_ignores_unrelated_processes() -> None:
    table = [
        (100, 1, "python3 scripts/autopilot/autopilot.py start"),
        (101, 100, "python3 -c from multiprocessing.spawn import spawn_main; spawn_main()"),
        (102, 101, "python3 -c from multiprocessing.spawn import spawn_main; spawn_main()"),
        (103, 100, "python3 helper_not_spawn.py"),
        # Unrelated processes on the shared host must NOT be counted:
        (200, 1, "pytest -n 4"),
        (201, 200, "python3 -c from multiprocessing.spawn import spawn_main; spawn_main()"),
        (301, 1, "python3 -c from multiprocessing.spawn import spawn_main; spawn_main()"),
    ]
    assert dashboard._count_descendant_spawn_workers(100, process_table=table) == 2
    assert dashboard._count_descendant_spawn_workers(None, process_table=table) == 0


def test_a1_21_count_descendant_spawn_workers_returns_none_on_probe_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dashboard_freshness.reset_degraded_log_cache()

    def boom() -> list[tuple[int, int, str]]:
        raise OSError("ps failed")

    monkeypatch.setattr(dashboard, "_read_process_table", boom)
    monkeypatch.setattr(
        dashboard,
        "_process_info_by_match",
        lambda _needle: {"running": True, "pid": 4242},
    )
    monkeypatch.setattr(dashboard, "AUTOPILOT_LOG", tmp_path / "missing_autopilot.log")
    monkeypatch.setattr(dashboard, "AUTOPILOT_PHASE_PATH", tmp_path / "missing_phase.json")
    monkeypatch.setattr(dashboard, "_PLANNER_TAP_PATH", tmp_path / "missing_planner_tap.log")

    with caplog.at_level(logging.WARNING, logger="src.api.routes.dashboard"):
        resp = asyncio.run(dashboard.process_status())

    body = json.loads(resp.body)
    assert body["gepa_worker_count"] is None
    errors = body.get("_freshness", {}).get("errors", [])
    assert any(err.get("source") == "gepa_worker_count" for err in errors)
