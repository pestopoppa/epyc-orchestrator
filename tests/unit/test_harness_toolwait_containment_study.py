"""Tests for HARNESS-TOOLWAIT-CONTAINMENT-STUDY-1 (offline replay)."""

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from src.registry.tool_registry import SideEffect, Tool, ToolCategory, ToolRegistry

_P = Path(__file__).resolve().parents[2] / "scripts/analysis/harness_toolwait_containment_study.py"
_spec = importlib.util.spec_from_file_location("htcs", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules["htcs"] = m
_spec.loader.exec_module(m)


def _reg():
    r = ToolRegistry()
    r.register_tool(
        Tool("my_reader", "d", ToolCategory.DATA, {}, side_effects=[SideEffect.READ_ONLY.value])
    )
    r.register_tool(
        Tool("my_writer", "d", ToolCategory.DATA, {}, side_effects=[SideEffect.MODIFIES_FILES.value])
    )
    return r


def C(tool, wait=0.0, **args):
    return m.ToolCall(tool, args, wait)


def test_allowlist_from_registry():
    allow = m.resolve_read_only_allowlist(_reg())
    assert "my_reader" in allow["read_only"]
    assert "my_writer" not in allow["read_only"]
    assert "read_file" in allow["read_only"]  # fallback
    assert m.classify_tool("my_writer", allow) == "mutating"
    assert m.classify_tool("zzz", allow) == "unknown"


def test_containment_whole_then_subrange_and_identical():
    allow = m.resolve_read_only_allowlist(_reg())
    calls = [C("read_file", path="a.py"), C("read_file", path="a.py", start_line=5, end_line=9)]
    assert m.containment_hits(calls, allow) == (2, 1)
    assert m.containment_hits([C("grep", pattern="x"), C("grep", pattern="x")], allow) == (2, 1)
    narrow_then_wide = [
        C("read_file", path="a", start_line=1, end_line=2),
        C("read_file", path="a"),
    ]
    assert m.containment_hits(narrow_then_wide, allow) == (2, 0)


def test_mutation_invalidates():
    allow = m.resolve_read_only_allowlist(_reg())
    calls = [C("read_file", path="a"), C("my_writer", path="a"), C("read_file", path="a")]
    assert m.containment_hits(calls, allow) == (2, 0)


def test_share_prefetch_and_mi210_math():
    eps = [
        m.Episode(
            f"e{i}",
            [C("read_file", 100, path="a"), C("grep", 100, pattern="x")],
            explicit_wall_ms=1000,
        )
        for i in range(3)
    ]
    r = m.analyze(eps, _reg(), mi210_decode_tps=90.0, spec_tokens_per_call=32)
    d = r["denominator"]
    assert d["total_episodes"] == 3 and d["episodes_with_tools"] == 3
    assert d["total_tool_calls"] == 6 and d["read_only_tool_calls"] == 6
    assert r["metrics"]["tool_wait_share_pct"] == pytest.approx(20.0)
    # 3 transitions: first has no history (miss), next two hit
    assert r["metrics"]["top3_prefetch_hit_rate_pct"] == pytest.approx(200 / 3)
    assert r["mi210_decode_bw_cost_projection"]["extra_decode_token_seconds"] == 0
    pf = {"transitions": 4, "hits": 1, "predictions_fired": 3, "wasted_prefetches": 9}
    p = m.mi210_cost_projection(pf, 90.0, 32, 10000.0)
    assert p["extra_decode_tokens"] == 288
    assert p["extra_decode_token_seconds"] == pytest.approx(3.2)
    assert p["extra_decode_pct_of_episode_wall"] == pytest.approx(32.0)


def test_unknown_counted_separately():
    ep = m.Episode("e", [C("mystery", 5), C("read_file", 5, path="a")], explicit_wall_ms=100)
    d = m.analyze([ep], _reg())["denominator"]
    assert d["unknown_tool_calls"] == 1
    assert d["read_only_tool_calls"] == 1


def test_gate_boundaries():
    g = m.gate_verdicts
    assert g(10.0, 30.0, 5, 5)["m5_containment_cache_verdict"] == "GO"
    assert g(9.99, 30.0, 5, 5)["m5_containment_cache_verdict"] == "NO_GO"
    assert g(10.0, 29.9, 5, 5)["m5_containment_cache_verdict"] == "NO_GO"
    assert g(50.0, 50.0, 5, 0)["m5_containment_cache_verdict"] == "NO_GO"
    assert g(15.0, 0.0, 5, 5)["spork_prefix_fork_verdict"] == "GO"
    assert g(14.9, 0.0, 5, 5)["spork_prefix_fork_verdict"] == "NO_GO"
    assert set(g(0.0, 0.0, 0, 0).values()) == {"STOP_INSUFFICIENT_DATA"}


def test_end_to_end_sqlite_cli(tmp_path):
    db = tmp_path / "events.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE event (id INTEGER PRIMARY KEY, ts_utc TEXT, session_id TEXT, trial_id INTEGER,"
        " category TEXT, status TEXT, detail_json TEXT)"
    )
    rows = [
        ("2026-01-01T00:00:00+00:00", "task_started", {}),
        (
            "2026-01-01T00:00:01+00:00",
            "tool_call",
            {"tool": "read_file", "args": {"path": "a"}, "latency_ms": 300},
        ),
        (
            "2026-01-01T00:00:02+00:00",
            "tool_call",
            {
                "tool": "read_file",
                "args": {"path": "a", "start_line": 1, "end_line": 5},
                "latency_ms": 300,
            },
        ),
        ("2026-01-01T00:00:04+00:00", "task_completed", {}),
    ]
    for i, (ts, cat, det) in enumerate(rows):
        con.execute(
            "INSERT INTO event VALUES (?,?,?,?,?,?,?)",
            (i, ts, "s1", None, cat, "ok", json.dumps(det)),
        )
    con.commit()
    con.close()
    out = tmp_path / "out.json"
    rc = m.main(
        [
            "--trace-db",
            str(db),
            "--progress-dir",
            str(tmp_path / "none"),
            "--tool-audit-log",
            str(tmp_path / "no-audit.jsonl"),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["denominator"]["total_episodes"] == 1
    assert r["denominator"]["total_tool_calls"] == 2
    assert r["denominator"]["total_episode_wall_ms"] == pytest.approx(4000.0)
    assert r["metrics"]["tool_wait_share_pct"] == pytest.approx(15.0)
    assert r["metrics"]["containment_hit_rate_pct"] == pytest.approx(50.0)
    assert r["gate_verdicts"]["m5_containment_cache_verdict"] == "GO"
    assert r["gate_verdicts"]["spork_prefix_fork_verdict"] == "GO"


def test_tool_audit_log_ingestion_and_yaml_registry(tmp_path):
    audit = tmp_path / "tool_call_audit.jsonl"
    audit.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {
                    "ts": 1000.0,
                    "tool": "web_fetch",
                    "text": "https://example.com/a",
                    "duration_s": 0.1,
                    "outcome": "ok",
                    "request_id": "req-1",
                },
                {
                    "ts": 1001.0,
                    "tool": "web_fetch",
                    "text": "https://example.com/a",
                    "duration_s": 0.1,
                    "outcome": "ok",
                    "request_id": "req-1",
                },
                {
                    "ts": 1002.0,
                    "tool": "run_shell",
                    "text": "echo hi",
                    "duration_s": 0.05,
                    "outcome": "ok",
                    "request_id": "req-1",
                },
                # Uncorrelated row (request_id=None) must be skipped from episode replay
                {
                    "ts": 1003.0,
                    "tool": "fetch_docs",
                    "text": "https://example.com/docs",
                    "duration_s": 0.01,
                    "outcome": "ok",
                    "request_id": None,
                },
            ]
        )
        + "\n"
    )
    out = tmp_path / "audit_out.json"
    rc = m.main(
        [
            "--trace-db",
            str(tmp_path / "missing.sqlite"),
            "--progress-dir",
            str(tmp_path / "none"),
            "--tool-audit-log",
            str(audit),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["denominator"]["total_episodes"] == 1
    assert r["denominator"]["total_tool_calls"] == 3
    assert r["denominator"]["read_only_tool_calls"] == 2
    assert r["denominator"]["mutating_tool_calls"] == 1
    assert r["denominator"]["unknown_tool_calls"] == 0
    assert r["metrics"]["containment_hit_rate_pct"] == pytest.approx(50.0)
    # Default allowlist loads orchestration/tool_registry.yaml tools
    allow = m.resolve_read_only_allowlist()
    assert len(allow["registered"]) > 0
    assert "web_fetch" in allow["read_only"]
