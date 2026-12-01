"""UTM-B1-MCP-SESSION: per-session MCP launcher binds ORCHESTRATOR_MCP_SESSION_ID."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastmcp import Client, FastMCP

from src.features import reset_features
from src.trace import navigation
from src.trace.mcp_session_launcher import (
    BOUND_SESSION_ENV,
    TRACE_SESSION_ENV,
    SessionBindingError,
    build_session_mcp_config,
    build_session_mcp_launch_spec,
    launch_session_mcp,
    main,
    resolve_session_id,
    validate_session_id,
)
from src.trace.mcp_tools import register_trace_navigation_tools
from src.trace.store import Event, ensure_schema, upsert_events

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "none.json"))
    monkeypatch.delenv(TRACE_SESSION_ENV, raising=False)
    monkeypatch.delenv(BOUND_SESSION_ENV, raising=False)
    reset_features()
    yield
    reset_features()


def test_explicit_session_id_wins_over_everything(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("from-file")
    got = resolve_session_id(
        session_id=" explicit-1 ", session_file=f, env={TRACE_SESSION_ENV: "from-env"}
    )
    assert got == "explicit-1"


def test_session_file(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("file-sess\n")
    assert resolve_session_id(session_file=f, env={}) == "file-sess"


def test_session_file_missing_or_empty_fails(tmp_path):
    with pytest.raises(SessionBindingError):
        resolve_session_id(session_file=tmp_path / "absent", env={})
    empty = tmp_path / "e.txt"
    empty.write_text("  \n")
    with pytest.raises(SessionBindingError):
        resolve_session_id(session_file=empty, env={})


def test_trace_env_fallback():
    assert resolve_session_id(env={TRACE_SESSION_ENV: "env-sess"}) == "env-sess"


def test_new_session_writes_file(tmp_path):
    f = tmp_path / "sub" / "sid.txt"
    sid = resolve_session_id(new_session=True, write_session_file=f, env={})
    assert f.read_text().strip() == sid
    assert validate_session_id(sid) == sid
    assert resolve_session_id(new_session=True, env={}) != sid


def test_no_implicit_generation():
    with pytest.raises(SessionBindingError, match="no session bound"):
        resolve_session_id(env={})


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "\t",
        "a/b",
        "..",
        "a..b",
        "a\\b",
        "a\nb",
        "a\x00b",
        "-lead",
        "sp ace",
        "x" * 200,
        None,
        5,
    ],
)
def test_malformed_ids_rejected(bad):
    with pytest.raises(SessionBindingError):
        validate_session_id(bad)
    if isinstance(bad, str):
        with pytest.raises(SessionBindingError):
            resolve_session_id(session_id=bad, env={})
        with pytest.raises(SessionBindingError):
            build_session_mcp_config(bad)


def test_empty_trace_env_fails_closed():
    with pytest.raises(SessionBindingError):
        resolve_session_id(env={TRACE_SESSION_ENV: "  "})


def test_config_is_mcp_json_compatible(tmp_path):
    cfg = build_session_mcp_config(
        "s1", server_name="srv", trace_db_path=tmp_path / "t.db", python_executable="/py"
    )
    entry = cfg["srv"]
    assert entry["command"] == "/py"
    assert entry["args"] == ["-m", "src.mcp_server"]
    assert entry["env"][BOUND_SESSION_ENV] == "s1"
    assert entry["env"]["ORCHESTRATOR_TRACE_DB_PATH"] == str(tmp_path / "t.db")
    json.dumps(cfg)
    default = build_session_mcp_config("s1")["orchestrator"]
    assert default["command"] == sys.executable
    assert "ORCHESTRATOR_TRACE_DB_PATH" not in default["env"]


def test_launch_spec_overrides_inherited_binding():
    spec = build_session_mcp_launch_spec("mine", base_env={BOUND_SESSION_ENV: "other", "X": "1"})
    assert spec["env"][BOUND_SESSION_ENV] == "mine"
    assert spec["env"]["X"] == "1"
    assert spec["argv"] == [sys.executable, "-m", "src.mcp_server"]


def test_dry_run_does_not_spawn(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("spawned")

    monkeypatch.setattr(subprocess, "call", boom)
    out = launch_session_mcp("s1", dry_run=True)
    assert out["env"][BOUND_SESSION_ENV] == "s1"
    assert out["mcpServers"]["orchestrator"]["env"][BOUND_SESSION_ENV] == "s1"


def test_launch_runs_spec(monkeypatch):
    seen = {}

    def fake(argv, env, cwd):
        seen.update(argv=argv, env=env, cwd=cwd)
        return 7

    monkeypatch.setattr(subprocess, "call", fake)
    assert launch_session_mcp("s1") == 7
    assert seen["env"][BOUND_SESSION_ENV] == "s1"
    assert seen["cwd"] == str(REPO)


def test_cli_dry_run_json(capsys):
    assert main(["--session-id", "cli-1", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["env"][BOUND_SESSION_ENV] == "cli-1"


def test_cli_unbound_refusal_nonzero(capsys):
    assert main(["--dry-run"]) == 2
    assert "refusing to launch" in capsys.readouterr().err
    assert main(["--session-id", "  ", "--dry-run"]) == 2


def test_cli_new_session_writes_file(tmp_path, capsys):
    f = tmp_path / "sid"
    assert main(["--new-session", "--write-session-file", str(f), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["session_id"] == f.read_text().strip()


def test_wrapper_script_subprocess(tmp_path):
    base = {"PATH": "/usr/bin:/bin"}
    ok = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/mcp/launch_session_mcp.py"),
            "--session-id",
            "w1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=base,
        cwd=tmp_path,
    )
    assert ok.returncode == 0 and json.loads(ok.stdout)["session_id"] == "w1"
    bad = subprocess.run(
        [sys.executable, str(REPO / "scripts/mcp/launch_session_mcp.py"), "--dry-run"],
        capture_output=True,
        text=True,
        env=base,
        cwd=tmp_path,
    )
    assert bad.returncode != 0


# ---- end-to-end with ms.* tools --------------------------------------------------------------


def _nav(tmp_path):
    db = tmp_path / "synthetic.sqlite"
    conn = ensure_schema(db)
    try:
        upsert_events(
            conn,
            [
                Event(
                    ts_utc=f"2026-10-07T00:00:{i:02d}+00:00",
                    source="synthetic",
                    source_path="s.jsonl",
                    source_line=i,
                    session_id=sess,
                    category="observe",
                    summary=text,
                    detail_json=json.dumps({}),
                )
                for i, (sess, text) in enumerate(
                    [("sess-a", "needle alpha"), ("sess-b", "needle secret beta")], start=1
                )
            ],
        )
    finally:
        conn.close()
    return SimpleNamespace(
        search_records=lambda text, **f: navigation.search_records(text, db_path=db, **f),
        get_records=lambda ids: navigation.get_records(ids, db_path=db),
    )


def _call(server, tool, args):
    async def go():
        async with Client(server) as c:
            return json.loads((await c.call_tool(tool, args)).content[0].text)

    return asyncio.run(go())


def test_ms_tools_succeed_under_launcher_env_and_reject_cross_session(tmp_path, monkeypatch):
    spec = build_session_mcp_launch_spec("sess-a", base_env={})
    monkeypatch.setenv(BOUND_SESSION_ENV, spec["env"][BOUND_SESSION_ENV])
    server = FastMCP("e2e")
    register_trace_navigation_tools(server, navigation=_nav(tmp_path))  # env-bound, no override
    out = _call(server, "ms.search", {"text": "needle"})
    assert "error" not in out
    assert {r["session_id"] for r in out["records"]} == {"sess-a"}
    bad = _call(server, "ms.search", {"text": "needle", "session_id": "sess-b"})
    assert bad["records"] == [] and "does not match" in bad["error"]
    assert "secret" not in json.dumps(bad)


def test_ms_tools_unbound_without_launcher_env(tmp_path):
    server = FastMCP("unbound")
    register_trace_navigation_tools(server, navigation=_nav(tmp_path))
    out = _call(server, "ms.search", {"text": "needle"})
    assert "no server-bound session" in out["error"]
