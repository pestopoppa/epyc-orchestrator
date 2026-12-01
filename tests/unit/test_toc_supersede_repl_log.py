"""Offline unit and end-to-end subprocess replay tests for TOC-SUPERSEDE-REPL-LOG.

Verifies:
1. Default-off flag discipline (False in test & prod, declared baseline in runtime_flags.spec.yaml).
2. Zero overhead, zero sink emission, and byte-identical legacy schema when OFF.
3. Real multi-turn REPL execution via ``_execute_turn`` + ``REPLEnvironment`` with flag ON
   recording per-turn tool calls, tool-output text, exact sha256, char/byte length,
   output bounding, credential redaction, registry CALL() capture, and compact boundaries.
4. End-to-end subprocess replay using ``/workspace/scripts/analysis/toc_supersede_replay.py``
   over 24 deterministic recorded REPL episodes (>= 20), verifying exact parser compatibility
   (bad_lines == 0) and exact supersession share / M2 threshold computation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.features import Features, get_features, reset_features, set_features
from src.graph import trajectory_artifact as ta
from src.graph.helpers import _execute_turn
from src.graph.state import TaskDeps, TaskState
from src.repl_environment import REPLEnvironment, task_root
from src.runtime_flag_spec import load_spec

_REPLAY_SCRIPT = Path("/workspace/scripts/analysis/toc_supersede_replay.py")


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv(ta.DIR_ENV, raising=False)
    monkeypatch.delenv(ta.MAX_SUPERSEDE_OUTPUT_CHARS_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_TOC_SUPERSEDE_REPL_LOG", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_TOC_SUPERSEDE_REPL_LOG", raising=False)
    ta._reset_for_tests()
    reset_features()
    yield
    reset_features()
    ta._reset_for_tests()


# ---------------------------------------------------------------------------
# 1. Default-off flag & runtime_flags.spec.yaml registration
# ---------------------------------------------------------------------------


def test_flag_default_off_in_test_prod_and_spec(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing.json"))
    assert Features().toc_supersede_repl_log is False
    assert get_features(production=False).toc_supersede_repl_log is False
    assert get_features(production=True).toc_supersede_repl_log is False

    spec = load_spec()
    assert "toc_supersede_repl_log" in spec.flags
    assert spec.flags["toc_supersede_repl_log"].follows_baseline is True

    monkeypatch.setenv("ORCHESTRATOR_TOC_SUPERSEDE_REPL_LOG", "1")
    assert get_features(production=False).toc_supersede_repl_log is True
    assert get_features(production=True).toc_supersede_repl_log is True


# ---------------------------------------------------------------------------
# 2. Zero overhead, zero emission, and byte-identical legacy schema when OFF
# ---------------------------------------------------------------------------


def test_flag_off_zero_overhead_and_no_sink_emission(monkeypatch, tmp_path):
    traj_dir = tmp_path / "traj"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))
    set_features(Features(toc_supersede_repl_log=False, trajectory_artifact=False))

    repl = REPLEnvironment(context="alpha beta gamma " * 20, task_id="off-task")
    assert repl._supersede_tool_log is None
    assert repl.get_exploration_log().supersede_log is None

    state = TaskState(task_id="off-task", prompt="test")
    worker = SimpleNamespace(llm_call=lambda *a, **k: 'out = peek(100)\nprint(out)\nFINAL("ok")')
    ctx = SimpleNamespace(state=state, deps=TaskDeps(repl=repl, primitives=worker))
    asyncio.run(_execute_turn(ctx, "worker_general"))
    ta.finalize(state, "ok", True)

    assert repl._supersede_tool_log is None
    assert repl.get_exploration_log().supersede_log is None
    assert not traj_dir.exists()


def test_flag_off_preserves_legacy_trajectory_schema_without_tool_text(monkeypatch, tmp_path):
    traj_dir = tmp_path / "traj"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))
    set_features(Features(trajectory_artifact=True, toc_supersede_repl_log=False))

    secret_marker = "UNIQUE_TOOL_OUTPUT_PAYLOAD_MUST_NOT_LEAK"
    repl = REPLEnvironment(context=secret_marker * 5, task_id="legacy-task")
    state = TaskState(task_id="legacy-task", prompt="test")
    worker = SimpleNamespace(llm_call=lambda *a, **k: 'print(peek(200))\nFINAL("42")')
    ctx = SimpleNamespace(state=state, deps=TaskDeps(repl=repl, primitives=worker))
    asyncio.run(_execute_turn(ctx, "worker_general"))
    ta.finalize(state, "42", True)

    events = ta.read_events(traj_dir / "legacy-task.trajectory.jsonl")
    assert [e["event"] for e in events] == ["turn", "final"]
    assert secret_marker not in json.dumps(events)
    assert repl._supersede_tool_log is None


def test_flag_on_without_dir_fails_closed(monkeypatch):
    set_features(Features(toc_supersede_repl_log=True))
    assert ta.enabled() is False
    assert ta.supersede_log_enabled() is False


# ---------------------------------------------------------------------------
# 3. Real multi-turn REPL execution with flag ON
# ---------------------------------------------------------------------------


def test_real_multiturn_repl_emits_tool_calls_output_sha256_and_lengths(monkeypatch, tmp_path):
    traj_dir = tmp_path / "traj"
    work = tmp_path / "work"
    work.mkdir()
    app_py = work / "app.py"
    util_py = work / "util.py"
    v1_body = "def compute(x):\n    # version 1 implementation details for analysis\n    return x + 1\n" * 4
    v2_body = "def compute(x):\n    # version 2 fixed implementation details for analysis\n    return x * 2\n" * 4
    util_body = "def helper(v):\n    # utility helper comment line for grep testing\n    return v + 10\n" * 4
    app_py.write_text(v1_body, encoding="utf-8")
    util_py.write_text(util_body, encoding="utf-8")

    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(work))
    set_features(Features(
        toc_supersede_repl_log=True,
        trajectory_artifact=True,
        credential_redaction=True,
    ))

    repl = REPLEnvironment(context="task context", task_id="repl-multi")
    assert repl._supersede_tool_log == []
    assert repl.get_exploration_log().supersede_log is repl._supersede_tool_log

    scripted_turns = [
        'print(peek(2000, file_path="app.py"))',
        f'print(file_write_safe("app.py", {v2_body!r}))',
        'print(peek(2000, file_path="app.py"))',
        'print(grep("def helper", file_path="util.py"))',
        'print(grep("def helper", file_path="util.py"))',
        'print(peek(2000, file_path="util.py"))\nFINAL("42")',
    ]
    turn_iter = iter(scripted_turns)
    worker = SimpleNamespace(llm_call=lambda *a, **k: next(turn_iter))
    state = TaskState(task_id="repl-multi", prompt="update compute")
    deps = TaskDeps(repl=repl, primitives=worker)

    scope_token = task_root._scope.set(task_root.TaskScope(root=str(work), edit_mode="direct"))
    try:
        for _ in scripted_turns:
            out, err, is_final, _ = asyncio.run(_execute_turn(SimpleNamespace(state=state, deps=deps), "worker_general"))
            assert err is None
            if is_final:
                ta.finalize(state, out, True)
                break
    finally:
        task_root._scope.reset(scope_token)

    events = ta.read_events(traj_dir / "repl-multi.trajectory.jsonl")
    use_events = [e for e in events if e["event"] == "repl_tool_use"]
    res_events = [e for e in events if e["event"] == "repl_tool_result"]
    assert len(use_events) == 6
    assert len(res_events) == 6

    # Check canonical mapping + exact sha256 + exact char/byte lengths
    names = [
        b["name"]
        for ev in use_events
        for b in ev["message"]["content"]
        if b["type"] == "tool_use"
    ]
    assert names == ["Read", "Edit", "Read", "Grep", "Grep", "Read"]

    for ev in res_events:
        assert ev["type"] == "user"
        assert "timestamp" in ev
        blocks = ev["message"]["content"]
        metas = ev["tool_results_meta"]
        assert len(blocks) == len(metas) == 1
        content = blocks[0]["content"]
        meta = metas[0]
        assert blocks[0]["tool_use_id"] == meta["tool_use_id"]
        assert meta["output_chars"] == len(content)
        assert meta["output_bytes"] == len(content.encode("utf-8"))
        assert meta["output_sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
        assert meta["output_truncated"] is False
        assert meta["is_error"] is False

    # Turn 1 captured v1_body, Turn 3 captured v2_body verbatim!
    assert res_events[0]["message"]["content"][0]["content"] == v1_body
    assert res_events[2]["message"]["content"][0]["content"] == v2_body


def test_output_bounding_credential_redaction_and_registry_call_capture(monkeypatch, tmp_path):
    from src.registry.tool_registry import Tool, ToolCategory, ToolRegistry

    traj_dir = tmp_path / "traj"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))
    monkeypatch.setenv(ta.MAX_SUPERSEDE_OUTPUT_CHARS_ENV, "120")
    set_features(Features(toc_supersede_repl_log=True, credential_redaction=True))

    reg = ToolRegistry()
    raw_secret = "AKIAIOSFODNN7EXAMPLE"
    big_payload = f"token={raw_secret} " + ("payload_chunk_" * 40)
    reg.register_tool(
        Tool(
            name="inspect_status",
            description="Return test payload",
            category=ToolCategory.SYSTEM,
            parameters={"target": {"type": "string"}},
            handler=lambda target="": big_payload,
        )
    )

    repl = REPLEnvironment(context="ctx", task_id="bound-task", tool_registry=reg, role="frontdoor")
    state = TaskState(task_id="bound-task", prompt="check")
    worker = SimpleNamespace(
        llm_call=lambda *a, **k: 'res = TOOL("inspect_status", target="svc")\nprint(len(res))\nFINAL("ok")'
    )
    ctx = SimpleNamespace(state=state, deps=TaskDeps(repl=repl, primitives=worker))
    asyncio.run(_execute_turn(ctx, "frontdoor"))
    ta.finalize(state, "ok", True)

    events = ta.read_events(traj_dir / "bound-task.trajectory.jsonl")
    raw_dump = json.dumps(events)
    assert raw_secret not in raw_dump
    assert "[REDACTED:aws_access_key]" in raw_dump

    res_ev = next(e for e in events if e["event"] == "repl_tool_result")
    meta = res_ev["tool_results_meta"][0]
    block = res_ev["message"]["content"][0]
    assert meta["tool"] == "inspect_status"
    assert meta["output_truncated"] is True
    assert len(block["content"]) == 120
    assert meta["output_chars"] > 120
    assert meta["output_bytes"] == meta["output_chars"]  # ASCII payload


def test_compact_boundary_marker_gated_by_flag(monkeypatch, tmp_path):
    traj_dir = tmp_path / "traj"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))

    # Flag OFF: boundary event has NO type/subtype
    set_features(Features(trajectory_artifact=True, toc_supersede_repl_log=False))
    st_off = TaskState(task_id="b-off", turns=2)
    ta.note_context_boundary(st_off, before=100, after=40, summary_tokens=20, wall_s=0.1)
    ev_off = ta.read_events(traj_dir / "b-off.trajectory.jsonl")[0]
    assert "type" not in ev_off and "subtype" not in ev_off

    # Flag ON: boundary event carries system/compact_boundary for toc_supersede_replay.py
    ta._reset_for_tests()
    set_features(Features(trajectory_artifact=True, toc_supersede_repl_log=True))
    st_on = TaskState(task_id="b-on", turns=2)
    ta.note_context_boundary(st_on, before=100, after=40, summary_tokens=20, wall_s=0.1)
    ev_on = ta.read_events(traj_dir / "b-on.trajectory.jsonl")[0]
    assert ev_on["type"] == "system" and ev_on["subtype"] == "compact_boundary"


# ---------------------------------------------------------------------------
# 4. End-to-end subprocess replay over >= 20 deterministic REPL episodes
# ---------------------------------------------------------------------------


def _run_deterministic_repl_episode(
    *,
    ep_idx: int,
    work_dir: Path,
    high_supersession: bool,
) -> Path:
    """Execute one real multi-turn REPL episode through _execute_turn and return its trajectory path."""
    ep_root = work_dir / f"ep_{ep_idx:02d}"
    ep_root.mkdir(parents=True, exist_ok=True)
    target_a = ep_root / "module_a.py"
    target_b = ep_root / "module_b.py"
    target_c = ep_root / "module_c.py"
    blob_a_v1 = f"# ep {ep_idx} v1 " + ("alpha_line_value_0123456789\n" * 45)
    blob_a_v2 = f"# ep {ep_idx} v2 " + ("beta_line_value_9876543210\n" * 45)
    blob_b = f"# ep {ep_idx} b " + ("gamma_helper_line_abcdef0123\n" * 18)
    blob_c = f"# ep {ep_idx} c " + ("delta_unique_line_456789abcd\n" * 18)
    target_a.write_text(blob_a_v1, encoding="utf-8")
    target_b.write_text(blob_b, encoding="utf-8")
    target_c.write_text(blob_c, encoding="utf-8")

    task_id = f"repl-ep-{ep_idx:02d}"
    repl = REPLEnvironment(context=f"episode {ep_idx}", task_id=task_id)
    state = TaskState(task_id=task_id, prompt=f"solve episode {ep_idx}")

    if high_supersession:
        # Round 0: Read module_a (large, superseded by round 1 Edit -> grace elapsed by round 3!)
        # Round 1: Edit module_a (superseded by round 2 Read -> grace elapsed by round 4!)
        # Round 2: Read module_a (large, superseded by round 3 Read -> grace elapsed by round 5!)
        # Round 3: Read module_a (fresh)
        # Round 4: Read module_b (grace turn 1)
        # Round 5: Read module_c + FINAL (grace turn 2)
        turns = [
            'print(peek(4000, file_path="module_a.py"))',
            f'print(file_write_safe("module_a.py", {blob_a_v2!r}))',
            'print(peek(4000, file_path="module_a.py"))',
            'print(peek(4000, file_path="module_a.py"))',
            'print(peek(4000, file_path="module_b.py"))',
            f'print(peek(4000, file_path="module_c.py"))\nFINAL("ok-{ep_idx}")',
        ]
    else:
        # Zero supersession: every turn reads a distinct path.
        turns = [
            'print(peek(4000, file_path="module_a.py"))',
            'print(peek(4000, file_path="module_b.py"))',
            f'print(peek(4000, file_path="module_c.py"))\nFINAL("ok-{ep_idx}")',
        ]

    turn_iter = iter(turns)
    worker = SimpleNamespace(llm_call=lambda *a, **k: next(turn_iter))
    deps = TaskDeps(repl=repl, primitives=worker)

    scope_token = task_root._scope.set(task_root.TaskScope(root=str(ep_root), edit_mode="direct"))
    try:
        for _ in turns:
            out, err, is_final, _ = asyncio.run(_execute_turn(SimpleNamespace(state=state, deps=deps), "worker_general"))
            assert err is None
            if is_final:
                ta.finalize(state, out, True)
                break
    finally:
        task_root._scope.reset(scope_token)
    return Path(os.environ[ta.DIR_ENV]) / f"{task_id}.trajectory.jsonl"


@pytest.mark.skipif(not _REPLAY_SCRIPT.is_file(), reason="toc_supersede_replay.py not found in workspace")
def test_end_to_end_subprocess_replay_over_24_repl_episodes(monkeypatch, tmp_path):
    traj_dir = tmp_path / "traj_24"
    work_dir = tmp_path / "work_24"
    out_dir = tmp_path / "replay_out"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))
    set_features(Features(toc_supersede_repl_log=True, trajectory_artifact=True))

    # Record 24 deterministic real REPL episodes: 18 high-supersession + 6 non-superseded
    files = []
    for i in range(24):
        files.append(_run_deterministic_repl_episode(ep_idx=i, work_dir=work_dir, high_supersession=(i < 18)))
    assert len(files) == 24 and all(p.is_file() for p in files)

    proc = subprocess.run(
        [
            sys.executable,
            str(_REPLAY_SCRIPT),
            "--cc-glob",
            str(traj_dir / "*.trajectory.jsonl"),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    per_rows = [
        json.loads(line)
        for line in (out_dir / "per_transcript.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert summary["manifest_files"] == 24
    assert len(per_rows) == 24
    assert all(r["bad_lines"] == 0 for r in per_rows)
    assert all(r["calls"] > 0 and r["rounds"] > 0 for r in per_rows)

    pooled = summary["pooled"]
    assert pooled["transcripts"] == 24
    assert pooled["transcripts_with_calls"] == 24
    assert pooled["transcripts_zero_calls"] == 0
    # 18 high-supersession episodes x 6 calls + 6 low-supersession episodes x 3 calls = 126 calls
    assert pooled["calls"] == 18 * 6 + 6 * 3
    # In each high-supersession episode: rounds 0, 1, 2 are superseded and pass the 2-round grace window!
    assert pooled["superseded_outputs"] == 18 * 3
    assert pooled["candidate_rounds"] == 18 * 3
    assert pooled["superseded_by_kind"] == {"edit": 18, "read": 36}
    assert pooled["candidate_share_of_history"] >= 0.15
    assert pooled["candidate_share_of_tool_output"] > pooled["candidate_share_of_history"]
    assert pooled["fires_m2"] is True

    # Cross-check exact share arithmetic against per_transcript.jsonl sums
    tot_cand = sum(r["cand_round_chars"] for r in per_rows)
    tot_hist = sum(r["history_chars"] for r in per_rows)
    tot_out = sum(r["out_chars"] for r in per_rows)
    assert pooled["candidate_share_of_history"] == pytest.approx(round(tot_cand / tot_hist, 6), abs=1e-6)
    assert pooled["candidate_share_of_tool_output"] == pytest.approx(round(tot_cand / tot_out, 6), abs=1e-6)

    # Also verify a zero-supersession cohort produces share == 0.0 and fires_m2 is False
    low_dir = tmp_path / "traj_low"
    low_out = tmp_path / "replay_low"
    monkeypatch.setenv(ta.DIR_ENV, str(low_dir))
    ta._reset_for_tests()
    for i in range(4):
        _run_deterministic_repl_episode(ep_idx=100 + i, work_dir=work_dir, high_supersession=False)
    proc_low = subprocess.run(
        [
            sys.executable,
            str(_REPLAY_SCRIPT),
            "--cc-glob",
            str(low_dir / "*.trajectory.jsonl"),
            "--out-dir",
            str(low_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_low.returncode == 0, proc_low.stderr
    low_summary = json.loads((low_out / "summary.json").read_text(encoding="utf-8"))
    assert low_summary["pooled"]["candidate_share_of_history"] == 0.0
    assert low_summary["pooled"]["fires_m2"] is False


def test_runtime_toggle_after_repl_init_and_shell_test_build_mapping(monkeypatch, tmp_path):
    """Enabling toc_supersede_repl_log after REPL construction attaches cleanly and maps shell/build/test."""
    import sys as _sys

    traj_dir = tmp_path / "traj_rt"
    monkeypatch.setenv(ta.DIR_ENV, str(traj_dir))

    # Construct REPL while flag is OFF
    set_features(Features(toc_supersede_repl_log=False))
    repl = REPLEnvironment(context="runtime toggle context " * 10, task_id="rt-toggle")
    assert repl._supersede_tool_log is None

    # Flip flag ON at runtime before executing a multi-call turn
    set_features(Features(toc_supersede_repl_log=True))
    state = TaskState(task_id="rt-toggle", prompt="runtime flip")
    worker = SimpleNamespace(
        llm_call=lambda *a, **k: 'a = peek(80)\nb = peek(80)\nprint(len(a), len(b))\nFINAL("ok")'
    )
    ctx = SimpleNamespace(state=state, deps=TaskDeps(repl=repl, primitives=worker))
    asyncio.run(_execute_turn(ctx, "worker_general"))
    ta.finalize(state, "ok", True)

    events = ta.read_events(traj_dir / "rt-toggle.trajectory.jsonl")
    use_ev = next(e for e in events if e["event"] == "repl_tool_use")
    res_ev = next(e for e in events if e["event"] == "repl_tool_result")
    tool_uses = [b for b in use_ev["message"]["content"] if b["type"] == "tool_use"]
    assert len(tool_uses) == 2
    assert len(res_ev["tool_results_meta"]) == 2
    assert all(m["cc_name"] == "Read" for m in res_ev["tool_results_meta"])

    # Verify shell / test / build mapping feeds toc_supersede_replay.py directly
    if _REPLAY_SCRIPT.is_file():
        _sys.path.insert(0, str(_REPLAY_SCRIPT.parent))
        import toc_supersede_replay as T  # noqa: E402

        ta._reset_for_tests()
        st = TaskState(task_id="shell-map", turns=1)
        ta.note_turn(
            st,
            role="worker",
            code='run_shell("pytest tests/x.py")',
            supersede_calls=[{
                "function": "run_shell",
                "args": {"cmd": "pytest tests/x.py"},
                "output_text": "1 failed in 0.2s\n" + ("F" * 60),
                "is_error": True,
            }],
        )
        st.turns = 2
        ta.note_turn(
            st,
            role="worker",
            code='run_shell("pytest tests/x.py")',
            supersede_calls=[{
                "function": "run_shell",
                "args": {"cmd": "pytest tests/x.py"},
                "output_text": "3 passed in 0.1s\n" + ("." * 60),
                "is_error": False,
            }],
        )
        raw_lines = (traj_dir / "shell-map.trajectory.jsonl").read_bytes().splitlines()
        segs, meta = T.parse_claude_code(raw_lines)
        assert meta["bad_lines"] == 0 and len(segs) == 1
        assert len(segs[0].calls) == 2
        assert segs[0].calls[0].kind == "test" and segs[0].calls[0].err is True
        assert segs[0].calls[1].kind == "test" and segs[0].calls[1].err is False
        assert T.supersession(segs[0]) == {0: 1}

