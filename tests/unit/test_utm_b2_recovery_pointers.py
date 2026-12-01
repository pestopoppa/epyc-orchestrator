"""Offline unit tests for UTM-B2-RECOVERY-POINTERS (intake-2729).

Verifies:
1. Tool-result clearing and spill placeholders emit concrete byte-addressed
   ``peek(file_path="...", offset=..., length=...)`` recovery pointers into the
   verbatim log whose byte spans slice back the exact original bytes (ASCII and
   multi-byte UTF-8 + CRLF) and execute identically in ``REPLEnvironment._peek``.
2. Compaction text (normal session compaction, session-log prompt block, and
   context-arm boundary renders) carries verbatim recovery pointers and names
   ``grep_history`` ONLY when ``grep_history`` is actually registered on the
   active REPL/tool surface (and never on control arms or when unregistered).
3. Flags-off and legacy-without-verbatim outputs are 100% byte-identical,
   verified against pre-change SHA-256 golden digests.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.features import Features, reset_features, set_features
from src.graph import context_arm_ab as ab
from src.graph.compaction import _maybe_compact_context
from src.graph.file_artifacts import _spill_if_truncated
from src.graph.helpers import _clear_stale_tool_outputs
from src.graph.session_summary import (
    _init_session_log,
    _record_session_turn,
    _session_log_prompt_block,
)
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.registry.tool_registry import ToolCategory, ToolPermissions, ToolRegistry
from src.repl_environment import REPLEnvironment, history_search

_BYTE_PEEK_RE = re.compile(r'peek\(file_path="([^"]+)", offset=(\d+), length=(\d+)\)')

# Pre-change golden SHA-256 digests captured before UTM-B2-RECOVERY-POINTERS edits.
_PRECHANGE_GOLDEN_SHA256 = {
    "clear_all_off": "11e063caabb99f3b5e94df34b5b5de9be3d21e8c9774eebdc08830c33d46df15",
    "clear_legacy_no_verbatim": "a348d594fc4539a4905d1e0d9f7ae9639c612339ad5c025210be5002d02b24e3",
    "compact_legacy_no_verbatim": "bba05322b5e6f8421871ca10a93499184044c53ddab9056e537b36ad6e3b3ec3",
    "compact_off": "c591c44ac7a6e0f19c23426677be478b7ac51a78d837b9c304dd0cbea4e2745f",
    "session_block_legacy_no_verbatim": "2528817482a753887084bfa704d2212c8ef0d8eed69e13a0783523be0034e447",
    "spill_legacy_no_verbatim": "b6e1ab901b2ed749593e8c2263787111d2cc80d276ba597814e68ffd696ce754",
    "spill_off": "d29dfcd0c161ac1049f4c063aa8c238a0b49f33b12e6b241d45f440bbee7e0b2",
    "ab_persistence_floor_nav_off": "f09254e8c05f1285477315296cf1c99400b2560d097b27261a2ddf16a9f59e99",
    "ab_pointer_only_nav_off": "24f724864518c80f946ab14a346f8d7accf906793fb94f31fca1a00100565d82",
    "ab_prune_pointer_nav_off": "d982d837701453e853be746e970e659ae785c89dad24d59dcbf0018d6ee0903f",
    "ab_summary_only_nav_off": "f8c97688bfdcbe10ad557c60d90896dd3220159a8c2abcce9314c9bb7ad0fc48",
    "ab_summary_pointer_nav_off": "9ef25ef20aa75f7908834b2af5b8446dbcdc374bd1712545946e108f90b6be2b",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tool_block(body: str) -> str:
    return f"<<<TOOL_OUTPUT>>>{body}<<<END_TOOL_OUTPUT>>>"


def _make_repl_and_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_id: str = "utm_b2_owner",
    with_registry: bool = True,
) -> tuple[REPLEnvironment, TaskState]:
    monkeypatch.setattr(
        "src.repl_environment.session_artifacts.session_artifact_root",
        lambda: tmp_path / "artifacts",
    )
    registry = None
    if with_registry:
        registry = ToolRegistry()
        registry._permissions["worker_general"] = ToolPermissions(
            allowed_categories=[ToolCategory.DATA, ToolCategory.FILE],
        )
    repl = REPLEnvironment(context="test-ctx", task_id=task_id, tool_registry=registry)
    repl._session_artifact_dir.mkdir(parents=True, exist_ok=True)
    state = TaskState(task_id=task_id, context="x" * 20000)
    _init_session_log(state, repl=repl)
    return repl, state


# ---------------------------------------------------------------------------
# 1. Tool-result clearing & spill byte-offset recovery pointers
# ---------------------------------------------------------------------------


def test_cleared_tool_output_carries_exact_verbatim_byte_peek_pointer_ascii_and_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            tool_result_clearing=True,
        )
    )
    try:
        repl, state = _make_repl_and_state(tmp_path, monkeypatch)

        # Turn 1 injects multi-byte UTF-8 so char_offset != byte_offset for Turn 2!
        state.turns = 1
        _record_session_turn(
            state,
            role="worker",
            code='print("αβγ💡")',
            output="warmup café 日本語 🚀\r\n",
            error=None,
        )

        # Turn 2 contains 4 tool output blocks (ASCII + multi-byte UTF-8 + CRLF).
        b0 = _tool_block("ascii-payload-0001 line1\nline2")
        b1 = _tool_block("utf8-payload: café 日本語 💡\r\nend-b1")
        b2 = _tool_block("keep-recent-2")
        b3 = _tool_block("keep-recent-3")
        sep = "\n—sep💡—\n"
        turn2_output = b0 + sep + b1 + sep + b2 + sep + b3

        state.turns = 2
        _record_session_turn(
            state,
            role="worker",
            code="run_tools()",
            output=turn2_output,
            error=None,
        )
        state.last_output = turn2_output

        recorded_turn2 = state.history_turns[-1]
        assert recorded_turn2["output_byte_offset"] > recorded_turn2["output_char_offset"]

        freed = _clear_stale_tool_outputs(state, keep_recent=2, repl=repl)
        assert freed > 0

        # Recent 2 blocks survive verbatim; old 2 blocks are cleared with peek pointers.
        assert b2 in state.last_output
        assert b3 in state.last_output
        assert "ascii-payload-0001" not in state.last_output
        assert "utf8-payload" not in state.last_output

        pointers = _BYTE_PEEK_RE.findall(state.last_output)
        assert len(pointers) == 2

        verbatim_path = state.history_log_path
        raw_bytes = Path(verbatim_path).read_bytes()

        # First cleared block begins at char 0 of turn 2 output -> matches recorded output_byte_offset!
        p0_path, p0_off_s, p0_len_s = pointers[0]
        p0_off, p0_len = int(p0_off_s), int(p0_len_s)
        assert p0_path == verbatim_path
        assert p0_off == recorded_turn2["output_byte_offset"]
        assert p0_len == len(b0.encode("utf-8"))
        assert raw_bytes[p0_off : p0_off + p0_len] == b0.encode("utf-8")
        assert repl._peek(file_path=p0_path, offset=p0_off, length=p0_len) == b0

        # Second cleared block accounts for multi-byte UTF-8 separator and b0 bytes!
        p1_path, p1_off_s, p1_len_s = pointers[1]
        p1_off, p1_len = int(p1_off_s), int(p1_len_s)
        expected_p1_off = recorded_turn2["output_byte_offset"] + len((b0 + sep).encode("utf-8"))
        assert p1_path == verbatim_path
        assert p1_off == expected_p1_off
        assert p1_len == len(b1.encode("utf-8"))
        assert p1_len > len(b1)  # multi-byte UTF-8 byte length strictly exceeds char length
        assert raw_bytes[p1_off : p1_off + p1_len] == b1.encode("utf-8")
        assert repl._peek(file_path=p1_path, offset=p1_off, length=p1_len) == b1

        # Also verify the emitted peek(...) call executes directly inside the REPL sandbox!
        exec_res = repl.execute(
            f'artifacts["rec"] = peek(file_path={p1_path!r}, offset={p1_off}, length={p1_len})'
        )
        assert not exec_res.error, exec_res.error
        assert repl.artifacts["rec"] == b1
    finally:
        reset_features()


def test_cleared_tool_output_duplicate_blocks_get_distinct_exact_byte_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            tool_result_clearing=True,
        )
    )
    try:
        repl, state = _make_repl_and_state(tmp_path, monkeypatch)
        dup = _tool_block("duplicate-é💡-block")
        keep = _tool_block("recent-block")
        output = f"{dup}\nmiddle-α\n{dup}\n{keep}"
        state.turns = 1
        _record_session_turn(state, role="worker", code="x()", output=output, error=None)
        state.last_output = output

        freed = _clear_stale_tool_outputs(state, keep_recent=1, repl=repl)
        assert freed > 0
        pointers = _BYTE_PEEK_RE.findall(state.last_output)
        assert len(pointers) == 2
        off0, len0 = int(pointers[0][1]), int(pointers[0][2])
        off1, len1 = int(pointers[1][1]), int(pointers[1][2])
        assert off0 < off1
        assert len0 == len1 == len(dup.encode("utf-8"))
        raw_bytes = Path(state.history_log_path).read_bytes()
        assert raw_bytes[off0 : off0 + len0] == dup.encode("utf-8")
        assert raw_bytes[off1 : off1 + len1] == dup.encode("utf-8")
        assert repl._peek(file_path=pointers[0][0], offset=off0, length=len0) == dup
        assert repl._peek(file_path=pointers[1][0], offset=off1, length=len1) == dup
    finally:
        reset_features()


def test_cleared_tool_output_unrecorded_fallback_and_foreign_owner_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            tool_result_clearing=True,
        )
    )
    try:
        repl, state = _make_repl_and_state(tmp_path, monkeypatch, task_id="owner_a")
        b0 = _tool_block("unrecorded-λ-payload")
        b1 = _tool_block("keep-this")
        state.turns = 3
        state.last_output = b0 + "\n" + b1

        freed = _clear_stale_tool_outputs(state, keep_recent=1, repl=repl)
        assert freed > 0
        pointers = _BYTE_PEEK_RE.findall(state.last_output)
        assert len(pointers) == 1
        vpath, off_s, len_s = pointers[0]
        off, length = int(off_s), int(len_s)
        assert vpath == state.history_log_path
        assert Path(vpath).name == "session.verbatim.md"
        assert Path(vpath).read_bytes()[off : off + length] == b0.encode("utf-8")
        assert repl._peek(file_path=vpath, offset=off, length=length) == b0

        # A foreign REPL (different task_id) must NEVER receive an advertised pointer to owner_a's log!
        foreign_repl = REPLEnvironment(context="other", task_id="foreign_b")
        state.last_output = b0 + "\n" + b1
        freed2 = _clear_stale_tool_outputs(state, keep_recent=1, repl=foreign_repl)
        assert freed2 > 0
        assert "[Tool result cleared]" in state.last_output
        assert "peek(" not in state.last_output
        assert "[ERROR:" in foreign_repl._peek(file_path=vpath, offset=off, length=length)
    finally:
        reset_features()


def test_spill_placeholder_emits_verbatim_byte_pointer_for_recorded_utf8_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            output_spill_to_file=True,
        )
    )
    try:
        repl, state = _make_repl_and_state(tmp_path, monkeypatch)
        big_output = "START-α💡-" + ("segment-é日本語🚀-" * 250) + "-END"
        state.turns = 1
        _record_session_turn(state, role="worker", code="big()", output=big_output, error=None)

        excerpt = _spill_if_truncated(big_output, 600, "output", state, repl=repl)
        assert "chars truncated; exact output span:" in excerpt
        match = _BYTE_PEEK_RE.search(excerpt)
        assert match is not None, excerpt
        vpath, off, length = match.group(1), int(match.group(2)), int(match.group(3))
        assert vpath == state.history_log_path

        # Recover omitted middle directly via raw byte slice and REPL _peek; reassemble full output!
        raw_bytes = Path(vpath).read_bytes()
        recovered_bytes = raw_bytes[off : off + length]
        recovered_text = repl._peek(file_path=vpath, offset=off, length=length)
        assert recovered_text.encode("utf-8") == recovered_bytes

        marker_start = excerpt.index("\n[... ")
        marker_end = excerpt.index("]\n", marker_start) + 2
        reassembled = excerpt[:marker_start] + recovered_text + excerpt[marker_end:]
        assert reassembled == big_output

        # Error spill (not matching output field) points to spill file with exact UTF-8 bytes!
        big_err = "ERR-α-" + ("trace-💡-" * 200) + "-ENDERR"
        err_excerpt = _spill_if_truncated(big_err, 500, "error", state, repl=repl)
        err_match = _BYTE_PEEK_RE.search(err_excerpt)
        assert err_match is not None, err_excerpt
        epath, eoff, elen = err_match.group(1), int(err_match.group(2)), int(err_match.group(3))
        assert Path(epath).read_bytes()[eoff : eoff + elen].decode("utf-8") == repl._peek(
            file_path=epath, offset=eoff, length=elen
        )
        em_start = err_excerpt.index("\n[... ")
        em_end = err_excerpt.index("]\n", em_start) + 2
        assert err_excerpt[:em_start] + repl._peek(file_path=epath, offset=eoff, length=elen) + err_excerpt[em_end:] == big_err
    finally:
        reset_features()


def test_peek_byte_mode_passes_tool_arg_validation_and_blocks_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_REPL_TOOL_ARG_VALIDATION", "1")
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            tool_result_clearing=True,
        )
    )
    try:
        repl, state = _make_repl_and_state(tmp_path, monkeypatch)
        payload = _tool_block("validated-α💡-span")
        keep = _tool_block("keep-last")
        state.turns = 1
        _record_session_turn(state, role="worker", code="t()", output=payload + "\n" + keep, error=None)
        state.last_output = payload + "\n" + keep

        _clear_stale_tool_outputs(state, keep_recent=1, repl=repl)
        match = _BYTE_PEEK_RE.search(state.last_output)
        assert match is not None
        vpath, off, length = match.group(1), int(match.group(2)), int(match.group(3))

        res = repl.execute(f'artifacts["v"] = peek(file_path={vpath!r}, offset={off}, length={length})')
        assert not res.error, res.error
        assert repl.artifacts["v"] == payload

        # Replace verbatim log with symlink to an external secret file -> MUST be denied!
        outside = tmp_path / "outside_secret.txt"
        outside.write_text("TOP-SECRET-VALUE", encoding="utf-8")
        Path(vpath).unlink()
        Path(vpath).symlink_to(outside)
        denied = repl._peek(file_path=vpath, offset=0, length=16)
        assert "[ERROR:" in denied and "TOP-SECRET" not in denied
    finally:
        reset_features()


# ---------------------------------------------------------------------------
# 2. Compaction recovery pointers & conditional grep_history mention
# ---------------------------------------------------------------------------


def test_normal_compaction_names_grep_history_only_when_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primitives = SimpleNamespace(_count_tokens=lambda t: len(t) // 4, registry=None, server_urls={})

    # (a) session_log_verbatim=True, trace_navigation_tools=False -> pointer present, NO grep_history!
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            session_compaction=True,
            trace_navigation_tools=False,
        )
    )
    try:
        repl_off, state_off = _make_repl_and_state(tmp_path / "case_off", monkeypatch, task_id="c_off")
        state_off.context = "Important context line α💡\n" * 800
        for i in range(6):
            state_off.turns += 1
            _record_session_turn(state_off, role="worker", code=f"step({i})", output=f"out-{i} é💡", error=None)
        state_off.session_summary_cache = "[Session History]\nSummary of turns."

        ctx_off = SimpleNamespace(
            state=state_off,
            deps=TaskDeps(primitives=primitives, repl=repl_off, config=GraphConfig()),
        )
        asyncio.run(_maybe_compact_context(ctx_off))

        assert state_off.compaction_count == 1
        assert not history_search.is_registered(repl_off)
        assert "grep_history" not in state_off.context

        m_off = _BYTE_PEEK_RE.search(state_off.context)
        assert m_off is not None, state_off.context
        vpath, off, length = m_off.group(1), int(m_off.group(2)), int(m_off.group(3))
        assert vpath == state_off.history_log_path
        raw_bytes = Path(vpath).read_bytes()
        assert off == 0 and length == len(raw_bytes)
        assert repl_off._peek(file_path=vpath, offset=off, length=length) == raw_bytes.decode("utf-8")

        block_off = _session_log_prompt_block(state_off, repl=repl_off)
        assert _BYTE_PEEK_RE.search(block_off) is not None
        assert "grep_history" not in block_off
    finally:
        reset_features()

    # (b) session_log_verbatim=True, trace_navigation_tools=True -> grep_history registered & named!
    set_features(
        Features(
            session_log=True,
            session_log_verbatim=True,
            session_compaction=True,
            trace_navigation_tools=True,
        )
    )
    try:
        repl_on, state_on = _make_repl_and_state(tmp_path / "case_on", monkeypatch, task_id="c_on")
        state_on.context = "Important context line α💡\n" * 800
        for i in range(6):
            state_on.turns += 1
            _record_session_turn(state_on, role="worker", code=f"step({i})", output=f"out-{i} é💡", error=None)
        state_on.session_summary_cache = "[Session History]\nSummary of turns."

        # Before compaction boundary, grep_history is NOT registered -> prompt block omits grep_history!
        assert not history_search.is_registered(repl_on)
        pre_block = _session_log_prompt_block(state_on, repl=repl_on)
        assert "grep_history" not in pre_block
        assert _BYTE_PEEK_RE.search(pre_block) is not None

        ctx_on = SimpleNamespace(
            state=state_on,
            deps=TaskDeps(primitives=primitives, repl=repl_on, config=GraphConfig()),
        )
        asyncio.run(_maybe_compact_context(ctx_on))

        assert state_on.compaction_count == 1
        assert history_search.is_registered(repl_on)
        assert "grep_history" in state_on.context

        m_on = _BYTE_PEEK_RE.search(state_on.context)
        assert m_on is not None, state_on.context
        vpath2, off2, len2 = m_on.group(1), int(m_on.group(2)), int(m_on.group(3))
        assert vpath2 == state_on.history_log_path
        raw_bytes2 = Path(vpath2).read_bytes()
        assert off2 == 0 and len2 == len(raw_bytes2)
        assert repl_on._peek(file_path=vpath2, offset=off2, length=len2) == raw_bytes2.decode("utf-8")

        post_block = _session_log_prompt_block(state_on, repl=repl_on)
        assert "grep_history" in post_block
        assert _BYTE_PEEK_RE.search(post_block) is not None

        # Explicitly unregister grep_history from REPL -> prompt block stops naming it immediately!
        repl_on._globals.pop("grep_history", None)
        if repl_on.tool_registry is not None:
            repl_on.tool_registry._tools.pop("grep_history", None)
        assert not history_search.is_registered(repl_on)
        assert "grep_history" not in _session_log_prompt_block(state_on, repl=repl_on)

        # Compaction with repl=None (cannot register grep_history) -> omits grep_history!
        state_norepl = TaskState(
            task_id="c_on",
            turns=10,
            context="Important context line α💡\n" * 800,
            history_log_path=state_on.history_log_path,
            history_turns=list(state_on.history_turns),
        )
        ctx_norepl = SimpleNamespace(
            state=state_norepl,
            deps=TaskDeps(primitives=primitives, repl=None, config=GraphConfig()),
        )
        monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path / "norepl_tmp"))
        asyncio.run(_maybe_compact_context(ctx_norepl))
        assert state_norepl.compaction_count == 1
        assert "grep_history" not in state_norepl.context
        assert _BYTE_PEEK_RE.search(state_norepl.context) is not None
    finally:
        reset_features()


@pytest.mark.parametrize(
    "arm,expect_grep_when_nav_on",
    [
        ("pointer_only", True),
        ("summary_pointer", True),
        ("prune_pointer", True),
        ("digest_unfold", True),
        ("summary_only", False),
        ("persistence_floor", False),
    ],
)
def test_context_arm_boundaries_name_grep_history_only_when_registered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
    expect_grep_when_nav_on: bool,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_CONTEXT_ARM", arm)
    monkeypatch.setenv("ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR", str(tmp_path / "traj"))
    monkeypatch.setenv("ORCHESTRATOR_CONTEXT_BUDGET_TOKENS", "400")
    monkeypatch.setenv("ORCHESTRATOR_CONTEXT_TRIGGER_FRACTION", ".5")
    monkeypatch.setenv("ORCHESTRATOR_SESSION_SUMMARY_PROMPT", "openclaw_0e7b5c3")
    monkeypatch.setattr(
        "src.repl_environment.session_artifacts.session_artifact_root",
        lambda: tmp_path / "arts",
    )

    worker = SimpleNamespace(chat_completion_call=lambda msgs, **kw: {"content": "SUMMARY"})

    def _run_case(nav_enabled: bool, suffix: str) -> tuple[TaskState, REPLEnvironment, str]:
        set_features(
            Features(
                session_log=True,
                session_log_verbatim=True,
                context_arm_ab=True,
                context_fold_digest=(arm in {"digest_unfold", "digest_unfold_compressor"}),
                output_spill_to_file=True,
                trajectory_artifact=True,
                trace_navigation_tools=nav_enabled,
            )
        )
        registry = ToolRegistry()
        registry._permissions["worker_general"] = ToolPermissions(allowed_categories=[ToolCategory.DATA])
        repl = REPLEnvironment(context="test", task_id=f"arm_{suffix}", tool_registry=registry)
        repl._session_artifact_dir.mkdir(parents=True, exist_ok=True)
        st = TaskState(
            task_id=f"arm_{suffix}",
            session_log_path=str(repl._session_artifact_dir / "session.md"),
        )
        for i in range(5):
            st.turns += 1
            ab.record_turn(
                st,
                role="worker",
                code=f"run_shell('step {i}')",
                output=f"item-{i} café 💡 " + ("x" * 500),
                error=None,
            )
        ctx = SimpleNamespace(state=st, deps=SimpleNamespace(repl=repl, primitives=worker))
        asyncio.run(ab.boundary(ctx, force=True))
        return st, repl, ab.render(st, repl)

    try:
        # 1. trace_navigation_tools=False -> grep_history NOT registered -> NEVER named!
        _, repl_off, rendered_off = _run_case(False, "off")
        assert not history_search.is_registered(repl_off)
        assert "grep_history" not in rendered_off

        # 2. trace_navigation_tools=True -> grep_history registered on owning REPL.
        st_on, repl_on, rendered_on = _run_case(True, "on")
        assert history_search.is_registered(repl_on)
        if expect_grep_when_nav_on:
            assert "grep_history" in rendered_on
            match = _BYTE_PEEK_RE.search(rendered_on)
            assert match is not None, rendered_on
            vpath, off, length = match.group(1), int(match.group(2)), int(match.group(3))
            assert vpath == st_on.history_log_path
            raw_bytes = Path(vpath).read_bytes()
            assert repl_on._peek(file_path=vpath, offset=off, length=length).encode("utf-8") == raw_bytes[off : off + length]

            if arm == "prune_pointer":
                # Cleared turn output placeholder carries exact byte offset/length for turn 0!
                t0 = st_on.history_turns[0]
                expected_ptr = history_search.recovery_pointer(
                    st_on.history_log_path,
                    t0["output_byte_offset"],
                    t0["output_byte_length"],
                )
                assert expected_ptr in rendered_on
                assert repl_on._peek(
                    file_path=st_on.history_log_path,
                    offset=t0["output_byte_offset"],
                    length=t0["output_byte_length"],
                ) == t0["output"]

            # Unregistering grep_history immediately removes grep_history from render()!
            repl_on._globals.pop("grep_history", None)
            repl_on.tool_registry._tools.pop("grep_history", None)
            assert not history_search.is_registered(repl_on)
            assert "grep_history" not in ab.render(st_on, repl_on)
        else:
            # Control arms (summary_only, persistence_floor) MUST NOT expose grep_history or pointers.
            assert "grep_history" not in rendered_on
    finally:
        reset_features()


# ---------------------------------------------------------------------------
# 3. Byte-identical flags-off SHA-256 golden verification
# ---------------------------------------------------------------------------


def test_flags_off_golden_sha256_byte_identical_tool_clearing_spill_and_compaction(
    tmp_path: Path,
) -> None:
    root = tmp_path / "golden"
    root.mkdir()
    raw_last = (
        "head\n"
        + _tool_block("alpha é💡") + "\n"
        + _tool_block("beta 日本語") + "\n"
        + _tool_block("gamma") + "\n"
        + _tool_block("delta") + "\n"
        + "tail"
    )
    long_txt = "HEAD-" + ("é💡block-" * 400) + "-TAIL"
    orig_ctx = "Important line α💡\n" * 1000
    prims = SimpleNamespace(_count_tokens=lambda t: len(t) // 4, registry=None, server_urls={})

    try:
        # 1. Tool clearing: all flags off
        set_features(Features())
        st = TaskState(task_id="t0", context="x" * 20000, last_output=raw_last)
        assert _clear_stale_tool_outputs(st, keep_recent=2) == 0
        assert _sha256(st.last_output) == _PRECHANGE_GOLDEN_SHA256["clear_all_off"]

        # 2. Tool clearing: tool_result_clearing=True, session_log_verbatim=False
        set_features(Features(tool_result_clearing=True, session_log_verbatim=False))
        st2 = TaskState(task_id="t0", context="x" * 20000, last_output=raw_last)
        assert _clear_stale_tool_outputs(st2, keep_recent=2) > 0
        assert _sha256(st2.last_output) == _PRECHANGE_GOLDEN_SHA256["clear_legacy_no_verbatim"]

        # 3. Spill: all flags off
        set_features(Features())
        st3 = TaskState(task_id="t0")
        assert _sha256(_spill_if_truncated(long_txt, 500, "output", st3)) == _PRECHANGE_GOLDEN_SHA256["spill_off"]

        # 4. Spill: output_spill_to_file=True, session_log_verbatim=False
        # (max_chars=250 clamps body to _SPILL_MIN_BODY=200 so the hash is path-length-invariant)
        set_features(Features(output_spill_to_file=True, session_log_verbatim=False))
        repl = REPLEnvironment(context="c", task_id="t0")
        repl._session_artifact_base = root
        repl._session_artifact_dir = root / "fixed"
        repl._session_artifact_nonce = "fixednonce"
        repl._session_artifact_dir.mkdir(parents=True, exist_ok=True)
        spilled = _spill_if_truncated(long_txt, 250, "output", st3, repl=repl).replace(str(root), "<ROOT>")
        assert _sha256(spilled) == _PRECHANGE_GOLDEN_SHA256["spill_legacy_no_verbatim"]

        # 5. Compaction: all flags off
        set_features(Features())
        st5 = TaskState(task_id="t0", turns=10, context=orig_ctx)
        ctx5 = SimpleNamespace(state=st5, deps=TaskDeps(primitives=prims, repl=repl, config=GraphConfig()))
        asyncio.run(_maybe_compact_context(ctx5))
        assert _sha256(st5.context) == _PRECHANGE_GOLDEN_SHA256["compact_off"]

        # 6. Compaction: session_compaction=True, session_log_verbatim=False, trace_navigation_tools=False
        set_features(
            Features(
                session_compaction=True,
                session_log_verbatim=False,
                trace_navigation_tools=False,
            )
        )
        st6 = TaskState(task_id="t0", turns=10, context=orig_ctx)
        ctx6 = SimpleNamespace(state=st6, deps=TaskDeps(primitives=prims, repl=repl, config=GraphConfig()))
        asyncio.run(_maybe_compact_context(ctx6))
        assert _sha256(st6.context.replace(str(root), "<ROOT>")) == _PRECHANGE_GOLDEN_SHA256["compact_legacy_no_verbatim"]
        assert "grep_history" not in st6.context

        # 7. Session log prompt block: session_log=True, session_log_verbatim=False, trace_navigation_tools=False
        set_features(
            Features(
                session_log=True,
                session_log_verbatim=False,
                trace_navigation_tools=False,
            )
        )
        sess_file = repl._session_artifact_dir / "session.md"
        sess_file.write_text("log", encoding="utf-8")
        st7 = TaskState(task_id="t0", session_log_path=str(sess_file), session_summary_cache="Summary body.")
        block = _session_log_prompt_block(st7, repl=None).replace(str(root), "<ROOT>")
        assert _sha256(block) == _PRECHANGE_GOLDEN_SHA256["session_block_legacy_no_verbatim"]
        assert "grep_history" not in block
    finally:
        reset_features()


def test_flags_off_golden_sha256_byte_identical_context_arms_nav_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ab_golden"
    root.mkdir()
    monkeypatch.setenv("ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR", str(root / "traj"))
    monkeypatch.setenv("ORCHESTRATOR_CONTEXT_BUDGET_TOKENS", "400")
    monkeypatch.setenv("ORCHESTRATOR_CONTEXT_TRIGGER_FRACTION", ".5")
    monkeypatch.setenv("ORCHESTRATOR_SESSION_SUMMARY_PROMPT", "openclaw_0e7b5c3")

    try:
        with patch("src.repl_environment.session_artifacts.session_artifact_root", lambda: root / "arts"):
            for arm in ("pointer_only", "summary_pointer", "summary_only", "prune_pointer", "persistence_floor"):
                monkeypatch.setenv("ORCHESTRATOR_CONTEXT_ARM", arm)
                set_features(
                    Features(
                        session_log=True,
                        session_log_verbatim=True,
                        context_arm_ab=True,
                        output_spill_to_file=True,
                        trajectory_artifact=True,
                        trace_navigation_tools=False,
                    )
                )
                repl = REPLEnvironment(context="test", task_id="armtest")
                repl._session_artifact_nonce = f"nonce_{arm}"
                repl._session_artifact_dir = repl._session_artifact_base / "arts" / repl._session_artifact_nonce
                repl._session_artifact_dir.mkdir(parents=True, exist_ok=True)
                st = TaskState(
                    task_id="armtest",
                    session_log_path=str(repl._session_artifact_dir / "session.md"),
                )
                worker = SimpleNamespace(chat_completion_call=lambda msgs, **kw: {"content": "SUMMARY"})
                ctx = SimpleNamespace(state=st, deps=SimpleNamespace(repl=repl, primitives=worker))
                for i in range(5):
                    st.turns += 1
                    ab.record_turn(
                        st, role="worker", code=f"print({i})", output=f"item-{i} é💡 " + "x" * 500, error=None
                    )
                asyncio.run(ab.boundary(ctx, force=True))
                rendered = ab.render(st, repl).replace(str(root), "<ROOT>")
                assert _sha256(rendered) == _PRECHANGE_GOLDEN_SHA256[f"ab_{arm}_nav_off"]
                assert "grep_history" not in rendered
    finally:
        reset_features()


def test_feature_flag_defaults_remain_off() -> None:
    defaults = Features()
    assert defaults.session_log_verbatim is False
    assert defaults.trace_navigation_tools is False
    assert defaults.context_arm_ab is False
    assert defaults.tool_result_clearing is False
    assert defaults.session_compaction is False
    assert defaults.output_spill_to_file is False
    assert os.environ.get("ORCHESTRATOR_TRACE_NAVIGATION_TOOLS", "") != "1"
