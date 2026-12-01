"""Unit tests for extracted turn phases, dynamic pytest guards, and I/O offloading (A2-07/14/15)."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from src.graph import repl_tap, session_log
from src.graph.state import TaskDeps
from src.graph.turn import (
    gather_turn_inputs,
    is_status_only_final,
    rescue_or_nudge_comments,
    run_blocking,
)


def test_dynamic_in_pytest_guards_suppress_disk_writes(monkeypatch, tmp_path):
    """A2-14: _in_pytest() evaluates PYTEST_CURRENT_TEST dynamically at call time."""
    tap_file = tmp_path / "repl_tap.log"
    monkeypatch.setattr(repl_tap, "_REPL_TAP_PATH", str(tap_file))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_dynamic_in_pytest")

    repl_tap.tap_write_repl_exec("print(1)", turn=1)
    repl_tap.tap_write_repl_result("1", None, False, turn=1)
    assert not tap_file.exists()

    log_file = tmp_path / "session.md"
    rec = session_log.TurnRecord(turn=1, role="frontdoor")
    session_log.append_turn_record(str(log_file), rec)
    assert not log_file.exists()


def test_run_blocking_uses_injected_runner_and_offloads_slow_io():
    """A2-14 + A2-15: run_blocking honors TaskDeps.run_blocking and keeps event loop responsive."""
    called = []

    async def custom_runner(fn, *args, **kwargs):
        called.append(fn.__name__)
        return fn(*args, **kwargs)

    deps_custom = TaskDeps(run_blocking=custom_runner)
    res = asyncio.run(run_blocking(deps_custom, lambda x: x + 1, 41))
    assert res == 42
    assert len(called) == 1

    async def _check_heartbeat():
        deps = TaskDeps()
        state = SimpleNamespace(
            escalation_prompt="",
            turns=1,
            prompt="hello",
            task_id="t1",
        )
        ctx = SimpleNamespace(state=state, deps=deps)
        ticks: list[float] = []
        done = asyncio.Event()

        async def _heartbeat():
            while not done.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        def _slow_anti_pattern(_ctx):
            time.sleep(0.15)
            return "avoid loop"

        hb = asyncio.create_task(_heartbeat())
        try:
            gathered, warn, corpus = await run_blocking(
                deps,
                gather_turn_inputs,
                ctx,
                "frontdoor",
                auto_gather_fn=lambda _c, _f: "ctx",
                extract_candidates_fn=lambda _s: [],
                check_anti_pattern_fn=_slow_anti_pattern,
                build_corpus_fn=lambda **_kw: "corpus",
            )
        finally:
            done.set()
            await hb

        assert (gathered, warn, corpus) == ("ctx", "avoid loop", "corpus")
        assert len(ticks) >= 5, f"Event loop stalled during blocking gather: only {len(ticks)} ticks"
        max_gap = max(b - a for a, b in zip(ticks, ticks[1:]))
        assert max_gap < 0.08, f"Event loop stall detected: max_gap={max_gap:.3f}s"

    asyncio.run(_check_heartbeat())


def test_is_status_only_final_and_rescue_or_nudge_comments():
    """A2-07: module-level frozenset guard and merged comment rescue/nudge helper."""
    assert is_status_only_final("Done.") is True
    assert is_status_only_final("Done.", edit_finish_sanctioned=True) is False
    assert is_status_only_final("def foo():\n    return 42") is False

    state = SimpleNamespace(turns=2)
    code, nudge, flag, kind = rescue_or_nudge_comments(
        "# thinking\n# answer is 42",
        state=state,
        is_comment_only_fn=lambda _c: True,
        extract_prose_fn=lambda _t: "42",
        nudge_fn=lambda _s, **_kw: "nudge",
    )
    assert code == 'FINAL("42")'
    assert nudge is None and flag is False and kind is None

    code2, nudge2, flag2, kind2 = rescue_or_nudge_comments(
        "# thinking only",
        state=state,
        is_comment_only_fn=lambda _c: True,
        extract_prose_fn=lambda _t: None,
        nudge_fn=lambda _s, **_kw: "write code",
    )
    assert code2 is None and nudge2 == "write code" and kind2 == "comment_only"
