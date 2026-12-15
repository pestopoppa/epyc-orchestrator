"""Coder delegation latency and completion regressions."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.backends.repl_thinking_budget import current_thinking_controls, thinking_controls_scope

SOLUTION = """def solve():
    n = int(input())
    total = 0
    for i in range(n):
        total += i
    print(total)

if __name__ == "__main__":
    solve()"""


@pytest.fixture
def specialist(monkeypatch):
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(
        is_final=False, output="", error="blocked", final_answer=None
    )
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    monkeypatch.setattr(delegation, "_delegation_specialist_turn_token_cap", lambda **kw: 4096)
    monkeypatch.delenv("ORCHESTRATOR_CODER_DELEGATION_THINKING", raising=False)
    prim = MagicMock()
    prim.llm_call.return_value = SOLUTION
    return prim, repl


def run_specialist(prim, brief="short"):
    return delegation._run_specialist_loop(
        "Write a Python solution for stdin", "", brief, "coder_escalation", "repl", prim, None
    )


@pytest.mark.parametrize(
    "brief,override,expected",
    [
        ("x" * 200, None, {"enable_thinking": True, "reasoning_budget_tokens": 768}),
        ("x" * 200, "0", {"enable_thinking": False}),
        ("short", " OFF ", {"enable_thinking": False}),
        ("short", " True ", {"enable_thinking": True, "reasoning_budget_tokens": 1536}),
        ("short", None, {"enable_thinking": True, "reasoning_budget_tokens": 768}),
        ("x" * 200, "1", {"enable_thinking": True, "reasoning_budget_tokens": 1536}),
    ],
)
def test_coder_thinking_controls(specialist, monkeypatch, brief, override, expected):
    prim, _ = specialist
    if override:
        monkeypatch.setenv("ORCHESTRATOR_CODER_DELEGATION_THINKING", override)
    seen = []
    prim.llm_call.side_effect = lambda *a, **k: seen.append(current_thinking_controls()) or SOLUTION
    run_specialist(prim, brief)
    assert seen == [expected]
    assert current_thinking_controls() == {}


def test_explicit_thinking_controls_are_preserved(specialist):
    prim, _ = specialist
    seen = []
    prim.llm_call.side_effect = lambda *a, **k: seen.append(current_thinking_controls()) or SOLUTION
    with thinking_controls_scope(enable_thinking=True, reasoning_budget_tokens=42):
        run_specialist(prim, "x" * 200)
    assert seen == [{"enable_thinking": True, "reasoning_budget_tokens": 42}]


def test_coding_compact_prompt_is_code_only():
    from src.api.routes.chat_delegation_reports import _build_compact_specialist_prompt

    args = ("coder_escalation", "question", "brief", 0, "", "")
    coding = _build_compact_specialist_prompt(*args, is_coding=True)
    generic = _build_compact_specialist_prompt(*args)
    assert "Output ONLY a single complete, runnable ```python solution block" in coding
    assert "Do NOT write multi-paragraph prose derivations" in coding
    assert "Output Python code only when computation is required" in generic


def test_structured_input_solution_is_rescued(specialist):
    prim, repl = specialist
    result = run_specialist(prim)
    assert result.report == SOLUTION
    assert result.report_rescued
    repl.execute.assert_not_called()


def test_invalid_input_solution_is_not_rescued(specialist):
    prim, repl = specialist
    prim.llm_call.return_value = SOLUTION.replace("print(total)", "print(")
    run_specialist(prim)
    repl.execute.assert_not_called()


@pytest.mark.parametrize("reason", ["max_loops", "role_repetition", "specialist_timeout"])
@pytest.mark.parametrize("incomplete", [False, True])
def test_complete_coding_report_skips_synthesis(monkeypatch, reason, incomplete):
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    prim.llm_call.return_value = "synthesized"
    decisions = iter(["first", "second", "third"])
    monkeypatch.setattr(
        delegation,
        "_run_architect_decision",
        lambda *a, **k: (f"I|brief:{next(decisions)}|to:coder_escalation", 1, 0, None),
    )
    monkeypatch.setattr(
        delegation,
        "_run_specialist_loop",
        lambda *a, **k: (
            SOLUTION,
            0,
            [],
            [],
            reason == "specialist_timeout",
            False,
            {"finish_reason": "length"} if incomplete else {},
            [],
        ),
    )
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    answer, stats = delegation._architect_delegated_answer(
        "Write a Python solution",
        "",
        prim,
        SimpleNamespace(tool_registry=None),
        max_loops=1 if reason == "max_loops" else 3,
    )
    assert stats["break_reason"] == reason
    assert answer == ("synthesized" if incomplete else SOLUTION)
    assert prim.llm_call.call_count == int(incomplete)
