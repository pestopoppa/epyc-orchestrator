"""Wave BD-2: one-shot nudge when a tool_required FINAL exits with 0 tool calls."""

from __future__ import annotations


from src.graph.helpers import _no_executable_code_nudge, _tool_call_directive
from src.graph.state import TaskState
from tests.unit.test_repl_harness_guards import _drive

FINAL_CODE = '```python\nFINAL("42")\n```'


def _state(**kw):
    kw.setdefault("tool_required", True)
    kw.setdefault("tool_hint", "web_search")
    st = TaskState(task_id="t", prompt="p", escalation_prompt="skip prompt build")
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def test_directive():
    assert 'TOOL("web_search"' in _tool_call_directive(" web_search ")
    assert "TOOL(" in _tool_call_directive(None)
    assert "TOOL(" in _tool_call_directive("  ")


def test_no_code_nudge_uses_hint():
    msg = _no_executable_code_nudge(_state(), comment_ratio=0.9)
    assert "web_search" in msg and "get_eval_secret" not in msg and msg.startswith("Your code is 90%")


def test_no_code_nudge_generic_without_hint():
    msg = _no_executable_code_nudge(_state(tool_hint=None))
    assert "get_eval_secret" not in msg and "TOOL(" in msg


def test_no_code_nudge_explicit_secret_hint():
    assert "get_eval_secret" in _no_executable_code_nudge(_state(tool_hint="get_eval_secret"))




def _exec(monkeypatch, invocations=0, **kw):
    st = _state(turns=kw.pop("turns", 1), max_turns=kw.pop("max_turns", 4), **kw)
    st, run = _drive(monkeypatch, [FINAL_CODE], state=st)
    return st, run


def _patch_repl(monkeypatch, n):
    import src.repl_environment as re_mod

    orig = re_mod.REPLEnvironment.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self._tool_invocations = n

    monkeypatch.setattr(re_mod.REPLEnvironment, "__init__", init)


def test_rejects_once(monkeypatch):
    _patch_repl(monkeypatch, 0)
    st, run = _exec(monkeypatch)
    _o, _e, is_final, arts = run()
    assert is_final is False
    assert "web_search" in arts["_nudge"]
    assert st.tool_required_nudge_sent is True


def test_second_final_allowed(monkeypatch):
    _patch_repl(monkeypatch, 0)
    st, run = _exec(monkeypatch, tool_required_nudge_sent=True)
    assert run()[2] is True


def test_with_tool_calls_allowed(monkeypatch):
    _patch_repl(monkeypatch, 1)
    st, run = _exec(monkeypatch)
    assert run()[2] is True
    assert st.tool_required_nudge_sent is False


def test_last_turn_allowed(monkeypatch):
    _patch_repl(monkeypatch, 0)
    st, run = _exec(monkeypatch, turns=3, max_turns=4)  # turns increments to 4 == max
    assert run()[2] is True


def test_not_required_allowed(monkeypatch):
    _patch_repl(monkeypatch, 0)
    st, run = _exec(monkeypatch, tool_required=False)
    assert run()[2] is True
