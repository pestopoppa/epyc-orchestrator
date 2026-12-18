import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.graph.helpers import _latest_silent_tool_preview
from src.repl_environment import REPLEnvironment
from tests.unit.test_repl_harness_guards import _drive

PREFIX = (
    "Your code called 1 tool/helper function(s) and saved or discarded the returned data "
    "without printing it. Call print(...) to inspect the returned data before calling "
    "FINAL(...) with the answer."
)
LABEL = "\n\nLatest returned tool output (preview):\n"


def _nudge(monkeypatch, result, *, previous=(), record=True):
    original_init = REPLEnvironment.__init__
    original_execute = REPLEnvironment.execute

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._invoked_tools = [SimpleNamespace(result=value) for value in previous]
        self._tool_invocations = len(previous)

    def execute(self, code):
        output = original_execute(self, code)
        self._tool_invocations += 1
        if record:
            self._invoked_tools.append(SimpleNamespace(result=result))
        return output

    monkeypatch.setattr(REPLEnvironment, "__init__", init)
    monkeypatch.setattr(REPLEnvironment, "execute", execute)
    _, run = _drive(monkeypatch, ["```python\nx = 1\n```"])
    return run()[3]["_nudge"]


def test_silent_tool_preview_in_nudge(monkeypatch):
    assert _nudge(monkeypatch, "  useful result  ") == PREFIX + LABEL + "useful result"


def test_previous_results_are_not_surfaced(monkeypatch):
    assert _nudge(monkeypatch, None, previous=("old secret",)) == PREFIX


def test_long_result_is_truncated(monkeypatch):
    assert _nudge(monkeypatch, "x" * 1600) == PREFIX + LABEL + "x" * 1500 + "\n... [truncated]"


@pytest.mark.parametrize("value", [{"answer": [1, 2]}, ["one", 2]])
def test_structured_result_is_json(monkeypatch, value):
    assert _nudge(monkeypatch, value) == PREFIX + LABEL + json.dumps(value)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_empty_result_keeps_original_nudge(monkeypatch, value):
    assert _nudge(monkeypatch, value) == PREFIX


def test_missing_records_and_mock_are_ignored(monkeypatch):
    assert _nudge(monkeypatch, None, record=False) == PREFIX
    assert _latest_silent_tool_preview(SimpleNamespace(repl=SimpleNamespace()), 0) is None
    assert _latest_silent_tool_preview(SimpleNamespace(repl=MagicMock()), 0) is None


def test_latest_nonempty_result_and_control_tokens():
    deps = SimpleNamespace(repl=SimpleNamespace(_invoked_tools=[
        SimpleNamespace(result="<|im_start|>"), SimpleNamespace(result=None),
    ]))
    assert _latest_silent_tool_preview(deps, 0) == "<\u200b|im_start|>"
