"""Codemode reliability fix 1: ORCHESTRATOR_REPL_EXPLICIT_FINAL gates auto_wrap_final's one-line branch (default off)."""

from __future__ import annotations

import pytest

from src.prompt_builders.code_utils import ENV_EXPLICIT_FINAL, auto_wrap_final

TOOL_CALLS = [
    'list_dir("data/inbox")',
    'file_info("data/x.json")',
    "list_tools()",
    'CALL("syn_sku_price", sku="SKU-1")',
    'TOOL("syn_sku_price", sku="SKU-1")',
    'read_file("data/a.json")',
    "json.loads(raw)",
]
ANSWER_VALUES = ['"done"', "42", "-3.5", "'ok'", "answer", "result", "final_answer", 'f"total={total}"', "answer = 42", 'result = "x"']
# Flag OFF behaviour is the pre-existing one: everything single-line and non-assignment is wrapped.
OFF_WRAPPED = TOOL_CALLS + [v for v in ANSWER_VALUES if "=" not in v or v.startswith(("answer =", "result ="))]


@pytest.fixture(autouse=True)
def _flag_off(monkeypatch):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "0")


@pytest.mark.parametrize("code", OFF_WRAPPED)
def test_flag_off_is_the_legacy_wrap(code):
    assert auto_wrap_final(code) == f"FINAL({code})"


@pytest.mark.parametrize("val", ["0", "off", "false", "no"])
def test_off_values_restore_legacy(monkeypatch, val):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, val)
    assert auto_wrap_final('list_dir("d")') == 'FINAL(list_dir("d"))'


def test_default_is_explicit_final(monkeypatch):
    monkeypatch.delenv(ENV_EXPLICIT_FINAL, raising=False)
    assert auto_wrap_final('list_dir("d")') == 'list_dir("d")'


@pytest.mark.parametrize("code", TOOL_CALLS)
def test_flag_on_never_wraps_a_tool_call(monkeypatch, code):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    assert auto_wrap_final(code) == code


@pytest.mark.parametrize("code", ANSWER_VALUES)
def test_flag_on_wraps_clear_answer_values(monkeypatch, code):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    assert auto_wrap_final(code) == f"FINAL({code})"


def test_flag_on_assignment_of_a_call_is_not_wrapped(monkeypatch):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    assert auto_wrap_final("result = list_dir('d')") == "result = list_dir('d')"


def test_flag_on_leaves_explicit_final_exploration_and_multiline_alone(monkeypatch):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    for code in ("FINAL('x')", "peek(10, file_path='a')", "a = 1\nprint(a)"):
        assert auto_wrap_final(code) == code


def test_flag_on_keeps_error_payload_and_pure_definition_wraps(monkeypatch):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    assert auto_wrap_final("[ERROR: x]") == 'FINAL("[ERROR: x]")'
    assert auto_wrap_final("def f():\n    return 1").startswith("FINAL('''")


def test_auto_wrap_final_consults_explicit_final_mode_at_runtime(monkeypatch):
    """The gate lives inside auto_wrap_final, so every caller inherits it: the mode is read per call."""
    from src.prompt_builders import code_utils

    seen: list[str] = []

    def fake_mode(mode):
        def _mode():
            seen.append(mode)
            return mode

        return _mode

    tool_call, answer_value = 'list_dir("d")', "x == 5"
    expected = {
        "legacy": (f"FINAL({tool_call})", f"FINAL({answer_value})"),
        "tools": (tool_call, f"FINAL({answer_value})"),
        "strict": (tool_call, answer_value),
    }
    for mode, (tool_out, value_out) in expected.items():
        monkeypatch.setattr(code_utils, "_explicit_final_mode", fake_mode(mode))
        assert auto_wrap_final(tool_call) == tool_out, mode
        assert auto_wrap_final(answer_value) == value_out, mode
    assert seen == [m for m in expected for _ in range(2)]

    # Real env toggle: flag on vs off flips the same input without any monkeypatching.
    monkeypatch.undo()
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "1")
    on = auto_wrap_final(tool_call)
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "0")
    off = auto_wrap_final(tool_call)
    assert (on, off) == (tool_call, f"FINAL({tool_call})")


def test_package_reexport_is_the_gated_function():
    """Production call sites import auto_wrap_final from the package; it must be the gated function."""
    import src.prompt_builders as pb

    assert pb.auto_wrap_final is auto_wrap_final


@pytest.mark.parametrize("code", ["x == 5", "result = compute_answer()", "json.loads(raw)", "len(items)", "total"])
def test_default_tools_mode_keeps_legacy_wrap_for_non_tool_lines(monkeypatch, code):
    monkeypatch.delenv(ENV_EXPLICIT_FINAL, raising=False)
    assert auto_wrap_final(code) == f"FINAL({code})"


@pytest.mark.parametrize("code", ['list_dir("d")', "list_tools()", 'CALL("t", a=1)', 'peek(5, file_path="f")'])
def test_default_tools_mode_never_wraps_repl_tool_calls(monkeypatch, code):
    monkeypatch.delenv(ENV_EXPLICIT_FINAL, raising=False)
    assert auto_wrap_final(code) == code
