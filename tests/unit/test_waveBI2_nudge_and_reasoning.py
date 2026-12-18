from src.graph.helpers import _tool_call_directive, _repeated_nudge_failure, normalize_format_prefix

P = "Return it in the format: solution = <code>"


def test_failure_markers_not_prefixed():
    for m in ("[FAILED: x]", "[ERROR: y]", "[Max turns reached]"):
        assert normalize_format_prefix(m, P) == m
    assert normalize_format_prefix("42", P) == "solution = 42"


def test_directive_uses_call():
    assert _tool_call_directive("foo").startswith('CALL("foo"')
    assert "CALL(" in _tool_call_directive(None)
    assert _repeated_nudge_failure("r", "n").startswith("[FAILED:")
