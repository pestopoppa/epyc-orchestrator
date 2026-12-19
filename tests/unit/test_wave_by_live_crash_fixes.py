import json
from unittest import mock

import pytest

from src.backends.llama_wire import sanitize_json_schema_for_llama_gbnf as san
from src.backends import repl_thinking_budget as rtb


def test_schemas_have_no_maxlength():
    from src.api.routes import chat_delegation_decision as d
    from src.graph import compaction, session_log  # noqa: F401

    for s in (d._decision_repair_schema(), d._phase_a_typed_schema()):
        assert "maxLength" not in json.dumps(s)


def test_sanitizer_strips_large_keeps_small():
    s = {"a": {"type": "string", "maxLength": 200, "minLength": 2},
         "b": {"type": "array", "maxItems": 40, "minItems": 1, "items": {"maxLength": 64}}}
    out = san(s)
    assert "maxLength" not in out["a"] and out["a"]["minLength"] == 2
    assert "maxItems" not in out["b"] and out["b"]["minItems"] == 1
    assert out["b"]["items"]["maxLength"] == 64
    assert s["a"]["maxLength"] == 200  # copy


@pytest.mark.parametrize("role", ["coder_escalation", "architect_critic", "frontdoor"])
@pytest.mark.parametrize("val,exp", [(20, "low"), (50, "medium"), (80, "xhigh"), ("high", "xhigh")])
def test_non_ds41f_effort_coerced(role, val, exp):
    p = {"reasoning_effort": val}
    with rtb.thinking_controls_scope(reasoning_effort=val):
        rtb.apply_thinking_controls(p, role)
    assert p["reasoning_effort"] == exp
    assert p["chat_template_kwargs"]["reasoning_effort"] == exp


def test_ds41f_keeps_20():
    p = {}
    with rtb.thinking_controls_scope(reasoning_effort=20):
        rtb.apply_thinking_controls(p, "architect_general")
    assert p["chat_template_kwargs"]["reasoning_effort"] == 20


def test_repair_completer_scopes_thinking_off():
    from src.structured_output import repair

    seen = {}

    class P:
        def llm_call(self, *a, **k):
            seen.update(rtb.current_thinking_controls())
            return "{}"

    fn = [getattr(repair, n) for n in dir(repair) if n == "primitives_completer"][0]
    with mock.patch("src.structured_output.parse_events.note_repair_turn_from_last_call"):
        c = fn(P(), role="coder_escalation") if True else None
        c([{"role": "user", "content": "x"}], {})
    assert seen.get("enable_thinking") is False
