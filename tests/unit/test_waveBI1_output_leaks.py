import ctypes
import pytest

from pydantic_graph import GraphRunContext

from src.graph.decision_gates import TurnAction, decide_after_turn
from src.graph.state import GraphConfig, TaskDeps, TaskState
from src.roles import Role


def test_landlock_struct_layout():
    from pathlib import Path

    from src.repl_environment import _fence_kernel_shim as m

    src = Path(m.__file__).read_text()
    assert "_pack_ =" not in src.split("class _KPathBeneath")[1].split("class _KRuleset")[0]
    ns = {}
    body = src[src.index("class _KPathBeneath"):src.index("class _KRulesetAttrV6")]
    exec("import ctypes as _k_ctypes\n" + body, ns)
    cls = ns["_KPathBeneath"]
    assert ctypes.sizeof(cls) == 12
    r = cls(0x1_0000_00FF, 7)
    assert bytes(r) == (0x1_0000_00FF).to_bytes(8, "little") + (7).to_bytes(4, "little", signed=True)
    assert r.allowed_access == 0x1_0000_00FF



def _ctx(turns=1, max_turns=15):
    st = TaskState(prompt="t", current_role=Role.FRONTDOOR)
    st.turns, st.max_turns = turns, max_turns
    return GraphRunContext(state=st, deps=TaskDeps(config=GraphConfig()))


def _final(ctx, ans, outs=None):
    return decide_after_turn(ctx, ans, None, True, {"_tool_outputs": outs or []}, escalate_to=None)


BIG = "x" * 200
BIGD = {"k": BIG}


def test_failed_prefix_excluded():
    from pathlib import Path
    src = Path("src/api/routes/chat_pipeline/repl_executor.py").read_text()
    assert '("[ERROR", "[Max turns", "[FAILED")' in src


@pytest.mark.parametrize("raw", [BIG, BIGD, [BIG]])
def test_raw_tool_output_one_shot(raw):
    import json
    ctx = _ctx()
    ans = raw if isinstance(raw, str) else json.dumps(raw, indent=2)
    r = _final(ctx, ans, [raw])
    assert r.action == TurnAction.RETRY
    assert ctx.state.last_error and ctx.state.last_output == ans[:2000]
    assert _final(ctx, ans, [raw]).action == TurnAction.END_OK


def test_tiny_tool_return_allowed():
    assert _final(_ctx(), "secret-123", ["secret-123"]).action == TurnAction.END_OK


def test_llm_json_allowed():
    import json
    assert _final(_ctx(), json.dumps(BIGD), []).action == TurnAction.END_OK


@pytest.mark.parametrize("a", ["[STDERR] boom", "<answer></answer>", 'CALL("foo", x=1)'])
def test_other_triggers_one_shot(a):
    ctx = _ctx()
    assert _final(ctx, a).action == TurnAction.RETRY
    assert _final(ctx, a).action == TurnAction.END_OK


def test_max_turns_no_retry():
    assert _final(_ctx(15, 15), "[STDERR] boom").action == TurnAction.END_OK


def test_repl_invoked_tools_triggers_retry():
    from types import SimpleNamespace
    from src.graph.decision_gates import TurnAction, decide_after_turn

    blob = {"success": True, "query": "test", "sources": [{"title": "x" * 200}]}
    import json as _json
    raw = _json.dumps(blob, indent=2)
    repl = SimpleNamespace(_invoked_tools=[SimpleNamespace(result=blob)])
    state = SimpleNamespace(
        turns=1, max_turns=4, artifacts={}, escalation_count=0,
        role_history=["frontdoor"], current_role="frontdoor",
        last_output="", last_error="", consecutive_failures=0, consecutive_nudges=0,
        think_harder_attempted=False, think_harder_succeeded=None,
    )
    ctx = SimpleNamespace(state=state, deps=SimpleNamespace(repl=repl))
    tr = decide_after_turn(ctx, raw, None, True, {}, escalate_to=None)
    assert tr.action == TurnAction.RETRY
    assert state.artifacts.get("_raw_tool_final_nudge_sent") is True
    assert "raw tool output" in state.last_error
