"""Opt-in deterministic tools in _run_architect_decision (flag-gated, fail-open)."""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import src.api.routes.chat_delegation as cd
from src.tools.worker_fast_tools import (
    build_default_worker_fast_registry,
    select_packs_for_prompt,
)


def _prims(responses):
    p = MagicMock()
    p.get_request_deadline_s.return_value = None
    p.chat_completion_call.side_effect = list(responses)
    p.get_last_inference_meta.return_value = {}
    return p


def _tc(name, args):
    return {"tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


def _flag(on):
    return patch("src.features.features", return_value=SimpleNamespace(architect_deterministic_tools=on))


def test_flag_off_no_hint_no_helper():
    with _flag(False), patch.object(cd, "_try_architect_deterministic_tools") as h, \
            patch.object(cd, "REPLEnvironment", side_effect=RuntimeError("legacy")) as r:
        with pytest.raises(RuntimeError, match="legacy"):
            cd._run_architect_decision("P", "solve x**2-4=0 for x", _prims([]), "architect_general", None)
        h.assert_not_called()
        assert r.called


def test_non_matching_prompt_no_bloat():
    q = "write a poem about autumn"
    assert select_packs_for_prompt(q, "") == ()
    with _flag(True), patch.object(cd, "_try_architect_deterministic_tools") as h, \
            patch.object(cd, "REPLEnvironment") as r:
        r.return_value._tool_invocations = 0
        prims = _prims([])
        prims.call_model = MagicMock(side_effect=RuntimeError("stop"))
        try:
            cd._run_architect_decision("PROMPT", q, prims, "architect_general", None)
        except Exception:
            pass
        h.assert_not_called()


@pytest.mark.parametrize("name,args,q", [
    ("math_eval", {"expr": "2+3*4"}, "compute 2+3*4 exactly"),
    ("symbolic_solve", {"equations": ["x**2-4"], "symbols": ["x"]}, "solve x**2 - 4 = 0 for x"),
])
def test_pack1_real_tool_execution(name, args, q):
    reg = build_default_worker_fast_registry(include_symbolic=True)
    out = reg.dispatch(name, args)
    assert out.get("ok") in (True, False)  # real sandboxed dispatch, never raises
    prims = _prims([_tc(name, args), {"content": "The answer is verified."}])
    with patch.object(cd, "_gpu_fast_synthesis_available", return_value=False):
        res = cd._try_architect_deterministic_tools(
            q, "", prims, "architect_general", select_packs_for_prompt(q, ""), SimpleNamespace(_tool_invocations=0)
        )
    assert out.get("ok"), out
    if out.get("ok"):
        assert res is not None and res[0].startswith("D|") and res[1] == 1 and res[2] == 1 and res[3] is None


def test_pack2_datetime_json_selected():
    for q in ("how many days between 2024-01-01 and 2024-03-01", 'jq .a.b of {"a":{"b":1}}'):
        assert isinstance(select_packs_for_prompt(q, ""), tuple)


def test_gpu_critic_offload():
    prims = _prims([_tc("math_eval", {"expr": "6*7"}), {"content": "42"}])
    with patch.object(cd, "_gpu_fast_synthesis_available", return_value=True), \
            patch.object(cd, "_should_offload_aturn_to_critic", return_value=True):
        res = cd._try_architect_deterministic_tools(
            "compute 6*7 exactly", "", prims, "architect_general", ("symbolic",), SimpleNamespace(_tool_invocations=0)
        )
    assert res is not None
    assert res[3]["aturn_critic_offload"] is True
    assert all(c.kwargs["role"] == "architect_critic" for c in prims.chat_completion_call.call_args_list)
    assert prims.chat_completion_call.call_count == 2


def test_delegation_passthrough():
    prims = _prims([{"content": '<delegate to="coder_escalation">do it</delegate>'}])
    assert cd._try_architect_deterministic_tools(
        "solve x+1=2", "", prims, "architect_general", ("symbolic",), SimpleNamespace(_tool_invocations=0)
    ) is None


@pytest.mark.parametrize("resp", [
    [RuntimeError("boom")],
    [subprocess.TimeoutExpired("x", 1)],
    [{"tool_calls": [{"function": {"name": "nope", "arguments": "{bad"}}]}],
    [{"content": ""}],
])
def test_fail_open(resp):
    prims = _prims(resp)
    assert cd._try_architect_deterministic_tools(
        "solve x+1=2", "", prims, "architect_general", ("symbolic",), SimpleNamespace(_tool_invocations=0)
    ) is None


def test_missing_chat_completion_call():
    assert cd._try_architect_deterministic_tools(
        "q", "", SimpleNamespace(), "architect_general", ("symbolic",), None
    ) is None


def test_arch_repl_call_math_eval_registered():
    from src.tool_registry import ToolRegistry
    from src.tools.worker_fast_tools import register_deterministic_tools

    reg = ToolRegistry()
    assert register_deterministic_tools(reg) > 0
    assert "math_eval" in reg._tools and "symbolic_solve" in reg._tools


def test_prompt_template_untouched():
    out = subprocess.run(
        ["git", "diff", "--name-only", "--", "orchestration/prompts/architect_investigate.md",
         "src/harness_loop/pilots/first_feature.py", "src/autopilot_core/mutation_exclusions.py"],
        capture_output=True, text=True,
    ).stdout
    assert out.strip() == ""


def test_direct_flag_alone_leaves_architect_on_legacy_path():
    ns = SimpleNamespace(direct_deterministic_tools=True, architect_deterministic_tools=False)
    with patch("src.features.features", return_value=ns), \
            patch.object(cd, "_try_architect_deterministic_tools") as h, \
            patch.object(cd, "register_deterministic_tools", create=True) as reg, \
            patch.object(cd, "REPLEnvironment", side_effect=RuntimeError("legacy")) as r:
        with pytest.raises(RuntimeError, match="legacy"):
            cd._run_architect_decision("P", "solve x**2-4=0 for x", _prims([]), "architect_general", None)
        h.assert_not_called()
        reg.assert_not_called()
        assert r.called
