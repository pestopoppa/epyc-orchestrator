"""Wave BT-1: typed decisions in delegation (MCQ-misroute enum + Phase-A think->typed)."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes import chat_delegation_decision as decision

MCQ_Q = "Which is largest?\nA) 1\nB) 2\nC) 3\nD) 4"
INVESTIGATE = {
    "mode": "investigate",
    "answer": "",
    "brief": "look it up",
    "delegate_to": "coder_escalation",
    "delegate_mode": "react",
}


def _guard(prim, question=MCQ_Q):
    return decision._apply_decision_guards(dict(INVESTIGATE), question, 0, prim, "architect_x")


# ── SITE #1: MCQ misroute ───────────────────────────────────────────────


def test_option_letters_default_and_extended():
    assert decision._mcq_option_letters(MCQ_Q) == ["A", "B", "C", "D"]
    ext = MCQ_Q + "\nE) 5\nF) 6\nH) 8"
    assert decision._mcq_option_letters(ext) == ["A", "B", "C", "D", "E", "F"]
    assert decision._mcq_letter_grammar(["A", "B"]) == 'root ::= "A" | "B"'


def test_mcq_native_typed_one_token_grammar(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_MCQ_MISROUTE_NATIVE_TYPED", raising=False)
    prim = MagicMock()
    prim.llm_call.return_value = "C"
    out = _guard(prim)
    assert out["mode"] == "direct" and out["answer"] == "C"
    assert prim.llm_call.call_count == 1
    kw = prim.llm_call.call_args.kwargs
    assert kw["n_tokens"] == 4
    assert kw["grammar"] == 'root ::= "A" | "B" | "C" | "D"'


def test_mcq_native_invalid_falls_back_to_legacy(monkeypatch):
    prim = MagicMock()
    prim.llm_call.side_effect = ["zzz", "D|B"]
    out = _guard(prim)
    assert out["answer"] == "B" and prim.llm_call.call_count == 2
    assert "grammar" not in prim.llm_call.call_args_list[1].kwargs


def test_mcq_native_raise_falls_back_to_legacy():
    prim = MagicMock()
    prim.llm_call.side_effect = [RuntimeError("grammar unsupported"), "D|A"]
    assert _guard(prim)["answer"] == "A"


def test_mcq_native_env_off_uses_legacy_only(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MCQ_MISROUTE_NATIVE_TYPED", "0")
    prim = MagicMock()
    prim.llm_call.return_value = "D|D"
    assert _guard(prim)["answer"] == "D"
    assert "grammar" not in prim.llm_call.call_args.kwargs


# ── SITE #2: Phase-A think -> typed ─────────────────────────────────────


def _typed(action="direct", answer="", brief="", to="", mode=""):
    return json.dumps(
        {"action": action, "answer": answer, "brief": brief, "delegate_to": to, "delegate_mode": mode}
    )


@pytest.fixture
def runtime(monkeypatch):
    prim = MagicMock()
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    prim._early_stop_check = None
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(is_final=False, output="42", error="")
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    return prim


def _run(prim, tele=None):
    return delegation._run_architect_decision(
        "Decide", "Question", prim, "architect_general", None, telemetry=tele
    )


def test_mode_parsing(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    assert decision.phase_a_typed_decision_mode() == "shadow"
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "ENFORCE")
    assert decision.phase_a_typed_decision_mode() == "enforce"
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "bogus")
    assert decision.phase_a_typed_decision_mode() == "shadow"


def test_schema_reuses_repair_enums():
    schema = decision._phase_a_typed_schema()
    assert schema["properties"]["action"]["enum"] == ["direct", "delegate", "compute"]
    repair = decision._decision_repair_schema()["properties"]
    assert schema["properties"]["delegate_to"] == repair["delegate_to"]


@pytest.mark.parametrize(
    "bad",
    [
        _typed(answer="D|B"),
        _typed(answer=""),
        _typed(answer="<answer>x</answer>"),
        _typed(answer="<think>hmm"),
        _typed("delegate", brief=""),
        _typed("delegate", brief="x", to="not_a_role"),
        "not json",
        "[ERROR: down]",
    ],
)
def test_coerce_rejects_leaks(bad):
    assert decision._coerce_typed_phase_a(bad) is None


def test_reasoning_summary_tails_think():
    raw = "<think>" + "x" * 3000 + "ANSWER IS 9"
    assert decision.phase_a_reasoning_summary(raw).endswith("ANSWER IS 9")
    assert len(decision.phase_a_reasoning_summary(raw)) == 2000


def test_shadow_clean_parse_adds_no_call(runtime, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    runtime.llm_call.return_value = "<think>ok</think>D|42"
    tele: dict = {}
    assert _run(runtime, tele)[0] == "D|42"
    assert runtime.llm_call.call_count == 1 and "phase_a_typed_decision" not in tele


def test_shadow_recoverable_miss_keeps_nudge(runtime, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    runtime.llm_call.side_effect = ["D|", "D|7"]
    assert _run(runtime)[0] == "D|7"
    assert runtime.llm_call.call_count == 2


def test_shadow_terminal_miss_uses_typed(runtime, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    runtime.llm_call.side_effect = ["D|", "<think>so it is 12", _typed(answer="12")]
    tele: dict = {}
    response, _turns, _tools, reason = _run(runtime, tele)
    assert response == "<answer>12</answer>" and reason is None
    first, second = runtime.llm_call.call_args_list[:2]
    # Reasoning calls untouched: no grammar/schema, full skip_suffix + budget.
    for call in (first, second):
        assert "json_schema" not in call.kwargs and "grammar" not in call.kwargs
        assert call.kwargs["skip_suffix"] is True
    typed_call = runtime.llm_call.call_args_list[2]
    assert typed_call.kwargs["json_schema"]["properties"]["action"]
    assert "so it is 12" in typed_call.args[0]
    rec = tele["phase_a_typed_decision"][0]
    assert rec["trigger"] == "terminal_miss" and rec["used"] and rec["action"] == "direct"
    assert decision.resolve_architect_decision(
        response, primitives=runtime, architect_role="architect_general"
    )["answer"] == "12"


def test_shadow_terminal_miss_invalid_typed_fails_open(runtime, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    runtime.llm_call.side_effect = ["D|", "D|", "garbage"]
    response, *_rest, reason, _detail = _run(runtime)
    assert response is None and reason == "unparseable_output"


def test_enforce_first_miss_uses_typed_delegate(runtime, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "enforce")
    role = sorted(delegation._valid_delegate_roles())[0]
    runtime.llm_call.side_effect = ["D|", _typed("delegate", brief="sum it", to=role, mode="repl")]
    response = _run(runtime)[0]
    parsed = decision._parse_native_architect_decision(response)
    assert parsed["mode"] == "investigate" and parsed["brief"] == "sum it"
    assert parsed["delegate_to"] == role and parsed["delegate_mode"] == "repl"


def test_enforce_compute_falls_back_to_nudge(runtime, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "enforce")
    runtime.llm_call.side_effect = ["D|", _typed("compute"), "D|5"]
    assert _run(runtime)[0] == "D|5"


def test_off_mode_never_calls_typed(runtime, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "off")
    runtime.llm_call.return_value = "D|"
    assert _run(runtime)[0] is None
    assert all("json_schema" not in c.kwargs for c in runtime.llm_call.call_args_list)


def test_synthesis_never_calls_typed(runtime, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "enforce")
    runtime.llm_call.return_value = "D|"
    response = delegation._run_architect_decision(
        "Decide", "Question", runtime, "architect_general", None, synthesis=True
    )[0]
    assert response is None
    assert all("json_schema" not in c.kwargs for c in runtime.llm_call.call_args_list)

