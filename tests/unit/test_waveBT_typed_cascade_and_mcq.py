"""Typed frontdoor wire formats and post-reasoning option resolution."""

import json
import time
from unittest.mock import Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends import repl_thinking_budget as budget
from src.proactive_delegation import consultation_cascade as cascade


@pytest.fixture(autouse=True)
def isolated_flags(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CASCADE_TYPED_SCHEMA", "1")
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", "fallback")
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "0")
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE", "0")


def test_seed_schema_and_rendering(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "1")
    data = {"constraints": ["one choice"], "eliminated": ["A"], "strategy": "compare"}
    call = Mock(return_value=json.dumps(data))
    prompt = "Question: Which?\nA) one\nB) two"
    result = cascade.prepend_initial_analysis(call, prompt)
    assert call.call_args.kwargs["json_schema"] == cascade.SEED_SCHEMA
    assert call.call_args.kwargs["enable_thinking"] is False
    assert "Constraints: one choice\nEliminated: A\nStrategy: compare" in result
    assert result.endswith(prompt)


@pytest.mark.parametrize("typed", [True, False])
def test_distillation_schema_and_full_question(monkeypatch, typed):
    monkeypatch.setenv("ORCHESTRATOR_CASCADE_TYPED_SCHEMA", "1" if typed else "0")
    question = "Which?\nA) first\n\nB) second " + "detail " * 400
    calls = []

    def call(prompt, **kwargs):
        calls.append((prompt, kwargs))
        if len(calls) == 1:
            return json.dumps({"key_facts": ["keep --flag=3"], "summary": "compare choices"})
        return "uncertain" if len(calls) == 2 else "B"

    result = cascade.run_tier2_first_consultation(call, f"Context --flag=3\n\nQuestion: {question}")
    assert ("json_schema" in calls[0][1]) is typed
    if typed:
        assert calls[0][1]["json_schema"] == cascade.DISTILLATION_SCHEMA
        assert "compare choices" in calls[1][0]
        assert "keep --flag=3" in calls[1][0]
    assert question.strip() in calls[1][0]
    assert question.strip() in calls[2][0]
    assert calls[-1][1]["enable_thinking"] is True
    assert calls[-1][1]["max_tokens"] == 3072
    assert result.answer == "B"


@pytest.mark.parametrize("schema", [cascade.SEED_SCHEMA, cascade.DISTILLATION_SCHEMA])
@pytest.mark.parametrize(
    "error", [TypeError("unexpected json_schema"), ValueError("unsupported schema")]
)
def test_schema_rejection_retries_plain(schema, error):
    call = Mock(side_effect=[error, "legacy text"])
    raw, data = cascade._typed_frontdoor(call, "plain", schema, "typed", enable_thinking=False)
    assert (raw, data) == ("legacy text", None)
    assert "json_schema" not in call.call_args.kwargs
    assert call.call_args.args == ("plain",)


@pytest.mark.parametrize("raw", ["legacy text", "{bad", "{}", '{"key_facts": [1], "summary": "x"}'])
def test_invalid_json_uses_legacy_result(raw):
    call = Mock(return_value=raw)
    assert cascade._typed_frontdoor(call, "plain", cascade.DISTILLATION_SCHEMA, "typed") == (
        raw,
        None,
    )
    assert call.call_count == 1


@pytest.mark.parametrize(
    "mode,output,expected,calls",
    [
        ("fallback", "<think>compare all</think>B", "B", 0),
        ("fallback", "compare all</think>B", "B", 0),
        ("fallback", "<think>compare all", "J", 1),
        ("fallback", "<think>compare all</think>", "J", 1),
        ("fallback", "", "J", 1),
        ("fallback", "A or B", "J", 1),
        ("fallback", "Answer: B", "B", 0),
        ("always", "<think>compare all</think>B", "J", 1),
        ("always", "B", "B", 0),
        ("off", "<think>compare all</think>B", "<think>compare all</think>B", 0),
    ],
)
def test_mcq_modes(monkeypatch, mode, output, expected, calls):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", mode)
    seen = []

    def call(prompt, **kwargs):
        seen.append((prompt, kwargs, budget.current_thinking_controls()))
        return "J"

    primitive = Mock(llm_call=Mock(side_effect=call))
    assert (
        direct_stage._mcq_final(
            primitive, "complete question", output, "architect_general", list("ABCDEFGHIJ")
        )
        == expected
    )
    assert len(seen) == calls
    if calls:
        prompt, kwargs, controls = seen[0]
        assert "complete question" in prompt
        if "compare all" in output:
            assert "compare all" in prompt
        assert (
            kwargs["grammar"]
            == 'root ::= "A" | "B" | "C" | "D" | "E" | "F" | "G" | "H" | "I" | "J"'
        )
        assert kwargs["n_tokens"] == 4
        assert controls["enable_thinking"] is False
        assert controls["reasoning_budget_tokens"] == 0


@pytest.mark.parametrize(
    "outcome", [TypeError("grammar"), RuntimeError("unavailable"), "prose", "C"]
)
def test_mcq_failure_retains_original(outcome):
    primitive = Mock()
    if isinstance(outcome, Exception):
        primitive.llm_call.side_effect = outcome
    else:
        primitive.llm_call.return_value = outcome
    output = "<think>private trace</think>A or B"
    assert (
        direct_stage._mcq_final(primitive, "question", output, "architect_general", ["A", "B"])
        == output
    )


def _execute(monkeypatch, primitives, state, prompt):
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda _: (False, None))
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, pr, r, **kw: (a, r))
    monkeypatch.setattr(direct_stage, "score_completed_task", lambda *a, **k: None)
    request = ChatRequest(prompt=prompt, real_mode=True, max_tokens=3000)
    routing = RoutingResult(
        task_id="typed",
        task_ir={},
        use_mock=False,
        routing_decision=["architect_general"],
        routing_strategy="test",
    )
    return direct_stage._execute_direct(
        request, routing, primitives, state, time.perf_counter(), "architect_general"
    )


def test_direct_reasoning_then_grammar(monkeypatch, mock_llm_primitives, mock_app_state):
    seen = []

    def call(prompt, **kwargs):
        seen.append((prompt, kwargs, budget.current_thinking_controls()))
        return "<think>compare every option" if len(seen) == 1 else "E"

    mock_llm_primitives.llm_call.side_effect = call
    result = _execute(
        monkeypatch,
        mock_llm_primitives,
        mock_app_state,
        "Which?\n" + "\n".join(f"{c}) value" for c in "ABCDE"),
    )
    assert result.answer == "E"
    assert len(seen) == 2
    assert seen[0][1]["n_tokens"] == 3000
    assert seen[0][2]["enable_thinking"] is True
    assert seen[0][2]["reasoning_budget_tokens"] == 2488
    assert not seen[0][1].get("grammar")
    assert seen[1][1]["n_tokens"] == 4
    assert seen[1][1]["grammar"] == 'root ::= "A" | "B" | "C" | "D" | "E"'
    assert "compare every option" in seen[1][0]
    assert seen[1][2]["enable_thinking"] is False


def test_seed_schema_reaches_wire(monkeypatch, mock_llm_primitives, mock_app_state):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "1")
    mock_llm_primitives.llm_call.side_effect = [
        json.dumps({"constraints": [], "eliminated": [], "strategy": "compare"}),
        "Solved",
    ]
    result = _execute(monkeypatch, mock_llm_primitives, mock_app_state, "Explain the constraints")
    calls = mock_llm_primitives.llm_call.call_args_list
    assert result.answer == "Solved"
    assert calls[0].kwargs["json_schema"] == cascade.SEED_SCHEMA
    assert "[Initial Analysis]" in calls[1].args[0]
    assert calls[1].kwargs["json_schema"] is None
