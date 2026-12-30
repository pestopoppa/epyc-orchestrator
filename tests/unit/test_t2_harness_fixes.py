"""Regression coverage for the T2 harness and scorer fixes."""

import time

import pytest

from scripts.benchmark import debug_scorer
from scripts.benchmark.dataset_adapter_modules.coding import CRUXEvalAdapter
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.prompt_builders.code_utils import ENV_EXPLICIT_FINAL, auto_wrap_final


@pytest.mark.parametrize(
    "code",
    [
        'result = CALL("web_search", query="example")',
        'answer = json.loads(CALL("web_research", query="example"))',
        'result = CALL("run_python_code", code="print(1)")',
        'answer = web_research("example")',
        'result = tools.call("web_search")',
    ],
)
def test_tool_calls_in_alias_assignments_are_not_wrapped(monkeypatch, code):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "tools")
    assert auto_wrap_final(code) == code


@pytest.mark.parametrize("code", ["answer = 42", 'result = "done"', "result = compute_answer()"])
def test_answer_aliases_are_wrapped(monkeypatch, code):
    monkeypatch.setenv(ENV_EXPLICIT_FINAL, "tools")
    assert auto_wrap_final(code) == f"FINAL({code})"


@pytest.mark.parametrize(
    "instruction",
    [
        "Return valid JSON.",
        "End with solution = <value>.",
        "Include checkpoint_indices.",
        "Use Q1: ... and Q2: ...",
        "Follow the object schema.",
        "Follow the array schema.",
        "Follow the dict schema.",
    ],
)
def test_structured_prompt_skips_mcq_detection(monkeypatch, instruction):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP", "1")
    options = "Choose one:\n(A) one\n(B) two"
    assert direct_stage._is_mcq_prompt(options)
    assert direct_stage._concise_lookup_hint(options)
    assert not direct_stage._is_mcq_prompt(f"{instruction}\n{options}")
    assert not direct_stage._concise_lookup_hint(f"{instruction}\n{options}")


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ('The result is 42.\n<tool_call>\n{"name":"search"}\n</tool_call>', "The result is 42."),
        ('<function=search>{"query":"example"}</function>\n<answer>42', "<answer>42</answer>"),
        ("<tool_call>{}</tool_call>", "<tool_call>{}</tool_call>"),
    ],
)
def test_direct_tool_call_leak(monkeypatch, mock_llm_primitives, mock_app_state, completion, expected):
    request = ChatRequest(prompt="Explain the result", real_mode=True)
    routing = RoutingResult(
        task_id="t2-harness",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="deterministic",
    )
    mock_llm_primitives.llm_call.return_value = completion
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda *_: (False, None))
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, pr, r, **kw: (a, r))
    monkeypatch.setattr(direct_stage, "score_completed_task", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    response = direct_stage._execute_direct(
        request, routing, mock_llm_primitives, mock_app_state, time.perf_counter(), "frontdoor"
    )
    assert response.answer == expected


def test_judge_receives_balanced_boxed_answer(monkeypatch):
    expression = r"\theta_0 \left(\frac{x_0}{x}\right)^{3/4}"

    def judge(prompt, config, **kwargs):
        assert f"CANDIDATE ANSWER:\n{expression}\n\n" in prompt
        return "true"

    monkeypatch.setattr(debug_scorer, "request_llm_judge_text", judge)
    assert debug_scorer._score_llm_judge(rf"Therefore \boxed{{{expression}}}", "reference", {})


@pytest.mark.parametrize(
    ("answer", "expected", "matches"),
    [
        ('{"b": [2], "a": 1}', '{"a": 1, "b": [2]}', True),
        ("```json\n[1, 2]\n```", "[1, 2]", True),
        ("[2, 1]", "[1, 2]", False),
    ],
)
def test_structural_match_with_bare_json(answer, expected, matches):
    assert debug_scorer._score_structural_exact_match(answer, expected, {}) is matches


@pytest.mark.parametrize("answer", ["[1, 2] extra", "1"])
def test_structural_match_rejects_non_container_or_trailing_prose(answer):
    with pytest.raises(debug_scorer.AnswerParseError):
        debug_scorer._score_structural_exact_match(answer, "[1, 2]", {})


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('f(")))))", 3)', '")))))", 3'),
        ("f((1, 'a'))", "1, 'a'"),
        ("(1, 'a')", "1, 'a'"),
        ("f((1, 'a'))", "(1, 'a')"),
        (r'f("a\")))", 3)', r'"a\")))", 3'),
    ],
)
def test_cruxeval_wrapper_is_quote_aware_and_opt_in(answer, expected):
    tagged = f"<answer>{answer}</answer>"
    assert debug_scorer._score_exact_match(tagged, expected, {"unwrap_call_wrapper": True})
    assert not debug_scorer._score_exact_match(tagged, expected, {})


def test_cruxeval_input_prompt_enables_wrapper_scoring():
    adapter = CRUXEvalAdapter()
    adapter._raw_dataset = [{"code": "def f(x, y): return x", "input": "1, 'a'", "output": "1"}]
    row = adapter._input_prompt(0)
    assert "For f(1, 'a') answer <answer>1, 'a'</answer>" in row["prompt"]
    assert row["scoring_config"]["unwrap_call_wrapper"] is True
    assert "unwrap_call_wrapper" not in adapter._output_prompt(0)["scoring_config"]
