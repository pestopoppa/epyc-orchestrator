"""Wave BR-3: single-retry guard for raw tool_call leaks on the direct lane."""

import time
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct, _is_raw_tool_call_leak
from src.api.routes.chat_utils import RoutingResult
from src.config import reset_config

XML = "<tool_call>\n<function=python>\n<parameter=code>print(1)</parameter>\n</function>\n</tool_call>"
JSON = '<tool_call>\n{"name": "python", "arguments": {}}\n</tool_call>'


@pytest.fixture(autouse=True)
def _reset():
    reset_config()
    yield
    reset_config()


@pytest.mark.parametrize("text,expected", [
    (XML, True),
    (JSON, True),
    ("  \n" + JSON, True),
    ("<function=foo><parameter=x>1</parameter></function>", True),
    ("<function=foo>no params</function>", False),
    ("Use the <tool_call> tag to call tools.", False),
    ("[ERROR: backend down]", False),
    ("", False),
    ("   ", False),
    (None, False),
])
def test_is_raw_tool_call_leak(text, expected):
    assert _is_raw_tool_call_leak(text) is expected


def _run(outputs, mock_app_state, prim):
    prim.llm_call.side_effect = outputs
    request = ChatRequest(prompt="Explain the result", real_mode=True)
    routing = RoutingResult(
        task_id="wave-br", task_ir={}, use_mock=False,
        routing_decision=["frontdoor"], routing_strategy="deterministic",
    )
    with (
        patch("src.api.routes.chat_pipeline.direct_stage._should_formalize", return_value=(False, None)),
        patch("src.api.routes.chat_pipeline.direct_stage._quality_escalate", side_effect=lambda a, p, pr, r, **kw: (a, r)),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch("src.proactive_delegation.consultation_cascade.should_use_consultation_cascade", return_value=False),
    ):
        resp = _execute_direct(request, routing, prim, mock_app_state, time.perf_counter(), "frontdoor")
    return resp, prim


def test_clean_retry_replaces_leak(mock_app_state, mock_llm_primitives):
    resp, prim = _run([XML, "Plain answer."], mock_app_state, mock_llm_primitives)
    assert prim.llm_call.call_count == 2
    assert "Tools are unavailable in this mode" in prim.llm_call.call_args_list[1].args[0]
    assert resp.answer == "Plain answer."


def test_error_retry_keeps_original(mock_app_state, mock_llm_primitives):
    resp, prim = _run([XML, "[ERROR: boom]"], mock_app_state, mock_llm_primitives)
    assert prim.llm_call.call_count == 2
    assert "<tool_call>" in resp.answer


def test_exception_retry_keeps_original(mock_app_state, mock_llm_primitives):
    resp, prim = _run([XML, RuntimeError("x")], mock_app_state, mock_llm_primitives)
    assert prim.llm_call.call_count == 2
    assert "<tool_call>" in resp.answer


def test_second_leak_no_loop(mock_app_state, mock_llm_primitives):
    resp, prim = _run([XML, JSON, "never"], mock_app_state, mock_llm_primitives)
    assert prim.llm_call.call_count == 2
    assert resp.answer.lstrip().startswith("<tool_call>")


def test_clean_initial_no_retry(mock_app_state, mock_llm_primitives):
    resp, prim = _run(["Fine answer."], mock_app_state, mock_llm_primitives)
    assert prim.llm_call.call_count == 1
