"""Same-role final-answer continuation after reasoning consumes the answer."""

from __future__ import annotations

import copy
import json
import time
from unittest.mock import patch

import httpx
import pytest

from src.features import get_features, reset_features, set_features
from src.model_server import InferenceRequest
from tests.support import thinking_lane_helpers as helpers

role_config = helpers.role_config
RESCUE_ENV = "ORCHESTRATOR_THINKING_EXHAUSTED_SAME_ROLE_RESCUE"


@pytest.fixture(autouse=True)
def rescue_defaults(monkeypatch):
    monkeypatch.delenv(RESCUE_ENV, raising=False)
    reset_features()
    set_features(get_features(override={"thinking_budget_headroom": True}))
    yield
    reset_features()


def run_completion(role_config, stream, rescue, *, finish="length", content="", reasoning="thought"):
    backend = helpers._backend(True)
    request = InferenceRequest(role=role_config.name, prompt="original question", n_tokens=1000)
    original = helpers._chat_response(content, reasoning)
    original.json.return_value["choices"][0]["finish_reason"] = finish
    original.json.return_value["usage"]["completion_tokens"] = 1000
    terminal = {
        "choices": [{"delta": {}, "finish_reason": finish}],
        "usage": {"completion_tokens": 1000},
    }
    lines = [
        helpers._sse({"reasoning_content": reasoning, "content": content}),
        "data: " + json.dumps(terminal),
        "data: [DONE]",
    ]
    responses = [rescue] if stream else [original, rescue]
    try:
        with (
            patch.object(backend.client, "post", side_effect=responses) as post,
            patch.object(backend.client, "stream", return_value=helpers._FakeStream(lines)) as streaming,
            patch("src.registry.registry_loader.chat_template_kwargs_for_role", return_value=helpers.REGISTRY_CTK),
        ):
            if stream:
                result = backend._infer_stream_text_chat_completions(
                    role_config, request, lambda _: None, time.time()
                )
                initial_payload = streaming.call_args.kwargs["json"]
            else:
                result = backend._infer_chat_completions(role_config, request, time.time())
                initial_payload = post.call_args_list[0].kwargs["json"]
        return result, post, initial_payload
    finally:
        backend.client.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", ["length", "stop"])
def test_continuation_success(role_config, stream, finish, caplog):
    reasoning = "discarded prefix" + "r" * 3000
    with caplog.at_level("INFO", logger="src.backends.llama_server"):
        result, post, initial = run_completion(
            role_config, stream, helpers._chat_response("  final answer \n", None),
            finish=finish, reasoning=reasoning,
        )
    assert result.success and not result.degraded
    assert result.role == role_config.name
    assert result.output == "final answer"
    assert result.failure_stage == result.failure_reason == ""
    assert result.tokens_generated == 1012
    assert result.elapsed_time > 0
    assert result.reasoning_content == reasoning
    assert "Thinking-exhausted same-role rescue succeeded" in caplog.text
    assert post.call_count == (1 if stream else 2)
    call = post.call_args
    assert call.args == ("/v1/chat/completions",)
    payload = call.kwargs["json"]
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["stream"] is False and payload["temperature"] == 0.0
    assert payload["max_tokens"] == 512
    assert 0 < call.kwargs["timeout"] <= 60
    assert payload["messages"][:-2] == initial["messages"]
    assert payload["messages"][-2] == {"role": "assistant", "content": "r" * 3000}
    assert payload["messages"][-1]["content"] == (
        "Reasoning complete. Based on your analysis above, output ONLY the final answer "
        "(or complete corrected code if requested). No preamble."
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", ["length", "stop"])
@pytest.mark.parametrize("failure", ["empty", "timeout", "http", "malformed", "unmatched", "reasoning"])
def test_rescue_failure_preserves_classification(role_config, stream, finish, failure, caplog):
    response = helpers._chat_response("", "still reasoning")
    if failure == "timeout":
        response = httpx.ReadTimeout("timed out")
    elif failure == "http":
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "unavailable", request=httpx.Request("POST", "http://test/v1/chat/completions"),
            response=httpx.Response(503),
        )
    elif failure == "malformed":
        response.json.return_value = {}
    elif failure == "unmatched":
        response = StopIteration("no second response configured")
    result, post, _ = run_completion(role_config, stream, response, finish=finish)
    assert not result.success and result.degraded
    assert result.output == ""
    assert result.failure_stage == "generation"
    assert result.failure_reason == ("thinking_exhausted" if finish == "length" else "reasoning_only")
    assert result.reasoning_content == "thought"
    assert result.tokens_generated == 1000
    assert post.call_count == (1 if stream else 2)
    assert "same-role rescue failed" in caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish", ["length", "stop"])
def test_disabled_keeps_original_result(role_config, stream, finish, monkeypatch):
    monkeypatch.setenv(RESCUE_ENV, "0")
    result, post, _ = run_completion(
        role_config, stream, helpers._chat_response("must not be used", None), finish=finish,
    )
    assert not result.success and result.degraded
    assert result.output == ""
    assert post.call_count == (0 if stream else 1)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("content,reasoning", [("answer", "thought"), ("", "")])
def test_no_rescue_for_answer_or_missing_reasoning(role_config, stream, content, reasoning):
    _, post, _ = run_completion(role_config, stream, AssertionError("unexpected rescue"),
                                 finish="stop", content=content, reasoning=reasoning)
    assert post.call_count == (0 if stream else 1)


@pytest.mark.parametrize("cap,expected", [(None, 512), (0, 512), (100, 512), (2048, 1024), (10000, 2048)])
def test_clean_payload_and_token_cap(role_config, cap, expected):
    backend = helpers._backend(True)
    payload = {
        "model": "same model", "messages": [{"role": "user", "content": "question"}],
        "max_tokens": cap, "reasoning_budget_tokens": 9999, "thinking_budget_tokens": 9999,
        "reasoning_budget": 9999, "chat_template_kwargs": {"enable_thinking": True,
        "reasoning_budget_tokens": 9999, "thinking_budget_tokens": 9999, "reasoning_budget": 9999},
        "tools": [{"type": "function"}], "tool_choice": "required", "stream_options": {},
    }
    before = copy.deepcopy(payload)

    def post(path, *, json, timeout):
        assert backend._thinking_rescue_state.active
        assert backend._attempt_thinking_exhausted_rescue(role_config, payload, "thought", 10, 2, 4) is None
        assert json["model"] == "same model"
        assert json["max_tokens"] == expected
        assert json["chat_template_kwargs"] == {"enable_thinking": False}
        assert not {"reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget",
                    "tools", "tool_choice", "stream_options"}.intersection(json)
        assert timeout == 4
        return helpers._chat_response("answer", None)

    try:
        with patch.object(backend.client, "post", side_effect=post) as mocked:
            result = backend._attempt_thinking_exhausted_rescue(role_config, payload, "thought", 10, 2, 4)
        assert mocked.call_count == 1
        assert result.success and result.tokens_generated == 22
        assert result.elapsed_time >= 2
        assert not backend._thinking_rescue_state.active
        assert payload == before
    finally:
        backend.client.close()


def test_spent_timeout_skips_http_and_clears_guard(role_config, caplog):
    backend = helpers._backend(True)
    try:
        with patch.object(backend.client, "post") as post:
            assert backend._attempt_thinking_exhausted_rescue(role_config, {}, "thought", 10, 2, 0) is None
        post.assert_not_called()
        assert not backend._thinking_rescue_state.active
        assert "No request time remaining" in caplog.text
    finally:
        backend.client.close()
