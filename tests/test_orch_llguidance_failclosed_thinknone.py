"""Regression tests for terminal grammar rejection and Anthropic thinking controls."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import src.roles
from src.api.dependencies import dep_app_state
from src.api.models.openai import OpenAIChatResponse, OpenAIChoice, OpenAIMessage, OpenAIUsage
from src.api.routes import anthropic_compat, openai_compat
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.backends.llama_wire.results import GrammarRejection, ReasoningEffortRejection
from src.llm_primitives import LLMPrimitives
from src.model_server import InferenceRequest

ROLE = "worker_general"
PRIMARY = "http://primary.test"
FALLBACK = "http://fallback.test"
GRAMMAR = 'root ::= "ok"'
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


@pytest.fixture
def backend_factory():
    backends = []

    def make(handler, *, chat=False, url=PRIMARY):
        backend = LlamaServerBackend(ServerConfig(base_url=url, use_chat_completions=chat))
        backend.client.close()
        backend.client = httpx.Client(base_url=url, transport=httpx.MockTransport(handler))
        backends.append(backend)
        return backend

    yield make
    for backend in backends:
        backend.close()


def role_config(name):
    return SimpleNamespace(
        name=name, acceleration=SimpleNamespace(temperature=0.0), generation_defaults=None
    )


def error_response(status, message, *, kind="invalid_request_error"):
    return httpx.Response(
        status, json={"error": {"code": status, "type": kind, "message": message}}
    )


def sse(*events):
    return httpx.Response(200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events))


def success_stream():
    return sse({"content": "ok"}, {"stop": True, "stop_type": "eos"})


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("status", "message", "constraint"),
    [
        (400, "Failed to initialize samplers: failed to parse grammar", {"grammar": GRAMMAR}),
        (400, "JSON schema conversion failed: invalid reference", {"json_schema": SCHEMA}),
        (400, "Unsupported grammar keyword: something", {"grammar": GRAMMAR}),
        (500, "got exception: llg_matcher_compute_mask() failed", {"grammar": GRAMMAR}),
    ],
)
def test_http_grammar_rejection(backend_factory, chat, stream, status, message, constraint):
    handler = Mock(side_effect=lambda _: error_response(status, message))
    backend = backend_factory(handler, chat=chat)
    infer = backend.infer_stream_text if stream else backend.infer
    with pytest.raises(GrammarRejection, match="grammar|schema|llg_matcher"):
        infer(role_config(ROLE), InferenceRequest(role=ROLE, prompt="hi", **constraint))
    handler.assert_called_once()
    request = handler.call_args.args[0]
    assert request.url.path == ("/v1/chat/completions" if chat else "/completion")
    payload = json.loads(request.content)
    if "grammar" in constraint:
        assert payload["grammar"] == GRAMMAR
    elif chat:
        assert payload["response_format"]["json_schema"]["schema"] == SCHEMA
    else:
        assert payload["json_schema"] == SCHEMA


@pytest.mark.parametrize("chat", [False, True])
def test_batch_error_envelope_with_success_status(backend_factory, chat):
    backend = backend_factory(
        lambda _: httpx.Response(200, json={"error": {"type": "invalid_grammar", "code": 400}}),
        chat=chat,
    )
    with pytest.raises(GrammarRejection):
        backend.infer(role_config(ROLE), InferenceRequest(role=ROLE, prompt="hi", grammar=GRAMMAR))


@pytest.fixture
def prims(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MODEL_FALLBACK", "1")
    monkeypatch.setenv("ORCHESTRATOR_TOOL_CALL_PARSE_ERROR_RETRY", "1")
    fallback_roles = Mock(return_value=["worker_math"])
    monkeypatch.setattr(src.roles, "get_fallback_roles", fallback_roles)
    health = Mock()
    health.is_available.return_value = True
    primitives = LLMPrimitives(
        mock_mode=False,
        server_urls={ROLE: PRIMARY, "worker_math": FALLBACK},
        health_tracker=health,
    )
    return primitives, fallback_roles


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("shape", ["http", "sse_first", "sse_after_text"])
def test_rejection_never_reaches_fallback_or_endpoint_accounting(
    backend_factory, prims, chat, shape
):
    primitives, fallback_roles = prims
    attempted = []
    error = {"error": {"type": "server_error", "message": "LLGuidance matcher failed"}}
    prefix = {"choices": [{"delta": {"content": "prefix"}}]} if chat else {"content": "prefix"}

    def reject(request):
        attempted.append(json.loads(request.content))
        if shape == "http":
            return error_response(400, "Invalid grammar")
        return sse(prefix, error) if shape == "sse_after_text" else sse(error)

    fallback = Mock(side_effect=lambda _: success_stream())
    primitives._backends[ROLE] = backend_factory(reject, chat=chat)
    primitives._backends["worker_math"] = backend_factory(fallback, url=FALLBACK)
    chunks = []
    with pytest.raises(GrammarRejection):
        primitives._real_call("hi", ROLE, 32, grammar=GRAMMAR, on_chunk=chunks.append)
    assert [payload["grammar"] for payload in attempted] == [GRAMMAR]
    assert chunks == (["prefix"] if shape == "sse_after_text" else [])
    fallback_roles.assert_not_called()
    fallback.assert_not_called()
    primitives.health_tracker.record_failure.assert_not_called()
    primitives.health_tracker.record_success.assert_not_called()


@pytest.mark.parametrize("failure", ["http_500", "http_503", "read_timeout"])
def test_transient_failure_preserves_grammar_on_fallback(backend_factory, prims, failure):
    primitives, fallback_roles = prims

    def reject(request):
        assert json.loads(request.content)["grammar"] == GRAMMAR
        if failure == "read_timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        status = 503 if failure == "http_503" else 500
        return error_response(status, "Server unavailable while processing grammar")

    def complete(request):
        assert json.loads(request.content)["grammar"] == GRAMMAR
        return success_stream()

    primitives._backends[ROLE] = backend_factory(reject)
    primitives._backends["worker_math"] = backend_factory(complete, url=FALLBACK)
    assert primitives._real_call("hi", ROLE, 32, grammar=GRAMMAR) == "ok"
    fallback_roles.assert_called_once_with(ROLE)
    primitives.health_tracker.record_failure.assert_called_once_with(PRIMARY)
    primitives.health_tracker.record_success.assert_called_once_with(FALLBACK)


def test_grammar_rejection_on_fallback_ends_the_chain(backend_factory, prims):
    primitives, fallback_roles = prims
    fallback_roles.return_value = ["worker_math", "worker_summarize"]
    primary = Mock(side_effect=lambda _: error_response(503, "Server unavailable"))
    rejected = Mock(side_effect=lambda _: error_response(400, "Invalid grammar"))
    last = Mock(side_effect=lambda _: success_stream())
    primitives._backends[ROLE] = backend_factory(primary)
    primitives._backends["worker_math"] = backend_factory(rejected, url=FALLBACK)
    primitives._backends["worker_summarize"] = backend_factory(last)

    with pytest.raises(GrammarRejection, match="Invalid grammar"):
        primitives._real_call("hi", ROLE, 32, grammar=GRAMMAR)

    assert json.loads(rejected.call_args.args[0].content)["grammar"] == GRAMMAR
    primary.assert_called_once()
    rejected.assert_called_once()
    last.assert_not_called()
    primitives.health_tracker.record_failure.assert_called_once_with(PRIMARY)


@pytest.mark.parametrize("stream", [False, True])
def test_reasoning_only_does_not_rescue_without_constraint(backend_factory, stream):
    handler = Mock(
        side_effect=lambda _: (
            sse(
                {"choices": [{"delta": {"reasoning_content": "thought"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            )
            if stream
            else httpx.Response(
                200, json={"choices": [{"message": {"reasoning_content": "thought"}}]}
            )
        )
    )
    backend = backend_factory(handler, chat=True)
    infer = backend.infer_stream_text if stream else backend.infer
    result = infer(
        role_config(ROLE),
        InferenceRequest(role=ROLE, prompt="hi", grammar=GRAMMAR, n_tokens=32),
    )
    assert not result.success and result.failure_reason == "reasoning_only"
    handler.assert_called_once()


@pytest.fixture
def messages_client(monkeypatch, backend_factory):
    sent = []
    monkeypatch.setenv(anthropic_compat.ENABLED_ENV, "1")
    monkeypatch.setattr(
        "src.registry.registry_loader.chat_template_kwargs_for_role",
        lambda _: {"enable_thinking": True, "reasoning_effort": "high", "preserve_thinking": True},
    )

    def handle(request):
        payload = json.loads(request.content)
        sent.append(payload)
        if payload.get("reasoning_effort") == "max":
            return error_response(
                400,
                'reasoning_effort "max" is not supported by the chat template, supported levels: high',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    backend = backend_factory(handle, chat=True)

    async def openai(req, _request, _state):
        try:
            result = await asyncio.to_thread(
                backend.infer,
                role_config(req.model),
                InferenceRequest(role=req.model, prompt="hi", n_tokens=req.max_tokens),
            )
        except ReasoningEffortRejection as exc:
            # The OpenAI non-streaming route wraps backend exceptions this way.
            raise HTTPException(502, f"Backend failed: {exc}") from exc
        return OpenAIChatResponse(
            choices=[OpenAIChoice(message=OpenAIMessage(role="assistant", content=result.output))],
            usage=OpenAIUsage(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(openai_compat, "openai_chat_completions", openai)
    app = FastAPI()
    app.include_router(anthropic_compat.router, prefix="/v1")
    app.dependency_overrides[dep_app_state] = lambda: object()
    with TestClient(app) as client:
        yield client, sent


def post_messages(client, **options):
    return client.post(
        "/v1/messages",
        json={
            "model": "frontdoor",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            **options,
        },
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "overrides",
    [{}, {"chat_template_kwargs": {"enable_thinking": True}}, {"enable_thinking": False}],
)
def test_disabled_overrides_effort_and_keeps_only_explicit_thinking(
    messages_client, stream, overrides
):
    client, sent = messages_client
    response = post_messages(
        client,
        thinking={"type": "disabled"},
        output_config={"effort": "max"},
        stream=stream,
        **overrides,
    )
    assert response.status_code == 200
    assert sent[0]["reasoning_effort"] == "none"
    expected = {"preserve_thinking": True, "enable_thinking": False}
    expected.update(overrides.get("chat_template_kwargs", overrides))
    assert sent[0]["chat_template_kwargs"] == expected


def test_omitted_and_adaptive_effort(messages_client):
    client, sent = messages_client
    assert post_messages(client).status_code == 200
    assert "reasoning_effort" not in sent[0]
    assert sent[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert (
        post_messages(
            client, thinking={"type": "adaptive"}, output_config={"effort": "medium"}
        ).status_code
        == 200
    )
    assert sent[1]["reasoning_effort"] == "medium"
    assert sent[1]["chat_template_kwargs"]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("effort", ["turbo", "", "LOW", " high ", 3, True, None, [], {}])
def test_invalid_effort_is_http_400_without_dispatch(messages_client, effort):
    client, sent = messages_client
    response = post_messages(
        client, thinking={"type": "disabled"}, output_config={"effort": effort}
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "output_config.effort" in response.json()["error"]["message"]
    assert not sent


def test_template_rejected_effort_is_http_400(messages_client):
    client, sent = messages_client
    response = post_messages(client, stream=True, output_config={"effort": "max"})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "supported levels: high" in response.json()["error"]["message"]
    assert [payload["reasoning_effort"] for payload in sent] == ["max"]
