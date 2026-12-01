#!/usr/bin/env python3
"""Unit tests for HS-OD-4: explicit max_tokens contract in default text REPL mode."""

from __future__ import annotations

import base64
import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api.state import get_state, reset_state
from src.features import Features, get_features, reset_features

_TINY_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").decode("ascii")


@pytest.fixture
def client(monkeypatch, request):
    flag_on = getattr(request, "param", False)
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    if flag_on:
        monkeypatch.setenv("ORCHESTRATOR_EXPLICIT_REPL_MAX_TOKENS_CONTRACT", "1")
    else:
        monkeypatch.delenv("ORCHESTRATOR_EXPLICIT_REPL_MAX_TOKENS_CONTRACT", raising=False)
    reset_features()
    reset_state()
    get_state()
    with TestClient(app, raise_server_exceptions=False) as c:
        state = get_state()
        if state.registry is None:
            state.registry = MagicMock()
        yield c
    reset_features()
    reset_state()


def _install_primitives(
    monkeypatch,
    responses: list[str] | str,
    *,
    usage_summaries: list[dict[str, Any] | None] | None = None,
    client_tool_result: dict[str, Any] | None = None,
) -> MagicMock:
    import src.llm_primitives as llm_primitives_module

    primitives = MagicMock()
    if isinstance(responses, str):
        resp_seq = [responses]
    else:
        resp_seq = list(responses)

    call_idx = {"n": 0}

    def _llm_call(*_args, **_kwargs):
        idx = call_idx["n"]
        call_idx["n"] += 1
        return resp_seq[min(idx, len(resp_seq) - 1)]

    primitives.llm_call.side_effect = _llm_call
    primitives.total_tokens_generated = 7
    primitives.get_last_inference_meta.return_value = {}

    if usage_summaries is not None:
        def _get_request_usage():
            if call_idx["n"] == 0:
                return {"completion_tokens": None, "usage_status": "unknown", "calls": []}
            idx = min(call_idx["n"] - 1, len(usage_summaries) - 1)
            return usage_summaries[idx]

        primitives.get_request_usage.side_effect = _get_request_usage
    else:
        primitives.get_request_usage.return_value = None

    if client_tool_result is not None:
        primitives.chat_completion_call.return_value = client_tool_result

    monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
    return primitives


def _extract_response_meta(response, stream: bool) -> tuple[dict[str, Any], str | None]:
    if not stream:
        payload = response.json()
        return payload.get("x_orchestrator_metadata") or {}, payload["choices"][0]["finish_reason"]
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    meta = next((e["x_orchestrator_metadata"] for e in events if "x_orchestrator_metadata" in e), {})
    finish_reason = next(
        (
            e["choices"][0]["finish_reason"]
            for e in events
            if e.get("choices") and e["choices"][0].get("finish_reason") is not None
        ),
        None,
    )
    return meta, finish_reason


def _usage_summary(
    per_call_tokens: list[int | None],
    *,
    usage_status: str = "reported",
    censored: bool = False,
) -> dict[str, Any]:
    calls = [
        {
            "call_id": f"call-{i}",
            "role": "frontdoor",
            "prompt_tokens": 10,
            "completion_tokens": tok,
            "provenance": "server_reported" if tok is not None and not censored else None,
            "censored": censored,
            "pending": False,
        }
        for i, tok in enumerate(per_call_tokens)
    ]
    complete = (
        usage_status != "unknown"
        and not censored
        and all(t is not None for t in per_call_tokens)
    )
    total_completion = sum(t for t in per_call_tokens if t is not None) if complete else None
    total_prompt = 10 * len(per_call_tokens) if complete else None
    return {
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": (
            total_prompt + total_completion
            if total_prompt is not None and total_completion is not None
            else None
        ),
        "usage_status": usage_status if complete else "unknown",
        "usage_provenance": ["server_reported"] if complete else [],
        "calls": calls,
    }


def test_flag_defaults_false():
    assert Features().explicit_repl_max_tokens_contract is False
    assert get_features().explicit_repl_max_tokens_contract is False


@pytest.mark.parametrize("stream", [False, True])
def test_default_off_preserves_legacy_repl_behavior(client, monkeypatch, stream):
    primitives = _install_primitives(monkeypatch, '"the answer"')
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 1024
    meta, finish = _extract_response_meta(resp, stream)
    assert finish == "stop"
    assert "max_tokens_semantics" not in meta
    assert "effective_n_tokens" not in meta
    assert meta["token_budget"] == {
        "requested": 64,
        "effective_value": 64,
        "effective_source": "request",
        "interpretation": "turn_count_input",
        "max_turns": 1,
        "per_outer_generation_limit": 1024,
        "total_generation_limit": None,
    }


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_enabled_enforces_max_tokens_64_and_exposes_contract_metadata(client, monkeypatch, stream):
    primitives = _install_primitives(
        monkeypatch,
        '"the answer"',
        usage_summaries=[_usage_summary([18])],
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(primitives.llm_call.call_args_list) == 1
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 64
    meta, finish = _extract_response_meta(resp, stream)
    assert finish == "stop"
    assert meta["max_tokens_semantics"] == "cumulative_generation_budget"
    assert meta["effective_n_tokens"] == 64
    assert meta["max_turns"] == 5
    assert meta["token_budget"] == {
        "requested": 64,
        "effective_value": 64,
        "effective_source": "request",
        "interpretation": "cumulative_generation_budget",
        "max_tokens_semantics": "cumulative_generation_budget",
        "effective_n_tokens": 64,
        "max_turns": 5,
        "per_outer_generation_limit": 1024,
        "total_generation_limit": 64,
        "turns_executed": 1,
        "per_turn_n_tokens": [64],
        "consumed_tokens": 18,
        "remaining_tokens": 46,
        "budget_status": "answered",
    }


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_enabled_enforces_cumulative_budget_across_turns(client, monkeypatch, stream):
    primitives = _install_primitives(
        monkeypatch,
        ["x = 1", "y = 2", 'FINAL("done")'],
        usage_summaries=[
            _usage_summary([1000]),
            _usage_summary([1000, 1000]),
            _usage_summary([1000, 1000, 300]),
        ],
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "multi-turn"}],
            "max_tokens": 2500,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    n_tokens_calls = [c.kwargs["n_tokens"] for c in primitives.llm_call.call_args_list]
    assert n_tokens_calls == [1024, 1024, 500]
    meta, finish = _extract_response_meta(resp, stream)
    assert finish == "stop"
    assert meta["effective_n_tokens"] == 1024
    assert meta["max_turns"] == 5
    assert meta["token_budget"]["per_turn_n_tokens"] == [1024, 1024, 500]
    assert meta["token_budget"]["consumed_tokens"] == 2300
    assert meta["token_budget"]["remaining_tokens"] == 200
    assert meta["token_budget"]["budget_status"] == "answered"


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_enabled_stops_on_exhaustion_with_finish_reason_length(client, monkeypatch, stream):
    primitives = _install_primitives(
        monkeypatch,
        ["step = 1", "step = 2"],
        usage_summaries=[_usage_summary([64])],
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "keep going"}],
            "max_tokens": 64,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(primitives.llm_call.call_args_list) == 1
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 64
    meta, finish = _extract_response_meta(resp, stream)
    assert finish == "length"
    assert meta["token_budget"]["budget_status"] == "exhausted"
    assert meta["token_budget"]["remaining_tokens"] == 0


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "unknown_summary",
    [
        None,
        {"completion_tokens": None, "usage_status": "unknown", "calls": []},
        {"completion_tokens": 10, "usage_status": "unknown", "calls": [{"completion_tokens": 10, "censored": True, "pending": False}]},
    ],
)
def test_enabled_stops_fail_closed_on_unknown_usage(client, monkeypatch, stream, unknown_summary):
    primitives = _install_primitives(
        monkeypatch,
        ["step = 1", 'FINAL("unreachable")'],
        usage_summaries=[unknown_summary] if unknown_summary is not None else None,
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "keep going"}],
            "max_tokens": 2500,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(primitives.llm_call.call_args_list) == 1
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 1024
    meta, finish = _extract_response_meta(resp, stream)
    # Must NOT claim length exhaustion when usage is unknown, and must NOT run turn 2.
    assert finish == "stop"
    assert meta["token_budget"]["budget_status"] == "unknown_usage"
    assert meta["token_budget"]["remaining_tokens"] is None


@pytest.mark.parametrize("client", [True], indirect=True)
def test_enabled_honors_max_completion_tokens_alias(client, monkeypatch):
    primitives = _install_primitives(
        monkeypatch,
        '"ok"',
        usage_summaries=[_usage_summary([5])],
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 64,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 64
    meta, _ = _extract_response_meta(resp, False)
    assert meta["effective_n_tokens"] == 64
    assert meta["token_budget"]["effective_source"] == "request"


@pytest.mark.parametrize("client", [False, True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_x_disable_repl_parity_preserved(client, monkeypatch, stream):
    primitives = _install_primitives(monkeypatch, "direct answer")
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "x_disable_repl": True,
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 64
    meta, _ = _extract_response_meta(resp, stream)
    assert "token_budget" not in meta
    assert "max_tokens_semantics" not in meta


@pytest.mark.parametrize("client", [False, True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_client_tool_mode_parity_preserved(client, monkeypatch, stream):
    primitives = _install_primitives(
        monkeypatch,
        "unused",
        client_tool_result={
            "content": "client answer",
            "tool_calls": [],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 5, "completion_tokens": 4},
        },
    )
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "x_tool_mode": "client",
            "x_session_id": "sess-hs-od-4",
            "stream": stream,
            "x_show_routing": True,
        },
    )
    assert resp.status_code == 200, resp.text
    assert primitives.chat_completion_call.call_args.kwargs["n_tokens"] == 64
    meta, _ = _extract_response_meta(resp, stream)
    assert "token_budget" not in meta
    assert "max_tokens_semantics" not in meta


@pytest.mark.parametrize("client", [False, True], indirect=True)
def test_image_request_422_preserved(client, monkeypatch):
    primitives = _install_primitives(monkeypatch, "should not run")
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{_TINY_PNG_B64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 64,
        },
    )
    assert resp.status_code == 422
    assert "max_tokens" in resp.text
    assert primitives.llm_call.call_count == 0
