"""Cross-lane contract tests for LlamaServerBackend (A2-22).

Parametrizes over all 4 request lanes:
  - completion_batch  (/completion, infer)
  - completion_stream (/completion, infer_stream_text)
  - chat_batch        (/v1/chat/completions, infer with use_chat_completions=True)
  - chat_stream       (/v1/chat/completions, infer_stream_text with use_chat_completions=True)

Uses httpx.MockTransport and a shared scenario table so every lane is pinned
to the same (success, partial, degraded, failure_reason, completion_reason)
contract before and after de-duplication (A2-06).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.model_server import InferenceRequest
from src.registry_loader import (
    AccelerationConfig,
    MemoryConfig,
    ModelConfig,
    PerformanceMetrics,
    RoleConfig,
)

ALL_LANES = ("completion_batch", "completion_stream", "chat_batch", "chat_stream")
STREAM_LANES = ("completion_stream", "chat_stream")


class _PartialTimeoutStream(httpx.SyncByteStream):
    """Yields initial SSE chunks, then raises httpx.ReadTimeout."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self):
        yield from self._chunks
        raise httpx.ReadTimeout("simulated stream read timeout")


def _make_role(name: str = "frontdoor") -> RoleConfig:
    return RoleConfig(
        name=name,
        tier="B",
        description="Contract test role",
        model=ModelConfig(
            name="test-model",
            path="test-model.gguf",
            quant="Q4_K_M",
            size_gb=1.0,
        ),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )


def _make_backend(lane: str, handler) -> LlamaServerBackend:
    use_chat = lane.startswith("chat_")
    backend = LlamaServerBackend(
        ServerConfig(
            base_url="http://contract.test:8080",
            timeout=10,
            num_slots=1,
            use_chat_completions=use_chat,
        )
    )
    backend.client.close()
    backend.client = httpx.Client(
        base_url="http://contract.test:8080",
        transport=httpx.MockTransport(handler),
    )
    return backend


def _invoke_lane(
    backend: LlamaServerBackend,
    lane: str,
    role: RoleConfig,
    request: InferenceRequest,
    on_chunk=None,
):
    if lane.endswith("_batch"):
        return backend.infer(role, request)
    return backend.infer_stream_text(role, request, on_chunk=on_chunk)


def _sse_lines(events: list[dict[str, Any] | str]) -> bytes:
    out: list[str] = []
    for ev in events:
        if isinstance(ev, str):
            out.append(f"data: {ev}\n\n")
        else:
            out.append(f"data: {json.dumps(ev)}\n\n")
    return "".join(out).encode("utf-8")


def _scenario_response(lane: str, scenario: str) -> httpx.Response:
    is_chat = lane.startswith("chat_")
    is_stream = lane.endswith("_stream")

    if scenario == "ok":
        if is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Hello world"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                    "timings": {
                        "prompt_ms": 5.0,
                        "predicted_ms": 15.0,
                        "predicted_per_second": 200.0,
                        "cache_n": 4,
                    },
                },
            )
        if is_chat and is_stream:
            body = _sse_lines(
                [
                    {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]},
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                        "timings": {
                            "prompt_ms": 5.0,
                            "predicted_ms": 15.0,
                            "predicted_per_second": 200.0,
                            "cache_n": 4,
                        },
                    },
                    "[DONE]",
                ]
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if not is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "content": "Hello world",
                    "tokens_predicted": 3,
                    "tokens_evaluated": 12,
                    "stop": True,
                    "stop_type": "stop",
                    "timings": {
                        "prompt_ms": 5.0,
                        "predicted_ms": 15.0,
                        "predicted_per_second": 200.0,
                        "cache_n": 4,
                    },
                },
            )
        body = _sse_lines(
            [
                {"content": "Hello ", "stop": False},
                {
                    "content": "world",
                    "stop": True,
                    "stop_type": "stop",
                    "tokens_predicted": 3,
                    "tokens_evaluated": 12,
                    "timings": {
                        "prompt_ms": 5.0,
                        "predicted_ms": 15.0,
                        "predicted_per_second": 200.0,
                        "cache_n": 4,
                    },
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    if scenario == "http_400_overflow":
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "type": "exceed_context_size_error",
                    "message": "request (5000 tokens) exceeds the available context size (4096 tokens)",
                    "n_prompt_tokens": 5000,
                    "n_ctx": 4096,
                }
            },
        )

    if scenario == "http_500":
        return httpx.Response(500, text="internal server failure")

    if scenario == "in_band_sse_error":
        body = _sse_lines([{"error": {"message": "KV pool exhausted", "code": 500}}])
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    if scenario == "read_timeout_partial":
        if is_chat:
            first = _sse_lines(
                [{"choices": [{"delta": {"content": "partial chunk"}, "finish_reason": None}]}]
            )
        else:
            first = _sse_lines([{"content": "partial chunk", "stop": False}])
        return httpx.Response(
            200,
            stream=_PartialTimeoutStream([first]),
            headers={"content-type": "text/event-stream"},
        )

    if scenario == "read_timeout_empty":
        return httpx.Response(
            200,
            stream=_PartialTimeoutStream([]),
            headers={"content-type": "text/event-stream"},
        )

    if scenario == "length_below_max_tokens":
        if is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "cut short"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                },
            )
        if is_chat and is_stream:
            body = _sse_lines(
                [
                    {"choices": [{"delta": {"content": "cut short"}, "finish_reason": "length"}]},
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 50}},
                    "[DONE]",
                ]
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if not is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "content": "cut short",
                    "tokens_predicted": 50,
                    "tokens_evaluated": 100,
                    "stop": True,
                    "stop_type": "limit",
                    "truncated": True,
                },
            )
        body = _sse_lines(
            [
                {
                    "content": "cut short",
                    "stop": True,
                    "stop_type": "limit",
                    "truncated": True,
                    "tokens_predicted": 50,
                    "tokens_evaluated": 100,
                }
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    if scenario == "usage_nulls":
        if is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": None, "completion_tokens": None},
                },
            )
        if is_chat and is_stream:
            body = _sse_lines(
                [
                    {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": None, "completion_tokens": None}},
                    "[DONE]",
                ]
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if not is_chat and not is_stream:
            return httpx.Response(
                200,
                json={
                    "content": "ok",
                    "tokens_predicted": None,
                    "tokens_evaluated": None,
                    "stop": True,
                    "stop_type": "stop",
                },
            )
        body = _sse_lines(
            [
                {
                    "content": "ok",
                    "stop": True,
                    "stop_type": "stop",
                    "tokens_predicted": None,
                    "tokens_evaluated": None,
                }
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    raise ValueError(f"Unknown scenario: {scenario}")


# Shared contract table:
# scenario -> (success, partial, degraded, failure_reason, completion_reason)
ALL_LANE_SCENARIOS = [
    ("ok", (True, False, False, "", "stop")),
    ("http_400_overflow", (False, False, True, "context_overflow", "context_overflow")),
    ("http_500", (False, False, False, "http_status", "http_error")),
    ("length_below_max_tokens", (True, False, False, "", "context_limit")),
    ("usage_nulls", (True, False, False, "", "stop")),
]

STREAM_ONLY_SCENARIOS = [
    ("in_band_sse_error", (False, False, True, "server_error", "server_error")),
    ("read_timeout_partial", (False, True, True, "read_timeout", "read_timeout_partial")),
    ("read_timeout_empty", (False, False, False, "timeout", "timeout")),
]


@pytest.mark.parametrize("lane", ALL_LANES)
@pytest.mark.parametrize("scenario,expected", ALL_LANE_SCENARIOS)
def test_cross_lane_contract_all_lanes(lane: str, scenario: str, expected: tuple) -> None:
    """Every lane must produce identical terminal flags for shared scenarios."""
    role = _make_role()
    request = InferenceRequest(role="frontdoor", prompt="Say hello", n_tokens=200)
    backend = _make_backend(lane, lambda _req: _scenario_response(lane, scenario))
    try:
        res = _invoke_lane(backend, lane, role, request)
    finally:
        backend.close()

    actual = (
        res.success,
        res.partial,
        res.degraded,
        res.failure_reason,
        res.completion_reason,
    )
    assert actual == expected, f"lane={lane} scenario={scenario} got={actual} expected={expected}"
    if scenario == "ok":
        assert res.output == "Hello world"
    if scenario == "usage_nulls":
        assert res.output == "ok"


@pytest.mark.parametrize("lane", STREAM_LANES)
@pytest.mark.parametrize("scenario,expected", STREAM_ONLY_SCENARIOS)
def test_cross_lane_contract_stream_lanes(lane: str, scenario: str, expected: tuple) -> None:
    """Both streaming lanes must share identical SSE error and read-timeout semantics."""
    role = _make_role()
    request = InferenceRequest(role="frontdoor", prompt="Say hello", n_tokens=200)
    received: list[str] = []
    backend = _make_backend(lane, lambda _req: _scenario_response(lane, scenario))
    try:
        res = _invoke_lane(backend, lane, role, request, on_chunk=received.append)
    finally:
        backend.close()

    actual = (
        res.success,
        res.partial,
        res.degraded,
        res.failure_reason,
        res.completion_reason,
    )
    assert actual == expected, f"lane={lane} scenario={scenario} got={actual} expected={expected}"
    if scenario == "read_timeout_partial":
        assert res.output == "partial chunk"
        assert received == ["partial chunk"]
        assert res.failure_stage == "stream_read"
    elif scenario == "read_timeout_empty":
        assert res.output == ""
        assert res.error_message is not None and len(res.error_message) > 0
        assert res.failure_stage == "stream_read"
