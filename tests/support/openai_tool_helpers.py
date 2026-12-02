"""Shared constants/fakes for the /v1 client-executed tool-mode tests."""

from __future__ import annotations

from typing import Any

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
BASH_TOOL = {
    "type": "function",
    "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}},
}
MODEL_TOOL_CALL = {
    "id": "call_abc",
    "type": "function",
    "function": {"name": "read", "arguments": "{\"path\": \"README.md\"}"},
}


class _FakeBackend:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.requests: list[Any] = []
        self.stream_calls = 0

    def infer(self, role_config, request):
        from src.model_server import InferenceResult

        self.requests.append(request)
        return InferenceResult(
            role="frontdoor",
            output="",
            tokens_generated=5,
            output_tokens_reported=5,
            output_tokens_source="llama_server:/v1/chat/completions.usage.completion_tokens",
            generation_speed=10.0,
            elapsed_time=0.1,
            success=True,
            completion_reason="tool_calls",
            tool_calls=list(self.tool_calls),
        )

    def infer_stream_text(self, role_config, request, on_chunk=None):
        self.stream_calls += 1
        if on_chunk is None:
            raise AssertionError("structured tool path streamed without a chunk observer")
        from src.model_server import InferenceResult

        on_chunk("visible ")
        on_chunk("content")
        self.requests.append(request)
        return InferenceResult(
            role="frontdoor", output="visible content", tokens_generated=5,
            output_tokens_reported=5,
            output_tokens_source="llama_server:/v1/chat/completions.usage.completion_tokens",
            generation_speed=10.0, elapsed_time=0.1, success=True,
            completion_reason="tool_calls", tool_calls=list(self.tool_calls),
        )


def _real_primitives(backend):
    from src.llm_primitives import LLMPrimitives

    primitives = LLMPrimitives(mock_mode=False, server_urls={})
    primitives._backends = {"frontdoor": backend}
    return primitives
