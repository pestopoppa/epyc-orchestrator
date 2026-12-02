"""Shared metered-primitives fixtures for usage-provenance tests."""

from contextlib import nullcontext
from dataclasses import replace

from src.features import features
from src.llm_primitives import LLMPrimitives
from src.model_server import InferenceResult


def metered_primitives(monkeypatch, results):
    class Server:
        def __init__(self):
            self.calls = []

        def infer(self, role, request):
            self.calls.append((request.prompt, request.n_tokens))
            result = results[len(self.calls) - 1]
            if isinstance(result, Exception):
                raise result
            return result

    server = Server()
    primitives = LLMPrimitives(mock_mode=False, model_server=server)
    # Real calls dispatch only via _backends -> _call_caching_backend (LOOP-84 D3).
    primitives._backends["worker"] = server
    primitives.bind_request_usage()
    # Bypass admission/host locks, retaining the real cache/attempt/backend seam.
    monkeypatch.setattr(primitives, "_real_call", primitives._real_call_impl)
    monkeypatch.setattr(primitives, "_should_rag", lambda role: False)
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *a, **kw: nullcontext())
    monkeypatch.setattr("src.features.features", lambda: replace(features(), content_cache=True, model_fallback=False))
    return primitives, server


def native_result(prompt=11, completion=4):
    return InferenceResult(
        role="worker", output="long answer whose chars do not define token counts", tokens_generated=99,
        generation_speed=1.0, elapsed_time=0.1, success=True,
        prompt_tokens=prompt, output_tokens_reported=completion,
        output_tokens_source="llama_server:/completion.tokens_predicted", completion_reason="stop",
    )
