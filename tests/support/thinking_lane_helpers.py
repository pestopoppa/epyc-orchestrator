"""Shared helpers/fixtures for the thinking-roles chat-lane test family (LOOP-89 A6-14)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from src import chat_completions_roles as cc
from src.features import get_features, reset_features, set_features

THINKING_ROLES = {"architect_critic", "coder_escalation", "ingest_long_context"}
REGISTRY_CTK = {"enable_thinking": True, "reasoning_effort": "medium", "preserve_thinking": True}


@pytest.fixture(autouse=True)
def _clean_features():
    reset_features()
    yield
    reset_features()


@pytest.fixture
def flag_on():
    set_features(get_features(override={"thinking_roles_chat_lane": True}))
    yield


@pytest.fixture
def thinking_roles(monkeypatch):
    monkeypatch.setattr(cc, "thinking_chat_lane_roles", lambda: set(THINKING_ROLES))


@pytest.fixture
def role_config():
    from src.registry_loader import (
        AccelerationConfig,
        MemoryConfig,
        ModelConfig,
        PerformanceMetrics,
        RoleConfig,
    )

    return RoleConfig(
        name="architect_critic",
        tier="A",
        description="test",
        model=ModelConfig(name="m", path="m.gguf", quant="Q8_0", size_gb=1.0),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )


def _backend(use_chat_completions: bool = False):
    from src.backends.llama_server import LlamaServerBackend, ServerConfig

    return LlamaServerBackend(
        config=ServerConfig(base_url="http://test:8083", use_chat_completions=use_chat_completions)
    )


def _completion_response(content: str = "done") -> Mock:
    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.json.return_value = {
        "content": content,
        "tokens_predicted": 3,
        "tokens_evaluated": 10,
        "stop_type": "eos",
        "timings": {"prompt_ms": 1.0, "predicted_ms": 1.0, "predicted_per_second": 30.0},
    }
    return response


def _chat_response(content: str, reasoning: str | None) -> Mock:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.json.return_value = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 12},
        "timings": {"prompt_ms": 5.0, "predicted_ms": 5.0, "predicted_per_second": 30.0},
    }
    return response


def _infer(backend, role_config, request, response):
    captured: dict[str, Any] = {}

    def _post(path, json=None, timeout=None):
        captured["path"] = path
        captured["payload"] = json
        return response

    with patch.object(backend.client, "post", side_effect=_post), patch(
        "src.registry.registry_loader.chat_template_kwargs_for_role",
        return_value=REGISTRY_CTK,
    ):
        result = backend.infer(role_config, request)
    return captured, result


class _FakeStream:
    def __init__(self, lines):
        self._lines = lines
        self.status_code = 200
        self.headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield from self._lines

    def read(self):
        return b""


def _sse(delta: dict[str, Any], finish: str | None = None) -> str:
    return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})


class _FakeBackend:
    def __init__(self, reasoning: str | None):
        self.reasoning = reasoning
        self.requests: list[Any] = []

    def infer(self, role_config, request):
        from src.model_server import InferenceResult

        self.requests.append(request)
        return InferenceResult(
            role="architect_critic",
            output="OK",
            tokens_generated=2,
            generation_speed=10.0,
            elapsed_time=0.1,
            success=True,
            completion_reason="stop",
            reasoning_content=self.reasoning,
        )


def _primitives(backend):
    from src.llm_primitives import LLMPrimitives

    primitives = LLMPrimitives(mock_mode=False, server_urls={})
    primitives._backends = {"architect_critic": backend}
    return primitives


@pytest.fixture
def v1_client(monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import app
    from src.api.routes import openai_compat
    from src.api.state import get_state, reset_state

    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.delenv("ORCHESTRATOR_V1_ESCALATION", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_THINKING_ROLES_CHAT_LANE", "1")
    reset_features()
    reset_state()
    get_state()
    monkeypatch.setattr(cc, "_live_chat_completions_roles", lambda: {"frontdoor"})
    monkeypatch.setattr(cc, "thinking_chat_lane_roles", lambda: set(THINKING_ROLES))
    monkeypatch.setattr(
        openai_compat, "_servable_role_names", lambda: {"frontdoor", "architect_critic"}
    )
    registry = MagicMock()
    registry.get_role.return_value.model.name = "Qwen3.8-27B-Q8_0"
    with TestClient(app, raise_server_exceptions=False) as c:
        get_state().registry = registry
        yield c
    reset_features()


def _install(monkeypatch, answer: str, reasoning: str | None) -> MagicMock:
    import src.llm_primitives as llm_primitives_module

    primitives = MagicMock()
    primitives.llm_call.return_value = answer
    primitives.total_tokens_generated = 5
    primitives.total_prompt_tokens_reported = 0
    primitives.get_last_inference_meta.return_value = (
        {"reasoning_content": reasoning} if reasoning is not None else {}
    )
    monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
    return primitives


def _body(**kw):
    return {
        "model": "orchestrator",
        "messages": [{"role": "user", "content": "In one sentence: what is 17*23?"}],
        "max_tokens": 64,
        "x_force_role": "architect_critic",
        "x_disable_repl": True,
        **kw,
    }
