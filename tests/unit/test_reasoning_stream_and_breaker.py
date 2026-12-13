"""Phase 2 A.1: reasoning-only streams never trip the breaker; per-role thinking defaults."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src.api.health_tracker import BackendHealthTracker
from src.backends.concurrency_aware import ConcurrencyAwareBackend
from src.backends.repl_thinking_budget import (
    apply_role_thinking_defaults,
    bounded_reasoning_budget,
)
from tests.support import thinking_lane_helpers as _tlh
from tests.support.thinking_lane_helpers import _backend, _FakeStream, _sse

_clean_features = _tlh._clean_features
role_config = _tlh.role_config


def _stream_result(role_config, lines):
    from src.model_server import InferenceRequest

    backend = _backend(True)
    request = InferenceRequest(role="coder_escalation", prompt="p", n_tokens=256)
    with patch.object(backend.client, "stream", return_value=_FakeStream(lines)), patch(
        "src.registry.registry_loader.chat_template_kwargs_for_role", return_value=None
    ):
        return backend.infer_stream_text(role_config, request, on_chunk=lambda _c: None)


def _record(result) -> BackendHealthTracker:
    tracker = BackendHealthTracker(failure_threshold=1)
    stub = SimpleNamespace(
        _health_tracker=tracker, _endpoint_url_for_idx=lambda _i: "http://localhost:8083"
    )
    ConcurrencyAwareBackend._record_endpoint_result(stub, 0, result)
    return tracker


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_reasoning_only_stream_does_not_trip_breaker(role_config, finish, monkeypatch):
    if finish == "length":
        monkeypatch.setenv("ORCHESTRATOR_THINKING_BUDGET_HEADROOM", "1")
        from src.features import reset_features
        reset_features()
    lines = [
        _sse({"role": "assistant", "reasoning_content": "thinking..."}),
        _sse({"content": ""}, finish),
        "data: [DONE]",
    ]
    result = _stream_result(role_config, lines)
    assert result.success is False
    assert result.failure_reason in {"reasoning_only", "thinking_exhausted"}
    assert result.reasoning_content == "thinking..."
    tracker = _record(result)
    assert tracker.is_available("http://localhost:8083")
    err = SimpleNamespace(failure_reason=result.failure_reason)
    assert tracker.classify_failure(err) != "connection_error"


def test_empty_stream_without_reasoning_still_trips_breaker():
    result = SimpleNamespace(success=False, partial=False, failure_reason="empty_generation")
    tracker = _record(result)
    assert not tracker.is_available("http://localhost:8083")


def test_transport_error_still_classified_connection_error():
    tracker = BackendHealthTracker()
    assert tracker.classify_failure(SimpleNamespace(failure_reason="connect_error")) == (
        "connection_error"
    )


def _payload(**kw: Any) -> dict[str, Any]:
    return {"messages": [], "max_tokens": kw.pop("max_tokens", 4096), **kw}


@pytest.mark.parametrize(
    "role", ["frontdoor", "worker_summarize", "worker", "worker_general", "worker_explore",
             "worker_math", "toolrunner"],
)
def test_fast_roles_default_thinking_off(role):
    payload = _payload(chat_template_kwargs={"enable_thinking": True})
    apply_role_thinking_defaults(payload, role, SimpleNamespace(extra={}))
    assert payload["chat_template_kwargs"]["enable_thinking"] is False


def test_strict_grammar_defaults_thinking_off_any_role():
    payload = _payload(json_schema={"type": "object"})
    apply_role_thinking_defaults(payload, "coder_escalation", SimpleNamespace(extra={}))
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_tokens" not in payload


def test_explicit_caller_enable_thinking_wins():
    payload = _payload(chat_template_kwargs={"enable_thinking": True})
    req = SimpleNamespace(chat_template_kwargs={"enable_thinking": True}, extra={})
    apply_role_thinking_defaults(payload, "worker_summarize", req)
    assert payload["chat_template_kwargs"]["enable_thinking"] is True


@pytest.mark.parametrize("role", ["coder_escalation", "architect_critic", "architect_general"])
@pytest.mark.parametrize("max_tokens", [32, 64, 300, 1024, 4096, 100000])
def test_specialist_budget_leaves_headroom(role, max_tokens):
    payload = _payload(max_tokens=max_tokens)
    apply_role_thinking_defaults(payload, role, SimpleNamespace(extra={}))
    budget = payload["reasoning_budget_tokens"]
    assert isinstance(budget, int) and 0 <= budget < max_tokens
    if budget:
        assert max_tokens - budget >= 256
    assert budget <= 16384


def test_specialist_clamps_unbounded_explicit_budget():
    payload = _payload(max_tokens=2048, reasoning_budget_tokens=-1)
    apply_role_thinking_defaults(payload, "architect_general", SimpleNamespace(extra={}))
    assert 0 < payload["reasoning_budget_tokens"] <= 2048 - 512


def test_specialist_thinking_disabled_untouched():
    payload = _payload(chat_template_kwargs={"enable_thinking": False})
    apply_role_thinking_defaults(payload, "coder_escalation", SimpleNamespace(extra={}))
    assert "reasoning_budget_tokens" not in payload


def test_bounded_budget_tiny_cap_is_zero():
    assert bounded_reasoning_budget(16384, 100, 256) == 0
    assert bounded_reasoning_budget(16384, 1000, 256) == 744


def test_zero_budget_disables_thinking_preserving_ctk():
    payload = _payload(max_tokens=256, chat_template_kwargs={"foo": 1})
    req = SimpleNamespace(chat_template_kwargs=None, extra={})
    apply_role_thinking_defaults(payload, "architect_general", req)
    assert payload["reasoning_budget_tokens"] == 0
    assert payload["chat_template_kwargs"] == {"foo": 1, "enable_thinking": False}


def test_zero_budget_explicit_caller_thinking_kept():
    payload = _payload(max_tokens=256, chat_template_kwargs={"enable_thinking": True})
    req = SimpleNamespace(chat_template_kwargs={"enable_thinking": True}, extra={})
    apply_role_thinking_defaults(payload, "architect_general", req)
    assert payload["reasoning_budget_tokens"] == 0
    assert payload["chat_template_kwargs"]["enable_thinking"] is True


def test_nonzero_budget_does_not_force_thinking_off():
    payload = _payload(max_tokens=512)
    req = SimpleNamespace(chat_template_kwargs=None, extra={})
    apply_role_thinking_defaults(payload, "architect_general", req)
    assert payload["reasoning_budget_tokens"] > 0
    assert "enable_thinking" not in payload.get("chat_template_kwargs", {})
