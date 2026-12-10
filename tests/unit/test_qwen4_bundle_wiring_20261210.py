"""CPU-only regression coverage for the default-off bundle caller wiring."""

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as rd
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.backends.llama_wire import build_chat_payload
from src.config.model_capability_cards import (
    CapabilityCards,
    get_model_sampler,
    load_model_capability_cards,
)
from src.features import get_features
from src.llm_primitives.phase_sampler import role_reasoning_budget
from src.model_server import InferenceRequest
from src.registry_loader import RegistryLoader


@pytest.fixture(autouse=True)
def isolated_toggles(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DECODE_RATE_TIMEOUT", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET", raising=False)
    monkeypatch.setattr(rd, "role_timeout_for", lambda _: 600)
    flags = replace(get_features(), derived_prefill_timeout=False, ingest_triviality_guard=False)
    monkeypatch.setattr(rd, "features", lambda: flags)


@pytest.mark.parametrize("toggle", [None, "0", "true"])
def test_decode_off_never_reads_metadata(monkeypatch, toggle):
    if toggle is not None:
        monkeypatch.setenv("ORCHESTRATOR_DECODE_RATE_TIMEOUT", toggle)
    registry = Mock()
    request = ChatRequest(prompt="hi", max_tokens=30001)
    assert rd.resolve_decode_estimate(request, ["frontdoor"], registry) is None
    registry.get_role.assert_not_called()
    assert rd.resolve_timeout(request, ["frontdoor"]) == 600


def test_decode_card_rate_and_request_clamp(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DECODE_RATE_TIMEOUT", "1")
    cfg = SimpleNamespace(model=SimpleNamespace(name="Qwen4-35B-A3B"))
    registry = SimpleNamespace(get_role=lambda _: cfg)
    request = ChatRequest(prompt="hi", max_tokens=30001)
    estimate = rd.resolve_decode_estimate(request, ["frontdoor"], registry)
    assert estimate == (30001, 35.0)
    assert rd.resolve_timeout(request, ["frontdoor"], estimate) == math.ceil(30001 / 35 * 1.25)
    request.timeout_s = 30
    assert rd.resolve_timeout(request, ["frontdoor"], estimate) == 30
    cfg.performance = SimpleNamespace(slot_tps=60.0)
    assert rd.resolve_decode_estimate(request, ["frontdoor"], registry) == (30001, 60.0)


@pytest.mark.parametrize("rate", [None, 0, -1, math.nan, math.inf, True])
def test_decode_missing_invalid_metadata(monkeypatch, rate):
    monkeypatch.setenv("ORCHESTRATOR_DECODE_RATE_TIMEOUT", "1")
    cfg = SimpleNamespace(performance=SimpleNamespace(slot_tps=rate))
    registry = SimpleNamespace(get_role=lambda _: cfg)
    assert rd.resolve_decode_estimate(ChatRequest(prompt="hi"), ["frontdoor"], registry) == (
        32768,
        35.0,
    )
    assert rd.resolve_decode_estimate(ChatRequest(prompt="hi", max_tokens=20001), [], None) == (
        20001,
        35.0,
    )


def test_cards_and_sampler_backwards_compatibility():
    cards = load_model_capability_cards()
    qwen = cards.models["Qwen4-35B-A3B"]
    assert (qwen.quant, qwen.family, qwen.arch_type, qwen.device) == (
        "Q8_0",
        "Qwen4",
        "moe",
        "MI210#0 (NUMA 1)",
    )
    assert qwen.spec_dec_recipe.method == "draft-mtp"
    assert get_model_sampler(qwen.model_id).model_dump() == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
    }
    assert qwen.sampler_source == "HARNESS-QWEN4-SAMPLER-AB-1, EIR@f431f4287"
    assert get_model_sampler("Qwen3.6-35B-A3B") is None
    deepseek = cards.models["DeepSeek-V4.1-Flash"]
    assert deepseek.device == "EPYC 9655 96T"
    assert "LLAMA_DSV41_SPARSE=1" in deepseek.policy_quirks
    assert "fallback: Qwen3.8-Flash-Next" in deepseek.policy_quirks
    data = cards.model_dump()
    data["models"][qwen.model_id]["sampler"]["top_p"] = 1.1
    with pytest.raises(ValidationError):
        CapabilityCards.model_validate(data)


@pytest.fixture
def wire():
    backend = LlamaServerBackend(config=ServerConfig(base_url="http://unused.invalid"))
    cfg = RegistryLoader().get_role("frontdoor")

    def build(role, lane, request=None):
        cfg.name = role
        request = request or InferenceRequest(role=role, prompt="hello", n_tokens=30001)
        if lane == "native":
            return backend._build_payload(cfg, request)
        payload, _, _ = build_chat_payload(
            cfg,
            request,
            base_url=backend.config.base_url,
            stream=lane == "stream",
            apply_sampling=backend._apply_deterministic_sampling,
            apply_schema=backend._apply_schema_constraint,
            chat_payload_fn=lambda req: req.chat_payload,
            cache_prompt_fn=lambda _: True,
            apply_pinned_slot_fn=lambda *_: None,
            chat_template_kwargs_fn=lambda *_: None,
        )
        return payload

    return build


@pytest.mark.parametrize("lane", ["native", "chat", "stream"])
def test_budget_off_payload_identical(monkeypatch, wire, lane):
    original = wire("frontdoor", lane)
    assert "reasoning_budget_tokens" not in original
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET", "0")
    assert wire("frontdoor", lane) == original


@pytest.mark.parametrize("lane", ["native", "chat", "stream"])
@pytest.mark.parametrize(
    "role,budget",
    [
        ("frontdoor", 8192),
        ("worker_general", 8192),
        ("worker_explore", 8192),
        ("architect_general", 16384),
        ("architect_critic", 16384),
        ("architect_coding", 16384),
        ("coder_escalation", 16384),
    ],
)
def test_budget_roles_on_live_builders(monkeypatch, wire, lane, role, budget):
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET", "1")
    assert wire(role, lane)["reasoning_budget_tokens"] == budget


@pytest.mark.parametrize("lane", ["native", "chat", "stream"])
@pytest.mark.parametrize("explicit", [-1, 0, 512])
def test_explicit_caller_budget(monkeypatch, wire, lane, explicit):
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET", "1")
    request = InferenceRequest(role="frontdoor", prompt="hi", thinking_budget=explicit)
    assert wire("frontdoor", lane, request)["reasoning_budget_tokens"] == explicit
    request.thinking_budget = None
    request.chat_payload = {"messages": [], "reasoning_budget_tokens": explicit}
    assert wire("frontdoor", lane, request)["reasoning_budget_tokens"] == explicit


def test_role_override_and_unknown(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET", "1")
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET_FRONTDOOR", "4096")
    assert role_reasoning_budget("frontdoor") == 4096
    monkeypatch.setenv("ORCHESTRATOR_QWEN4_REASONING_BUDGET_FRONTDOOR", "invalid")
    assert role_reasoning_budget("frontdoor") == 8192
    assert role_reasoning_budget("unknown") is None


@pytest.mark.parametrize("enabled", [False, True])
def test_live_routing_passes_decode_estimate(monkeypatch, mock_app_state, enabled):
    from src.api.routes.chat_pipeline import routing

    if enabled:
        monkeypatch.setenv("ORCHESTRATOR_DECODE_RATE_TIMEOUT", "1")
    monkeypatch.setattr(routing, "log_routing_start", lambda *args: None)
    spy = Mock(wraps=rd.resolve_timeout)
    monkeypatch.setattr(routing, "resolve_timeout", spy)
    result = routing._route_request(ChatRequest(prompt="hi", max_tokens=30001), mock_app_state)
    if enabled:
        assert spy.call_args.kwargs["decode_estimate"] == (30001, 35.0)
        assert result.timeout_s == math.ceil(30001 / 35 * 1.25)
    else:
        assert spy.call_args.kwargs == {}
        assert result.timeout_s == 600
