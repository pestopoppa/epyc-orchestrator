"""Wave Z: preserve hard-query routing and allow explicit MCQ reasoning."""

import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends.repl_thinking_budget import DS41F_ROLES
from src.llm_primitives import LLMPrimitives
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


def decision(choice):
    return SimpleNamespace(
        failures=(), decisions=[SimpleNamespace(question_id="route_tier", value=choice)]
    )


@pytest.mark.parametrize(
    "override,expected",
    [(None, 8.0), ("3.5", 3.5), ("20", 12.0), ("nan", 8.0), ("bad", 8.0), ("0", 8.0)],
)
def test_gate_timeout_default_override_and_cap(monkeypatch, override, expected):
    monkeypatch.delenv("EPYC_DECISION_GATE_TIMEOUT_S", raising=False)
    if override is not None:
        monkeypatch.setenv("EPYC_DECISION_GATE_TIMEOUT_S", override)
    assert gate._default_pre_routing_gate_timeout_s() == expected


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("elephant timeout"), OSError("offline"), decision("invalid")],
)
def test_elephant_failure_preserves_knowline(monkeypatch, failure):
    run = Mock(side_effect=[decision("architect_consult"), failure])
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("Hard reasoning")
    assert result["decision_model_used"] is True
    assert result["decision_model_gate"]["role"] == "architect_general"
    assert result["decision_model_gate"]["tiebreak_fallback"] == "knowline_preserved"
    assert result["decision_model_gate"]["catalogues"][0]["route_tier"] == "architect_consult"
    assert result["decision_model_decisions"] == 1
    assert run.call_count == 2


def test_outer_deadline_preserves_knowline_while_elephant_is_in_flight(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def run(*args, role, **kwargs):
        if role == "routing_decider_priority":
            return decision("architect_consult")
        entered.set()
        assert release.wait(2)
        return decision("simple_worker")

    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    try:
        result = gate.run_pre_routing_gate("Hard reasoning", timeout_s=0.1)
        assert entered.is_set()
        assert result["decision_model_used"] is True
        assert result["decision_model_gate"]["role"] == "architect_general"
        assert result["decision_model_gate"]["tiebreak_fallback"] == "knowline_preserved"
        assert result["decision_model_decisions"] == 1
    finally:
        release.set()
        assert gate._ROUTING_GATE_LOCK.acquire(timeout=2)
        gate._ROUTING_GATE_LOCK.release()


@pytest.fixture
def sidecar_transport(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"tokens": [11, 12]})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    factory = Mock(return_value=client)
    monkeypatch.setattr(native, "_SIDECAR_CLIENTS", {})
    monkeypatch.setattr(native, "_SIDECAR_TOKEN_CACHE", OrderedDict())
    monkeypatch.setattr(native.httpx, "Client", factory)
    yield requests, factory
    client.close()


@pytest.mark.parametrize("length,expected_calls", [(1, 1), (256, 1), (257, 2)])
def test_short_tokenize_cache_and_long_prompt_bypass(sidecar_transport, length, expected_calls):
    requests, _ = sidecar_transport
    client = native.PrefixCachedSidecar("http://sidecar.test", timeout_s=2)
    assert client.tokenize("x" * length) == [11, 12]
    assert client.tokenize("x" * length) == [11, 12]
    assert len(requests) == expected_calls
    assert all(request.url.path == "/tokenize" for request in requests)


def test_http_client_reused_by_url_with_per_request_timeout(sidecar_transport):
    requests, factory = sidecar_transport
    for url in ("http://sidecar.test/", "http://sidecar.test"):
        client = native.PrefixCachedSidecar(url, timeout_s=2)
        client.tokenize("x" * 257)
    factory.assert_called_once_with(trust_env=False)
    assert len(requests) == 2
    assert all(0 < request.extensions["timeout"]["read"] <= 2 for request in requests)


def test_tokenize_cache_shared_across_instances_but_isolated_by_url(sidecar_transport):
    requests, _ = sidecar_transport
    for url in ("http://sidecar.test", "http://sidecar.test/", "http://other.test"):
        client = native.PrefixCachedSidecar(url, timeout_s=2)
        assert client.tokenize("A") == [11, 12]
    assert len(requests) == 2


def test_tokenize_cache_is_bounded_lru_and_returns_independent_lists(sidecar_transport):
    requests, _ = sidecar_transport
    client = native.PrefixCachedSidecar("http://sidecar.test", timeout_s=10)
    for i in range(512):
        client.tokenize(str(i))
    client.tokenize("0").append(99)
    client.tokenize("512")
    assert client.tokenize("0") == [11, 12]
    assert len(requests) == 513
    client.tokenize("1")  # Oldest untouched entry was evicted.
    assert len(requests) == 514


@pytest.mark.parametrize(
    "instruction",
    [
        "Think step by step",
        "Think step-by-step",
        "Show your work",
        "Explain your reasoning",
        "Chain of thought",
        "Think carefully",
        "Work through the problem",
        "Derive the answer",
        "Choose one letter",
    ],
)
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("cap", [None, 128, 4096])
def test_frontdoor_mcq_reasoning_and_retry_budget(monkeypatch, instruction, retry, cap):
    assert_direct_budget(monkeypatch, "frontdoor", instruction, True, retry, cap, 2048)


@pytest.mark.parametrize("role", sorted(DS41F_ROLES))
@pytest.mark.parametrize("mcq", [False, True])
@pytest.mark.parametrize("retry", [False, True])
def test_ds41f_floors_unchanged(monkeypatch, role, mcq, retry):
    assert_direct_budget(monkeypatch, role, "Explain", mcq, retry, None, 2048 if mcq else 4096)


def assert_direct_budget(monkeypatch, role, instruction, mcq, retry, cap, expected):
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "1")
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(direct_stage, "_quality_escalate", lambda a, p, prim, role, **k: (a, role))
    prompt = instruction + ("\nA) one\nB) two\nC) three\nD) four" if mcq else " the evidence")
    request = ChatRequest(prompt=prompt, force_role=role, max_tokens=cap)
    routing = RoutingResult(
        task_id="wave-z",
        task_ir={},
        use_mock=False,
        routing_decision=[role],
        routing_strategy="rules",
    )
    state = SimpleNamespace(progress_logger=None, increment_request=Mock())
    primitives = LLMPrimitives(mock_mode=True)
    generate = Mock(side_effect=[ValueError("temporary"), "A"] if retry else ["A"])
    monkeypatch.setattr(primitives, "llm_call", generate)
    response = direct_stage._execute_direct(
        request, routing, primitives, state, time.perf_counter(), role
    )
    assert response.answer == "A"
    assert generate.call_count == (2 if retry else 1)
    assert [call.kwargs["n_tokens"] for call in generate.call_args_list] == [
        min(expected, cap) if cap is not None else expected
    ] * generate.call_count
