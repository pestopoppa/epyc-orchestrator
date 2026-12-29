import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.attest.generate_attestation import load_declared_feature_env
from scripts.server.v14_cutover_flags import apply_v14
from src.api.routes import ufh_voice_async
from src.features import RUNTIME_FLAGS_ENV, get_features
from src.typed_decisions import transition_gates as gates


@pytest.mark.parametrize("reasoning_args", [("--reasoning", "off"), ("--reasoning=off",)])
def test_v14_removes_global_no_think_only_on_frontdoor(reasoning_args):
    argv = ["server", *reasoning_args]
    assert apply_v14(argv, 8070, enabled=True) == apply_v14(["server"], 8070, enabled=True)
    for port in (8072, 8086, 8087):
        assert apply_v14(argv, port, enabled=True)[: len(argv)] == argv


def test_fast_worker_default_threshold_and_override(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_PROFILE", "v5")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "enforce")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_TEMPERATURE", "1")
    monkeypatch.delenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", raising=False)
    monkeypatch.setattr(gates, "_query_direct_binary_logprobs", Mock(return_value=(2, 0)))

    result = gates.evaluate_fast_worker_gate(request_text="Say hello.")
    assert result.threshold == 0.95
    assert not result.should_escalate

    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", "0.75")
    assert gates.evaluate_fast_worker_gate(request_text="Say hello.").should_escalate


@pytest.mark.parametrize(
    ("prompt", "context", "reason"),
    [
        ("x" * 1500, "", "long_context"),
        ("Summarize", "x" * 1491, "long_context"),
        ("Answer the multi-hop question.", "", "complex_request"),
        ("Compare the claims.", "Document 1: rain\nDocument 2: snow", "complex_request"),
        ("Solve for x.", "", "complex_request"),
        ("Write a Python function.", "", "complex_request"),
    ],
)
def test_complex_input_skips_fast_worker_classifier(monkeypatch, prompt, context, reason):
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "enforce")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", "0.05")
    query = Mock(return_value=(20, 0))
    monkeypatch.setattr(gates, "_query_direct_binary_logprobs", query)

    result = gates.evaluate_fast_worker_gate(request_text=prompt, context_text=context)
    assert result.decision == "no" and not result.should_escalate
    assert result.reason == reason
    query.assert_not_called()


def test_skillbank_uses_production_default_only(monkeypatch, tmp_path):
    monkeypatch.setenv(RUNTIME_FLAGS_ENV, str(tmp_path / "flags.json"))
    monkeypatch.delenv("ORCHESTRATOR_SKILLBANK", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_SKILLBANK", raising=False)
    assert get_features().skillbank is False
    assert get_features(production=True).skillbank is True
    assert load_declared_feature_env()["flags"]["skillbank"] is True


def test_voice_interlocutor_frontdoor_call_disables_thinking():
    llm_call = Mock(return_value="Hello.")
    state = SimpleNamespace(llm_primitives=SimpleNamespace(llm_call=llm_call))
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    assert asyncio.run(ufh_voice_async._run_role(request, "Hi", "frontdoor")) == "Hello."
    llm_call.assert_called_once_with("Hi", role="frontdoor", enable_thinking=False)
