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


def test_frontdoor_chat_template_kwargs_thinking_on_no_reasoning_effort():
    from src.registry.registry_loader import chat_template_kwargs_for_role

    assert chat_template_kwargs_for_role("frontdoor") == {
        "enable_thinking": True,
        "preserve_thinking": True,
    }


def test_frontdoor_wire_kwargs_default_on_and_per_request_off():
    from src.backends.llama_server import _chat_template_kwargs
    from src.model_server import InferenceRequest

    cfg = SimpleNamespace(name="frontdoor")
    default = _chat_template_kwargs(cfg, InferenceRequest(role="frontdoor", prompt="x"))
    assert default["enable_thinking"] is True
    off = _chat_template_kwargs(
        cfg,
        InferenceRequest(
            role="frontdoor", prompt="x", chat_template_kwargs={"enable_thinking": False}
        ),
    )
    assert off["enable_thinking"] is False
    assert off["preserve_thinking"] is True


def test_frontdoor_payload_end_to_end_thinking_on_and_voice_off():
    from src.backends.llama_server import _chat_template_kwargs
    from src.backends.llama_wire.payloads import build_chat_payload
    from src.backends.repl_thinking_budget import thinking_controls_scope
    from src.model_server import InferenceRequest

    cfg = SimpleNamespace(name="frontdoor")

    def _noop_sampling(p, rc, req):
        return None

    def _apply_schema(p, req):
        if getattr(req, "json_schema", None):
            p["json_schema"] = req.json_schema

    # 1. Default frontdoor call -> enable_thinking=True + bounded headroom budget (3072 on 4096)
    req_default = InferenceRequest(role="frontdoor", prompt="Solve 2+2", n_tokens=4096)
    payload, _, _ = build_chat_payload(
        cfg,
        req_default,
        base_url="http://localhost:8070",
        stream=False,
        apply_sampling=_noop_sampling,
        apply_schema=_apply_schema,
        chat_payload_fn=lambda _r: None,
        cache_prompt_fn=lambda _r: True,
        apply_pinned_slot_fn=lambda _p, _r: None,
        chat_template_kwargs_fn=_chat_template_kwargs,
    )
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert payload["reasoning_budget_tokens"] == 3072

    # 2. Voice / UFH fast-path (thinking_controls_scope enable_thinking=False) -> thinking OFF
    with thinking_controls_scope(enable_thinking=False):
        payload_voice, _, _ = build_chat_payload(
            cfg,
            req_default,
            base_url="http://localhost:8070",
            stream=False,
            apply_sampling=_noop_sampling,
            apply_schema=_apply_schema,
            chat_payload_fn=lambda _r: None,
            cache_prompt_fn=lambda _r: True,
            apply_pinned_slot_fn=lambda _p, _r: None,
            chat_template_kwargs_fn=_chat_template_kwargs,
        )
    assert payload_voice["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_budget_tokens" not in payload_voice

    # 3. Strict json_schema call on frontdoor -> thinking OFF
    req_strict = InferenceRequest(
        role="frontdoor", prompt="Return JSON", n_tokens=1024, json_schema={"type": "object"}
    )
    payload_strict, _, _ = build_chat_payload(
        cfg,
        req_strict,
        base_url="http://localhost:8070",
        stream=False,
        apply_sampling=_noop_sampling,
        apply_schema=_apply_schema,
        chat_payload_fn=lambda _r: None,
        cache_prompt_fn=lambda _r: True,
        apply_pinned_slot_fn=lambda _p, _r: None,
        chat_template_kwargs_fn=_chat_template_kwargs,
    )
    assert payload_strict["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_budget_tokens" not in payload_strict
