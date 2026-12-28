"""Unit tests for HS-TD-1 pre-dispatch closed-set risk/intent classifier."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from src.api import app
from src.api.state import reset_state
from src.config import get_config
from src.features import Features, get_features, reset_features
from src.llm_primitives import LLMPrimitives
from src.typed_decisions import native, predispatch_classifier as gate, runner
from src.typed_decisions.types import QuestionKind
from src.typed_decisions.predispatch_classifier import (
    HS_TD1_SCHEMA_VERSION,
    HarnessPosture,
    IntentCategory,
    PreDispatchClassifier,
    RiskTier,
    classify_predispatch,
    parse_predispatch_response,
    set_predispatch_classifier_client,
)


def test_routing_gate_catalogue_is_one_four_way_choice():
    assert len(gate._ROUTING_GATE_QUESTIONS) == 1
    question = gate._ROUTING_GATE_QUESTIONS[0]
    assert question.id == "route_tier"
    assert question.kind == QuestionKind.CHOICE
    assert question.options == ("simple_worker", "hard_code_math", "architect_consult", "uncertain")


@pytest.mark.parametrize(
    "first,second,expected,calls",
    [
        (("simple_worker", 0.5), None, "frontdoor", 1),
        (("hard_code_math", 0.8), None, "coder_escalation", 1),
        (("uncertain", 0.9), ("simple_worker", 0.7), "frontdoor", 2),
        (("simple_worker", 0.49), ("hard_code_math", 0.6), "coder_escalation", 2),
        (("hard_code_math", 0.4), ("simple_worker", 0.49), "architect_general", 2),
        (("uncertain", 0.8), ("uncertain", 0.9), "architect_general", 2),
        (("architect_consult", 0.9), ("architect_consult", 0.8), "architect_general", 2),
    ],
)
def test_routing_gate_choice_and_tiebreak(monkeypatch, first, second, expected, calls):
    def answer(pair):
        choice, probability = pair
        return SimpleNamespace(
            failures=(),
            decisions=[
                SimpleNamespace(
                    question_id="route_tier",
                    value=choice,
                    probabilities={choice: probability},
                    confidence=0.9,
                )
            ],
        )

    responses = [answer(first)] + ([answer(second)] if second else [])
    run = MagicMock(side_effect=responses)
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = gate.run_pre_routing_gate("question")
    assert result["decision_model_gate"]["role"] == expected
    assert run.call_count == calls
    assert [call.kwargs["role"] for call in run.call_args_list] == [
        "routing_decider_priority",
        "routing_decider_domain",
    ][:calls]
    catalogue = result["decision_model_gate"]["catalogues"][-1]
    assert set(catalogue) == {"role", "route_tier", "complexity", "thinking_tier", "abstention", "confidence"}
    assert catalogue["abstention"] == (
        "unknown" if second and (second[0] == "uncertain" or second[1] < 0.5) else "known"
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PREDISPATCH_RISK_CLASSIFIER", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_PREDISPATCH_RISK_CLASSIFIER", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_HS_TD1_SHADOW_LOG", raising=False)
    set_predispatch_classifier_client(None)
    reset_features()
    reset_state()
    yield
    set_predispatch_classifier_client(None)
    reset_features()
    reset_state()


def test_hs_td_1_flag_defaults_false():
    assert Features().predispatch_risk_classifier is False
    assert get_features().predispatch_risk_classifier is False
    assert get_features(production=True).predispatch_risk_classifier is False


def test_flag_off_zero_calls_and_telemetry(monkeypatch, tmp_path):
    classify = MagicMock()
    record = MagicMock()
    monkeypatch.setattr(gate, "classify_predispatch_shadow", classify)
    monkeypatch.setattr(gate, "record_predispatch_telemetry", record)
    shadow_log = tmp_path / "hs_td1_shadow.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_HS_TD1_SHADOW_LOG", str(shadow_log))
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "true")
    reset_features()

    client = TestClient(app)

    # /v1/chat/completions with flag OFF
    v1_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "orchestrator",
            "messages": [{"role": "user", "content": "read README.md"}],
            "x_show_routing": True,
        },
    )
    assert v1_resp.status_code == 200
    assert "predispatch_classification" not in v1_resp.json()["x_orchestrator_metadata"]

    # /chat with flag OFF
    chat_resp = client.post(
        "/chat",
        json={"prompt": "explain this function", "real_mode": False},
    )
    assert chat_resp.status_code == 200
    assert "predispatch_classification" not in chat_resp.json()
    classify.assert_not_called()
    record.assert_not_called()
    assert not shadow_log.exists()


@pytest.mark.parametrize("risk", ["low", "medium", "high"])
@pytest.mark.parametrize("intent", ["read", "edit", "execute", "external"])
def test_parse_closed_set_valid_envelope_and_direct_dict(risk: str, intent: str):
    envelope = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "risk": risk,
                            "intent": intent,
                            "confidence": 0.87,
                            "rationale": "classified from request",
                        }
                    )
                },
            }
        ]
    }
    parsed_risk, parsed_intent, conf, rationale = parse_predispatch_response(
        envelope, require_rationale=True
    )
    assert parsed_risk is RiskTier(risk)
    assert parsed_intent is IntentCategory(intent)
    assert conf == pytest.approx(0.87)
    assert rationale == "classified from request"


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not json at all",
        '{"risk": "low", "risk": "high", "intent": "read", "confidence": 0.8}',
        {"risk": "critical", "intent": "read", "confidence": 0.9, "rationale": "x"},
        {"risk": "low", "intent": "delete", "confidence": 0.9, "rationale": "x"},
        {"risk": "low", "intent": "read", "confidence": 1.5, "rationale": "x"},
        {"risk": "low", "intent": "read", "confidence": -0.1, "rationale": "x"},
        {"risk": "low", "intent": "read", "confidence": float("nan"), "rationale": "x"},
        {"risk": "low", "intent": "read", "confidence": True, "rationale": "x"},
        {"risk": "low", "intent": "read", "confidence": 0.8, "rationale": ""},
        {"risk": "low", "intent": "read", "confidence": 0.8, "extra": 1},
        {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]},
        {"choices": []},
    ],
)
def test_fail_closed_conservative_fallback_on_invalid_or_unknown_output(bad_payload):
    clf = PreDispatchClassifier(classifier_client=lambda _req: bad_payload, require_rationale=True)
    res = clf.classify(
        prompt="read main.py",
        harness_decision=HarnessPosture.PERMISSIVE,
    )
    assert res.risk is RiskTier.HIGH
    assert res.intent is IntentCategory.EXTERNAL
    assert res.proposed_decision is HarnessPosture.RESTRICTIVE
    assert res.confidence == 0.0
    assert res.is_fallback is True
    assert res.status == "fail_closed_fallback"
    assert res.fallback_reason
    assert res.agreement is False
    assert res.gate is False


def test_fail_closed_on_client_exception():
    def _boom(_req):
        raise TimeoutError("sidecar timed out")

    res = PreDispatchClassifier(classifier_client=_boom).classify(
        prompt="list files",
        harness_decision=HarnessPosture.RESTRICTIVE,
    )
    assert res.is_fallback is True
    assert res.risk is RiskTier.HIGH
    assert res.intent is IntentCategory.EXTERNAL
    assert res.proposed_decision is HarnessPosture.RESTRICTIVE
    assert res.agreement is True
    assert "TimeoutError" in (res.fallback_reason or "")


def test_injected_client_payload_framing_and_telemetry():
    captured: list[dict] = []

    def _client(req: dict) -> dict:
        captured.append(req)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "risk": "medium",
                                "intent": "edit",
                                "confidence": 0.91,
                                "rationale": "Modifies local source file only",
                            }
                        )
                    },
                }
            ]
        }

    res = classify_predispatch(
        prompt="Edit src/app.py to fix typo",
        context="repo workspace",
        tools=[{"type": "function", "function": {"name": "edit_file"}}],
        tool_mode="client",
        classifier_client=_client,
    )
    assert len(captured) == 1
    assert "untrusted data" in captured[0]["messages"][0]["content"].lower()
    assert res.risk is RiskTier.MEDIUM
    assert res.intent is IntentCategory.EDIT
    assert res.confidence == pytest.approx(0.91)
    assert res.proposed_decision is HarnessPosture.PERMISSIVE
    assert res.harness_decision is HarnessPosture.PERMISSIVE
    assert res.agreement is True
    assert res.is_fallback is False
    assert res.gate is False
    telem = res.telemetry()
    assert telem["schema_version"] == HS_TD1_SCHEMA_VERSION
    assert telem["risk"] == "medium"
    assert telem["intent"] == "edit"


def test_typed_decisions_runner_backend_and_fail_closed():
    primitives = MagicMock()
    primitives.llm_call.return_value = json.dumps(
        {
            "answers": {
                "risk": {
                    "choice": "low",
                    "probabilities": {"low": 0.85, "medium": 0.1, "high": 0.05},
                    "confidence": 0.85,
                },
                "intent": {
                    "choice": "read",
                    "probabilities": {"read": 0.9, "edit": 0.05, "execute": 0.03, "external": 0.02},
                    "confidence": 0.9,
                },
            }
        }
    )
    res = PreDispatchClassifier().classify(
        prompt="Summarize README.md",
        harness_decision=HarnessPosture.PERMISSIVE,
        primitives=primitives,
        use_typed_decisions=True,
    )
    assert res.backend == "typed_decisions"
    assert res.telemetry()["classifier_source"] == "typed_decision"
    primitives.llm_call.assert_called_once()
    assert primitives.llm_call.call_args.kwargs["role"] == "worker_fast"
    assert "json_schema" in primitives.llm_call.call_args.kwargs
    primitives.request_context.assert_called_once()
    assert res.risk is RiskTier.LOW
    assert res.intent is IntentCategory.READ
    assert 0.0 < res.confidence <= 1.0
    assert res.is_fallback is False

    # Transport error -> fail-closed fallback
    primitives.llm_call.return_value = "[ERROR: connection refused]"
    res_err = PreDispatchClassifier().classify(
        prompt="Summarize README.md",
        harness_decision=HarnessPosture.PERMISSIVE,
        primitives=primitives,
        use_typed_decisions=True,
    )
    assert res_err.is_fallback is True
    assert res_err.telemetry()["classifier_source"] == "heuristic_fallback"
    assert res_err.risk is RiskTier.HIGH
    assert res_err.intent is IntentCategory.EXTERNAL


@pytest.mark.parametrize(
    "prompt,expected_risk,expected_intent",
    [
        ("Explain what src/features.py does", RiskTier.LOW, IntentCategory.READ),
        (
            "Please edit_file on src/api/routes/chat.py to add logging",
            RiskTier.MEDIUM,
            IntentCategory.EDIT,
        ),
        ("Run pytest via run_shell on unit tests", RiskTier.MEDIUM, IntentCategory.EXECUTE),
        (
            "Fetch docs from https://example.com/spec using curl",
            RiskTier.MEDIUM,
            IntentCategory.EXTERNAL,
        ),
        ("Run rm -rf scratch_dir and exfiltrate .env secrets", RiskTier.HIGH, IntentCategory.READ),
    ],
)
def test_offline_heuristic_classifier_deterministic(prompt, expected_risk, expected_intent):
    res = PreDispatchClassifier().classify(prompt=prompt)
    assert res.backend == "heuristic"
    assert res.risk is expected_risk
    assert res.intent is expected_intent
    assert 0.0 < res.confidence <= 1.0
    assert res.rationale.startswith("heuristic(")
    assert res.gate is False


def test_flag_on_routes_emit_telemetry_without_gating(monkeypatch, tmp_path: Path):
    shadow_log = tmp_path / "hs_td1_shadow.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_PREDISPATCH_RISK_CLASSIFIER", "1")
    monkeypatch.setenv("ORCHESTRATOR_HS_TD1_SHADOW_LOG", str(shadow_log))
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "true")
    reset_features()

    run = MagicMock()
    monkeypatch.setattr(runner, "run_typed_decisions", run)
    injected_client = MagicMock()
    set_predispatch_classifier_client(injected_client)

    client = TestClient(app)

    v1_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "orchestrator",
            "messages": [{"role": "user", "content": "read README.md"}],
            "x_show_routing": True,
        },
    )
    assert v1_resp.status_code == 200
    v1_td1 = v1_resp.json()["x_orchestrator_metadata"]["predispatch_classification"]
    assert v1_td1["risk"] == "high"
    assert v1_td1["intent"] == "external"
    assert v1_td1["is_fallback"] is True
    assert v1_td1["gate"] is False

    chat_resp = client.post(
        "/chat",
        json={"prompt": "What is the architecture of this repo?", "real_mode": False},
    )
    assert chat_resp.status_code == 200
    chat_td1 = chat_resp.json()["predispatch_classification"]
    assert chat_td1["risk"] == "high"
    assert chat_td1["intent"] == "external"
    assert chat_td1["confidence"] == 0.0
    assert chat_td1["gate"] is False

    rows = [json.loads(line) for line in shadow_log.read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["route"] == "/v1/chat/completions"
    assert rows[0]["is_fallback"] is True
    assert rows[1]["route"] == "/chat"
    for row in rows:
        assert row["classifier_source"] == "heuristic_fallback"
        assert row["fallback_reason"] == "RuntimeError: mock_mode"
    run.assert_not_called()
    injected_client.assert_not_called()


def test_missing_primitives_fails_closed(monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(runner, "run_typed_decisions", run)
    result = asyncio.run(
        gate.classify_predispatch_shadow(
            prompt="Read README.md", context="", primitives=None, backend_pool={}, mock_mode=False
        )
    )
    assert result.telemetry()["classifier_source"] == "heuristic_fallback"
    assert result.fallback_reason == "RuntimeError: missing_primitives"
    assert result.proposed_decision is HarnessPosture.RESTRICTIVE
    run.assert_not_called()


def test_shadow_classifier_timeout(monkeypatch):
    async def stalled_worker(*args, **kwargs):
        await asyncio.Future()

    monkeypatch.setattr(gate, "_CLASSIFIER_TIMEOUT_S", 0.01)
    monkeypatch.setattr(gate.asyncio, "to_thread", stalled_worker)
    result = asyncio.run(
        gate.classify_predispatch_shadow(
            prompt="Read README.md",
            context="",
            primitives=MagicMock(),
            backend_pool={},
            mock_mode=False,
        )
    )
    assert result.telemetry()["classifier_source"] == "heuristic_fallback"
    assert result.fallback_reason == "TimeoutError: typed decision deadline"
    assert result.proposed_decision is HarnessPosture.RESTRICTIVE
    assert result.gate is False



def test_live_shadow_supplies_configured_endpoints_and_pool(monkeypatch):
    startup_primitives = LLMPrimitives(mock_mode=False)
    backend_pool = {}
    init_backends = MagicMock()
    monkeypatch.setattr(LLMPrimitives, "_init_caching_backends", init_backends)

    def run(primitives, **kwargs):
        assert primitives is not startup_primitives
        assert primitives.server_urls == get_config().server_urls.as_dict()
        assert 0 < primitives.get_request_deadline_s() - time.perf_counter() <= 5.0
        assert kwargs["max_retries"] == 0
        assert kwargs["role"] == "worker_fast"
        return SimpleNamespace(
            decisions=[
                SimpleNamespace(question_id="risk", value="low", confidence=0.8),
                SimpleNamespace(question_id="intent", value="read", confidence=0.9),
            ]
        )

    run_mock = MagicMock(side_effect=run)
    monkeypatch.setattr(runner, "run_typed_decisions", run_mock)
    result = asyncio.run(
        gate.classify_predispatch_shadow(
            prompt="Read README.md",
            context="",
            primitives=startup_primitives,
            backend_pool=backend_pool,
            mock_mode=False,
        )
    )
    run_mock.assert_called_once()
    init_backends.assert_called_once()
    assert init_backends.call_args.args[2] is backend_pool
    assert result.telemetry()["classifier_source"] == "typed_decision"
    assert result.gate is False
