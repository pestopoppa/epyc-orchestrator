"""Regression coverage for the production routing and fast-worker promotions."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.routes import worker_fast_routing as fast
from src.feature_waves import PRODUCTION_FEATURE_WAVE_OVERRIDES, production_feature_env
from src.features import get_features, reset_features
from src.runtime_flag_spec import load_spec
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate

WORKER_FLAGS = (
    "worker_fast_routing",
    "worker_fast_repl_batch",
    "worker_fast_escalation_brief",
    "worker_fast_format_rescue",
    "worker_fast_tool_compress",
)
ROUTING_FLAG = "decision_model_routing_v2"
PROMOTED_FLAGS = (ROUTING_FLAG, *WORKER_FLAGS)


@pytest.fixture
def clean_feature_env(monkeypatch, tmp_path):
    for key in tuple(os.environ):
        if key.startswith(("ORCHESTRATOR_", "EPYC_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "1")
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    reset_features()
    yield
    reset_features()


@pytest.fixture
def production_profile(clean_feature_env, monkeypatch):
    for key, value in production_feature_env().items():
        monkeypatch.setenv(key, value)


def test_clean_production_defaults_and_declared_posture(clean_feature_env):
    resolved = get_features(production=True)
    expected = load_spec().expected_posture()
    for name in PROMOTED_FLAGS:
        assert getattr(resolved, name) is True
        assert PRODUCTION_FEATURE_WAVE_OVERRIDES[name] is True
        assert expected[name] is True


@pytest.mark.parametrize("disabled", (None, *PROMOTED_FLAGS))
def test_production_profile_honors_independent_disables(production_profile, monkeypatch, disabled):
    if disabled is not None:
        monkeypatch.setenv(f"ORCHESTRATOR_{disabled.upper()}", "0")
    for resolved in (get_features(), get_features(production=True)):
        for name in PROMOTED_FLAGS:
            assert getattr(resolved, name) is (name != disabled)
    expected_questions = (
        gate._ROUTING_GATE_QUESTIONS
        if disabled == ROUTING_FLAG
        else gate._ROUTING_GATE_QUESTIONS_V2
    )
    assert gate._routing_gate_questions() is expected_questions


def test_production_profile_formats_v2_specialist_prior(production_profile, monkeypatch):
    decision = SimpleNamespace(
        question_id="route_tier",
        value="simple_worker",
        confidence=0.9,
        probabilities={"simple_worker": 0.9},
    )
    run = Mock(return_value=SimpleNamespace(failures=(), decisions=[decision]))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    monkeypatch.setattr(native, "PrefixCachedSidecar", Mock())
    priors = {
        "top_role": "frontdoor",
        "neighbors": [{"role": "frontdoor"}, {"role": "coder_escalation", "q": 0.9}],
    }

    result = gate.run_pre_routing_gate("Summarize the note.", memrl_priors=priors)

    assert result["decision_model_used"]
    run.assert_called_once()
    assert run.call_args.kwargs["questions"][0] is gate._ROUTING_GATE_QUESTIONS_V2[0]
    assert json.loads(run.call_args.kwargs["state"]) == {
        "request": "Summarize the note.",
        "context": "Historical routing prior: neighbors=coder_escalation(q=0.9).",
    }


def test_production_fast_worker_unhealthy_falls_back(production_profile, monkeypatch):
    health = Mock(return_value=True)
    monkeypatch.setattr(fast, "is_worker_fast_healthy", health)
    assert fast.resolve_fast_worker_role() == "worker_fast"
    assert all(fast.is_fast_worker_feature_ready(name) for name in WORKER_FLAGS)

    health.return_value = False
    assert not any(fast.is_fast_worker_feature_ready(name) for name in WORKER_FLAGS)
    primitives = Mock()
    primitives.llm_call.return_value = "summary"
    assert fast.llm_call_with_fast_worker_fallback(primitives, "note") == "summary"
    primitives.llm_call.assert_called_once_with("note", role="worker_summarize")
