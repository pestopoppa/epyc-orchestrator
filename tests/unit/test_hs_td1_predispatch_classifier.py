"""Backend selection for the HS-TD-1 typed classifier."""

import importlib
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.llm_primitives import LLMPrimitives
from src.typed_decisions import native, runner
from src.typed_decisions.predispatch_classifier import (
    IntentCategory,
    PreDispatchClassifier,
    RiskTier,
)
from src.typed_decisions.sidecar_profiles import KNOWLINE4B_PROFILE


@pytest.mark.parametrize("real_primitives", [True, False], ids=["native", "json-double"])
def test_cpu_sidecar_backend_selection(monkeypatch, real_primitives):
    features_module = importlib.import_module("src.features")
    monkeypatch.setattr(
        features_module, "features", lambda: SimpleNamespace(typed_decisions_cpu_sidecar=True)
    )
    primitives = LLMPrimitives(mock_mode=False) if real_primitives else SimpleNamespace()
    decision_result = SimpleNamespace(
        decisions=(
            SimpleNamespace(question_id="risk", value="medium", confidence=0.99),
            SimpleNamespace(question_id="intent", value="edit", confidence=0.98),
        ),
        failures=(),
    )
    client = Mock()
    sidecar = Mock(return_value=client)
    native_runner = Mock(return_value=decision_result)
    json_runner = Mock(return_value=decision_result)
    monkeypatch.setattr(native, "PrefixCachedSidecar", sidecar)
    monkeypatch.setattr(native, "run_typed_decisions_native", native_runner)
    monkeypatch.setattr(runner, "run_typed_decisions", json_runner)

    result = PreDispatchClassifier().classify(
        prompt="Update the README",
        primitives=primitives,
        use_typed_decisions=True,
        deadline_s=time.perf_counter() + 5.0,
    )

    assert result.backend == "typed_decisions"
    assert result.is_fallback is False
    assert result.risk is RiskTier.MEDIUM
    assert result.intent is IntentCategory.EDIT
    assert result.confidence == 0.98

    if real_primitives:
        json_runner.assert_not_called()
        sidecar.assert_called_once()
        assert sidecar.call_args.args == (KNOWLINE4B_PROFILE.resolved_url(),)
        assert 0 < sidecar.call_args.kwargs["timeout_s"] <= 5.0
        native_runner.assert_called_once()
        assert native_runner.call_args.args == (client,)
        kwargs = native_runner.call_args.kwargs
        assert kwargs["role"] == KNOWLINE4B_PROFILE.role
        assert kwargs["tokenize_fn"] is client.tokenize
        assert "header" not in kwargs
    else:
        sidecar.assert_not_called()
        native_runner.assert_not_called()
        json_runner.assert_called_once()
        assert json_runner.call_args.args == (primitives,)
        kwargs = json_runner.call_args.kwargs
        assert kwargs["mode"] == "json"
        assert kwargs["question_family"] == "triage"

    assert json.loads(kwargs["state"]) == {
        "request": "Update the README",
        "context": "",
        "tools": [],
    }
    assert [question.id for question in kwargs["questions"]] == ["risk", "intent"]
