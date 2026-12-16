"""Specialist-only MemRL evidence in the v2 routing prompt."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.features import Features, set_features
from src.typed_decisions import native
from src.typed_decisions import predispatch_classifier as gate


@pytest.mark.parametrize(
    "v2,top_role,neighbors,expected",
    [
        (True, "frontdoor", ["frontdoor", "worker_general"], None),
        (
            True,
            "frontdoor",
            ["frontdoor", "coder_escalation", "worker_general"],
            {
                "strategy": "frequency",
                "confidence": 0.9,
                "neighbors": [{"role": "coder_escalation"}],
            },
        ),
        (
            True,
            "architect_general",
            ["worker_general", "architect_general", "frontdoor"],
            {
                "top_role": "architect_general",
                "strategy": "frequency",
                "confidence": 0.9,
                "neighbors": [{"role": "architect_general"}],
            },
        ),
        (
            False,
            "frontdoor",
            ["frontdoor", "worker_general"],
            {
                "top_role": "frontdoor",
                "strategy": "frequency",
                "confidence": 0.9,
                "neighbors": [{"role": "frontdoor"}, {"role": "worker_general"}],
            },
        ),
    ],
)
def test_routing_priors_in_state(monkeypatch, v2, top_role, neighbors, expected):
    monkeypatch.delenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", raising=False)
    set_features(Features(decision_model_routing_v2=v2))
    decision = SimpleNamespace(
        question_id="route_tier",
        value="simple_worker",
        confidence=0.9,
        probabilities={"simple_worker": 0.9},
    )
    run = Mock(return_value=SimpleNamespace(failures=(), decisions=[decision]))
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    priors = {
        "top_role": top_role,
        "strategy": "frequency",
        "confidence": 0.9,
        "neighbors": [{"role": role} for role in neighbors],
    }
    try:
        result = gate.run_pre_routing_gate("question", memrl_priors=priors)
        assert result["decision_model_used"]
        assert result["memrl_priors_supplied"] is True
        assert result["memrl_top_role"] == top_role
        state = run.call_args.kwargs["state"]
        payload = json.loads(state)
        if v2:
            assert state == json.dumps(payload)
            assert ", " in state and ": " in state
            assert set(payload) == {"request", "context"}
            assert "frontdoor" not in payload["context"]
            assert "worker_general" not in payload["context"]
            if expected is None:
                assert "Historical routing prior" not in payload["context"]
            else:
                assert payload["context"].startswith("Historical routing prior: ")
                for neighbor in expected["neighbors"]:
                    assert neighbor["role"] in payload["context"]
                if "top_role" in expected:
                    assert f"top_role={expected['top_role']}" in payload["context"]
        else:
            assert payload["memrl_priors"] == expected
    finally:
        set_features(None)


def test_format_specialist_prior_metrics():
    assert gate._format_v2_memrl_context({}) == ""
    assert gate._format_v2_memrl_context(
        {
            "top_role": "architect_general",
            "neighbors": [
                {"role": "architect_general", "q": 0.91, "similarity": 0.86},
                {"role": "coder_escalation", "q": 0.75, "similarity": 0.72},
            ],
        }
    ) == (
        "Historical routing prior: top_role=architect_general; "
        "neighbors=architect_general(q=0.91,sim=0.86), coder_escalation(q=0.75,sim=0.72)."
    )
