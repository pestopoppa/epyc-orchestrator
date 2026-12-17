"""Wave AZ confidence telemetry and direct-stage integration."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct
from src.api.routes.chat_utils import RoutingResult
from src.routing.uncertainty_gate import (
    TokenConfidenceSummary,
    evaluate_uncertainty_voi,
    extract_explicit_consult,
    summarize_completion_probabilities,
    uncertainty_gate_mode,
)


def row(a, b):
    return {"top_logprobs": [{"logprob": a}, {"logprob": b}]}


def test_mean_logprob_avoids_single_token_outlier():
    summary = summarize_completion_probabilities([row(-0.01, -5.0)] * 15 + [row(-0.8, -0.9)])
    decision = evaluate_uncertainty_voi(summary)
    assert decision.action == "accept"
    assert decision.summary["uncertainty_score"] < 0.2
    assert decision.summary["uncertainty_signal"] == "mean_logprob"


@pytest.mark.parametrize(
    "logprob,is_code,action",
    [
        (-0.45, False, "escalate_gpu1"),
        (-0.70, False, "consult_architect"),
        (-0.70, True, "escalate_gpu1"),
    ],
)
def test_mean_logprob_decisions(logprob, is_code, action):
    summary = summarize_completion_probabilities([row(logprob, -2.0)])
    assert evaluate_uncertainty_voi(summary, is_code_task=is_code).action == action


def test_margin_fallback_and_explicit_consult():
    summary = TokenConfidenceSummary(1, None, -0.8, 0.1, 0.1, 1)
    decision = evaluate_uncertainty_voi(summary)
    assert decision.summary["uncertainty_signal"] == "min_margin_fallback"
    assert decision.summary["uncertainty_score"] == 1.0
    summary.explicit_consult = True
    decision = evaluate_uncertainty_voi(summary)
    assert decision.summary["uncertainty_signal"] == "explicit_consult"
    assert decision.summary["uncertainty_score"] == 0.85


@pytest.mark.parametrize("low,span", [("bad", "nan"), ("-1", "0.01"), ("inf", "-inf")])
def test_logprob_config_invalid_falls_back(monkeypatch, low, span):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_LOW", low)
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_SPAN", span)
    summary = summarize_completion_probabilities([row(-0.45, -2.0)])
    assert evaluate_uncertainty_voi(summary).summary["uncertainty_score"] == pytest.approx(0.5)


def test_logprob_config_overrides(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_LOW", "0.25")
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_SPAN", "0.40")
    summary = summarize_completion_probabilities([row(-0.45, -2.0)])
    assert evaluate_uncertainty_voi(summary).summary["uncertainty_score"] == pytest.approx(0.5)
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_LP_SPAN", "0.80")
    assert evaluate_uncertainty_voi(summary).summary["uncertainty_score"] == pytest.approx(0.25)


def test_tail_and_payloads():
    high = summarize_completion_probabilities([row(-0.1, -3.0)] * 20)
    assert high.token_count == 20 and high.answer_window_tokens == 16
    assert high.min_top1_top2_margin == pytest.approx(2.9)
    assert evaluate_uncertainty_voi(high).action == "accept"
    low = summarize_completion_probabilities([row(-0.7, -0.8)])
    assert low.min_top1_top2_margin == pytest.approx(0.1)
    assert evaluate_uncertainty_voi(low).action == "consult_architect"
    assert evaluate_uncertainty_voi(low, is_code_task=True).action == "escalate_gpu1"
    assert evaluate_uncertainty_voi(low, queue_depth_arch=3).action != "consult_architect"
    legacy = summarize_completion_probabilities([{"probs": [{"prob": 0.6}, {"prob": 0.4}]}])
    assert legacy.mean_logprob == pytest.approx(-0.5108256238)
    for payload in (None, {}, [None, {"probs": [{"prob": "bad"}]}]):
        assert (
            evaluate_uncertainty_voi(summarize_completion_probabilities(payload)).reason
            == "no_logprob_signal"
        )


def test_consult_and_mode(monkeypatch):
    assert extract_explicit_consult("<think><consult>hidden</consult></think>") == (False, "")
    assert extract_explicit_consult(
        "<THINK><consult>hidden</consult></THINK><CONSULT> help\nnow </CONSULT>"
    ) == (True, "help\nnow")
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "invalid")
    assert uncertainty_gate_mode() == "off"


@pytest.mark.parametrize("mode,expected_calls", [("shadow", 1), ("off", 1), ("enforce", 2)])
def test_direct_gate(monkeypatch, mock_llm_primitives, mock_app_state, mode, expected_calls):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", mode)
    primitives = mock_llm_primitives
    from src.backends.repl_thinking_budget import current_thinking_controls

    seen_controls = []

    def fake_llm(*a, **k):
        seen_controls.append(current_thinking_controls())
        return "original" if len(seen_controls) == 1 else "upgraded"

    primitives.llm_call.side_effect = fake_llm
    primitives.get_last_inference_meta.return_value = {
        "completion_probabilities": [row(-0.7, -0.8)]
    }
    primitives.server_urls = {"coder_escalation": "gpu", "architect_general": "arch"}
    mock_app_state.admission = SimpleNamespace(
        slot_capacity=lambda *a, **k: SimpleNamespace(queued=0)
    )
    routing = RoutingResult(
        task_id="az", task_ir={}, use_mock=False, routing_decision=["frontdoor"]
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage._should_formalize",
            return_value=(False, None),
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage._quality_escalate",
            side_effect=lambda a, p, pr, r, **kw: (a, r),
        ),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch(
            "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
            return_value=False,
        ),
    ):
        response = _execute_direct(
            ChatRequest(prompt="Explain", real_mode=True),
            routing,
            primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    assert primitives.llm_call.call_count == expected_calls
    assert primitives.llm_call.call_args_list[0].kwargs["n_probs"] == (None if mode == "off" else 2)
    assert response.answer == ("upgraded" if mode == "enforce" else "original")
    if mode != "off":
        assert routing.uncertainty_gate["action"] == "consult_architect"
    if mode == "enforce":
        assert seen_controls[-1]["reasoning_effort"] == 15
        assert "reasoning_effort" not in primitives.llm_call.call_args.kwargs
    assert response.completion_probabilities == []


@pytest.mark.parametrize("n_probs", [0, 1])
def test_direct_gate_explicit_low_n_probs_opts_out(
    monkeypatch, mock_llm_primitives, mock_app_state, n_probs
):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "shadow")
    primitives = mock_llm_primitives
    primitives.llm_call.return_value = "original"
    primitives.get_last_inference_meta.return_value = {
        "completion_probabilities": [row(-0.7, -0.8)]
    }
    primitives.server_urls = {"coder_escalation": "gpu", "architect_general": "arch"}
    mock_app_state.admission = SimpleNamespace(
        slot_capacity=lambda *a, **k: SimpleNamespace(queued=0)
    )
    routing = RoutingResult(
        task_id="az-optout", task_ir={}, use_mock=False, routing_decision=["frontdoor"]
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage._should_formalize",
            return_value=(False, None),
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage._quality_escalate",
            side_effect=lambda a, p, pr, r, **kw: (a, r),
        ),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch(
            "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
            return_value=False,
        ),
    ):
        _execute_direct(
            ChatRequest(prompt="Explain", real_mode=True, n_probs=n_probs),
            routing,
            primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    assert primitives.llm_call.call_count == 1
    assert primitives.llm_call.call_args.kwargs["n_probs"] == n_probs
    assert getattr(routing, "uncertainty_gate", None) is None


def test_direct_gate_shadow_reuses_explicit_n_probs(
    monkeypatch, mock_llm_primitives, mock_app_state
):
    monkeypatch.setenv("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "shadow")
    primitives = mock_llm_primitives
    primitives.llm_call.return_value = "original"
    primitives.get_last_inference_meta.return_value = {
        "completion_probabilities": [row(-0.7, -0.8)]
    }
    primitives.server_urls = {"coder_escalation": "gpu", "architect_general": "arch"}
    mock_app_state.admission = SimpleNamespace(
        slot_capacity=lambda *a, **k: SimpleNamespace(queued=0)
    )
    routing = RoutingResult(
        task_id="az-n5", task_ir={}, use_mock=False, routing_decision=["frontdoor"]
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage._should_formalize",
            return_value=(False, None),
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage._quality_escalate",
            side_effect=lambda a, p, pr, r, **kw: (a, r),
        ),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch(
            "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
            return_value=False,
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage.llm_completion_probabilities",
            return_value=[row(-0.7, -0.8)],
        ),
    ):
        response = _execute_direct(
            ChatRequest(prompt="Explain", real_mode=True, n_probs=5),
            routing,
            primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    assert primitives.llm_call.call_args_list[0].kwargs["n_probs"] == 5
    assert routing.uncertainty_gate is not None
    assert routing.uncertainty_gate["action"] == "consult_architect"
    assert response.completion_probabilities == [row(-0.7, -0.8)]
