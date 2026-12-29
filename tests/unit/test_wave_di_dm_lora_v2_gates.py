"""Wave DI calibration, direct routing and offline evaluator coverage."""

import json
import math
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import pytest

from scripts.analysis import eval_dm_lora_val_ab as evaluator
from src.api.models import ChatRequest
from src.api.routes import worker_fast_tier0
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.typed_decisions import native, transition_gates as gates
from src.typed_decisions import predispatch_classifier as classifier


@pytest.mark.parametrize(
    "getter,env",
    [
        (gates.post_frontdoor_temperature, "POST_FRONTDOOR"),
        (gates.post_specialist_temperature, "POST_SPECIALIST"),
        (gates.fast_worker_gate_temperature, "FAST_WORKER"),
        (classifier._dm_lora_route_tier_temperature, "ROUTE_TIER"),
        (classifier._dm_lora_thinking_tier_temperature, "THINKING_TIER"),
    ],
)
def test_edge_temperature(monkeypatch, getter, env):
    env = f"ORCHESTRATOR_DM_{env}_TEMPERATURE"
    monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", raising=False)
    assert getter() == 2.12
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "1.7")
    assert getter() == 1.7
    for value, expected in (("bad", 1.7), ("nan", 1.7), ("0", 0.25), ("99", 10), ("3", 3)):
        monkeypatch.setenv(env, value)
        assert getter() == expected


def test_fast_gate_state_and_positive_key(monkeypatch):
    query = Mock(return_value=(6.0, 0.0))
    monkeypatch.setattr(gates, "_query_direct_binary_logprobs", query)
    monkeypatch.delenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", raising=False)
    assert gates.evaluate_fast_worker_gate(request_text="question") is None
    query.assert_not_called()
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "shadow")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_TEMPERATURE", "2")
    result = gates.evaluate_fast_worker_gate(request_text="x" * 801, context_text="y" * 201)
    assert result.mode == "shadow"
    assert result.should_escalate and result.decision == "yes"
    assert result.temperature == 2
    assert result.p_escalate == pytest.approx(1 / (1 + math.exp(-3)))
    prompt = query.call_args.args[1]
    state = next(line for line in prompt.splitlines() if line.startswith("{"))
    assert json.loads(state) == {
        "request": "x" * 400 + " ... " + "x" * 400,
        "context": "y" * 100 + " ... " + "y" * 100,
        "request_chars": 801,
        "context_chars": 201,
    }
    assert "A = yes | B = no" in prompt
    assert prompt.endswith("\ndecision: ")


@pytest.mark.parametrize(
    "evaluate,edge",
    [
        (gates.evaluate_post_frontdoor_gate, "POST_FRONTDOOR"),
        (gates.evaluate_post_specialist_gate, "POST_SPECIALIST"),
    ],
)
def test_post_gate_temperature_is_forwarded(monkeypatch, evaluate, edge):
    monkeypatch.setenv(f"ORCHESTRATOR_DM_{edge}_GATE", "shadow")
    monkeypatch.setenv(f"ORCHESTRATOR_DM_{edge}_TEMPERATURE", "4")
    monkeypatch.setattr(gates, "_query_direct_binary_logprobs", Mock(return_value=(-4, 0)))
    result = evaluate(request_text="Question", candidate_answer="Answer")
    assert result.temperature == 4
    assert result.p_escalate == pytest.approx(1 / (1 + math.exp(-1)))


def test_ingress_calibrates_both_catalogue_distributions(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DECISION_MODEL_ROUTING_V2", "1")
    monkeypatch.setenv("ORCHESTRATOR_DM_THINKING_TIER", "1")
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_ENABLED", "1")
    monkeypatch.setenv("ORCHESTRATOR_DM_LORA_TEMPERATURE", "2")
    monkeypatch.setenv("ORCHESTRATOR_DM_ROUTE_TIER_TEMPERATURE", "4")
    monkeypatch.setenv("ORCHESTRATOR_DM_THINKING_TIER_TEMPERATURE", "0.5")
    route = {"simple_worker": 0.8, "hard_code_math": 0.2}
    thinking = {"none": 0.8, "concise": 0.2}
    run = Mock(
        return_value=SimpleNamespace(
            failures=(),
            decisions=[
                SimpleNamespace(
                    question_id="route_tier", value="simple_worker", probabilities=route
                ),
                SimpleNamespace(question_id="thinking_tier", value="none", probabilities=thinking),
            ],
        )
    )
    monkeypatch.setattr(native, "run_typed_decisions_native", run)
    result = classifier.run_pre_routing_gate("Question")
    catalogue = result["decision_model_gate"]["catalogues"][0]
    assert catalogue["dm_lora_temperature"] == 2
    assert catalogue["dm_lora_route_temperature"] == 4
    assert catalogue["dm_lora_thinking_temperature"] == 0.5
    assert catalogue["route_tier_probs_cal"] == classifier.calibrate_probs_temperature(route, 4)
    assert catalogue["thinking_tier_probs_cal"] == classifier.calibrate_probs_temperature(
        thinking, 0.5
    )


@pytest.mark.parametrize(
    "mode,draft,worker_enabled,attempted,accepted",
    [
        ("off", None, True, False, False),
        ("shadow", None, True, False, False),
        ("enforce", None, False, False, False),
        ("enforce", "Rain falls", True, True, True),
        ("enforce", "  ", True, True, False),
        ("enforce", "[ERROR: unavailable]", True, True, False),
        ("enforce", TimeoutError(), True, True, False),
    ],
)
def test_direct_fast_worker(
    monkeypatch,
    mock_llm_primitives,
    mock_app_state,
    mode,
    draft,
    worker_enabled,
    attempted,
    accepted,
):
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", mode)
    monkeypatch.setattr(
        "src.features.features", lambda: SimpleNamespace(worker_fast_routing=worker_enabled)
    )
    monkeypatch.setattr(
        "src.api.routes.worker_fast_routing.is_fast_worker_feature_ready",
        lambda _flag: worker_enabled,
    )
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda prompt: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    monkeypatch.setattr(worker_fast_tier0, "try_worker_fast_tier0", Mock(return_value=None))
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    evaluate = Mock(
        return_value=gates.TransitionGateResult(
            "fast_worker_gate", mode, "yes", True, 0.95, 0.99, 0.78, 2.12, 1, "threshold_met"
        )
    )
    monkeypatch.setattr(gates, "evaluate_fast_worker_gate", evaluate)
    mock_llm_primitives.llm_call.side_effect = (
        [draft, "Frontdoor answer"] if attempted else ["Frontdoor answer"]
    )
    mock_llm_primitives.get_last_inference_meta.return_value = {}
    routing = RoutingResult("direct", {}, False, routing_strategy="unit")
    request = ChatRequest(prompt="Describe rainfall.", context="Background", max_tokens=32)
    response = direct_stage._execute_direct(
        request, routing, mock_llm_primitives, mock_app_state, time.perf_counter(), "frontdoor"
    )
    if mode == "off":
        evaluate.assert_not_called()
    else:
        evaluate.assert_called_once_with(request_text=request.prompt, context_text="Background")
        assert routing.uncertainty_gate["dm_fast_worker_gate"]["mode"] == mode
    if attempted:
        assert mock_llm_primitives.llm_call.call_args_list[0] == call(
            f"{request.context}\n\n{request.prompt}", role="worker_fast", n_tokens=32,
            n_probs=2, skip_suffix=True,
        )
    if accepted:
        assert response.routed_to == "worker_fast"
        assert response.role_history == ["worker_fast"]
        assert response.routing_strategy == "unit:dm_fast_worker_gate"
        assert response.answer == draft
    else:
        assert response.routed_to == "frontdoor"
        assert response.answer == "Frontdoor answer"


@pytest.mark.parametrize(
    ("prompt", "draft", "meta", "reason"),
    [
        ("Describe rainfall.", "Rain falls", {"completion_reason": "length"}, "truncated:length"),
        ("Describe rainfall.", "Rain falls", {"confidence": 0.3}, "low_confidence"),
        ("Answer in <answer>...</answer> tags.", "Rain falls", {}, "missing_answer_tags"),
        ("Give the final number after ####.", "It is 4", {}, "missing_hash_marker"),
        ("Describe rainfall.", "Rain falls", {"role": "frontdoor"}, "redirected_role"),
        ("Describe rainfall.", "Rain falls", {"usage_censored": True}, "usage_censored"),
        ("Describe rainfall.", "Rain falls", "PF_ESCALATE", "post_frontdoor_escalate"),
    ],
)
def test_direct_fast_worker_post_check_falls_back(
    monkeypatch, mock_llm_primitives, mock_app_state, prompt, draft, meta, reason
):
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "enforce")
    monkeypatch.setattr(
        "src.api.routes.worker_fast_routing.is_fast_worker_feature_ready", lambda _f: True
    )
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda p: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    monkeypatch.setattr(worker_fast_tier0, "try_worker_fast_tier0", Mock(return_value=None))
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(
        gates,
        "evaluate_fast_worker_gate",
        Mock(
            return_value=gates.TransitionGateResult(
                "fast_worker_gate", "enforce", "yes", True, 0.95, 0.99, 0.78, 2.12, 1, "threshold_met"
            )
        ),
    )
    if meta == "PF_ESCALATE":
        meta = {}
        monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "enforce")
        monkeypatch.setattr(
            gates,
            "evaluate_post_frontdoor_gate",
            Mock(
                return_value=gates.TransitionGateResult(
                    "post_frontdoor", "enforce", "yes", True, 0.9, 0.9, 0.62, 2.0, 1, "threshold_met"
                )
            ),
        )
    mock_llm_primitives.llm_call.side_effect = [draft, "Frontdoor answer"]
    mock_llm_primitives.get_last_inference_meta.return_value = meta
    routing = RoutingResult("direct", {}, False, routing_strategy="unit")
    request = ChatRequest(prompt=prompt, context="Background", max_tokens=32)
    response = direct_stage._execute_direct(
        request, routing, mock_llm_primitives, mock_app_state, time.perf_counter(), "frontdoor"
    )
    assert response.routed_to == "frontdoor" and response.answer == "Frontdoor answer"
    check = routing.uncertainty_gate["dm_fast_worker_post_check"]
    assert check["accepted"] is False and check["reason"].startswith(reason)


def test_verify_dm_fast_worker_draft_accepts_and_uses_logprobs():
    v = worker_fast_tier0.verify_dm_fast_worker_draft
    assert v("Describe rainfall.", "", "Rain falls", {"confidence": 0.9}) == (True, "ok")
    ok, why = v(
        "Describe rainfall.", "", "x",
        {"completion_probabilities": [{"logprob": -2.0, "top_logprobs": []}]},
    )
    assert not ok and why.startswith("low_confidence")
    assert not v("Write exactly 3 words.", "", "one two", {})[0]


def test_worker_fast_routes_via_chat_completions(monkeypatch):
    from src import chat_completions_roles as cc

    monkeypatch.delenv(cc.ENV_VAR, raising=False)
    assert "worker_fast" in cc.static_chat_completions_roles()
    assert "worker_fast" in cc.chat_completions_roles()
    monkeypatch.setenv(cc.ENV_VAR, "frontdoor")
    assert "worker_fast" not in cc.static_chat_completions_roles()


def test_evaluator_renders_and_replays_predicted_key(monkeypatch):
    requests = []

    def post(url, *, json, timeout):
        requests.append((url, json, timeout))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "completion_probabilities": [
                    {
                        "top_logprobs": [
                            {"token": " B", "logprob": -0.5},
                            {"token": "A", "prob": 0.1},
                        ]
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    row = {
        "edge": "pre_routing",
        "features": {"request": "Question", "context": "", "unused": None},
        "labels": {"route_tier": "simple_worker", "thinking_tier": "concise"},
    }
    results = list(evaluator.score_row(row, "http://localhost:8198/", 5.0))
    assert [qid for qid, _, _ in results] == ["route_tier", "thinking_tier"]
    url, payload, timeout = requests[0]
    assert url == "http://localhost:8198/completion"
    assert timeout == 5
    prompt = payload.pop("prompt")
    assert payload == dict(
        n_predict=1, temperature=0.0, n_probs=16, post_sampling_probs=False, cache_prompt=True
    )
    assert 'STATE:\n{"context":"","request":"Question"}' in prompt
    assert classifier._ROUTING_GATE_QUESTIONS_V2[0].text in prompt
    assert "D = uncertain" in prompt
    assert "C = deep" in prompt
    assert requests[1][1]["prompt"] == prompt + "B\nthinking_tier: "
    assert results[0][1].scores == pytest.approx(
        (math.log(0.1), -0.5, math.log(0.1) - 2, math.log(0.1) - 2)
    )


def test_evaluator_metrics_and_thresholds():
    rows = [
        evaluator.Prediction((math.log(9), 0), 0),
        evaluator.Prediction((0, math.log(9)), 1),
    ]
    scores = evaluator.metrics(rows, temperature=1)
    assert scores == pytest.approx(
        dict(temperature=1, accuracy=1, auroc=1, ece_15bin=0.1, nll=-math.log(0.9))
    )
    refit = evaluator.fit_temperature(rows)
    assert refit == pytest.approx(0.25)
    sweep = evaluator.threshold_sweep(rows, 1)
    assert sweep[3] == dict(threshold=0.85, selected=1, coverage=0.5, precision=1, recall=1)
    assert sweep[-1] == dict(threshold=0.95, selected=0, coverage=0, precision=None, recall=0)
    assert evaluator.metrics([rows[0]], 1)["auroc"] is None
    assert (
        evaluator.metrics([evaluator.Prediction((0, 0), label) for label in (0, 1)], 1)["auroc"]
        == 0.5
    )


def test_fast_gate_controls(monkeypatch):
    for name in ("GATE", "THRESHOLD", "MAX_CHARS"):
        monkeypatch.delenv(f"ORCHESTRATOR_DM_FAST_WORKER_{name}", raising=False)
    assert gates.fast_worker_gate_mode() == "off"
    assert gates.fast_worker_gate_threshold() == 0.78
    assert gates.fast_worker_gate_max_chars() == 12000
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_GATE", "invalid")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", "1")
    monkeypatch.setenv("ORCHESTRATOR_DM_FAST_WORKER_MAX_CHARS", "100")
    assert gates.fast_worker_gate_mode() == "off"
    assert gates.fast_worker_gate_threshold() == 0.99
    assert gates.fast_worker_gate_max_chars() == 512


def test_evaluator_reports_fixed_and_refit_metrics_with_errors(monkeypatch):
    query = Mock(side_effect=[(2.0, 0.0), (0.0, 2.0), None])
    monkeypatch.setattr(evaluator, "_query_direct_binary_logprobs", query)
    rows = [
        {
            "edge": "fast_worker_gate",
            "features": {"request": "Question", "context": ""},
            "labels": {"decision": label},
        }
        for label in ("yes", "no", "yes")
    ]
    calibration = {"fast_worker_gate": {"decision": {"temperature": 2.0}}}
    report = evaluator.evaluate(rows, "http://localhost:8198", 5.0, calibration)
    decision = report["fast_worker_gate"]["decision"]
    assert decision["n"] == 2
    assert decision["errors"] == 1
    assert 0 <= decision["p50_ms"] <= decision["p95_ms"]
    assert decision["fixed"]["temperature"] == 2
    assert decision["fixed"]["nll"] == pytest.approx(math.log1p(math.exp(-1)))
    assert decision["refit"]["nll"] < decision["uncalibrated"]["nll"]
    assert decision["uncalibrated"]["threshold_sweep"][3]["selected"] == 1
    assert decision["fixed"]["threshold_sweep"][3]["selected"] == 0
    assert query.call_args.args[1] == gates._render_binary_native_prompt(
        '{"context":"","request":"Question"}', gates.FAST_WORKER_GATE_QUESTIONS[0]
    )
