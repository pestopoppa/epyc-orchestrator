import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from src.api.models import ChatRequest
from src.api.routes import worker_fast_tier0 as tier0
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.solo_isolation import strict_solo_scope


@pytest.mark.parametrize(
    ("prompt", "good", "bad"),
    [
        (
            'Return a JSON object with keys "name" and "color".',
            '{"name": "a", "color": "b"}',
            '{"name": "a"}',
        ),
        ("Respond in JSON.", "{}", "[]"),
        ("Return valid JSON.", '{"value": null}', '{"value": NaN}'),
        ("Write exactly 3 words.", "A small bird", "A bird"),
        ("Write at least 3 words.", "A small blue bird", "A bird"),
        ("Write at most 3 words.", "A small bird", "A small blue bird"),
        ("Use no more than 3 words.", "A bird", "A small blue bird"),
        ("Write exactly 2 sentences.", "Birds sing. Rain falls!", "Birds sing. Rain falls"),
        ("Write exactly 2 paragraphs.", "Birds sing.\n\nRain falls.", "Birds sing.\nRain falls."),
        ("Give 2 bullet points.", "- Birds\n* Rain", "- Birds\nRain"),
        ("Respond in all uppercase.", "BLUE BIRD", "Blue bird"),
        ("Respond in all lowercase.", "blue bird", "blue Bird"),
        ('Include the word "rain".', "rain falls", "a train"),
        ("Include the word rain.", "rain falls", "a train"),
        ('Write without using the word "rain".', "a train", "RAIN falls"),
        ('Write without using the letter "r".', "Blue sky", "RAIN"),
        ('Do not use "blue sky".', "Gray skies", "BLUE SKY"),
        ('Append the postscript "P.S. Hello".', "Hey. P.S. Hello", "P.S. Hello. Goodbye."),
        ("Write exactly 2 words in <answer>...</answer>.", "<answer>Blue sky</answer>", "Blue sky"),
        ('Write exactly 2 words in all uppercase and include "SKY".', "BLUE SKY", "blue sky"),
    ],
)
def test_structural_verification(prompt, good, bad):
    constraints = tier0.parse_verifiable_constraints(prompt)
    assert constraints
    assert tier0.verify_tier0_output(good, constraints) == (True, "all_constraints_verified")
    assert not tier0.verify_tier0_output(bad, constraints)[0]


@pytest.mark.parametrize(
    ("prompt", "context"),
    [
        ("Tell me a story.", ""),
        ("Wrap the answer in <answer>...</answer>.", ""),
        ("What is the capital of France? Answer in <answer>...</answer>.", ""),
        ("Who was the first president? Use all uppercase.", ""),
        ("Write exactly 2 words.", "```text\ndata\n```"),
        ("Write exactly 2 words. ``` hi ```", ""),
        ("Write a Python function. Respond in JSON.", ""),
        ("Debug the failing test. Use exactly 4 words.", ""),
        ("Provide a unified diff with exactly 4 words.", ""),
        ("Prove this theorem in exactly 2 paragraphs.", ""),
        ("Show the derivation in exactly 2 sentences.", ""),
        ("Solve x = 2. Use all lowercase.", ""),
        ("Implement this using standard input. Return valid JSON.", ""),
        ("Choose A) tree B) vine. Use all uppercase.", ""),
        ("Write exactly 2 words.", "x" * 12000),
        ("Analyze the image. Return valid JSON.", ""),
        ('Discuss "at least 5 words".', ""),
    ],
)
def test_ineligible(prompt, context):
    assert tier0.parse_verifiable_constraints(prompt, context) == []


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_WORKER_FAST_TIER0_VERIFY", raising=False)
    monkeypatch.setattr(tier0, "features", lambda: SimpleNamespace(worker_fast_tier0_verify=True))
    readiness = Mock(return_value=True)
    monkeypatch.setattr(tier0, "is_fast_worker_feature_ready", readiness)
    return readiness


def test_strict_solo_bypass(ready):
    with strict_solo_scope("frontdoor"):
        assert (
            tier0.try_worker_fast_tier0(
                ChatRequest(prompt="Write exactly 2 words."), Mock(), "route"
            )
            is None
        )
    ready.assert_not_called()


@pytest.mark.parametrize(
    "fields",
    [
        {"force_role": "frontdoor"},
        {"image_path": "test.png"},
        {"image_base64": "AAAA"},
        {"context": "Source material"},
    ],
)
def test_request_bypass(ready, fields):
    assert (
        tier0.try_worker_fast_tier0(
            ChatRequest(prompt="Write exactly 2 words.", **fields), Mock(), "route"
        )
        is None
    )
    ready.assert_not_called()


def test_environment_override(ready, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_WORKER_FAST_TIER0_VERIFY", "0")
    assert (
        tier0.try_worker_fast_tier0(ChatRequest(prompt="Write exactly 2 words."), Mock(), "route")
        is None
    )
    ready.assert_not_called()


def test_narrow_signature_and_cap(ready):
    def generate(prompt, *, role, n_tokens):
        assert (prompt, role, n_tokens) == ("Write exactly 2 words.", "worker_fast", 1024)
        return "Clouds gather"

    request = ChatRequest(prompt="Write exactly 2 words.")
    result = tier0.try_worker_fast_tier0(
        request, SimpleNamespace(llm_call=generate), "route", max_tokens=2000
    )
    assert result["constraints_verified"] == 1
    assert result["confidence"] is None
    ready.assert_called_once_with("worker_fast_routing")


@pytest.mark.parametrize(
    ("draft", "meta", "accepted", "unhealthy"),
    [
        ("Clouds gather", {"completion_reason": "stop", "confidence": 0.88}, True, False),
        ("Clouds are gathering", {}, False, False),
        ("Clouds gather", {"confidence": 0.59}, False, False),
        ("Clouds gather", {"completion_reason": "length"}, False, False),
        ("Clouds gather", {"completion_probabilities": [{"logprob": -0.6}]}, False, False),
        ("[ERROR: backend offline]", {}, False, True),
        (ConnectionError("offline"), {}, False, True),
        (TypeError("unexpected failure inside call"), {}, False, False),
    ],
)
def test_direct_accept_and_fallback(
    ready, monkeypatch, mock_llm_primitives, mock_app_state, draft, meta, accepted, unhealthy
):
    invalidate = Mock()
    monkeypatch.setattr(tier0, "mark_worker_fast_unhealthy", invalidate)
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda prompt: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    mock_app_state.admission = None
    mock_llm_primitives.llm_call.side_effect = [draft, "Rain falls"]
    mock_llm_primitives.get_last_inference_meta.return_value = meta
    request = ChatRequest(prompt="Write exactly 2 words.", real_mode=True, max_tokens=32)
    response = direct_stage._execute_direct(
        request,
        RoutingResult(
            task_id="direct",
            task_ir={},
            use_mock=False,
            routing_decision=["frontdoor"],
            routing_strategy="unit",
        ),
        mock_llm_primitives,
        mock_app_state,
        time.perf_counter(),
        "frontdoor",
    )
    assert mock_llm_primitives.llm_call.call_args_list[0] == call(
        request.prompt,
        role="worker_fast",
        n_tokens=32,
        n_probs=2,
    )
    mock_llm_primitives.chunk_sink.assert_called_once_with(None)
    assert invalidate.call_count == int(unhealthy)
    if accepted:
        assert mock_llm_primitives.llm_call.call_count == 1
        assert response.answer == draft
        assert response.routed_to == "worker_fast"
        assert response.role_history == ["worker_fast"]
        assert response.routing_strategy == "unit:worker_fast_tier0_verified"
    else:
        assert mock_llm_primitives.llm_call.call_count == 2
        assert mock_llm_primitives.llm_call.call_args.kwargs["role"] == "frontdoor"
        assert response.answer == "Rain falls"
        assert response.routed_to == "frontdoor"
        assert response.routing_strategy == "unit"
