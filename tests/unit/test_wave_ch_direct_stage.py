"""Direct-stage abstention and primary inference metadata regressions."""

import time
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct, _needs_abstention_escalation
from src.api.routes.chat_utils import RoutingResult
from src.routing.uncertainty_gate import summarize_completion_probabilities


@pytest.mark.parametrize(
    ("answer", "prompt", "expected"),
    [
        (("I don't have reliable information. I cannot verify " + "x" * 255)[:255], "Answer", True),
        (("I need to research " + "x" * 881)[:881], "Answer", True),
        (("x" * 700 + " I cannot verify " + "x" * 200)[:900], "Answer", False),
        ("I cannot verify", "If insufficient information, say I don't know", False),
        ("x" * 349 + " I cannot verify " + "x" * 150, "Answer", False),
    ],
)
def test_abstention_cues(answer, prompt, expected):
    assert _needs_abstention_escalation(answer, prompt) is expected


def test_mcq_preserves_primary_probabilities(monkeypatch, mock_llm_primitives, mock_app_state):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_MCQ_TYPED_FINAL", "fallback")
    probabilities = [{"probs": [{"prob": 0.6}, {"prob": 0.4}]}]
    metadata = {}

    def call(*args, **kwargs):
        if kwargs.get("n_tokens") == 4:
            metadata.clear()
            return "A"
        metadata["completion_probabilities"] = probabilities
        return "The answer is likely A because of the evidence."

    mock_llm_primitives.llm_call.side_effect = call
    mock_llm_primitives.get_last_inference_meta.side_effect = lambda: dict(metadata)
    routing = RoutingResult(
        task_id="metadata",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="deterministic",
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
            "src.api.routes.chat_pipeline.direct_stage.uncertainty_gate_mode", return_value="shadow"
        ),
        patch(
            "src.api.routes.chat_pipeline.direct_stage.summarize_completion_probabilities",
            wraps=summarize_completion_probabilities,
        ) as summarize,
    ):
        _execute_direct(
            ChatRequest(prompt="Choose:\nA) one\nB) two", real_mode=True),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    assert mock_llm_primitives.llm_call.call_count == 2
    assert summarize.call_args.args[0] == probabilities
