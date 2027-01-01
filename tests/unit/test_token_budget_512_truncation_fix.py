import time
from types import SimpleNamespace

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends.llama_wire.payloads import build_chat_payload
from src.classifiers.code_prompt_intent import _strict_compaction_limit
from src.model_server import InferenceRequest
from src.solo_isolation import strict_solo_scope


@pytest.fixture
def run_direct(monkeypatch, mock_app_state, mock_llm_primitives):
    """Run the primary direct call and capture its llama-server chat payload."""
    monkeypatch.setattr(direct_stage, "_try_direct_deterministic_tools", lambda *a: None)
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda *a: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", lambda *a, **kw: None)
    mock_llm_primitives.get_last_inference_meta.return_value = {"completion_reason": "stop"}

    def run(prompt, role="frontdoor", max_tokens=None):
        payloads = []

        def capture(prompt, *, role, n_tokens, **kwargs):
            payload, _, _ = build_chat_payload(
                SimpleNamespace(name=role),
                InferenceRequest(role=role, prompt=prompt, n_tokens=n_tokens),
                base_url="http://test",
                stream=False,
                apply_sampling=lambda *a: None,
                apply_schema=lambda *a: None,
                chat_payload_fn=lambda request: None,
                cache_prompt_fn=lambda request: False,
                apply_pinned_slot_fn=lambda *a: None,
                chat_template_kwargs_fn=lambda *a: {"enable_thinking": True},
            )
            payloads.append(payload)
            return "OK"

        mock_llm_primitives.llm_call.side_effect = capture
        routing = RoutingResult(
            task_id="budget",
            task_ir={},
            use_mock=False,
            routing_decision=[role],
            routing_strategy="forced",
        )
        with strict_solo_scope(role):
            response = direct_stage._execute_direct(
                ChatRequest(prompt=prompt, real_mode=True, max_tokens=max_tokens),
                routing,
                mock_llm_primitives,
                mock_app_state,
                time.perf_counter(),
                role,
            )
        assert response.answer == "OK"
        assert len(payloads) == 1
        return payloads[0]

    return run


@pytest.mark.parametrize("role", ["frontdoor", "coder_escalation"])
def test_short_answer_ceiling_does_not_cap_thinking_generation(run_direct, role):
    prompt = "Summarize these logs in at most 180 tokens. Log status is OK."
    assert _strict_compaction_limit(prompt) == (180, "token")
    payload = run_direct(prompt, role)
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert payload["reasoning_budget_tokens"] >= 512
    assert payload["max_tokens"] - payload["reasoning_budget_tokens"] >= 256
    assert "Stay strictly within 180 tokens" in payload["messages"][0]["content"]


def test_explicit_api_generation_cap_is_preserved(run_direct):
    payload = run_direct("Summarize these logs in at most 180 tokens.", max_tokens=512)
    assert payload["max_tokens"] == 512
    assert 0 < payload["reasoning_budget_tokens"] < payload["max_tokens"]


@pytest.mark.parametrize(
    ("prompt", "guided"),
    [
        ("List the required settings in at most 50 tokens.", True),
        ("Give me three titles in 12 words or fewer.", True),
        ("Describe the diagram within 80 characters.", True),
        ("Write a caption with a 90-character limit.", True),
        ("Name the required settings.", False),
        ("Explain this text.\n--- CONTEXT ---\nAnswer within 50 words.", False),
        ("Explain this text.\n```text\nAnswer within 50 words.\n```", False),
    ],
)
def test_direct_conciseness_guidance_is_conditional(run_direct, prompt, guided):
    assert _strict_compaction_limit(prompt) is None
    payload = run_direct(prompt)
    user_content = payload["messages"][0]["content"]
    assert ("omit introductions, filler and repeated labels" in user_content) is guided
