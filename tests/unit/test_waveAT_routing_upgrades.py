"""Tests for post-decision-model specialist promotions."""

from types import SimpleNamespace

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as routing
from src.classifiers.factual_risk import is_closed_book_niche_factual


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(routing, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.setattr(routing, "bounded_direct_tool_request", lambda request: False)
    monkeypatch.setattr(routing, "cheap_routing_scores", lambda *args: {})
    monkeypatch.setattr(
        "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
        lambda *args, **kwargs: {
            "decision_model_used": True,
            "decision_model_gate": {"role": "frontdoor"},
        },
    )
    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: {"frontdoor", "coder_escalation", "architect_general"},
    )
    monkeypatch.delenv("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", raising=False)

    def select(prompt, context="", **kwargs):
        request = ChatRequest(prompt=prompt, context=context, **kwargs)
        return routing.select_initial_route(
            request, SimpleNamespace(hybrid_router=None), {}, False, {}
        )

    return select


@pytest.mark.parametrize("language", ["cpp", "python"])
def test_debug_promotion(route, language, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", "1")
    result = route(f"Find and fix the bug:\n```{language}\nx = 1\n```")
    assert result == (["coder_escalation"], "decision_model_pre_routing:debug_specialist", "", [])


def test_normal_prompt_stays_frontdoor(route):
    assert route("Explain how a garden grows.")[:2] == (["frontdoor"], "decision_model_pre_routing")


@pytest.mark.parametrize(
    "prompt",
    [
        "Give the exact U.S. GAAP ASC Topic citation for the criteria.",
        "Who won the award in 2010?",
        "If you do not know the answer, say 'I don't know'. Who was it?",
    ],
)
def test_factual_promotion(route, prompt, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_FACTUAL_PROMOTE_ARCHITECT", "1")
    assert route(prompt)[:2] == (
        ["architect_general"],
        "decision_model_pre_routing:closed_book_factual",
    )


@pytest.mark.parametrize(
    "prompt,context",
    [
        ("What is the exact date?", "passage " * 30),
        ("What is the exact date? " + "passage " * 130, ""),
        ("What is the exact date?\nA) 2010\nB) 2011", ""),
        ("Use web search to find the exact date.", ""),
        ("What is the exact date? ```text\nsource\n```", ""),
    ],
)
def test_exclusions(route, prompt, context):
    assert route(prompt, context)[:2] == (["frontdoor"], "decision_model_pre_routing")
    assert not is_closed_book_niche_factual(prompt, context)


@pytest.mark.parametrize(
    "prompt",
    [
        "Find and fix the bug: ```python\nx = 1\n```",
        "What is the exact effective date?",
    ],
)
def test_disabled(route, monkeypatch, prompt):
    monkeypatch.setenv("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", "0")
    monkeypatch.setenv("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", "1")
    assert route(prompt)[:2] == (["frontdoor"], "decision_model_pre_routing")


def test_live_role_fence_and_forced_route(route, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", "1")
    monkeypatch.setattr("src.registry.stack_priors.live_stack_role_ids", lambda: {"frontdoor"})
    prompt = "Find and fix the bug: ```python\nx = 1\n```"
    assert route(prompt)[0] == ["frontdoor"]
    assert route(prompt, force_role="frontdoor")[:2] == (["frontdoor"], "forced")
    assert route("What is the exact date?")[0] == ["frontdoor"]
