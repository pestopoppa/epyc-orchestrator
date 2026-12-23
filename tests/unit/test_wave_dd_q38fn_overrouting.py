"""Regression coverage for deliberate frontdoor routing."""

import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage, routing_decision
from src.api.routes.chat_utils import RoutingResult
from src.classifiers.code_prompt_intent import _should_keep_on_frontdoor_over_coder
from src.routing.uncertainty_gate import UncertaintyDecision
from src.typed_decisions import transition_gates

_DEBUG = "Find and fix the bug:\n```python\nreturn count + 1\n```"
_DIFF = "```diff\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-return old\n+return new\n```"
_PROOF = "Prove that every compact operator has the stated spectral property."
_PROSE = "What did Maria promise during our first call?"


@pytest.mark.parametrize(
    ("prompt", "context", "expected"),
    [
        (
            "Triage the logs and explain the exit status for `worker.py`.",
            "```text\n11:33:08 worker exited with code 7\n```",
            True,
        ),
        ("Review the regressions in the diff. Do not write a patch.\n" + _DIFF, "", True),
        ("Scope disjoint work slices with file ownership for `src/a.py` and `src/b.py`.", "", True),
        (_PROSE, "Maria promised to send a new calendar invite.", True),
        ("Summarize what the author said about the funding vote.", "Article text. " * 1200, True),
        ("What is the capital of Bhutan?", "", True),
        ("Search the web and cite sources for when this museum opened.", "", True),
        ("Write a short biography of the astronomer.", "", True),
        (
            "Fix the bug and return a unified diff.",
            "```python\ndef value():\n    return 0\n```",
            False,
        ),
        ("Review this diff and list all affected callers and test files.\n" + _DIFF, "", False),
        ("Create a Python program for sorting. Input: n. Output: sorted values.", "", False),
        ("Input format: n. Output format: the shortest distance. 1 <= n <= 100000.", "", False),
        ("What does f(3) print?", "```python\ndef f(x):\n    print(x * 2)\n```", False),
        ("Complete this function: def collect(", "", False),
        (_DEBUG, "", False),
        ("Review the logs, then implement the corrected retry policy.", "Retry log.", False),
        (_PROOF, "", False),
        ("Solve for x given x^2 + 3x = 4.", "", False),
        (
            "Which quantity is conserved in the collision?\nA) Momentum\nB) Kinetic energy",
            "",
            False,
        ),
        ("Which compound is the stronger acid?\nA) HCl\nB) HCN", "", False),
        ("Which quantum state minimizes the Hamiltonian?\nA) Ground\nB) Excited", "", False),
    ],
)
def test_frontdoor_intent(prompt, context, expected, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", raising=False)
    assert _should_keep_on_frontdoor_over_coder(prompt, context) is expected


@pytest.fixture
def select_route(monkeypatch):
    monkeypatch.setattr(
        routing_decision, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(routing_decision, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing_decision, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.setattr(routing_decision, "bounded_direct_tool_request", lambda request: False)
    monkeypatch.setattr(routing_decision, "cheap_routing_scores", lambda *args: {})
    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: {"frontdoor", "coder_escalation", "architect_general"},
    )
    monkeypatch.delenv("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", raising=False)

    def select(prompt, gate_role, context=""):
        monkeypatch.setattr(
            "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
            lambda *args, **kwargs: {
                "decision_model_used": True,
                "decision_model_gate": {"role": gate_role},
            },
        )
        return routing_decision.select_initial_route(
            ChatRequest(prompt=prompt, context=context),
            SimpleNamespace(hybrid_router=None),
            {},
            False,
            {},
        )[:2]

    return select


def test_coder_demotion(select_route, monkeypatch):
    assert select_route(_PROSE, "coder_escalation") == (
        ["frontdoor"],
        "decision_model_pre_routing:frontdoor_non_code_demotion",
    )
    assert select_route(_PROOF, "coder_escalation", "Reference text. " * 1000) == (
        ["coder_escalation"],
        "decision_model_pre_routing",
    )
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", "0")
    assert select_route(_PROSE, "coder_escalation") == (
        ["coder_escalation"],
        "decision_model_pre_routing",
    )


@pytest.mark.parametrize("prompt", [_PROOF, _PROSE])
def test_architect_route_unchanged(select_route, prompt):
    assert select_route(prompt, "architect_general") == (
        ["architect_general"],
        "decision_model_pre_routing",
    )


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_debug_specialist_is_opt_in(select_route, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", raising=False)
    else:
        monkeypatch.setenv("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", setting)
    expected = (
        (["coder_escalation"], "decision_model_pre_routing:debug_specialist")
        if setting == "1"
        else (["frontdoor"], "decision_model_pre_routing")
    )
    assert select_route(_DEBUG, "frontdoor") == expected


@dataclass
class PostFrontdoorDecision:
    p_escalate: float
    mode: str = "enforce"
    should_escalate: bool = True


@pytest.mark.parametrize("gate", ["uncertainty", "post_frontdoor"])
@pytest.mark.parametrize("target", ["coder_escalation", "architect_general"])
@pytest.mark.parametrize(
    ("strategy", "allowed_targets"),
    [
        ("decision_model_pre_routing:long_doc_frontdoor", {"architect_general"}),
        ("decision_model_pre_routing:frontdoor_non_code_demotion", {"architect_general"}),
        ("strict_budget_compaction", set()),
        ("bounded_direct_tool", set()),
        ("decision_model_pre_routing", {"coder_escalation", "architect_general"}),
    ],
)
def test_direct_upgrade_respects_frontdoor_route(
    monkeypatch, mock_llm_primitives, mock_app_state, gate, target, strategy, allowed_targets
):
    uncertainty = gate == "uncertainty"
    arch = target == "architect_general"
    action = "consult_architect" if arch else "escalate_gpu1"
    monkeypatch.setattr(direct_stage, "get_strict_solo_role", lambda: None)
    monkeypatch.setattr(
        direct_stage, "uncertainty_gate_mode", lambda: "enforce" if uncertainty else "off"
    )
    monkeypatch.setattr(
        direct_stage,
        "evaluate_uncertainty_voi",
        lambda *args, **kwargs: UncertaintyDecision(action, 1, 1, 0, "positive_voi", "enforce", {}),
    )
    monkeypatch.setattr(
        transition_gates, "post_frontdoor_gate_mode", lambda: "off" if uncertainty else "enforce"
    )
    monkeypatch.setattr(transition_gates, "post_specialist_gate_mode", lambda: "off")
    monkeypatch.setattr(transition_gates, "post_frontdoor_arch_threshold", lambda: 0.99)
    monkeypatch.setattr(
        transition_gates,
        "evaluate_post_frontdoor_gate",
        lambda **kwargs: PostFrontdoorDecision(p_escalate=1.0 if arch else 0.8),
    )
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: 0)
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda prompt: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    mock_app_state.admission = None
    mock_llm_primitives.llm_call.side_effect = ["Maria promised an invite.", "Upgraded answer."]
    mock_llm_primitives.get_last_inference_meta.return_value = {"completion_reason": "stop"}
    routing = RoutingResult(
        task_id="direct",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy=strategy,
    )

    response = direct_stage._execute_direct(
        ChatRequest(prompt=_PROSE, real_mode=True),
        routing,
        mock_llm_primitives,
        mock_app_state,
        time.perf_counter(),
        "frontdoor",
    )

    roles = [call.kwargs["role"] for call in mock_llm_primitives.llm_call.call_args_list]
    assert roles == (["frontdoor", target] if target in allowed_targets else ["frontdoor"])
    assert response.routed_to == roles[-1]
    if uncertainty:
        assert routing.uncertainty_gate["action"] == action
    else:
        telemetry = routing.uncertainty_gate["dm_post_frontdoor"]
        assert telemetry["should_escalate"]
        assert telemetry.get("escalated_to") == (target if target in allowed_targets else None)
