"""Direct transition gates and queue-aware upgrades."""

import sys
import time
import types
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _execute_direct
from src.api.routes.chat_utils import RoutingResult


@dataclass
class GateResult:
    mode: str
    should_escalate: bool = True
    p_escalate: float = 1.0


@pytest.mark.parametrize(
    ("role", "pf_mode", "ps_mode", "depth", "prompt", "expected"),
    [
        ("frontdoor", "off", "off", 0, "Hello", []),
        ("frontdoor", "shadow", "off", 0, "Hello", []),
        ("frontdoor", "enforce", "off", 0, "Hello", ["architect_general"]),
        ("frontdoor", "enforce", "off", 2, "Hello", ["coder_escalation"]),
        ("frontdoor", "enforce", "off", 0, "Write a Python function", ["coder_escalation"]),
        ("coder_escalation", "off", "shadow", 0, "Hello", []),
        ("coder_escalation", "off", "enforce", 0, "Hello", ["architect_general"]),
        ("coder_escalation", "off", "enforce", 2, "Hello", ["architect_general"]),
    ],
)
def test_transition_gates(
    monkeypatch,
    mock_llm_primitives,
    mock_app_state,
    role,
    pf_mode,
    ps_mode,
    depth,
    prompt,
    expected,
):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: pf_mode
    gates.post_specialist_gate_mode = lambda: ps_mode
    gates.evaluate_post_frontdoor_gate = lambda **kwargs: GateResult(pf_mode)
    gates.evaluate_post_specialist_gate = lambda **kwargs: GateResult(ps_mode)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: depth)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPEC_NON_CB_MAX_BUSY", "4")
    mock_llm_primitives.llm_call.side_effect = lambda *a, **kw: "A valid response."
    routing = RoutingResult(
        task_id="gate",
        task_ir={},
        use_mock=False,
        routing_decision=[role],
        routing_strategy="deterministic",
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage.uncertainty_gate_mode", return_value="off"
        ),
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
            ChatRequest(prompt=prompt, real_mode=True),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            role,
        )
    calls = mock_llm_primitives.llm_call.call_args_list
    assert [call.kwargs["role"] for call in calls[1:]] == expected
    if role == "frontdoor" and pf_mode != "off":
        assert routing.uncertainty_gate["dm_post_frontdoor"]["mode"] == pf_mode
    if role == "coder_escalation" and ps_mode != "off":
        assert routing.uncertainty_gate["dm_post_specialist"]["mode"] == ps_mode


def test_gate_failure_open(monkeypatch, mock_llm_primitives, mock_app_state):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "enforce"
    gates.post_specialist_gate_mode = lambda: "off"

    def fail(**kwargs):
        raise RuntimeError("unavailable")

    gates.evaluate_post_frontdoor_gate = fail
    gates.evaluate_post_specialist_gate = fail
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    mock_llm_primitives.llm_call.return_value = "A valid response."
    routing = RoutingResult(
        task_id="gate",
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="deterministic",
    )
    with (
        patch(
            "src.api.routes.chat_pipeline.direct_stage.uncertainty_gate_mode", return_value="off"
        ),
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
            ChatRequest(prompt="Hello", real_mode=True),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    assert response.answer == "A valid response."
    assert mock_llm_primitives.llm_call.call_count == 1


@pytest.mark.parametrize(
    ("role", "pf_mode", "ps_mode", "lock_dict", "expected_target"),
    [
        ("frontdoor", "enforce", "off", {"active": 2, "waiting": 0, "total": 2}, "coder_escalation"),
        ("frontdoor", "enforce", "off", {"active": 1, "waiting": 0, "total": 1}, "architect_general"),
        ("frontdoor", "enforce", "off", {"active": 2, "waiting": 2, "total": 4}, "coder_escalation"),
        ("coder_escalation", "off", "enforce", {"active": 1, "waiting": 0, "total": 1}, "architect_general"),
        ("coder_escalation", "off", "enforce", {"active": 2, "waiting": 0, "total": 2}, "architect_general"),
        ("coder_escalation", "off", "enforce", {"active": 2, "waiting": 2, "total": 4}, None),
    ],
)
def test_transition_gates_real_dict_queue_depth(
    monkeypatch,
    mock_llm_primitives,
    mock_app_state,
    role,
    pf_mode,
    ps_mode,
    lock_dict,
    expected_target,
):
    """Regression: cpu_region_lock.get_role_queue_depth returns dict[str, int], not int."""
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: pf_mode
    gates.post_specialist_gate_mode = lambda: ps_mode
    gates.evaluate_post_frontdoor_gate = lambda **kwargs: GateResult(pf_mode)
    gates.evaluate_post_specialist_gate = lambda **kwargs: GateResult(ps_mode)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda r: lock_dict)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPEC_NON_CB_MAX_BUSY", "4")
    mock_llm_primitives.llm_call.side_effect = lambda *a, **kw: "Upgraded answer."
    routing = RoutingResult(
        task_id="gate-dict",
        task_ir={},
        use_mock=False,
        routing_decision=[role],
        routing_strategy="deterministic",
    )
    with patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"):
        response = _execute_direct(
            ChatRequest(prompt="Prove a hard theorem", real_mode=True),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            role,
        )
    key = "dm_post_frontdoor" if role == "frontdoor" else "dm_post_specialist"
    if expected_target is None:
        assert mock_llm_primitives.llm_call.call_count == 1
        assert routing.uncertainty_gate[key].get("escalation_applied") is None
    else:
        assert mock_llm_primitives.llm_call.call_count == 2
        assert response.routed_to == expected_target
        assert routing.uncertainty_gate[key]["escalated_to"] == expected_target
        assert routing.uncertainty_gate[key]["escalation_applied"] is True


@pytest.mark.parametrize(
    ("p_esc", "busy", "prompt", "factual_risk", "expected"),
    [
        (0.95, 1, "Hello", "low", "architect_general"),
        (0.96, 0, "Hello", "high", "coder_escalation"),
        (0.96, 0, "What is the output of def f(x): return x + 1?", "low", "coder_escalation"),
        (0.90, 0, "Hello", "low", "coder_escalation"),
        (0.72, 0, "Hello", "low", "coder_escalation"),
        (0.92, 0, "Hello " * 600, "low", "coder_escalation"),
        (0.92, {"active": 2, "waiting": 0, "total": 2}, "Hello", "low", "coder_escalation"),
    ],
)
def test_two_tier_ladder(
    monkeypatch, mock_llm_primitives, mock_app_state, p_esc, busy, prompt, factual_risk, expected
):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "enforce"
    gates.post_specialist_gate_mode = lambda: "off"
    gates.post_frontdoor_arch_threshold = lambda: 0.92
    gates.evaluate_post_frontdoor_gate = lambda **kw: GateResult("enforce", p_escalate=p_esc)
    gates.evaluate_post_specialist_gate = lambda **kw: GateResult("off")
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda r: busy)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    mock_llm_primitives.llm_call.side_effect = lambda *a, **kw: "Upgraded answer."
    routing = RoutingResult(
        task_id="ladder",
        factual_risk_band=factual_risk,
        task_ir={},
        use_mock=False,
        routing_decision=["frontdoor"],
        routing_strategy="deterministic",
    )
    with patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"):
        _execute_direct(
            ChatRequest(prompt=prompt, real_mode=True),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    tel = routing.uncertainty_gate["dm_post_frontdoor"]
    assert tel["escalated_to"] == expected
    tokens = mock_llm_primitives.llm_call.call_args.kwargs["n_tokens"]
    assert tokens == 2560 if expected == "architect_general" else tokens >= 3584
    assert "arch_busy" in tel


@pytest.mark.parametrize(("busy", "probability", "cap", "allowed"), [
    (2, 0.87, 3, True), (3, 0.88, 4, True),
    (3, 0.87, 3, False), (4, 0.88, 4, False),
])
def test_specialist_busy_cap(monkeypatch, mock_llm_primitives, mock_app_state, busy, probability, cap, allowed):
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "off"
    gates.evaluate_post_frontdoor_gate = lambda **kw: None
    gates.post_specialist_gate_mode = lambda: "enforce"
    gates.post_specialist_max_busy = lambda: 3
    gates.evaluate_post_specialist_gate = lambda **kw: GateResult("enforce", p_escalate=probability)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: busy)
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPEC_NON_CB_MAX_BUSY", "4")
    mock_llm_primitives.llm_call.return_value = "Valid response."
    routing = RoutingResult(task_id="cap", task_ir={}, use_mock=False,
                            routing_decision=["coder_escalation"], routing_strategy="deterministic")
    with patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"):
        _execute_direct(ChatRequest(prompt="Hello", real_mode=True), routing, mock_llm_primitives,
                        mock_app_state, time.perf_counter(), "coder_escalation")
    telemetry = routing.uncertainty_gate["dm_post_specialist"]
    assert telemetry["arch_busy_cap"] == cap
    assert bool(telemetry.get("escalation_applied")) is allowed
