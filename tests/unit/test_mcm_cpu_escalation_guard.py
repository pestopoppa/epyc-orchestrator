"""Regression coverage for GPU-first escalation and bounded architect calls."""

import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import direct_stage
from src.api.routes.chat_utils import RoutingResult
from src.backends.repl_thinking_budget import current_thinking_controls
from src.graph import nodes as pg
from src.graph.langgraph import nodes as lg
from src.graph.langgraph.state import task_state_to_lg
from src.graph.state import TaskDeps, TaskState
from src.roles import Role
from src.routing.uncertainty_gate import UncertaintyDecision
from src.typed_decisions import transition_gates


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["pydantic", "langgraph"])
@pytest.mark.parametrize(
    ("node", "current", "history", "requested", "expected"),
    [
        ("frontdoor", Role.FRONTDOOR, [], "coder_escalation", Role.CODER_ESCALATION),
        ("frontdoor", Role.FRONTDOOR, [], "architect_general", Role.ARCHITECT_GENERAL),
        ("frontdoor", Role.FRONTDOOR, [], None, Role.CODER_ESCALATION),
        ("frontdoor", Role.FRONTDOOR, [], "invalid", Role.CODER_ESCALATION),
        (
            "frontdoor",
            Role.FRONTDOOR,
            ["coder_escalation"],
            "coder_escalation",
            Role.ARCHITECT_GENERAL,
        ),
        ("worker", Role.WORKER_GENERAL, [], "coder_escalation", Role.CODER_ESCALATION),
        ("coder", Role.THINKING_REASONING, [], "coder_escalation", Role.CODER_ESCALATION),
        (
            "coder_escalation",
            Role.CODER_ESCALATION,
            [],
            "coder_escalation",
            Role.ARCHITECT_GENERAL,
        ),
    ],
)
async def test_graph_honors_escalation_target(
    monkeypatch, backend, node, current, history, requested, expected
):
    state = TaskState(current_role=current, role_history=[*history, str(current)])
    artifacts = {"_escalation_requested": True, "_escalation_reason": "Need another model"}
    if requested is not None:
        artifacts["_escalation_target"] = requested
    repl_artifacts = dict(artifacts)
    deps = TaskDeps(repl=SimpleNamespace(artifacts=repl_artifacts))
    module = pg if backend == "pydantic" else lg
    monkeypatch.setattr(
        pg, "_get_features", lambda: SimpleNamespace(**{f"langgraph_{node}": False})
    )
    monkeypatch.setattr(
        module, "_execute_turn", AsyncMock(return_value=("", None, False, artifacts))
    )
    monkeypatch.setattr(module, "_check_coder_escalation_patch_pre_gate", lambda ctx: None)
    escalation_log = Mock()
    monkeypatch.setattr(module, "_log_escalation", escalation_log)

    if backend == "pydantic":
        start = pg.CoderNode() if node == "coder" else pg.select_start_node(current)
        result = await start.run(SimpleNamespace(state=state, deps=deps))
        assert isinstance(result, type(pg.select_start_node(expected)))
        assert state.role_history[-1] == str(expected)
        assert state.current_role == expected
        assert state.escalation_count == 1
        assert "_escalation_requested" not in state.artifacts
    else:
        result = await getattr(lg, f"{node}_node")(
            task_state_to_lg(state), {"configurable": {"deps": deps}}
        )
        assert result["next_node"] == lg.select_start_lg_node(str(expected))
        assert result["current_role"] == str(expected)
        assert result["role_history"] == [str(expected)]
        assert result["escalation_count"] == 1
        assert "_escalation_requested" not in result["artifacts"]
    assert not repl_artifacts
    escalation_log.assert_called_once()
    assert escalation_log.call_args.args[1:3] == (str(current), str(expected))


@dataclass
class GateDecision:
    mode: str = "enforce"
    should_escalate: bool = True
    p_escalate: float = 1.0


@pytest.fixture
def direct_calls(monkeypatch, mock_llm_primitives, mock_app_state):
    monkeypatch.delenv("ORCHESTRATOR_DS41F_BOUNDED_THINKING_OFF", raising=False)
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(transition_gates, "post_frontdoor_gate_mode", lambda: "off")
    monkeypatch.setattr(transition_gates, "post_specialist_gate_mode", lambda: "off")
    monkeypatch.setattr(direct_stage, "_should_formalize", lambda _: (False, None))
    monkeypatch.setattr(direct_stage, "score_completed_task", Mock())
    monkeypatch.setattr(direct_stage, "_try_direct_deterministic_tools", lambda *args: None)
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: 0)
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE", "0")
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "0")
    mock_app_state.admission = None
    mock_llm_primitives.server_urls = {}
    mock_llm_primitives.get_last_inference_meta.return_value = {"completion_reason": "stop"}
    calls = []

    def llm_call(prompt, *, role, n_tokens, **kwargs):
        calls.append((role, n_tokens, current_thinking_controls()))
        return "A" if prompt.startswith("Choose one.") else "The selected answer is correct."

    mock_llm_primitives.llm_call.side_effect = llm_call

    def execute(role, *, strategy="deterministic", generation_cap=None, **request_kwargs):
        routing = RoutingResult(
            task_id="mcm-guard",
            task_ir={},
            use_mock=False,
            routing_decision=[role],
            routing_strategy=strategy,
            generation_max_tokens=generation_cap,
        )
        request_kwargs.setdefault("prompt", "Explain the relationship between the two ideas.")
        response = direct_stage._execute_direct(
            ChatRequest(**request_kwargs),
            routing,
            mock_llm_primitives,
            mock_app_state,
            time.perf_counter(),
            role,
        )
        assert response.routed_to == calls[-1][0]
        return calls

    return execute


@pytest.mark.parametrize(
    ("prompt", "cap", "strategy", "override", "enabled"),
    [
        ("Choose one.\n(A) North\n(B) South", None, "deterministic", False, False),
        ("Explain the choice.", 96, "deterministic", False, False),
        (
            "When was the bridge built?",
            None,
            "decision_model_pre_routing:closed_book_factual",
            False,
            False,
        ),
        ("Explain the choice.", 96, "deterministic", True, True),
        ("Explain the choice.", None, "deterministic", False, True),
    ],
)
def test_primary_ds41f_thinking(
    monkeypatch, direct_calls, prompt, cap, strategy, override, enabled
):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_DIRECT_MAX_TOKENS", "3072")
    if override:
        monkeypatch.setenv("ORCHESTRATOR_DS41F_BOUNDED_THINKING_OFF", "0")

    [(role, tokens, controls)] = direct_calls(
        "architect_general", prompt=prompt, max_tokens=cap, strategy=strategy
    )

    assert role == "architect_general"
    assert controls["enable_thinking"] is enabled
    if not enabled:
        assert controls["reasoning_budget_tokens"] == 0
    if cap is not None:
        assert tokens == cap


def test_routed_ds41f_generation_cap_turns_thinking_off(monkeypatch, direct_calls):
    monkeypatch.setattr("src.backends.repl_thinking_budget.enabled", lambda: True)

    [(_, _, controls)] = direct_calls("architect_general", generation_cap=256)

    assert controls == {"enable_thinking": False, "reasoning_budget_tokens": 0}


def test_explicit_thinking_budget_overrides_bounded_default(direct_calls):
    [(_, _, controls)] = direct_calls("architect_general", max_tokens=1024, thinking_budget=256)

    assert controls["enable_thinking"] is True


@pytest.mark.parametrize(
    ("gpu_available", "signal", "expected"),
    [
        (True, "mean_logprob", "coder_escalation"),
        (False, "mean_logprob", "architect_general"),
        (True, "explicit_consult", "architect_general"),
    ],
)
def test_uncertainty_upgrade_uses_gpu_unless_architect_is_needed(
    monkeypatch, direct_calls, mock_llm_primitives, gpu_available, signal, expected
):
    if gpu_available:
        mock_llm_primitives.server_urls = {"coder_escalation": "http://gpu.test"}
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "enforce")
    monkeypatch.setattr(
        direct_stage,
        "evaluate_uncertainty_voi",
        lambda *args, **kwargs: UncertaintyDecision(
            "consult_architect", 1, 1, 0, "positive_voi", "enforce", {"uncertainty_signal": signal}
        ),
    )

    primary, upgrade = direct_calls("frontdoor", max_tokens=96)
    assert primary[0] == "frontdoor"
    assert upgrade[:2] == (expected, 96)
    assert upgrade[2]["enable_thinking"] is (expected == "coder_escalation")


@pytest.mark.parametrize("entry", ["frontdoor", "coder_escalation"])
def test_calibrated_cpu_upgrades_use_bounded_thinking_off(monkeypatch, direct_calls, entry):
    if entry == "frontdoor":
        monkeypatch.setattr(transition_gates, "post_frontdoor_gate_mode", lambda: "enforce")
        monkeypatch.setattr(
            transition_gates, "evaluate_post_frontdoor_gate", lambda **kw: GateDecision()
        )
    else:
        monkeypatch.setattr(transition_gates, "post_specialist_gate_mode", lambda: "enforce")
        monkeypatch.setattr(
            transition_gates, "evaluate_post_specialist_gate", lambda **kw: GateDecision()
        )

    primary, upgrade = direct_calls(entry, max_tokens=128)
    assert primary[0] == entry
    assert upgrade == (
        "architect_general",
        128,
        {"enable_thinking": False, "reasoning_budget_tokens": 0},
    )


def test_uncertainty_upgrade_falls_back_to_bounded_cpu_after_gpu_failure(
    monkeypatch, direct_calls, mock_llm_primitives
):
    mock_llm_primitives.server_urls = {"coder_escalation": "http://gpu.test"}
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "enforce")
    monkeypatch.setattr(
        direct_stage,
        "evaluate_uncertainty_voi",
        lambda *args, **kwargs: UncertaintyDecision(
            "consult_architect", 1, 1, 0, "positive_voi", "enforce", {}
        ),
    )
    llm_call = mock_llm_primitives.llm_call.side_effect

    def fail_gpu(prompt, **kwargs):
        output = llm_call(prompt, **kwargs)
        return "[ERROR: GPU unavailable]" if kwargs["role"] == "coder_escalation" else output

    mock_llm_primitives.llm_call.side_effect = fail_gpu

    calls = direct_calls("frontdoor", max_tokens=96)
    assert [call[0] for call in calls] == ["frontdoor", "coder_escalation", "architect_general"]
    assert calls[-1][1:] == (96, {"enable_thinking": False, "reasoning_budget_tokens": 0})


@pytest.mark.parametrize(
    ("entry", "expected"),
    [("frontdoor", "coder_escalation"), ("coder_escalation", "architect_general")],
)
def test_quality_upgrade_uses_next_untried_role(monkeypatch, direct_calls, entry, expected):
    from src.api.routes.chat_pipeline import stages

    monkeypatch.setattr(stages, "features", lambda: SimpleNamespace(generation_monitor=True))
    monkeypatch.setattr(stages, "_detect_output_quality_issue", lambda answer: "quality issue")
    monkeypatch.setattr("src.trace.approval_live.record_live_escalation", Mock())

    primary, upgrade = direct_calls(entry)
    assert primary[0] == entry
    assert upgrade[:2] == (expected, 2048)
    if expected == "architect_general":
        assert upgrade[2] == {"enable_thinking": False, "reasoning_budget_tokens": 0}
