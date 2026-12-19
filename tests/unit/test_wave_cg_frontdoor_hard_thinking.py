"""Direct-stage thinking controls for hard routes."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import (
    _execute_direct,
    _frontdoor_hard_thinking_budget,
)
from src.api.routes.chat_utils import RoutingResult
from src.backends.repl_thinking_budget import current_thinking_controls


def run_direct(primitives, state, *, role="frontdoor", prompt="Explain this", **fields):
    routing = RoutingResult(
        task_id="thinking",
        task_ir={},
        use_mock=False,
        routing_decision=[role],
        routing_strategy="deterministic",
        **fields,
    )
    observed = []

    def call(*args, **kwargs):
        observed.append(current_thinking_controls())
        return "A" if "A)" in prompt else "answer"

    primitives.llm_call.side_effect = call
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
            ChatRequest(prompt=prompt, real_mode=True),
            routing,
            primitives,
            state,
            time.perf_counter(),
            role,
        )
    return observed[0]


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"dm_route_tier": "uncertain", "dm_complexity": "hard"}, 768),
        ({"thinking_tier": "deep"}, 1024),
        ({"dm_route_tier": "simple_worker", "dm_complexity": "easy"}, None),
        ({"thinking_tier": "none"}, None),
    ],
)
def test_frontdoor_controls(monkeypatch, mock_llm_primitives, mock_app_state, fields, expected):
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_HARD_THINKING", "1")
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_HARD_THINKING_BUDGET", "768")
    controls = run_direct(mock_llm_primitives, mock_app_state, **fields)
    assert controls == (
        {"enable_thinking": True, "reasoning_budget_tokens": expected} if expected else {}
    )


def test_frontdoor_disabled_and_small(monkeypatch):
    routing = SimpleNamespace(thinking_tier="deep")
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_HARD_THINKING", "0")
    assert _frontdoor_hard_thinking_budget(routing, n_tokens=4096) is None
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_HARD_THINKING", "1")
    assert _frontdoor_hard_thinking_budget(routing, n_tokens=767) is None
    assert _frontdoor_hard_thinking_budget(routing, n_tokens=768) == 256


@pytest.mark.parametrize(
    "prompt,running,effort,budget",
    [
        ("Choose:\nA) one\nB) two", 1, 20, 2560),
        ("Explain this", 1, 25, 2048),
        ("Explain this", 2, 20, None),
    ],
)
def test_ds41f_dynamic(
    monkeypatch, mock_llm_primitives, mock_app_state, prompt, running, effort, budget
):
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: {})
    mock_llm_primitives.server_urls = {"architect_general": "http://h:1"}
    mock_app_state.admission.slot_capacity.return_value = SimpleNamespace(running=running, queued=0)
    monkeypatch.delenv("ORCHESTRATOR_DS41F_ARCHITECT_EFFORT", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_DS41F_DYNAMIC_THINKING_POLICY", "1")
    controls = run_direct(
        mock_llm_primitives,
        mock_app_state,
        role="architect_general",
        prompt=prompt,
        thinking_tier="deep",
    )
    assert controls["reasoning_effort"] == effort
    assert controls.get("reasoning_budget_tokens") == budget
