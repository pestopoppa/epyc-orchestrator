"""Direct upgrades and format rescue retain complete, usable answers."""

import asyncio
import sys
import time
import types
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.api.models import ChatRequest
from src.api.routes import worker_fast_routing as fast
from src.api.routes.chat_pipeline.direct_stage import _execute_direct
from src.api.routes.chat_utils import RoutingResult
from src.backends.repl_thinking_budget import current_thinking_controls
from src.graph import helpers


@dataclass
class Gate:
    mode: str = "enforce"
    should_escalate: bool = True
    p_escalate: float = 0.8


@pytest.mark.parametrize("gate", ["uncertainty", "post"])
@pytest.mark.parametrize("cap", [None, 1000])
@pytest.mark.parametrize("reason", ["stop", "length"])
def test_coder_upgrade(monkeypatch, mock_llm_primitives, mock_app_state, gate, cap, reason):
    monkeypatch.setenv(
        "ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "enforce" if gate == "uncertainty" else "off"
    )
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_LENGTH_CONTINUATION", "0")
    gates = types.ModuleType("src.typed_decisions.transition_gates")
    gates.post_frontdoor_gate_mode = lambda: "enforce" if gate == "post" else "off"
    gates.post_specialist_gate_mode = lambda: "off"
    gates.evaluate_post_frontdoor_gate = lambda **kwargs: Gate()
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    mock_app_state.admission = SimpleNamespace(
        slot_capacity=lambda *a, **k: SimpleNamespace(queued=0)
    )
    primitives = mock_llm_primitives
    primitives.server_urls = {"coder_escalation": "gpu", "architect_general": "arch"}
    controls = []
    meta = {}

    def call(*args, **kwargs):
        controls.append(current_thinking_controls().copy())
        meta.clear()
        if len(controls) == 1:
            meta["completion_probabilities"] = [
                {"top_logprobs": [{"logprob": -0.7}, {"logprob": -0.8}]}
            ]
            return "Primary answer"
        meta["completion_reason"] = reason
        return "hidden reasoning</think>Upgraded answer"

    primitives.llm_call.side_effect = call
    primitives.get_last_inference_meta.side_effect = lambda: dict(meta)
    routing = RoutingResult(
        task_id="co", task_ir={}, use_mock=False, routing_decision=["frontdoor"]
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
            ChatRequest(prompt="Write a Python function", real_mode=True, max_tokens=cap),
            routing,
            primitives,
            mock_app_state,
            time.perf_counter(),
            "frontdoor",
        )
    upgrade = primitives.llm_call.call_args_list[1].kwargs
    assert upgrade["role"] == "coder_escalation"
    assert (
        upgrade["n_tokens"] == cap
        if cap
        else upgrade["n_tokens"] >= (3072 if gate == "uncertainty" else 3584)
    )
    assert controls[1]["enable_thinking"] is True
    assert controls[1]["reasoning_budget_tokens"] == 1536
    telemetry = (
        routing.uncertainty_gate
        if gate == "uncertainty"
        else routing.uncertainty_gate["dm_post_frontdoor"]
    )
    if reason == "length":
        assert response.answer == "Primary answer"
        assert response.routed_to == "frontdoor"
        assert telemetry["escalation_truncated_kept_primary"] is True
    else:
        assert response.answer == "Upgraded answer"
        assert response.routed_to == "coder_escalation"


def test_rescue_boundaries(monkeypatch):
    monkeypatch.setattr(fast, "is_fast_worker_feature_ready", lambda *a: True)
    calls = []
    meta = {"completion_reason": "stop"}
    p = SimpleNamespace(
        llm_call=lambda prompt, **kwargs: calls.append((prompt, kwargs)) or "FINAL('ok')",
        get_last_inference_meta=lambda: meta,
    )
    assert fast.rescue_truncated_format(p, "Q", "x" * 12000) == "FINAL('ok')"
    assert calls[0][1]["n_tokens"] == 1024
    assert "x" * 12000 in calls[0][0]
    assert fast.rescue_truncated_format(p, "Q", "x" * 12001) is None
    assert len(calls) == 1
    meta["completion_reason"] = "length"
    assert fast.rescue_truncated_format(p, "Q", "x" * 400) is None
    del p.get_last_inference_meta
    p._last_inference_meta = {"completion_reason": "length"}
    assert fast.rescue_truncated_format(p, "Q", "x" * 400) is None


@pytest.mark.parametrize(
    "rescue,success",
    [("# only a comment", False), ("FINAL('ok')", True), ("[ERROR: nope]", False), ("", False)],
)
def test_rescue_must_be_executable(monkeypatch, rescue, success):
    monkeypatch.setattr(fast, "is_fast_worker_feature_ready", lambda *a: True)
    monkeypatch.setattr(fast, "rescue_truncated_format", lambda *a: rescue)
    calls = []

    async def retry(*args, **kwargs):
        calls.append(current_thinking_controls().copy())
        return "FINAL('retry')", {}

    monkeypatch.setattr(helpers, "_call_llm_capturing_meta", retry)
    deps = SimpleNamespace(primitives=SimpleNamespace(llm_call=lambda *a, **k: None))
    result = asyncio.run(
        helpers._think_truncation_retry(
            deps,
            SimpleNamespace(turns=1, aggregate_tokens=0),
            "coder_escalation",
            "P",
            {},
            raw_output="x" * 400,
        )
    )
    if success:
        assert result == (rescue, {"worker_fast_format_rescue": True})
        assert not calls
    else:
        assert result == ("FINAL('retry')", {})
        assert calls[0]["enable_thinking"] is False
