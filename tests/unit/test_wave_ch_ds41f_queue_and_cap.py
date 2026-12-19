"""Queue pressure and token caps for architect reasoning."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import _live_architect_queue_depth
from src.backends.repl_thinking_budget import current_thinking_controls


@pytest.mark.parametrize("region,admission,expected", [(2, 1, 2), (1, 3, 3), (0, 0, 0)])
def test_queue_depth_combines_sources(monkeypatch, region, admission, expected):
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: {"total": region}
    )
    state = MagicMock()
    state.admission.slot_capacity.return_value = SimpleNamespace(running=admission, queued=0)
    primitives = SimpleNamespace(server_urls={"architect_general": "http://server"})
    assert (
        _live_architect_queue_depth("architect_general", state=state, primitives=primitives)
        == expected
    )


@pytest.mark.parametrize("depth,effort,budget,tokens", [(2, 20, 1536, 2560), (0, 25, 2048, 3072)])
def test_region_pressure_and_profile_telemetry(monkeypatch, depth, effort, budget, tokens):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "1")
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.get_role_queue_depth",
        lambda role: {"active": depth, "waiting": 0, "total": depth},
    )
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    primitives._early_stop_check = None
    primitives.server_urls = {"architect_general": "http://server"}
    seen = []

    def generate(*args, **kwargs):
        seen.append((current_thinking_controls(), kwargs["n_tokens"]))
        return "D|42"

    primitives.llm_call.side_effect = generate
    telemetry = {}
    delegation._run_architect_decision(
        "Verify",
        "Question",
        primitives,
        "architect_general",
        None,
        thinking_tier="deep",
        state=SimpleNamespace(admission=None),
        telemetry=telemetry,
    )
    controls, n_tokens = seen[0]
    assert (controls["reasoning_effort"], controls["reasoning_budget_tokens"], n_tokens) == (
        effort,
        budget,
        tokens,
    )
    assert telemetry["ds41f_thinking_profile"] == {
        "thinking_tier": "deep",
        "queue_depth": depth,
        "effort": effort,
        "budget_tokens": budget,
        "n_tok": tokens,
        "synthesis": False,
    }
