"""Dynamic DS41F reasoning profiles and delegation budgets."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import (
    _architect_thinking_controls,
    resolve_ds41f_thinking_profile,
)
from src.backends.repl_thinking_budget import current_thinking_controls


@pytest.mark.parametrize(
    "tier,depth,expected",
    [
        ("deep", 0, ("deep", 25, 2048)),
        ("deep", 2, ("concise", 20, 1536)),
        ("concise", 0, ("concise", 20, 1536)),
        ("", 0, ("default", 20, 2048)),
    ],
)
def test_profiles(tier, depth, expected):
    assert resolve_ds41f_thinking_profile(thinking_tier=tier, queue_depth=depth) == expected


def test_synthesis_and_disabled(monkeypatch):
    assert resolve_ds41f_thinking_profile(synthesis=True, thinking_tier="deep") == (
        "concise",
        20,
        1280,
    )
    monkeypatch.setenv("ORCHESTRATOR_DS41F_DYNAMIC_THINKING_POLICY", "0")
    assert resolve_ds41f_thinking_profile(thinking_tier="deep") == ("static", 20, 2048)
    assert resolve_ds41f_thinking_profile(synthesis=True) == ("static", 20, 1280)


def test_overrides_and_legacy(monkeypatch):
    legacy = _architect_thinking_controls("architect_general", 3072)
    assert (legacy["reasoning_effort"], legacy["reasoning_budget_tokens"]) == (20, 2048)
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_EFFORT", "41")
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS", "1900")
    controls = _architect_thinking_controls("architect_general", 4096, thinking_tier="deep")
    assert (controls["reasoning_effort"], controls["reasoning_budget_tokens"]) == (41, 1900)


@pytest.mark.parametrize("running,effort,budget,tokens", [(1, 25, 2048, 3072), (2, 20, 1536, 2560)])
def test_decision_budget(monkeypatch, running, effort, budget, tokens):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "1")
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: {})
    state = MagicMock()
    state.admission.slot_capacity.return_value = SimpleNamespace(running=running, queued=0)
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    primitives._early_stop_check = None
    primitives.server_urls = {"architect_general": "http://h:1"}
    seen = []

    def generate(*args, **kwargs):
        seen.append((current_thinking_controls(), kwargs["n_tokens"]))
        return "D|42"

    primitives.llm_call.side_effect = generate
    delegation._run_architect_decision(
        "Verify",
        "Question",
        primitives,
        "architect_general",
        None,
        thinking_tier="deep",
        state=state,
    )
    controls, n_tokens = seen[0]
    assert (controls["reasoning_effort"], controls["reasoning_budget_tokens"], n_tokens) == (
        effort,
        budget,
        tokens,
    )
    state.admission.slot_capacity.assert_called_once_with("http://h:1", role="architect_general")
