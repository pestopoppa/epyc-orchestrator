"""Wave AA: bounded non-thinking blueprints, computation, and syntax repair."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import _architect_thinking_controls
from src.api.routes.chat_delegation_decision import resolve_architect_decision
from src.backends.repl_thinking_budget import current_thinking_controls, thinking_controls_scope


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    # Wave AS flipped the default to thinking=on; Wave AA tests pin the opt-out path.
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", "128")
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_COMPUTE_N_TOKENS", "128")


@pytest.fixture
def runtime(monkeypatch):
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    primitives._early_stop_check = None
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(is_final=False, output="588", error=None)
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    return primitives, repl


@pytest.mark.parametrize("thinking,floor", [(False, 1536), (True, None)])
@pytest.mark.parametrize("synthesis,effort,budget", [(False, 20, 1024), (True, 20, 768)])
def test_phase_controls_and_floors(
    runtime, monkeypatch, thinking, floor, synthesis, effort, budget
):
    primitives, _ = runtime
    if thinking:
        floor = 1536 if synthesis else 2048
        monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "1")
    seen = []

    def generate(*args, **kwargs):
        seen.append((current_thinking_controls(), kwargs["n_tokens"]))
        return "D|588"

    primitives.llm_call.side_effect = generate
    result = delegation._run_architect_decision(
        "Compute", "Question", primitives, "architect_general", None, synthesis=synthesis
    )
    assert result == ("D|588", 1, 0, None)
    expected_floor = 1024 if (synthesis and not thinking) else floor
    expected_budget = min(
        budget,
        max(256, expected_floor - 768) if expected_floor >= 1536 else max(256, expected_floor // 2),
    )
    assert seen == [
        (
            {
                "enable_thinking": thinking,
                "reasoning_effort": effort,
                "reasoning_budget_tokens": expected_budget,
            },
            expected_floor,
        )
    ]
    assert current_thinking_controls() == {}
    assert _architect_thinking_controls("architect_critic", floor) == {}


def test_caller_can_override_opt_in(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "1")
    with thinking_controls_scope(enable_thinking=False):
        assert _architect_thinking_controls("architect_general", 1536)["enable_thinking"] is False


@pytest.mark.parametrize(
    "decision", ["D|B", "I|brief:Use a segment tree monoid|to:coder_escalation"]
)
def test_python_with_strict_trailing_decision_is_one_turn(runtime, decision):
    primitives, repl = runtime
    primitives.llm_call.return_value = f"```python\n# verification\nprint(11)\n```\n{decision}"
    result = delegation._run_architect_decision(
        "Verify", "Question", primitives, "architect_general", None
    )
    assert result == (decision, 1, 0, None)
    primitives.llm_call.assert_called_once()
    repl.execute.assert_not_called()


@pytest.mark.parametrize("trailing", ["", "\nD|formula", "\nI|brief:check|to:invalid_role"])
def test_python_without_strict_decision_executes_and_returns_evidence(runtime, trailing):
    primitives, repl = runtime
    code = "# D|B is only a comment\nprint(588)"
    primitives.llm_call.side_effect = [f"```python\n{code}\n```{trailing}", "D|588"]
    result = delegation._run_architect_decision(
        "Compute", "Question", primitives, "architect_general", None
    )
    assert result == ("D|588", 2, 0, None)
    repl.execute.assert_called_once_with(code)
    assert "588" in primitives.llm_call.call_args.args[0]


@pytest.mark.parametrize(
    "backends,role",
    [
        ({"frontdoor": object()}, "frontdoor"),
        ({}, "architect_general"),
        ({"frontdoor": None}, "architect_general"),
        (None, "architect_general"),
        (MagicMock(), "architect_general"),
    ],
)
def test_syntactic_repair_uses_registered_frontdoor(backends, role):
    primitives = MagicMock()
    if backends is not None:
        primitives._backends = backends
    seen = []

    def generate(*args, **kwargs):
        seen.append(current_thinking_controls())
        assert kwargs["role"] == role
        assert kwargs["n_tokens"] == 512
        return json.dumps({"mode": "direct", "answer": "588"})

    primitives.llm_call.side_effect = generate
    decision = resolve_architect_decision(
        "After checking all the calculations, the resulting value is 588.",
        primitives=primitives,
        architect_role="architect_general",
    )
    assert decision["answer"] == "588"
    assert seen == [{"enable_thinking": False}]
    assert current_thinking_controls() == {}


def test_clean_decision_needs_no_repair():
    primitives = MagicMock()
    primitives._backends = {"frontdoor": object()}
    assert (
        resolve_architect_decision(
            "D|B", primitives=primitives, architect_role="architect_general"
        )["answer"]
        == "B"
    )
    primitives.llm_call.assert_not_called()


def test_prompt_contains_concrete_blueprint_within_line_budget():
    prompt = (
        Path(__file__).resolve().parents[2] / "orchestration/prompts/architect_investigate.md"
    ).read_text()
    assert len(prompt.splitlines()) <= 40
    for phrase in (
        "2–4 sentence",
        "60–180 tokens",
        "recurrence/monoid/equations",
        "edge cases",
        "I/O spec",
        '<delegate to="coder_escalation">...</delegate>',
    ):
        assert phrase in prompt
