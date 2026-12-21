"""Coverage for coder REPL turn budgets and their AutoPilot surface."""

import asyncio
from types import SimpleNamespace

import pytest

from scripts.autopilot.config_applicator import ENV_PARAMS
from scripts.autopilot.species.numeric_swarm import SURFACES
from src.graph.budgets import _coder_repl_turn_token_cap
from src.graph.helpers import _execute_turn
from src.graph.state import TaskDeps, TaskState
from src.repl_environment import REPLEnvironment
from src.roles import Role

ENV = "ORCHESTRATOR_CODER_REPL_TURN_TOKEN_CAP"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 2560),
        ("1", 512),
        ("512", 512),
        ("6144", 6144),
        ("9999", 6144),
        ("0", 0),
        ("-1", 0),
        ("invalid", 2560),
    ],
)
def test_coder_cap_env(monkeypatch, value, expected):
    monkeypatch.delenv(ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(ENV, value)
    assert _coder_repl_turn_token_cap() == expected


def test_autopilot_surface():
    assert ENV_PARAMS["repl"]["coder_turn_token_cap"] == ENV
    spec = SURFACES["repl.coder_turn_token_cap"][0]
    assert spec.name == "repl.coder_turn_token_cap"


@pytest.mark.parametrize(
    ("role", "override", "cap", "expected"),
    [
        (Role.CODER_ESCALATION, None, "3000", 3000),
        (Role.CODER_ESCALATION, 4200, "3000", 4200),
        (Role.FRONTDOOR, None, "3000", 768),
        (Role.CODER_ESCALATION, None, "0", None),
    ],
)
def test_execute_turn_cap(monkeypatch, role, override, cap, expected):
    monkeypatch.setenv(ENV, cap)
    monkeypatch.setenv("ORCHESTRATOR_FRONTDOOR_REPL_NON_TOOL_N_TOKENS", "768")
    captured = {}

    async def capture(*args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after capturing call")

    monkeypatch.setattr("src.graph.helpers._call_llm_capturing_meta", capture)
    state = TaskState(
        task_id="cap-test",
        prompt="test",
        tool_required=False,
        escalation_prompt="test",
        think_harder_config={"n_tokens": override} if override else None,
    )
    repl = REPLEnvironment(context="test")
    primitives = SimpleNamespace(llm_call=lambda *args, **kwargs: "")
    asyncio.run(
        _execute_turn(
            SimpleNamespace(state=state, deps=TaskDeps(repl=repl, primitives=primitives)), role
        )
    )
    assert captured.get("n_tokens") == expected
