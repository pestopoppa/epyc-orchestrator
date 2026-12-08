"""RI-20: opt-in '## Routing Intelligence' on the graph path's turn-0 root prompt. Inference-free."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.graph.helpers import _execute_turn
from src.graph.state import TaskDeps, TaskState
from src.prompt_builders.builder import build_routing_context
from src.repl_environment import REPLEnvironment
from src.roles import Role
from tests.support.oab_helpers import _RecordingPrimitives

FLAG = "ORCHESTRATOR_GRAPH_ROUTING_INTELLIGENCE"
HEADER = "## Routing Intelligence"


def _router() -> Mock:
    router = Mock()
    router.retriever.retrieve_for_routing.return_value = []
    return router


async def _prompts(*, router=None, explicit=None, turns=1, on_deps=False) -> list[str]:
    prims = _RecordingPrimitives(["```python\nprint('x')\n```"] * turns)
    repl = REPLEnvironment(context="ctx", hybrid_router=router)
    state = TaskState(task_id="ri20", prompt="Sum two numbers.")
    deps = TaskDeps(primitives=prims, repl=repl)
    if explicit is not None:
        if on_deps:
            deps = SimpleNamespace(**vars(deps), routing_context=explicit)
        else:
            state.routing_context = explicit
    ctx = SimpleNamespace(state=state, deps=deps)
    for _ in range(turns):
        await _execute_turn(ctx, Role.FRONTDOOR)
    roots = prims.root_prompts()
    assert len(roots) == turns
    return roots


@pytest.mark.parametrize("value", [None, "", "0"])
async def test_default_off_is_byte_identical(monkeypatch, value):
    monkeypatch.delenv(FLAG, raising=False)
    baseline = await _prompts()
    if value is not None:
        monkeypatch.setenv(FLAG, value)
    router = _router()
    assert await _prompts(router=router, explicit="HINT") == baseline
    assert HEADER not in baseline[0]
    router.retriever.retrieve_for_routing.assert_not_called()


async def test_on_turn0_matches_streaming_section(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    expected = build_routing_context(
        role=Role.FRONTDOOR, hybrid_router=_router(), task_description="Sum two numbers."
    )
    assert expected
    prompt = (await _prompts(router=_router()))[0]
    assert f"{HEADER}\n{expected}" in prompt
    assert prompt.count(HEADER) == 1


@pytest.mark.parametrize("on_deps", [False, True])
async def test_on_explicit_context_from_state_or_deps(monkeypatch, on_deps):
    monkeypatch.setenv(FLAG, "1")
    prompt = (await _prompts(explicit="HINT", on_deps=on_deps))[0]
    assert f"{HEADER}\nHINT" in prompt


async def test_on_later_turns_not_reinjected(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    router = _router()
    first, second = await _prompts(router=router, turns=2)
    assert HEADER in first
    assert HEADER not in second
    router.retriever.retrieve_for_routing.assert_called_once()


@pytest.mark.parametrize("explicit", [None, ""])
async def test_on_without_context_is_noop(monkeypatch, explicit):
    monkeypatch.delenv(FLAG, raising=False)
    baseline = await _prompts()
    monkeypatch.setenv(FLAG, "1")
    assert await _prompts(explicit=explicit) == baseline
