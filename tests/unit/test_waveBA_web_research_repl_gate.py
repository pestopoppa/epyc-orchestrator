"""Live web research must reach the REPL and receive a tool hint."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.routes.chat_routing import (
    _requires_web_research_repl,
    _select_mode,
    _should_use_direct,
    detect_tool_requirement,
)


@pytest.mark.parametrize(
    "prompt",
    [
        "What is the current latest release version of Python?",
        "Who is the current CEO of AMD?",
        "Search online for the 2025 Nobel Prize in Physics",
        "Find the official documentation for FastAPI",
    ],
)
def test_live_research_forces_repl(prompt, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_WEB_RESEARCH_GUARD", "1")
    router = SimpleNamespace(route_with_mode=Mock(return_value=(None, None, "direct")))
    assert _requires_web_research_repl(prompt)
    assert not _should_use_direct(prompt, None)
    assert _select_mode(prompt, "", SimpleNamespace(hybrid_router=router)) == "repl"
    assert detect_tool_requirement(prompt) == (True, "web_search")
    router.route_with_mode.assert_not_called()


def test_guard_exclusions_and_toggle(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_WEB_RESEARCH_GUARD", "1")
    prompt = "What is the current CEO of AMD?"
    assert not _requires_web_research_repl("What is the capital of France?")
    assert _should_use_direct("What is the capital of France?", None)
    assert not _requires_web_research_repl(f"{prompt}\nA) A\nB) B\nC) C\nD) D")
    assert not _requires_web_research_repl(prompt, "x" * 200)
    monkeypatch.setenv("ORCHESTRATOR_REPL_WEB_RESEARCH_GUARD", "0")
    assert not _requires_web_research_repl(prompt)
    assert _should_use_direct(prompt, None)
    assert detect_tool_requirement(prompt) == (False, None)
