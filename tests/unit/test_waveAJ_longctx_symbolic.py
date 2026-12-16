"""Wave AJ-2: symbolic REPL guard and concise direct lookup hint."""

from __future__ import annotations

import pytest

from src.api.routes import chat_routing as cr
from src.api.routes.chat_pipeline import direct_stage as ds

MOVES = " ".join(["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"] * 4)
UCI = f"Starting from the initial position, apply these moves: {MOVES}. What is the final FEN?"
STEPS = "Simulate this machine.\n" + "\n".join(f"{i}. INC r{i % 3}" for i in range(1, 20)) + "\nGive the final register state."
LOOKUP = "Question: What is the value of key_8571?"
HAYSTACK_LOOKUP = (
    "Here is a long document that may explain and write about many topics. "
    + ("The grass is green. The sky is blue. " * 220)
    + "\n\nQuestion: What is the value of key_8571?"
)
LONG_MCQ = (
    "This essay will explain how to build a solution and write a Python program. "
    + ("doc text filler " * 1200)
    + "\nWhich option is right?\n"
    + "A) " + ("long option alpha " * 8) + "\n"
    + "B) " + ("long option beta " * 8) + "\n"
    + "C) " + ("long option gamma " * 8) + "\n"
    + "D) " + ("long option delta " * 8)
)


@pytest.fixture(autouse=True)
def _clear(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REPL_SYMBOLIC_GUARD", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP", raising=False)


class _Router:
    def route_with_mode(self, _ir):
        return ("r", "s", "direct")


class _State:
    hybrid_router = _Router()


def test_symbolic_triggers():
    assert cr._requires_symbolic_repl(UCI, None)
    assert cr._requires_symbolic_repl(STEPS, "")


def test_symbolic_blocks_memrl_demotion():
    assert cr._select_mode(UCI, "", _State()) == "repl"


def test_symbolic_env_disable(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_REPL_SYMBOLIC_GUARD", "0")
    assert not cr._requires_symbolic_repl(UCI, None)


def test_symbolic_flag_disable(monkeypatch):
    class F:
        repl_symbolic_guard = False

    monkeypatch.setattr("src.features.features", lambda: F())
    assert not cr._requires_symbolic_repl(UCI, None)


@pytest.mark.parametrize(
    "p",
    [
        "What is the capital of France?",
        "Which is correct?\nA) x\nB) y\nC) z\nD) w",
        "Write a short poem about the sea.",
        "The final board state matters in chess.",
    ],
)
def test_symbolic_negative(p):
    assert not cr._requires_symbolic_repl(p, None)


def test_hint_triggers():
    assert ds._concise_lookup_hint(LOOKUP)
    assert len(HAYSTACK_LOOKUP) > 7000
    assert ds._concise_lookup_hint(HAYSTACK_LOOKUP)
    assert len(LONG_MCQ) > 19000
    assert ds._concise_lookup_hint(LONG_MCQ)


@pytest.mark.parametrize(
    "p",
    [
        "Summarize the following document in detail.",
        "Explain why the sky is blue.",
        "Write a Python function that sorts a list.",
        "Question: What is the value of x? Explain your derivation step by step.",
    ],
)
def test_hint_skips(p):
    assert ds._concise_lookup_hint(p) == ""


def test_hint_env_disable(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP", "0")
    assert ds._concise_lookup_hint(LOOKUP) == ""


def test_hint_flag_disable(monkeypatch):
    class F:
        direct_concise_lookup = False

    monkeypatch.setattr("src.features.features", lambda: F())
    assert ds._concise_lookup_hint(LOOKUP) == ""


@pytest.mark.parametrize("prompt", [UCI, STEPS])
def test_symbolic_repl_prompt_appends_instruction(prompt):
    from src.api.routes.chat_pipeline.repl_executor import _symbolic_repl_prompt

    out = _symbolic_repl_prompt(prompt, None)
    assert out.startswith(prompt)
    assert "programmatically in the Python REPL before calling FINAL(answer)" in out


def test_symbolic_repl_prompt_normal_and_disabled(monkeypatch):
    from src.api.routes.chat_pipeline.repl_executor import _symbolic_repl_prompt

    assert _symbolic_repl_prompt("What is 2+2?", None) == "What is 2+2?"
    monkeypatch.setenv("ORCHESTRATOR_REPL_SYMBOLIC_GUARD", "0")
    assert _symbolic_repl_prompt(UCI, None) == UCI
