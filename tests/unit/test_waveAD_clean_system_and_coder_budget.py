"""Clean architect messages and specialist thinking headroom."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.backends.repl_thinking_budget import current_thinking_controls, thinking_controls_scope
from src.prompt_builders.review import build_architect_investigate_prompt


def test_split_messages_have_clean_boundaries():
    system, user = build_architect_investigate_prompt(
        "What is 2+2?", "evidence", separate_system=True
    )
    assert "Question:" not in system
    assert not system.endswith("Decision:")
    assert "What is 2+2?" in user and "evidence" in user
    assert user.endswith("\n\nDecision:")


def test_prompt_requires_bare_concise_answer():
    prompt = Path("orchestration/prompts/architect_investigate.md").read_text()
    assert len(prompt.splitlines()) <= 40
    assert "ONLY the concise final answer" in prompt
    assert "bare LaTeX formula" in prompt
    assert "No surrounding prose" in prompt


@pytest.mark.parametrize(
    "role,question,cap,override,expected",
    [
        (
            "coder_escalation",
            "Write a Python solution",
            4096,
            {},
            {"enable_thinking": True, "reasoning_budget_tokens": 1536},
        ),
        (
            "coder_escalation",
            "Write a Python solution",
            2048,
            {},
            {"enable_thinking": True, "reasoning_budget_tokens": 1024},
        ),
        ("coder_escalation", "Write a Python solution", 2047, {}, {}),
        ("worker_general", "Write a Python solution", 4096, {}, {}),
        ("coder_escalation", "What is the capital of France?", 4096, {}, {}),
        (
            "coder_escalation",
            "Write a Python solution",
            4096,
            {"enable_thinking": False, "reasoning_budget_tokens": 77},
            {"enable_thinking": False, "reasoning_budget_tokens": 77},
        ),
    ],
)
def test_specialist_budget_scope(monkeypatch, role, question, cap, override, expected):
    cfg = replace(
        delegation._delegation_config(),
        specialist_max_turns_repl=1,
        specialist_corpus_context=False,
        compact_specialist_prompt=True,
    )
    monkeypatch.setattr(delegation, "_delegation_config", lambda: cfg)
    monkeypatch.setattr(delegation, "_delegation_specialist_turn_token_cap", lambda **kwargs: cap)
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(
        is_final=True, final_answer="print(42)", output="", error=""
    )
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    primitives = MagicMock()
    primitives._last_inference_meta = {}
    seen = []

    def generate(*args, **kwargs):
        seen.append((current_thinking_controls(), kwargs["n_tokens"]))
        return "```python\nprint(42)\n```"

    primitives.llm_call.side_effect = generate
    with thinking_controls_scope(**override):
        delegation._run_specialist_loop(question, "", "implement", role, "repl", primitives, None)
        assert current_thinking_controls() == override
    assert seen == [(expected, cap)]
    assert current_thinking_controls() == {}
