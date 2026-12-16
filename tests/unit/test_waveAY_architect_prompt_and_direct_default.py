"""Wave AY-3: native <answer>/<delegate> architect prompt + MCQ direct default."""

from pathlib import Path

import pytest

from src.api.routes.chat import _is_architect_direct_mcq

PROMPT = (
    Path(__file__).resolve().parents[2] / "orchestration" / "prompts" / "architect_investigate.md"
).read_text()

MCQ = "Which gas is lightest?\nA) Helium\nB) Hydrogen\nC) Neon\nD) Argon"


def test_prompt_native_syntax():
    assert "<answer>" in PROMPT and "</answer>" in PROMPT
    assert '<delegate to="' in PROMPT
    assert "I|brief:" not in PROMPT and "D|" not in PROMPT
    for ph in ("{valid_roles_section}", "{context_section}", "{question}"):
        assert ph in PROMPT


def test_prompt_specialist_guidance_and_invariants():
    assert '<delegate to="worker_general">' in PROMPT and "GPU0" in PROMPT
    assert '<delegate to="coder_escalation">' in PROMPT and "GPU1" in PROMPT
    assert "60–180 tokens" in PROMPT
    assert "niche trivia" in PROMPT and "rather than delegating to a smaller model" in PROMPT
    assert "repository/file" in PROMPT and "Do NOT propose an implementation" in PROMPT
    assert "Do NOT delegate to coder" in PROMPT


def test_mcq_true(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_MCQ_DIRECT_FAST", raising=False)
    assert _is_architect_direct_mcq(MCQ)
    big = "Pick one.\n" + "\n".join(f"({c}) opt {c}" for c in "ABCDEFGHIJ")
    assert _is_architect_direct_mcq(big, "short ctx")


@pytest.mark.parametrize(
    "prompt,ctx",
    [
        (MCQ + "\n```py\nx=1\n```", ""),
        ("Implement a sorter.\nA) x\nB) y", ""),
        (MCQ, "c" * 2000),
        ("No options here", ""),
        (MCQ + "x" * 2500, ""),
    ],
)
def test_mcq_false(monkeypatch, prompt, ctx):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_MCQ_DIRECT_FAST", raising=False)
    assert not _is_architect_direct_mcq(prompt, ctx)


def test_mcq_env_disable(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_MCQ_DIRECT_FAST", "0")
    assert not _is_architect_direct_mcq(MCQ)
