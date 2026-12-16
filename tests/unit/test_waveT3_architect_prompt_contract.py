"""Contracts for compressed architect investigation and synthesis prompts."""

from pathlib import Path
from string import Formatter

PROMPTS = Path(__file__).resolve().parents[2] / "orchestration" / "prompts"
INVESTIGATE = (PROMPTS / "architect_investigate.md").read_text()
SYNTHESIS = (PROMPTS / "architect_synthesis.md").read_text()


def fields(template):
    return {name for _, name, _, _ in Formatter().parse(template) if name is not None}


def test_template_placeholders_and_decision_protocol():
    assert fields(INVESTIGATE) == {"valid_roles_section", "context_section", "question"}
    assert fields(SYNTHESIS) == {"investigate_option", "question", "report"}
    assert "<answer>" in INVESTIGATE and '<delegate to="role_name">' in INVESTIGATE
    assert "<answer>" in SYNTHESIS and "<answer>Approved</answer>" in SYNTHESIS
    assert "Do not emit <answer>Approved</answer>" in SYNTHESIS


def test_symbolic_computation_and_heavy_delegation():
    assert "fenced ```python block" in INVESTIGATE
    assert "print(result)" in INVESTIGATE
    for library in ("sympy", "mpmath", "fractions", "numpy", "scipy", "math", "itertools"):
        assert library in INVESTIGATE
    for guidance in (
        "multi-step derivation",
        "combinatorial search",
        "algorithmic implementation",
        "competition math",
        "multi-equation physics",
        "competitive coding",
        "mathematical reduction",
        "governing equations",
        "key invariant",
        "verification check",
        '<delegate to="coder_escalation">',
        '<delegate to="worker_general">',
        "grinding long arithmetic",
    ):
        assert guidance in INVESTIGATE


def test_codebase_discovery_guardrails_and_synthesis():
    for guidance in (
        "open questions",
        "file relationships",
        "missing evidence",
        "Do NOT propose an implementation",
        "Do NOT assume omitted files are irrelevant",
        "not as a solution plan",
    ):
        assert guidance in INVESTIGATE
    assert "Independently verify" in SYNTHESIS
    assert "verified REPL or specialist outputs" in SYNTHESIS
    assert "do not re-derive long arithmetic in prose" in SYNTHESIS


def test_prompts_are_concise():
    assert len(INVESTIGATE.splitlines()) <= 48
    assert len(SYNTHESIS.splitlines()) <= 50
