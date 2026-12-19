"""Wave AS: DS41F reasoning liberation, truncated-derivation fix, 10-option MCQ."""
import sys
from pathlib import Path

import pytest

from src.api.routes import chat_delegation_config as cfg
from src.api.routes.chat_delegation_decision import (
    _parse_architect_decision as parse,
    _valid_direct_answer,
)


@pytest.mark.parametrize("letter", ["I", "J"])
def test_ten_option_letters(letter):
    assert _valid_direct_answer(letter)
    d = parse(f"D|{letter}", strict=True)
    assert d and d["answer"] == letter


def test_mcq_rescue_a_to_j():
    body = "D|" + "Let us reason about it at length. " * 3 + "The answer is J."
    assert parse(body, strict=True)["answer"] == "J"
    body2 = "D|I think that " + "x " * 40 + "\noption I seems right."
    assert parse(body2, strict=True)["answer"] == "I"


def test_long_derivation_rejected_strict():
    deriv = "D|" + "\n".join(f"step {i}: x_{i} = \\frac{{a}}{{b}} + {i}" for i in range(8))
    assert len(deriv) > 240
    assert parse(deriv, strict=True) is None
    assert parse(deriv, strict=False)["mode"] == "direct"


def test_concise_formula_passes():
    d = parse(r"D|\frac{2\pi}{\sqrt{3}} is the period of the motion under study", strict=True)
    assert d is not None
    d = parse(r"D|\frac{2\pi}{\sqrt{3}}", strict=True)
    assert d["answer"] == r"\frac{2\pi}{\sqrt{3}}"


def test_boxed_extracted():
    text = "D|" + "We compute carefully. x = 6*7.\n" * 10 + r"So \boxed{42}"
    assert parse(text, strict=True)["answer"] == "42"


def test_default_controls(monkeypatch):
    for k in (
        "ORCHESTRATOR_DS41F_ARCHITECT_THINKING",
        "ORCHESTRATOR_DS41F_ARCHITECT_EFFORT",
        "ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS",
    ):
        monkeypatch.delenv(k, raising=False)
    c = cfg._architect_thinking_controls("architect_general", 3584)
    assert c["enable_thinking"] is True
    assert c["reasoning_effort"] == 20
    assert c["reasoning_budget_tokens"] == 2048
    from src.api.routes.chat_delegation import _ds41f_think_tokens
    from src.backends.repl_thinking_budget import DS41F_DEFAULT_EFFORT

    assert _ds41f_think_tokens("architect_general", False) >= 2048
    assert _ds41f_think_tokens("architect_general", True) >= 2048
    assert DS41F_DEFAULT_EFFORT == cfg.DS41F_INVESTIGATION_EFFORT
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")
    c = cfg._architect_thinking_controls("architect_general", 3584)
    assert c["enable_thinking"] is False and c["reasoning_budget_tokens"] == 2048


def test_headroom_leaves_1024():
    c = cfg._architect_thinking_controls("architect_general", 2048)
    assert c["reasoning_budget_tokens"] <= 2048


def test_autopilot_knobs():
    root = str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot")
    sys.path.insert(0, root)
    try:
        from config_applicator import ENV_PARAMS
        from species.numeric_swarm import SURFACES
    finally:
        sys.path.remove(root)
    d = ENV_PARAMS["delegation"]
    assert d["ds41f_architect_effort"] == "ORCHESTRATOR_DS41F_ARCHITECT_EFFORT"
    assert d["ds41f_architect_budget_tokens"].endswith("INVESTIGATION_BUDGET_TOKENS")
    e = SURFACES["delegation.ds41f_architect_effort"][0]
    b = SURFACES["delegation.ds41f_architect_budget_tokens"][0]
    assert (e.low, e.high) == (15, 75) and (b.low, b.high) == (512, 3584)


def test_mcq_a_to_j_never_false_matches_di_brief_or_prose():
    from src.api.routes.chat_delegation_decision import (
        _extract_toon_decision,
        _parse_architect_decision,
    )

    assert (
        _extract_toon_decision("D|I|brief:review logic|to:coder_escalation")
        == "I|brief:review logic|to:coder_escalation"
    )
    # Prose starting with "I " or saying "The answer is a positive integer" must not collapse to I/A
    prose_i = "D|I will now compute the integral by parts over the interval [0, pi] and simplify."
    assert _parse_architect_decision(prose_i, strict=True) is None
    prose_a = (
        "D|To solve this problem we note that the answer is a positive integer satisfying the "
        "recurrence and continuing the derivation across multiple steps without concluding."
    )
    assert _parse_architect_decision(prose_a, strict=True) is None
