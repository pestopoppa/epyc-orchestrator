"""Wave AY-2: native decisions bypass repair and stop completed streams."""

from unittest.mock import MagicMock, patch

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes import chat_delegation_decision as decision


@pytest.fixture(autouse=True)
def roles(monkeypatch):
    monkeypatch.setattr(
        decision, "_valid_delegate_roles", lambda: {"coder_escalation", "worker_general"}
    )


def resolve(reply):
    primitives = MagicMock()
    with patch.object(decision, "parse_with_repair") as repair:
        result = decision.resolve_architect_decision(
            reply, primitives=primitives, architect_role="architect_general"
        )
    repair.assert_not_called()
    primitives.llm_call.assert_not_called()
    return result


@pytest.mark.parametrize(
    "answer",
    [
        "42",
        "B",
        "ASC 606-10-25-15",
        r"\frac{2}{5}",
        "[1, 2, 3]",
        "First line\nSecond line",
        "This is correct. Verification is complete.",
    ],
)
def test_native_answer_needs_no_repair(answer):
    result = resolve(f"<answer>{answer}</answer>")
    assert result["mode"] == "direct"
    assert result["answer"] == answer


@pytest.mark.parametrize(
    "attrs,brief,role,mode",
    [
        ('to="worker_general"', "Compute 17^3 + 29^2 and verify.", "worker_general", "react"),
        ('to="coder_escalation" mode="repl"', "Implement Dijkstra...", "coder_escalation", "repl"),
        ("to='worker_general' mode='direct'", "Check X", "worker_general", "direct"),
        ("to=worker_general", "Check X", "worker_general", "react"),
        ("to=worker_coder", "Check X", "coder_escalation", "react"),
        ("to=invalid", "Check X", "coder_escalation", "react"),
        ("", "Check X", "coder_escalation", "react"),
    ],
)
def test_native_delegate_needs_no_repair(attrs, brief, role, mode):
    result = resolve(f"<delegate {attrs}> {brief} </delegate>")
    assert result == {
        "mode": "investigate",
        "answer": "",
        "brief": brief,
        "delegate_to": role,
        "delegate_mode": mode,
    }


def test_fallback_to_first_valid_role(monkeypatch):
    monkeypatch.setattr(decision, "_valid_delegate_roles", lambda: {"worker_general"})
    assert resolve("<delegate>Check X</delegate>")["delegate_to"] == "worker_general"


@pytest.mark.parametrize(
    "reply,mode,value",
    [
        (
            '<think>maybe <delegate to="coder_escalation">old</delegate></think><answer>B</answer>',
            "direct",
            "B",
        ),
        (
            "reasoning about <answer>wrong</answer></think>\n<answer>correct</answer>",
            "direct",
            "correct",
        ),
        ("<THINK><answer>wrong</answer></THINK><ANSWER>correct</ANSWER>", "direct", "correct"),
        ("<answer>old</answer><answer>new</answer><answer> </answer>", "direct", "new"),
        ("<delegate>old</delegate><delegate>new</delegate>", "investigate", "new"),
        ("<delegate>old</delegate><answer>new</answer>", "direct", "new"),
        ("<answer>old</answer><delegate>new</delegate>", "investigate", "new"),
        ("I|brief:old|to:coder_escalation\n<answer>new</answer>", "direct", "new"),
        ("<answer>new</answer>\nD|old", "direct", "new"),
    ],
)
def test_native_precedence_and_reasoning(reply, mode, value):
    result = resolve(reply)
    assert result["mode"] == mode
    assert result["answer" if mode == "direct" else "brief"] == value


@pytest.mark.parametrize(
    "reply",
    [
        "<answer> </answer>",
        "<answer>[ERROR: failed]</answer>",
        "<think><answer>wrong</answer>",
        "<delegate> </delegate>",
    ],
)
def test_invalid_native_is_not_a_clean_decision(reply):
    assert decision._parse_architect_decision(reply, strict=True) is None
    assert decision._extract_boxed_or_final_answer(decision._strip_think(reply)) is None


@pytest.mark.parametrize("reply", ["D|42", "I|brief:check X|to:coder_escalation"])
def test_legacy_is_unchanged(reply):
    assert resolve(reply) == decision._parse_architect_decision(reply, strict=True)


@pytest.mark.parametrize(
    "text,stop",
    [
        ('<delegate to="worker_general">Compute.</delegate>', True),
        ("reasoning</think><answer>42</answer>", True),
        ("<think>reasoning</think><DELEGATE>Compute.</DELEGATE>", True),
        ("<ANSWER>B</ANSWER>", True),
        ("<think><answer>wrong</answer>", False),
        ("<THINK><answer>wrong</answer>", False),
        ("<think><delegate>wrong</delegate>", False),
        ("<answer> </answer>", False),
        ("<answer>42</answer", False),
        ("<delegate>Compute.</delegate", False),
        ("D|42", False),
        ("I|brief:check X|to:coder_escalation\n", True),
    ],
)
def test_stream_completion_and_native_round_trip(monkeypatch, text, stop):
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    primitives._early_stop_check = None
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock())

    def generate(*args, **kwargs):
        assert primitives._early_stop_check(text) is stop
        return "<answer>42</answer>"

    primitives.llm_call.side_effect = generate
    result = delegation._run_architect_decision(
        "Decide", "6*7?", primitives, "architect_general", None
    )
    assert result[0] == "<answer>42</answer>"
    assert resolve(result[0])["answer"] == "42"
    assert primitives._early_stop_check is None
    primitives.llm_call.assert_called_once()
