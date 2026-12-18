from unittest.mock import MagicMock

import pytest

from src.api.routes.chat_delegation import (
    _failure_detail,
    _is_intent_only_preamble,
    _run_architect_decision,
)

PRE = "I will compute small cases to infer the exact extremal behavior."


def test_failure_detail_queue_full():
    msg = "[ERROR: [ERROR: admission] Backend queue full for http://localhost:8083]"
    assert _failure_detail(msg, in_band=True) == "InBandError; admission_queue_full"


def test_failure_detail_timeout_intact():
    msg = "[ERROR: admission] Deadline expired before acquiring ..."
    assert _failure_detail(msg, in_band=True) == "InBandError; admission_queue_timeout"
    assert _failure_detail("timed out", in_band=True) == "InBandError; timeout"


@pytest.mark.parametrize(
    "t", [PRE, "Let me check the edge cases first.", "First, let's compute the discriminant."]
)
def test_preamble_true(t):
    assert _is_intent_only_preamble(t)


@pytest.mark.parametrize(
    "t",
    [
        "I will pick B.",
        "The answer is 42.",
        "Let me explain: the value is 7.",
        "42",
        "D|42",
        "<answer>42</answer>",
        "I will compute\nthings",
        "I will " + "compute " * 40,
        "",
    ],
)
def test_preamble_false(t):
    assert not _is_intent_only_preamble(t)


def _run(outputs, synthesis=False):
    prim = MagicMock()
    prim.llm_call = MagicMock(side_effect=list(outputs))
    res = _run_architect_decision(
        "ARCH PROMPT", "q?", prim, "architect_general", None, synthesis=synthesis
    )
    return res, prim


def test_nudges_once_and_accepts_turn1():
    res, prim = _run([PRE, "D|42"])
    assert prim.llm_call.call_count == 2
    assert "You stated an intent" in prim.llm_call.call_args_list[1].args[0]
    assert "42" in str(res[0])


def test_no_loop_when_turn1_prose():
    res, prim = _run([PRE, "I will think more about it."])
    assert prim.llm_call.call_count == 2
    assert res[0] is not None


def test_no_nudge_in_synthesis():
    _, prim = _run([PRE], synthesis=True)
    assert prim.llm_call.call_count == 1
