"""Wave AW-1: executable code verification forces REPL mode."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes.chat_routing import (
    _requires_executable_verification as req,
    _select_mode,
    _should_use_direct,
)


def _state():
    router = MagicMock()
    router.route_with_mode.return_value = ("frontdoor", "direct")
    return SimpleNamespace(hybrid_router=router)


OUT = 'def f(s):\n    return s[::-1] + s[1:]\n\nComplete: assert f("abc") == ??'
INP = "def f(x):\n    return [x, x + 1]\n\nFind an input such that f(input) produces [1, 2]"
SHORT = "What is the output of f(3)?\ndef f(x): return x*2"


@pytest.mark.parametrize("prompt", [OUT, INP, SHORT])
def test_select_mode_repl_despite_memrl_direct(prompt):
    assert _select_mode(prompt, "", _state()) == "repl"


def test_short_not_direct():
    assert len(SHORT) < 300
    assert _should_use_direct(SHORT, None) is False


def test_negatives(monkeypatch):
    mcq = "def f(x):\n    return x\nWhat is the output of f(2)?\nA) 1\nB) 2\nC) 3\nD) 4"
    assert req(mcq) is False
    assert req("What is the capital of France?") is False
    assert req("Write a Python function to sort a list") is False
    assert req(OUT, "x" * 4000) is False
    monkeypatch.setenv("ORCHESTRATOR_REPL_EXEC_VERIFY_GUARD", "0")
    assert req(OUT) is False
