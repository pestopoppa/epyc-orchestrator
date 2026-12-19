"""Wave AT-1: DS41F bounded thinking (calibrated defaults + streaming unclosed-think cap)."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes import chat_delegation_config as cfg
from src.backends import repl_thinking_budget as rtb

DERIV = "Let x be the side length; expand the quadratic and collect terms carefully. " * 100  # ~7.4k


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (
        "ORCHESTRATOR_DS41F_ARCHITECT_THINKING",
        "ORCHESTRATOR_DS41F_ARCHITECT_EFFORT",
        "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_EFFORT",
        "ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS",
        "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS",
        "ORCHESTRATOR_DS41F_MAX_UNCLOSED_THINK_CHARS",
    ):
        monkeypatch.delenv(k, raising=False)


def test_calibrated_defaults():
    assert rtb.DS41F_DEFAULT_EFFORT == 20
    inv = cfg._architect_thinking_controls("architect_general", 3072)
    syn = cfg._architect_thinking_controls("architect_general", 2048, synthesis=True)
    assert inv["enable_thinking"] is True and syn["enable_thinking"] is True
    assert (inv["reasoning_effort"], inv["reasoning_budget_tokens"]) == (20, 2048)
    assert (syn["reasoning_effort"], syn["reasoning_budget_tokens"]) == (20, 1280)
    assert delegation._ds41f_think_tokens("architect_general", False) == 3072
    assert delegation._ds41f_think_tokens("architect_general", True) == 2048


def _harness(monkeypatch, llm):
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.deadline = None
    prim.get_request_deadline_s.return_value = None
    prim.get_request_priority.return_value = "interactive"
    prim.get_request_workload_class.return_value = "chat"
    prim._early_stop_check = None
    prim._backends = None

    @contextmanager
    def ctx(**kw):
        yield

    prim.request_context.side_effect = ctx
    prim.llm_call = MagicMock(side_effect=lambda *a, **k: llm(prim))
    return prim


def _probe(monkeypatch, probes, reply="D|42"):
    results = {}

    def llm(prim):
        for name, t in probes.items():
            results[name] = prim._early_stop_check(t)
        return reply

    prim = _harness(monkeypatch, llm)
    delegation._architect_delegated_answer(
        "What is 6*7?", "", prim, SimpleNamespace(tool_registry=None), max_loops=1
    )
    return results


PROBES = {
    "unclosed_long": "r" * 7000,
    "unclosed_short": "r" * 500,
    "closed_long": "r" * 9000 + "</think>D|42",
}


def test_early_stop_unclosed_only(monkeypatch):
    monkeypatch.setattr(delegation, "_valid_delegate_roles", lambda: {"coder_escalation"})
    r = _probe(monkeypatch, PROBES)
    assert r == {"unclosed_long": True, "unclosed_short": False, "closed_long": False}


def test_early_stop_off_when_thinking_disabled(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")
    assert _probe(monkeypatch, PROBES)["unclosed_long"] is False


def test_early_stop_off_when_env_zero(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_MAX_UNCLOSED_THINK_CHARS", "0")
    assert _probe(monkeypatch, PROBES)["unclosed_long"] is False


def test_unclosed_derivation_hands_off_to_coder_escalation(monkeypatch):
    stopped = []

    def llm(prim):
        stopped.append(prim._early_stop_check(DERIV))
        return DERIV

    prim = _harness(monkeypatch, llm)
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    spec = MagicMock(return_value=("verified 41", 0, [], [], False, False, {}, []))
    monkeypatch.setattr(delegation, "_run_specialist_loop", spec)
    monkeypatch.setattr(delegation, "_compress_report_for_loop", lambda r, *a, **k: (r, None))
    monkeypatch.setattr(
        delegation, "_valid_delegate_roles", lambda: {"coder_escalation", "worker_general"}
    )
    prim.llm_call.side_effect = lambda *a, **k: (
        llm(prim) if prim.llm_call.call_count == 1 else "[ERROR: repair unavailable]"
    )
    answer, _ = delegation._architect_delegated_answer(
        "Prove it", "", prim, SimpleNamespace(tool_registry=None), max_loops=1
    )
    assert stopped and stopped[0] is True
    spec.assert_called()
    assert "coder_escalation" in str(spec.call_args)
    assert not answer.startswith("[ERROR:")
