import json

import pytest

from src.api.routes import chat_delegation_config as cfg
from src.api.routes import chat_delegation_decision as d

OK = json.dumps({"action": "direct", "answer": "x", "brief": "", "delegate_to": "", "delegate_mode": ""})


class Prim:
    def __init__(self, replies, urls=None):
        self.replies = list(replies)
        self.calls = []
        if urls is not None:
            self.server_urls = urls

    def llm_call(self, prompt, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _emit(p):
    return d.emit_typed_phase_a_decision("q", "r", primitives=p, architect_role="architect_general")


def test_mode_default_and_overrides(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", raising=False)
    assert d.phase_a_typed_decision_mode() == "enforce"
    for m in ("off", "shadow"):
        monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", m)
        assert d.phase_a_typed_decision_mode() == m


def test_default_tokens_and_no_urls_stays_on_architect(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", raising=False)
    p = Prim([OK])
    assert _emit(p)["action"] == "direct"
    assert p.calls[0]["n_tokens"] == 512
    assert p.calls[0]["role"] == "architect_general"


def test_offload_to_fast_role(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", raising=False)
    p = Prim([OK], {"frontdoor": "u"})
    assert _emit(p) is not None
    assert [c["role"] for c in p.calls] == ["frontdoor"]


@pytest.mark.parametrize("bad", [RuntimeError("boom"), "not json"])
def test_fallback_to_architect(monkeypatch, bad):
    monkeypatch.delenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", raising=False)
    p = Prim([bad, OK], {"frontdoor": "u"})
    assert _emit(p) is not None
    assert [c["role"] for c in p.calls] == ["frontdoor", "architect_general"]


def test_fast_role_off(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE", "off")
    p = Prim([OK], {"frontdoor": "u"})
    _emit(p)
    assert [c["role"] for c in p.calls] == ["architect_general"]


def test_ds41f_default_budgets():
    assert (
        cfg.DS41F_INVESTIGATION_BUDGET_TOKENS,
        cfg.DS41F_CONCISE_BUDGET_TOKENS,
        cfg.DS41F_DEEP_BUDGET_TOKENS,
    ) == (1536, 1024, 1792)
