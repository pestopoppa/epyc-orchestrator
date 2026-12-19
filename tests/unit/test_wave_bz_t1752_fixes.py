import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.routes import chat_delegation as cd
from src.api.routes import chat_delegation_decision as dec
from src.proactive_delegation import consultation_cascade as cascade


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CASCADE_TYPED_SCHEMA", "1")
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "1")


def test_schema_key_facts():
    assert "key_facts" in cascade.SEED_SCHEMA["properties"]
    assert "eliminated" not in cascade.SEED_SCHEMA["properties"]


def test_seed_render_and_max_tokens():
    d = {"constraints": ["c"], "key_facts": ["f"], "strategy": "s"}
    call = Mock(return_value=json.dumps(d))
    out = cascade.prepend_initial_analysis(call, "Q")
    assert call.call_args.kwargs["max_tokens"] == 320
    assert call.call_args.kwargs["enable_thinking"] is False
    assert "Constraints: c\nKey facts: f\nStrategy: s" in out


def test_truncated_json_fails_open():
    call = Mock(return_value='{"constraints": ["a", "b')
    assert cascade.prepend_initial_analysis(call, "Q") == "Q"


def test_plain_text_legacy(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CASCADE_TYPED_SCHEMA", "0")
    out = cascade.prepend_initial_analysis(Mock(return_value="plain seed"), "Q")
    assert "plain seed" in out


def test_repair_instruction_concise():
    t = dec._DECISION_REPAIR_INSTRUCTION
    assert "NEVER copy long step-by-step" in t


def _resolve(monkeypatch, value, reason=""):
    res = SimpleNamespace(status="parsed", value=value, reason=reason)
    monkeypatch.setattr(dec, "parse_with_repair", lambda *a, **k: res)
    prim = Mock()
    out = dec.resolve_architect_decision(
        "unparseable prose " * 10, primitives=prim, architect_role="architect_general"
    )
    return out, res


def test_direct_salvage_from_brief(monkeypatch):
    out, _ = _resolve(monkeypatch, {"mode": "direct", "answer": "", "brief": "B"})
    assert out["mode"] == "direct" and out["answer"] == "B"


def test_investigate_salvage_to_direct(monkeypatch):
    v = {"mode": "investigate", "answer": "42", "brief": "", "delegate_to": ""}
    out, _ = _resolve(monkeypatch, v)
    assert out["mode"] == "direct" and out["answer"] == "42"


def test_nonempty_reject_reason(monkeypatch):
    out, res = _resolve(
        monkeypatch, {"mode": "investigate", "answer": "", "brief": "", "delegate_to": ""}
    )
    assert res.reason.startswith("semantic_reject:")
    assert "reason=''" not in out["answer"]
    assert "semantic_reject" in out["answer"]


def test_ds41f_outer_budget():
    role = next(iter(cd.DS41F_ROLES))
    assert cd.PHASE_A_CPU_MIN_SECONDS + cd._min_synthesis_remaining_s(role) == 420
