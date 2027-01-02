from __future__ import annotations

from pathlib import Path

import pytest

from src.typed_decisions import transition_gates as tg
from src.typed_decisions import utility_router_v7 as v7

CAL = Path("/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v7/mobius_dm_v7_calibration.json")


def test_default_lambda():
    assert v7.DEFAULT_DM_V7_LAMBDA == 0.005


@pytest.mark.skipif(not CAL.exists(), reason="v7 calibration absent")
def test_real_calibration_platt_keys():
    cal = v7.load_mobius_v7_calibration(CAL)
    assert "post_specialist.post_specialist" in cal.platt
    assert "pre_routing_cap_cost.cap_coder_escalation" in cal.platt
    for k in ("post_specialist.post_specialist", "pre_routing_cap_cost.cap_coder_escalation"):
        assert {"a", "b"} <= set(cal.platt[k]) or len(cal.platt[k]) >= 2


def _dec(esc, role="architect_general", p=0.3):
    return v7.V7EscalationDecision(
        should_escalate=esc, target_role=role, net_gain=0.1, p_verdict_correct=p,
        p_rescue={}, net_gains={}, lam=0.005, margin=0.0,
    )


@pytest.mark.parametrize("mode", ["enforce", "shadow"])
@pytest.mark.parametrize("esc", [True, False])
def test_gates_delegate_to_v7(monkeypatch, mode, esc):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", mode)
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPECIALIST_GATE", mode)
    monkeypatch.setattr(v7, "dm_v7_utility_router_enabled", lambda: True)
    monkeypatch.setattr(v7, "evaluate_v7_post_frontdoor", lambda **k: _dec(esc))
    monkeypatch.setattr(v7, "evaluate_v7_post_specialist", lambda **k: _dec(esc))
    fd = tg.evaluate_post_frontdoor_gate(request_text="q", candidate_answer="a")
    sp = tg.evaluate_post_specialist_gate(request_text="q", candidate_answer="a")
    for r, edge, e_lab, s_lab in ((fd, "post_frontdoor", "escalate", "accept"),
                                  (sp, "post_specialist", "reinvestigate", "finalize")):
        assert r.edge == edge and r.mode == mode
        assert r.decision == (e_lab if esc else s_lab)
        assert r.should_escalate is (esc and mode == "enforce")
        assert r.p_escalate == pytest.approx(0.7)
        assert r.reason.startswith("dm_v7:")


def test_fallback_when_v7_returns_none(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE", "shadow")
    monkeypatch.setenv("ORCHESTRATOR_DM_POST_SPECIALIST_GATE", "shadow")
    monkeypatch.setattr(v7, "dm_v7_utility_router_enabled", lambda: True)
    monkeypatch.setattr(v7, "evaluate_v7_post_frontdoor", lambda **k: None)
    monkeypatch.setattr(v7, "evaluate_v7_post_specialist", lambda **k: None)
    called = []
    monkeypatch.setattr(tg, "_run_gate", lambda **k: called.append(k["edge"]) or "legacy")
    assert tg.evaluate_post_frontdoor_gate(request_text="q", candidate_answer="a") == "legacy"
    assert tg.evaluate_post_specialist_gate(request_text="q", candidate_answer="a") == "legacy"
    assert called == ["post_frontdoor", "post_specialist"]


def test_v7_enabled_env_and_calibration_default(monkeypatch, tmp_path):
    from src.typed_decisions import utility_router_v7 as u
    cal = tmp_path / "cal.json"
    monkeypatch.setenv(u.ENV_DM_V7_CALIBRATION_PATH, str(cal))
    monkeypatch.delenv(u.ENV_DM_V7_UTILITY_ROUTER, raising=False)
    assert u.dm_v7_utility_router_enabled() is False
    cal.write_text("{}")
    assert u.dm_v7_utility_router_enabled() is True
    monkeypatch.setenv(u.ENV_DM_V7_UTILITY_ROUTER, "0")
    assert u.dm_v7_utility_router_enabled() is False
    monkeypatch.setenv(u.ENV_DM_V7_UTILITY_ROUTER, "on")
    assert u.dm_v7_utility_router_enabled() is True


def test_v7_pre_edge_has_eight_heads():
    from src.typed_decisions import utility_router_v7 as u
    assert len([h for h in u.DM_V7_HEADS if h.startswith(u.EDGE_PRE)]) == 8


def test_v7_state_builders_bound_long_inputs_while_preserving_prompt_chars():
    long_prompt = "A" * 50000
    long_ctx = "B" * 20000
    long_ans = "C" * 15000
    pre = v7.build_pre_routing_state(long_prompt, context=long_ctx)
    assert len(pre) < 4000
    assert "\"prompt_chars\": 70000" in pre or "\"prompt_chars\":70000" in pre
    assert "[...]" in pre
    pf = v7.build_post_frontdoor_state(long_prompt, long_ans)
    assert len(pf) < 4000 and "[...]" in pf
    ps = v7.build_post_specialist_state(long_prompt, "coder_escalation", long_ans)
    assert len(ps) < 4000 and "[...]" in ps
