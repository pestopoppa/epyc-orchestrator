"""Tests for R2-Router length-compliance probe + PCHIP budget curve (zero network)."""
from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from src.routing.decoupled_utility import (
    BudgetQualityCurve, CapabilityEstimate, HardwareCostModel,
    r2router_pchip_enabled, rank_role_budget_pairs, rank_roles_by_utility,
)

_P = Path(__file__).resolve().parents[2] / "scripts/analysis/r2router_length_compliance_probe.py"
_spec = importlib.util.spec_from_file_location("r2probe", _P)
probe = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402
sys.modules["r2probe"] = probe
_spec.loader.exec_module(probe)

ANCH = (50, 100, 200, 500, 1000, 2000)


@pytest.fixture(autouse=True)
def _no_net(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", boom)


def test_dry_run_pipeline(tmp_path):
    prompts = probe.load_probe_prompts(200, 42, core_path=tmp_path / "x", wal_glob=str(tmp_path / "*.jsonl"))
    assert len(prompts) == 200
    counts = {b: sum(p.budget == b for p in prompts) for b in probe.DEFAULT_BUDGETS}
    assert set(counts.values()) == {40}
    out = tmp_path / "r.json"
    assert probe.main(["--dry-run", "--n-prompts", "200", "--output", str(out)]) == 0
    r = json.loads(out.read_text())
    assert {"heatmap", "role_summaries", "gate", "verdict", "pchip_recommended"} <= set(r)
    c = r["heatmap"][0]
    assert {"n", "compliant_count", "compliance_rate", "mean_actual_tokens", "p95_actual_tokens",
            "mean_ratio", "mean_quality", "mean_latency_ms"} <= set(c)


def test_compliance_and_template_kwargs():
    assert probe.compliant(110, 100) and not probe.compliant(111, 100)
    assert probe.chat_template_kwargs("off") == {"enable_thinking": False}
    assert probe.chat_template_kwargs("low") == {"enable_thinking": True, "reasoning_effort": "low"}
    pl = probe.build_payload("m", "hi", 1000, "off")
    assert pl["max_tokens"] == 1500 and pl["chat_template_kwargs"] == {"enable_thinking": False}
    assert "at most 1000 tokens" in pl["messages"][1]["content"]
    assert probe.build_payload("m", "hi", 100, "off")["max_tokens"] == 150


def _summ(rates):
    return {r: {"compliance_rate": v, "passes_compliance_gate": v >= 0.75} for r, v in rates.items()}


def test_gate_halt_and_pass():
    h = probe.evaluate_empirical_gate(_summ({"a": 0.9, "b": 0.5, "c": 0.2}))
    assert h["verdict"] == "HALT_NON_COMPLIANT" and h["pchip_recommended"] is False
    p = probe.evaluate_empirical_gate(_summ({"a": 0.9, "b": 0.8, "c": 0.2}))
    assert p["verdict"] == "PASS_PCHIP_ELIGIBLE"


def _res(role, rate_ok):
    out = []
    for i, b in enumerate(probe.DEFAULT_BUDGETS * 4):
        ok = i < len(probe.DEFAULT_BUDGETS * 4) * rate_ok
        out.append(probe.CellResult(role, b, "off", str(i), b * (0.9 if ok else 2.0), 0.5, 1.0, ok))
    return out


def test_receipt_halt_vs_pass():
    halt = probe.build_receipt(_res("a", 1.0) + _res("b", 0.1), {})
    assert halt["verdict"] == "HALT_NON_COMPLIANT" and halt["pchip_curves"] == {}
    ok = probe.build_receipt(_res("a", 1.0) + _res("b", 0.9), {})
    assert ok["verdict"] == "PASS_PCHIP_ELIGIBLE"
    assert all(len(c["budgets"]) == 6 and c["budgets"][-1] == 2000 for c in ok["pchip_curves"].values())


def test_pchip_exact_monotone_no_overshoot():
    for q in ((0.1, 0.3, 0.5, 0.8, 0.9, 0.95), (0.2, 0.6, 0.6, 0.6, 0.9, 0.9)):
        c = BudgetQualityCurve(ANCH, q)
        for b, v in zip(ANCH, q):
            assert c.evaluate(b) == pytest.approx(v)
        xs = [50 + (2000 - 50) * i / 199 for i in range(200)]
        ys = [c.evaluate(x) for x in xs]
        assert all(y2 >= y1 - 1e-12 for y1, y2 in zip(ys, ys[1:]))
        assert min(ys) >= q[0] - 1e-12 and max(ys) <= q[-1] + 1e-12
        assert c.evaluate(1) == q[0] and c.evaluate(1e6) == q[-1]


def test_pchip_validation_and_from_cells():
    with pytest.raises(ValueError):
        BudgetQualityCurve((100,), (0.5,))
    with pytest.raises(ValueError):
        BudgetQualityCurve((100, 100), (0.5, 0.5))
    with pytest.raises(ValueError):
        BudgetQualityCurve((1, 2), (0.5, 1.5))
    cells = [{"budget": b, "mean_quality": q} for b, q in zip(probe.DEFAULT_BUDGETS, (0.2, 0.4, 0.6, 0.7, 0.8))]
    c = BudgetQualityCurve.from_probe_cells(cells)
    assert c.budgets == ANCH and c.qualities[-1] == 0.8


def _model():
    base = HardwareCostModel()
    return base.with_role("worker_fast", decode_tps=50.0).with_role("frontdoor", decode_tps=50.0)


def _caps(curved=True):
    strong = BudgetQualityCurve(ANCH, (0.80, 0.88, 0.90, 0.91, 0.92, 0.92)) if curved else None
    weak = BudgetQualityCurve(ANCH, (0.5, 0.6, 0.65, 0.7, 0.72, 0.72)) if curved else None
    return {"frontdoor": CapabilityEstimate(0.9, 300, budget_quality_curve=strong),
            "worker_fast": CapabilityEstimate(0.7, 300, budget_quality_curve=weak)}


KW = dict(prompt_tokens=200, lambda_ms=1e-4)


def test_flag_off_byte_identical(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_R2ROUTER_PCHIP", raising=False)
    assert r2router_pchip_enabled() is False
    m = _model()
    base = rank_roles_by_utility(_caps(False), cost_model=m, enabled=True, **KW)
    with_curve = rank_roles_by_utility(_caps(True), cost_model=m, enabled=True, candidate_budgets=[100, 1000], **KW)
    assert repr(base) == repr(with_curve) and base == with_curve
    monkeypatch.setenv("ORCHESTRATOR_R2ROUTER_PCHIP", "0")
    assert repr(rank_roles_by_utility(_caps(True), cost_model=m, enabled=True, candidate_budgets=[100], **KW)) == repr(base)
    off = rank_roles_by_utility(_caps(True), cost_model=m, enabled=False, pchip_enabled=True, candidate_budgets=[100], prompt_tokens=200)
    assert [s.selected_budget_tokens for s in off] == [None, None]


def test_flag_on_joint_ranking_prefers_tight_budget():
    m = _model()
    kw = dict(cost_model=m, enabled=True, pchip_enabled=True, candidate_budgets=[100, 1000], prompt_tokens=200,
              lambda_ms=2e-4)
    pairs = rank_role_budget_pairs(_caps(), cost_model=m, prompt_tokens=200, lambda_ms=2e-4,
                                   candidate_budgets=[100, 1000])
    assert len(pairs) == 4
    top = rank_roles_by_utility(_caps(), **kw)
    assert top[0].role == "frontdoor" and top[0].selected_budget_tokens == 100
    u = {(p.role, p.selected_budget_tokens): p.utility for p in pairs}
    assert u[("frontdoor", 100)] > u[("frontdoor", 1000)]
    assert u[("frontdoor", 100)] > u[("worker_fast", 100)]
    # no latency pressure -> larger budget wins for the strong role
    calm = rank_roles_by_utility(_caps(), **{**kw, "lambda_ms": 0.0})
    assert calm[0].selected_budget_tokens == 1000


def test_pchip_compliance_allowlist_guardrail():
    from src.routing.decoupled_utility import PCHIP_COMPLIANT_ROLE_EFFORTS, pchip_effort_compliant

    for role in ("worker_fast", "frontdoor", "coder_escalation", "architect_general"):
        assert pchip_effort_compliant(role, "off") is True
    assert pchip_effort_compliant("frontdoor", "low") is True
    # Explicitly excluded non-compliant / unsupported efforts from EIR@97fa382a6
    for bad_role, bad_eff in (
        ("frontdoor", "medium"),
        ("coder_escalation", "low"),
        ("coder_escalation", "medium"),
        ("architect_general", "low"),
        ("unknown_role", "off"),
    ):
        assert pchip_effort_compliant(bad_role, bad_eff) is False
    assert "medium" not in PCHIP_COMPLIANT_ROLE_EFFORTS["frontdoor"]

    m = _model()
    curve = BudgetQualityCurve(ANCH, (0.80, 0.88, 0.90, 0.91, 0.92, 0.92))
    caps = {
        "frontdoor": CapabilityEstimate(0.9, 300, budget_quality_curve=curve),
        "coder_escalation": CapabilityEstimate(0.85, 300, budget_quality_curve=curve),
        "architect_general": CapabilityEstimate(0.95, 300, budget_quality_curve=curve),
    }
    pairs = rank_role_budget_pairs(
        caps, cost_model=m, prompt_tokens=200, lambda_ms=2e-4, candidate_budgets=[100, 1000],
        effort_by_role={"frontdoor": "medium", "coder_escalation": "low", "architect_general": "low"},
    )
    # Every non-compliant (role, effort) falls back to a single unbudgeted scalar score
    assert len(pairs) == 3
    assert all(p.selected_budget_tokens is None and p.selected_effort is None for p in pairs)

    # Compliant frontdoor:low expands over candidate budgets with selected_effort='low'
    ok_pairs = rank_role_budget_pairs(
        {"frontdoor": caps["frontdoor"]}, cost_model=m, prompt_tokens=200, lambda_ms=2e-4,
        candidate_budgets=[100, 1000], effort_by_role={"frontdoor": "low"},
    )
    assert len(ok_pairs) == 2
    assert {p.selected_budget_tokens for p in ok_pairs} == {100, 1000}
    assert all(p.selected_effort == "low" for p in ok_pairs)
