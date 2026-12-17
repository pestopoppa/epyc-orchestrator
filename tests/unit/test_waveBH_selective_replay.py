import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
from src.autopilot_core.selective_replay import (
    merge_selective_replay_results as merge,
    plan_selective_replay as plan,
    target_roles_for_action as troles,
)

FP = {"a": 1}


def _base(n=40):
    rows = []
    for i in range(n):
        rows.append({"qid": f"q{i:03d}", "route": "architect_general" if i < 10 else "frontdoor",
                     "partition": "core", "correct": True})
    return rows


def _plan(**kw):
    base = _base()
    args = dict(baseline_fingerprint=FP, candidate_fingerprint=FP, comparable=True)
    args.update(kw)
    return plan([r["qid"] for r in base], base, {"architect_general"}, **args)


@pytest.mark.parametrize("a", [
    None, {}, {"type": "routing_change"}, {"type": "numeric_trial", "surface": "think_harder"},
    {"type": "numeric_trial", "surface": "escalation"},
    {"type": "numeric_trial", "surface": "repl_executor"},
    {"type": "prompt_mutation", "file": "rules.md"},
    {"type": "prompt_mutation", "file": "frontdoor_routing.md"},
    {"type": "prompt_mutation", "file": "unknown.md"}, {"type": "mystery"},
    {"type": "numeric_trial", "surface": "memrl_retrieval"},
])
def test_untargeted_fail_closed(a):
    assert troles(a) is None


def test_targeted():
    assert troles({"type": "prompt_mutation", "file": "roles/architect_general.md"}) == {"architect_general"}
    assert troles({"type": "gepa_optimize", "file": "architect_investigate.md"}) == {"architect_general"}
    assert troles({"type": "prompt_forge", "file": "frontdoor.md"}) == {"frontdoor"}
    assert troles({"type": "numeric_trial", "surface": "delegation.ds41f_architect_effort"}) == {"architect_general"}
    assert troles({"type": "numeric_trial", "surface": "delegation.coder_reasoning_budget"}) == {"coder_escalation", "architect_general"}


def test_missing_and_incompatible_fingerprint():
    assert _plan(candidate_fingerprint=None)["reason"] == "missing_or_incompatible_fingerprint"
    assert _plan(baseline_fingerprint={})["eligible"] is False
    assert _plan(comparable=False)["reason"] == "missing_or_incompatible_fingerprint"


def test_insufficient_savings():
    base = _base(15)
    p = plan([r["qid"] for r in base], base, {"architect_general"}, baseline_fingerprint=FP,
             candidate_fingerprint=FP, comparable=True)
    assert p["reason"] == "insufficient_savings"


def test_plan_partition():
    p = _plan()
    assert p["eligible"] and len(p["affected_qids"]) == 10 and len(p["canary_qids"]) == 10
    assert len(p["reused_qids"]) == 20
    assert p == _plan()  # deterministic
    assert p["expected_savings_frac"] == 0.5


def test_missing_baseline_is_affected():
    base = _base()
    base[20]["error"] = "x"
    base[21]["partition"] = "audit"
    base[22]["partition"] = "tool_sentinel"
    p = plan([r["qid"] for r in base] + ["new"], base, {"architect_general"}, baseline_fingerprint=FP,
             candidate_fingerprint=FP, comparable=True)
    assert {"q020", "q021", "q022", "new"}.issubset(set(p["affected_qids"]))


def test_merge_ok_and_divergence():
    p = _plan()
    base = _base()
    rep = [dict(r) for r in base if r["qid"] in set(p["replay_qids"])]
    m = merge(rep, base, p["reused_qids"], p["canary_qids"])
    assert m["canary_ok"] and sum(1 for r in m["merged"] if r.get("selective_reused")) == 20
    rep2 = [dict(r) for r in rep]
    for r in rep2:
        if r["qid"] == p["canary_qids"][0]:
            r["correct"] = False
    m2 = merge(rep2, base, p["reused_qids"], p["canary_qids"])
    assert not m2["canary_ok"] and m2["rerun_qids"] == p["reused_qids"]


def _tower():
    from eval_tower import EvalTower
    return EvalTower.__new__(EvalTower)


def _kw(calls, **over):
    base = _base()
    kw = dict(questions=[r["qid"] for r in base],
              action={"type": "prompt_mutation", "file": "roles/architect_general.md"},
              baseline_rows=base, baseline_fingerprint=FP, candidate_fingerprint=dict(FP),
              run_subset=lambda q: (calls.append(list(q)) or
                                    [dict(r) for r in base if r["qid"] in set(q)]))
    kw.update(over)
    return kw


def test_refusals(monkeypatch):
    t = _tower()
    monkeypatch.delenv("AUTOPILOT_SELECTIVE_REPLAY", raising=False)
    for over in ({"promotion_eval": True}, {"tier": 2}, {"action": {"type": "routing"}}):
        calls = []
        assert t.evaluate_selective_screening(**_kw(calls, **over))["used"] is False
        assert calls == []
    monkeypatch.setenv("AUTOPILOT_SELECTIVE_REPLAY", "0")
    calls = []
    assert t.evaluate_selective_screening(**_kw(calls))["reason"] == "env_disabled"
    assert calls == []


def test_tower_canary_pass_and_fallback(monkeypatch):
    from src.autopilot_core import infra_fingerprint as inf
    monkeypatch.setattr(inf, "compare_infra_fingerprints",
                        lambda c, r, **k: {"status": inf.COMPARABLE})
    monkeypatch.delenv("AUTOPILOT_SELECTIVE_REPLAY", raising=False)
    t = _tower()
    calls = []
    out = t.evaluate_selective_screening(**_kw(calls))
    assert out["used"] and out["canary_ok"] and len(calls) == 1
    assert sum(1 for r in out["rows"] if r.get("selective_reused")) == 20
    # divergence: candidate flips canary answers -> reused qids re-evaluated
    base = _base()
    calls = []

    def bad(q):
        calls.append(list(q))
        return [{**r, "correct": False} for r in base if r["qid"] in set(q)]
    out = t.evaluate_selective_screening(**_kw(calls, run_subset=bad))
    assert out["canary_ok"] is False and out["fell_back_to_full"]
    assert len(calls) == 2 and len(out["rows"]) == 40
