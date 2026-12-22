import json
import os

import pytest

from orchestration.repl_memory import serve_learn_adapter as sla
from orchestration.repl_memory import swm_lite
from orchestration.repl_memory.distillation import memory_probes as mp
from orchestration.repl_memory.skill_bank import Skill, SkillBank
from orchestration.repl_memory.skill_evolution import (
    CompressiveRuleStore,
    EvolutionMonitor,
)

CODE = "def pre(ctx):\n    return ctx.get('x', 0) > 0\ndef post(ctx, r):\n    return r == 'ok'\n"


def test_flag_default_off_rejects_executable(monkeypatch):
    monkeypatch.delenv(swm_lite.FLAG_ENV, raising=False)
    with pytest.raises(ValueError):
        Skill(id="e1", title="t", skill_type="executable", principle=CODE, when_to_apply="x")


def test_executable_skill_roundtrip_and_hooks(monkeypatch, tmp_path):
    monkeypatch.setenv(swm_lite.FLAG_ENV, "1")
    bank = SkillBank(tmp_path / "s.db")
    bank.store(Skill(id="e1", title="t", skill_type="executable", principle=CODE, when_to_apply="x"))
    assert bank.run_executable_hook("e1", "pre", {"x": 1}) is True
    assert bank.run_executable_hook("e1", "pre", {"x": 0}) is False
    assert bank.run_executable_hook("e1", "post", {}, "ok") is True


@pytest.mark.parametrize("bad", [
    "import os\n", "def pre(c):\n    return c.__class__\n", "def pre(c):\n    return open('/etc/passwd')\n",
    "def pre(c):\n    while True:\n        pass\n",
])
def test_sandbox_blocks(bad):
    with pytest.raises(swm_lite.SandboxError):
        swm_lite.run_skill_hook(bad, "pre", {}, enabled=True)


def test_sandbox_refuses_when_off(monkeypatch):
    monkeypatch.delenv(swm_lite.FLAG_ENV, raising=False)
    with pytest.raises(swm_lite.SandboxError):
        swm_lite.run_skill_hook(CODE, "pre", {})


def test_compressive_lineage_and_retro_flag():
    flagged = []
    st = CompressiveRuleStore(byte_budget=64, flag_fn=lambda e, r: flagged.append((e, r)))
    a = st.update("k", "rule A", 0)
    st.tag_episode(a.entry_id, "ep1")
    b = st.update("k", "rule B", 5)
    assert a.superseded_by == b.entry_id and b.effective_from == 5
    assert flagged == []  # 1 observation (the change itself) is not enough
    assert st.confirm(a.entry_id) is True
    assert flagged == [("ep1", a.entry_id)]
    assert st.confirm(a.entry_id) is False  # fires once


def test_byte_budget_enforced_and_default_off(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_SWM_LITE_COMPRESSIVE_EVOLUTION", raising=False)
    mon = EvolutionMonitor(skill_bank=None)
    assert mon.consolidate([("k", "x", 0)]) is None
    st = mon.consolidate([("k%d" % i, "y" * 20, i) for i in range(10)], byte_budget=60, force=True)
    assert st.size_bytes() <= 60


def test_probe_splits():
    r = mp.split_copyable_vs_induced(
        [{"id": 1, "answer": "42"}, {"id": 2, "answer": "zzz"}], ["the answer is 42"])
    assert r["copyable"] == [1] and r["induced"] == [2]
    items = [{"id": i, "counterfactual": i % 2 == 0} for i in range(10)]
    sp = mp.counterfactual_heldout_split(items, 0.4)
    assert not set(sp["train"]) & set(sp["heldout"]) and len(sp["heldout"]) == 4
    assert mp.counterfactual_probe_scores({**{i: 1.0 for i in sp["train"]}, **{i: 0.0 for i in sp["heldout"]}}, sp)["gap"] == 1.0


def test_adapter_isolation_and_metrics():
    m = sla.SkillBankMethod()
    assert m.context({"z": "secret"}) == ""
    m.update([{"instruction": "do x", "reward": 1.0, "z": "secret"}])
    ctx = m.context({"z": "secret"})
    assert "do x" in ctx and "secret" not in ctx
    with pytest.raises(ValueError):
        m.update([{}] * 13)
    assert sla.aulc([1, 0, 1, 1], 10) == 0.75
    assert sla.auc_exploration(["a", "b", "b", "c"], 8) == pytest.approx((0 + 1 + 1 + 2) / 4)
    assert sla.auc_ka([0, 1, 1, 0, 1, 1, 1], 5) == pytest.approx(0.8)
    lvd = sla.learn_vs_drop([1] * 10, [0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    assert lvd["ratio"]["1st"] == 0 and lvd["ratio"]["7-10"] == 1
    out = sla.analyze_rows([{"policy": "p", "encounter": i, "correct": c, "answer": a}
                            for i, (c, a) in enumerate([(0, "a"), (1, "b"), (1, "b")])])
    assert out["AUC_KA"] == 1.0


def test_curve_formulas_synthetic():
    assert sla.auc_e_from_curve([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert sla.auc_e_from_curve([1, 2, 3]) == pytest.approx(sla.auc_exploration(["a", "b", "c"], 8))
    x = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
    assert sla.auc_ka_from_curve(x, [0, 0, 0, 100, 50, 60, 70, 80, 90]) == pytest.approx(70.0)
    r = sla.learn_vs_drop([0.1, 0.5, 0.5, 0.7, 0.7, 0.7, 0.9, 0.9, 0.9, 0.9], [0.2] * 10)
    assert set(r["learn"]) == {"1st", "2-3", "4-6", "7-10"}
    assert sla.aulc([1, 0, 1, 0]) == 0.5


_FIG = "/mnt/raid0/llm/tmp/dive-20261222/repos/ServeLearnBench/website/data/figures.json"


@pytest.mark.skipif(not os.path.exists(_FIG), reason="figures.json not on disk")
def test_figures_json_curve_reproduction():
    d = json.load(open(_FIG))
    pts = {p["label"]: p["x"] for p in d["explore"]["harness_fit"]["points"]}
    for c in d["explore"]["harness_curves"]:
        assert sla.auc_e_from_curve(c["y"]) == pytest.approx(pts[c["name"]], abs=1e-6)
    pts = {p["label"]: p["x"] for p in d["ka"]["fit"]["points"]}
    for c in d["ka"]["curves"]:
        if c["name"] in pts:
            assert sla.auc_ka_from_curve(d["ka"]["x"], c["y"]) == pytest.approx(pts[c["name"]], abs=1e-6)
