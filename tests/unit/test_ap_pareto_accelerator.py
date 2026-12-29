import math

from scripts.autopilot import config_applicator as ca
from scripts.autopilot.species import search_efficiency as se
from scripts.autopilot.species.gepa_optimizer import (
    AtomicEvalSlotReservation,
    BestOfNEngine,
    OmniTask,
)
from scripts.autopilot.species.numeric_swarm import SURFACES, NumericSwarm
from scripts.autopilot.species.prompt_forge import PromptForge


def _swarm(tmp_path):
    return NumericSwarm(db_path=tmp_path / "o.db")


def _report(sw, surf, objectives=(1.5, 24.0, -1.0, 0.9), **kw):
    t = sw.suggest_trial(surf)
    sw.report_result(surf, t["trial_number"], objectives,
                     cost_tier_observed_count=1, reliability_observed_count=1, **kw)
    return sw._get_study(surf).trials[t["trial_number"]]


def test_swarm_flag_off_identity(tmp_path, monkeypatch):
    monkeypatch.delenv(se.ENV_FLAG, raising=False)
    tr = _report(_swarm(tmp_path), "dm.fast_worker_threshold", latency=3.0)
    assert tr.values[0] == 1.5 and tr.values[1] == 24.0
    assert "se_logit_quality" not in tr.user_attrs


def test_swarm_flag_on_transform_prescreen_reparam(tmp_path, monkeypatch):
    monkeypatch.setenv(se.ENV_FLAG, "1")
    sw = _swarm(tmp_path)
    # AutoPilot quality lives on [0, 3]: 1.5 vs 2.1 must remain strictly ordered (no 1.0 clamp)
    tr_lo = _report(sw, "dm.fast_worker_threshold", objectives=(1.5, 24.0, -1.0, 0.9))
    tr_hi = _report(sw, "dm.fast_worker_threshold", objectives=(2.1, 48.0, -1.0, 0.9))
    q_lo, lat_lo = se.transform_outcome(1.5 / 3.0, 1.0 / 24.0)
    q_hi, lat_hi = se.transform_outcome(2.1 / 3.0, 1.0 / 48.0)
    assert math.isclose(tr_lo.values[0], q_lo) and math.isclose(tr_lo.values[1], -lat_lo)
    assert math.isclose(tr_hi.values[0], q_hi) and math.isclose(tr_hi.values[1], -lat_hi)
    assert tr_hi.values[0] > tr_lo.values[0] and tr_hi.values[1] > tr_lo.values[1]
    assert tr_lo.user_attrs["se_raw_quality"] == 1.5 and tr_lo.user_attrs["se_raw_speed"] == 24.0
    # Explicit latency override also maximizes -log(latency)
    tr_lat = _report(sw, "dm.fast_worker_threshold", objectives=(1.5, 24.0, -1.0, 0.9), latency=3.0)
    _, explicit_lat = se.transform_outcome(1.5 / 3.0, 3.0)
    assert math.isclose(tr_lat.values[1], -explicit_lat)
    sw.configure_prescreen("dm.fast_worker_threshold", {"pruned": ["dm.fast_worker_threshold"]},
                           {"dm.fast_worker_threshold": 0.7})
    assert sw.suggest_trial("dm.fast_worker_threshold")["params"]["dm.fast_worker_threshold"] == 0.7
    sw._prescreen.clear()
    p = sw.suggest_trial("dm.fast_worker_threshold",
                         role_scores={"dm.fast_worker_threshold": [0.1, 0.5, 0.9]})["params"]
    assert p["dm.fast_worker_threshold"] in (0.1, 0.5, 0.9)


def test_bestofn_flag_off_and_on(monkeypatch):
    sampler = lambda t, i: f"cand_{i}"  # noqa: E731
    task = OmniTask(seed="cand_0", objective="maximize")
    scores = {"cand_0": 0.2, "cand_1": 0.9, "cand_2": 0.4, "cand_3": 0.7}
    monkeypatch.delenv(se.ENV_FLAG, raising=False)
    off = BestOfNEngine(sampler, n=4)
    assert off._effective_halving() == (None, None)
    res_off = off.run(task, lambda c: scores[c], AtomicEvalSlotReservation(16))
    assert res_off.incumbent == "cand_1" and "halving_eta" not in res_off.metadata
    monkeypatch.setenv(se.ENV_FLAG, "1")
    assert off._effective_halving() == (2, 2)
    res_on = off.run(task, lambda c: scores[c], AtomicEvalSlotReservation(16))
    assert res_on.incumbent == "cand_1" and res_on.metadata.get("halving_eta") == 2
    assert BestOfNEngine(sampler, n=4, halving_eta=0)._effective_halving() == (0, None)


def test_forge_halving(monkeypatch):
    monkeypatch.delenv(se.ENV_FLAG, raising=False)
    r = PromptForge.halve_candidates([1, 5, 3], lambda c, b: c)
    assert r["evals"] == 3 and r["rungs"] == []
    monkeypatch.setenv(se.ENV_FLAG, "1")
    r = PromptForge.halve_candidates([1, 5, 3, 4], lambda c, b: c)
    assert r["winner"] == 5 and r["rungs"]


def test_fast_worker_threshold_surface_and_env():
    sp = SURFACES["dm.fast_worker_threshold"][0]
    assert (sp.low, sp.high, sp.param_type) == (0.55, 0.96, "float")
    assert ca.ENV_PARAMS["dm"]["fast_worker_threshold"] == "ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD"
