import pytest

from scripts.autopilot.species import search_efficiency as se
from scripts.autopilot.species.gepa_optimizer import (
    AtomicEvalSlotReservation, BestOfNEngine, OmniTask)
from scripts.autopilot.species.numeric_swarm import NumericSwarm, ParamSpec
from scripts.autopilot.species.prompt_forge import PromptForge


def test_cdf_roundtrip_and_transforms():
    sc = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert se.load_fraction_cdf(sc)(0.3) == 0.6
    assert se.reparameterize_thresholds({"a": 0.6}, {"a": sc}) == {"a": 0.3}
    assert se.logit_quality(0.5) == 0.0
    assert se.log_latency(1.0) == 0.0
    assert se.logit_quality(1.0) < 40


def test_adaseek_prunes_low_spread():
    specs = [ParamSpec("a", 0, 1), ParamSpec("b", 0, 1), ParamSpec("c", 0, 1)]
    ev = lambda c: 5 * c["a"] + 1 * c["b"]  # noqa: E731
    r = se.adaseek_prescreen(specs, ev, {"a": .5, "b": .5, "c": .5}, keep_fraction=0.3)
    assert r["kept"] == ["a"] and r["pruned"] == ["b", "c"]


def test_swarm_prescreen_flag_off_noop(monkeypatch):
    monkeypatch.delenv(se.ENV_FLAG, raising=False)
    sw = NumericSwarm.__new__(NumericSwarm)
    r = sw.adaseek_prescreen("corvus.max_files", lambda c: 1 / 0, {})
    assert r["pruned"] == [] and r["kept"]


def test_halving_deterministic_and_early_stop():
    ev = lambda c, b: c  # noqa: E731
    r1 = se.successive_halving([1, 5, 3, 4], ev, eta=2)
    r2 = se.successive_halving([1, 5, 3, 4], ev, eta=2)
    assert r1 == r2 and r1["winner"] == 5 and r1["evals"] < 4 * 3
    assert se.successive_halving([1, 5, 3, 4], ev, eta=3, patience=1)["early_stopped"]
    with pytest.raises(ValueError):
        se.successive_halving([1], ev, eta=4)


def test_forge_flag_off_evaluates_all(monkeypatch):
    monkeypatch.delenv(se.ENV_FLAG, raising=False)
    r = PromptForge.halve_candidates([1, 3, 2], lambda c, b: c)
    assert r["winner"] == 3 and r["evals"] == 3


def test_bestofn_default_unchanged_and_halving():
    import inspect
    fields = list(inspect.signature(OmniTask).parameters)
    kw = {f: ("s" if f == "seed" else "t") for f in fields}
    kw = {k: v for k, v in kw.items() if inspect.signature(OmniTask).parameters[k].default is inspect.Parameter.empty}
    task = OmniTask(**kw)
    score = {"s": 0.1, "x1": 0.5, "x2": 0.9, "x3": 0.2}
    smp = lambda t, i: f"x{i}"  # noqa: E731
    slots = lambda: AtomicEvalSlotReservation(100)  # noqa: E731
    base = BestOfNEngine(smp, n=4).run(task, lambda c: score[c], slots())
    assert base.incumbent == "x2" and base.n_evals == 4
    hv = BestOfNEngine(smp, n=4, halving_eta=2).run(task, lambda c: score[c], slots())
    assert hv.metadata["halving_eta"] == 2
