import random

from src.routing.cascade_routing import (
    GammaMixPolicy, RoleOption, StageSample, StopCalibration, calibrate_gamma_mix,
    calibrate_stop, cascade_routing_enabled, emit_propensity, fold_split, replay_stopping,
    should_continue,
)
from src.routing.propensity_ope import PropensityLogger, load_records


def _queries(n=60, seed=1):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        out.append([RoleOption("fast", 0.5 + 0.2 * r.random(), 100.0),
                    RoleOption("mid", 0.7 + 0.2 * r.random(), 400.0),
                    RoleOption("big", 0.85 + 0.1 * r.random(), 1500.0)])
    return out


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_CASCADE_ROUTING", raising=False)
    assert cascade_routing_enabled() is False


def test_budget_within_2pct_and_marginals_sum_to_one():
    qs = _queries()
    for budget in (300.0, 600.0, 900.0):
        pol = calibrate_gamma_mix(qs, budget)
        assert abs(pol.achieved_ms - budget) / budget <= 0.02
        exp = sum(sum(p * next(o.latency_ms for o in q if o.role == r)
                      for r, p in pol.marginals(q).items()) for q in qs) / len(qs)
        assert abs(exp - budget) / budget <= 0.02
        for q in qs:
            assert abs(sum(pol.marginals(q).values()) - 1.0) < 1e-12


def test_nonbinding_budget_and_polarity():
    qs = _queries()
    pol = calibrate_gamma_mix(qs, 1e9)
    assert pol.lam_hi == 0.0 and pol.gamma == 0.0
    # larger lambda -> cheaper choice
    cheap = calibrate_gamma_mix(qs, 150.0)
    assert cheap.lam_hi > 0.0


def test_exact_tie_gamma_mix():
    qs = [[RoleOption("a", 0.5, 100.0), RoleOption("b", 0.9, 500.0)]] * 10
    pol = calibrate_gamma_mix(qs, 300.0)
    assert abs(pol.achieved_ms - 300.0) / 300.0 <= 0.02
    m = pol.marginals(qs[0])
    assert abs(m["a"] - 0.5) < 0.02


def test_propensity_logging(tmp_path):
    qs = _queries()
    pol = calibrate_gamma_mix(qs, 600.0)
    log = PropensityLogger(tmp_path / "p.jsonl", enabled=True)
    rng = random.Random(0)
    for i, q in enumerate(qs[:5]):
        role, mu = pol.sample(q, rng)
        assert emit_propensity(log, pol, q, role, request_id=str(i))
    recs = load_records(tmp_path / "p.jsonl")
    assert len(recs) == 5 and all(0 < r.propensity <= 1 for r in recs)
    off = PropensityLogger(tmp_path / "off.jsonl", enabled=False)
    assert emit_propensity(off, pol, qs[0], next(iter(pol.marginals(qs[0])))) is False
    assert isinstance(pol, GammaMixPolicy)


def _samples(n=400, seed=3):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        good = int(r.random() < 0.6)
        v = "ACCEPT" if (good and r.random() < 0.8) else ("ESCALATE" if r.random() < 0.7 else "NEURAL_FALLBACK")
        out.append(StageSample("post_specialist" if r.random() < 0.5 else "fast_worker_gate",
                               0.5 + 0.3 * good * r.random(), v, good, int(r.random() < 0.85), 800.0))
    return out


def test_should_continue_monotone_in_lambda():
    assert should_continue(0.2, 0.9, 800.0, 0.0)
    assert not should_continue(0.2, 0.9, 800.0, 1.0)
    assert not should_continue(1.0, 0.9, 800.0, 0.0)


def test_split_folds_disjoint_and_budget():
    s = _samples()
    a, b = fold_split(len(s))
    assert not set(a) & set(b) and len(a) + len(b) == len(s)
    cal, est_i, lam_i = calibrate_stop(s, cost_budget_ms=300.0)
    assert not set(est_i) & set(lam_i)
    out = replay_stopping([s[i] for i in lam_i], cal)
    assert out["mean_cost_ms"] <= 300.0 + 1e-9
    free = replay_stopping(s, StopCalibration(cal.verdict_rate, cal.blend, cal.p_next, 0.0))
    assert free["mean_quality"] >= replay_stopping(s, cal)["mean_quality"]


def test_variance_units_fixture():
    # ms->s rescale with lambda*1000 must leave decisions unchanged (lambda is quality per cost-unit)
    for q, p, c in [(0.3, 0.8, 800.0), (0.7, 0.9, 200.0), (0.9, 0.5, 50.0)]:
        lam = 4e-4
        assert should_continue(q, p, c, lam) == should_continue(q, p, c / 1000.0, lam * 1000.0)
        # gain is bounded by 1, so a lambda*cost term beyond 1 can never continue
        assert not should_continue(q, p, c, 1.0 / c + 1e-9)
