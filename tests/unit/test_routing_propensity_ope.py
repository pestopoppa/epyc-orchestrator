import json

import numpy as np

from scripts.routing.eval_routing_ope import main as cli_main
from src.routing.propensity_ope import (
    BoundaryPropensitySampler,
    OffPolicyEvaluator,
    PropensityLogger,
    load_records,
)


def _mean_reward(p, a):
    return np.where(a == 1, 0.2 + 0.6 * p, 0.7 - 0.4 * p)


def _log(n=20000, seed=1, tau0=0.5):
    s = BoundaryPropensitySampler(tau0, seed=seed)
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        p = float(rng.random())
        rec = s.decide(p, request_id=str(i), edge="e", ts=0.0)
        rec.reward = float(rng.random() < _mean_reward(p, rec.chosen_action))
        recs.append(rec)
    return recs


def test_outside_band_deterministic_and_seeded():
    s = BoundaryPropensitySampler(0.5, seed=3)
    r = s.decide(0.9)
    assert (r.propensity, r.chosen_action, r.in_band) == (1.0, 1, False)
    a = [BoundaryPropensitySampler(0.5, seed=3).decide(0.5).chosen_action for _ in range(3)]
    assert len(set(a)) == 1
    inb = [x for x in _log(3000) if x.in_band]
    assert any(x.chosen_action != x.greedy_action for x in inb)
    assert all(x.propensity >= 0.05 for x in inb)


def test_flag_off_inert(tmp_path):
    f = tmp_path / "sub" / "log.jsonl"
    s = BoundaryPropensitySampler(0.5, enabled=False)
    rec = s.decide(0.5)
    assert rec.propensity == 1.0 and rec.chosen_action == rec.greedy_action
    assert PropensityLogger(f, enabled=False).log(rec) is False
    assert not f.parent.exists()
    assert PropensityLogger(f, enabled=True).log(rec) is True
    assert len(load_records(f)) == 1


def test_ground_truth_recovery():
    recs = _log()
    ev = OffPolicyEvaluator(recs, n_boot=200, seed=0)
    grid = np.random.default_rng(9).random(400000)
    for tau in (0.5, 0.45):
        pi = (grid >= tau).astype(int)
        truth = float(_mean_reward(grid, pi).mean())
        out = ev.evaluate(tau)
        assert out["ips_ci95"][0] <= truth <= out["ips_ci95"][1]
        assert out["dr_ci95"][0] <= truth <= out["dr_ci95"][1]
        assert abs(out["snips"] - truth) < 0.03
        assert out["ess"] > 1000


def test_cli(tmp_path, capsys):
    f = tmp_path / "l.jsonl"
    f.write_text("\n".join(r.to_json() for r in _log(2000)))
    assert cli_main([str(f), "--taus", "0.45", "0.5", "--n-boot", "20"]) == 0
    res = json.loads(capsys.readouterr().out)["results"]
    assert len(res) == 2 and "dr_ci95" in res[0]
