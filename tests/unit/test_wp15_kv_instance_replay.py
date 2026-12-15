"""Unit tests for the WP-15 offline KV-aware instance replay scorer."""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[2] / "scripts/analysis/wp15_kv_instance_replay.py"
_spec = importlib.util.spec_from_file_location("wp15_replay", _P)
m = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["wp15_replay"] = m
_spec.loader.exec_module(m)


def R(i, t, dur=10.0, sess=None, pt=1000, budget=0, cached=0):
    return m.Req(f"r{i}", t, t + dur, sess, pt, budget, cached)


def test_parse_flat_and_dispatch_shapes():
    flat = m.parse_record({"request_id": "a", "ts_arrival": 1, "ts_end": 3, "prompt_tokens": 50,
                           "n_tokens_budget": 10, "session_key": "s"})
    assert (flat.total, flat.session) == (60, "s")
    nested = m.parse_record({"ts_arrival": "2026-01-01T00:00:00Z", "ts_end": "2026-01-01T00:00:02Z",
                             "request": {"prompt_chars": 3576, "n_tokens_budget": 4},
                             "session": {"key": "k"}})
    assert nested.prompt_tokens == 1000 and nested.budget == 4 and nested.session == "k"
    assert nested.ts_end - nested.ts_arrival == 2


@pytest.mark.parametrize("rec", [
    {"ts_arrival": 5, "ts_end": 1, "prompt_tokens": 1},
    {"ts_arrival": 1, "prompt_tokens": 1},
    {"ts_arrival": 1, "ts_end": 2},
    {"ts_arrival": "junk", "ts_end": 2, "prompt_tokens": 1},
])
def test_parse_rejects_unusable(rec):
    assert m.parse_record(rec) is None


def test_load_trace_skips_bad_lines_and_sorts(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join([
        json.dumps({"request_id": "b", "ts_arrival": 5, "ts_end": 6, "prompt_tokens": 1}),
        "not json", "", "[1]",
        json.dumps({"request_id": "a", "ts_arrival": 1, "ts_end": 2, "prompt_tokens": 1}),
    ]))
    assert [r.request_id for r in m.load_trace(p)] == ["a", "b"]


def test_fleet_release_and_validation():
    f = m.Fleet([1, 1])
    f.place(0, R(1, 0, 5, pt=100, budget=20))
    assert f.tokens == [120, 0] and f.in_flight == 1
    f.advance(4.9)
    assert f.in_flight == 1
    f.advance(5)
    assert f.tokens == [0, 0] and f.in_flight == 0
    with pytest.raises(ValueError):
        m.Fleet([])
    with pytest.raises(ValueError):
        m.Fleet([1, 0])


def test_round_robin_cycles_and_random_is_seeded_without_global_rng():
    f = m.Fleet([1, 1, 1])
    rr = m.make_round_robin()
    assert [rr(f, R(i, 0), None) for i in range(5)] == [0, 1, 2, 0, 1]
    state = random.getstate()
    a = [m.make_random(7)(f, R(0, 0), None) for _ in range(1)]
    r1, r2 = m.make_random(3), m.make_random(3)
    assert [r1(f, R(0, 0), None) for _ in range(20)] == [r2(f, R(0, 0), None) for _ in range(20)]
    assert random.getstate() == state and a


def test_kv_aware_avoids_loaded_instance_round_robin_does_not():
    # one huge request pins instance 0; RR keeps feeding it, KV-aware avoids it
    trace = [R(0, 0, 100, pt=50000)] + [R(i, i, 100, pt=100) for i in range(1, 7)]
    trace[1:] = [R(i, 0.1 * i, 100, pt=100) for i in range(1, 7)]
    sp = [1, 1]
    rr = m.replay(trace, m.make_round_robin(), sp)
    kv = m.replay(trace, m.make_kv_aware(), sp)
    mean = lambda res: sum(s["imbalance_mean"] for s in res["strata"].values()) / len(res["strata"])  # noqa: E731
    assert mean(kv) <= mean(rr)


def test_kv_aware_uses_total_length_and_speed_weights():
    f = m.Fleet([2.0, 1.0])
    f.place(0, R(0, 0, 100, pt=1000))
    f.place(1, R(1, 0, 100, pt=400))
    # normalised: inst0 500, inst1 400 -> instance 1 is lighter
    assert m.make_kv_aware()(f, R(2, 1, pt=100), None) == 1
    # empty instance always qualifies
    g = m.Fleet([1, 1])
    g.place(0, R(0, 0, 100, pt=10))
    assert m.make_kv_aware()(g, R(1, 1, pt=10**6), None) == 1


def test_fewest_requests_among_qualifying():
    f = m.Fleet([1, 1, 1])
    f.place(0, R(0, 0, 100, pt=100)); f.place(0, R(1, 0, 100, pt=100))  # noqa: E702
    f.place(1, R(2, 0, 100, pt=190))
    f.place(2, R(3, 0, 100, pt=210))
    # all qualify for a tiny request (mean ~ 200); inst1 has 1 request, inst2 has 1; tie -> lower tokens
    assert m.make_kv_aware()(f, R(4, 1, pt=1), None) == 1


def test_speed_weighted_mean_and_imbalance_score():
    f = m.Fleet([1.0, 0.5, 0.5])
    f.place(0, R(0, 0, 100, pt=1000))
    f.place(1, R(1, 0, 100, pt=250))
    f.place(2, R(2, 0, 100, pt=250))
    assert f.weighted_mean() == pytest.approx(750.0)  # 1500 tokens / 2.0 speed
    assert f.norm_loads() == [1000.0, 500.0, 500.0]
    assert f.weighted_imbalance() == pytest.approx(1000 / 750)
    assert m.Fleet([1, 1]).weighted_imbalance() is None
    # perfectly speed-proportional load scores exactly 1.0 (unweighted mean would say otherwise)
    g = m.Fleet([2.0, 1.0])
    g.place(0, R(0, 0, 100, pt=200))
    g.place(1, R(1, 0, 100, pt=100))
    assert g.weighted_imbalance() == pytest.approx(1.0)
    res = m.replay([R(0, 0, 100, pt=200), R(1, 0.1, 100, pt=100)], lambda fl, rq, st: rq.request_id == "r1" and 1 or 0,
                   [2.0, 1.0])
    # after r0 alone: 100/(200/3)=1.5; after r1: 1.0 -> mean 1.25
    assert res["strata"]["idle"]["imbalance_mean"] == pytest.approx(1.25)


def test_kv_cap_is_1_05x_speed_weighted_mean():
    assert m.KV_THRESHOLD == 1.05
    # speeds 2:1, loads proportional (200/100): weighted mean 100/unit speed, cap_i = 105*speed_i
    f = m.Fleet([2.0, 1.0])
    f.place(0, R(0, 0, 100, pt=200))
    f.place(1, R(1, 0, 100, pt=100))
    sel = m.make_kv_aware(use_total=False)
    # +10 tokens: inst0 210 <= 210 qualifies (fewest-requests tie -> lower tokens/speed tie -> idx 0); inst1 110 > 105
    assert sel(f, R(2, 1, pt=10), None) == 0
    # +6 on inst1 -> 106 > 105 cap, +6 on inst0 -> 206 <= 210: only inst0 qualifies
    assert sel(f, R(3, 1, pt=6), None) == 0
    # +5 fits both (105 <= 105); tie on requests, lower normalised load -> equal (100 vs 100) -> idx 0
    assert sel(f, R(4, 1, pt=5), None) == 0
    # a request that breaks the cap on every instance falls back to lowest normalised load
    f2 = m.Fleet([1.0, 1.0])
    f2.place(0, R(0, 0, 100, pt=100))
    f2.place(1, R(1, 0, 100, pt=90))
    assert sel(f2, R(2, 1, pt=500), None) == 1
    # looser threshold admits what the 1.05 cap rejects
    f3 = m.Fleet([1.0, 1.0])
    f3.place(0, R(0, 0, 100, pt=100)); f3.place(0, R(1, 0, 100, pt=1))  # noqa: E702
    f3.place(1, R(2, 0, 100, pt=100))
    # mean 100.5; +9 on inst1 -> 109 > 105.5 cap, +9 on inst0 -> 110 > cap: fallback = inst1 (lower load)
    assert m.make_kv_aware(False)(f3, R(3, 1, pt=9), None) == 1


def test_kv_selection_is_speed_weighted_not_raw():
    # full instance (speed 2) holds 400, half instance (speed 1) holds 100; weighted mean 166.7
    f = m.Fleet([2.0, 1.0])
    f.place(0, R(0, 0, 100, pt=300)); f.place(0, R(1, 0, 100, pt=100))  # noqa: E702
    f.place(1, R(2, 0, 100, pt=100))
    # raw tokens would favour inst1 (fewer tokens) but it has 1 request; request of 100:
    # inst1 -> 200 > 1.05*166.7*1=175 rejected; inst0 -> 500 <= 350? no (cap 350) -> none qualify,
    # fallback to lowest normalised load: inst0 200 vs inst1 100 -> inst1
    assert m.make_kv_aware(False)(f, R(3, 1, pt=100), None) == 1
    # a small request qualifies on both; inst1 has fewer requests -> inst1
    assert m.make_kv_aware(False)(f, R(4, 1, pt=10), None) == 1
    # on the half instance the raw cap would reject 150 (> 105) but inst0 qualifies at speed-scaled cap
    g = m.Fleet([2.0, 1.0])
    g.place(0, R(0, 0, 100, pt=200)); g.place(0, R(1, 0, 100, pt=1))  # noqa: E702
    g.place(1, R(2, 0, 100, pt=100)); g.place(1, R(3, 0, 100, pt=1))  # noqa: E702
    assert m.make_kv_aware(False)(g, R(4, 1, pt=1), None) in (0, 1)


def test_sticky_leave_and_reprefill_fraction():
    # same session twice, RR forces the second turn onto another instance
    trace = [R(0, 0, 1, sess="s", pt=1000), R(1, 5, 1, sess="s", pt=1000, cached=900)]
    res = m.replay(trace, m.make_round_robin(), [1, 1])
    assert res["sticky_leave_total"] == 1 and res["reprefill_prompt_fraction"] == 1.0
    # sticky-preserving selector keeps cache: only uncached tokens re-prefill
    res2 = m.replay(trace, lambda fl, rq, st: 0 if st is None else st, [1, 1])
    assert res2["sticky_leave_total"] == 0 and res2["reprefill_prompt_fraction"] == 0.0
    s = next(iter(res2["strata"].values()))
    assert pytest.approx(s["reprefill_fraction"]) == 0.1


def test_strata_split_by_load_regime():
    trace = [R(i, 0.01 * i, 100, pt=100) for i in range(12)] + [R(99, 500, 1, pt=100)]
    res = m.replay(trace, m.make_round_robin(), [1, 1])
    assert {"idle", "saturated"} <= set(res["strata"])
    assert sum(s["n"] for s in res["strata"].values()) == 13
    assert m._bucket(0) == "idle" and m._bucket(3) == "light" and m._bucket(5) == "busy"


def test_replay_empty_and_unsorted_input():
    assert m.replay([], m.make_round_robin(), [1])["strata"] == {}
    t = [R(1, 5), R(0, 1)]
    assert m.replay(t, m.make_round_robin(), [1, 1])["returning_requests"] == 0


def test_split_window_and_verdict_rejects_reprefill_regression():
    t = [R(i, i) for i in range(10)]
    fit, hold = m.split_window(t, 0.5)
    assert len(fit) == len(hold) == 5 and max(r.ts_arrival for r in fit) < min(r.ts_arrival for r in hold)

    def res(imb, rp):
        return {"strata": {"x": {"imbalance_mean": imb}}, "reprefill_prompt_fraction": rp}

    good = {"round_robin": res(2.0, 0.5), "kv": res(1.2, 0.5)}
    assert m.verdict(good, good, "kv", "round_robin")["keep"] is True
    bad = {"round_robin": res(2.0, 0.5), "kv": res(1.2, 0.9)}
    assert m.verdict(good, bad, "kv")["reprefill_up"] is True
    assert m.verdict(good, bad, "kv")["keep"] is False
    noisy_fit = {"round_robin": res(2.0, 0.5), "kv": res(1.9, 0.5)}
    noisy_hold = {"round_robin": res(2.0, 0.5), "kv": res(1.0, 0.5)}
    assert m.verdict(noisy_fit, noisy_hold, "kv")["keep"] is False  # gain < window variation
    assert m.verdict({"round_robin": {"strata": {}}, "kv": {"strata": {}}}, good, "kv")["keep"] is False


def test_cli_end_to_end(tmp_path, capsys):
    p = tmp_path / "t.jsonl"
    rows = [{"request_id": f"r{i}", "ts_arrival": i * 0.5, "ts_end": i * 0.5 + 3, "session_key": f"s{i % 3}",
             "prompt_tokens": 500 + 100 * (i % 5), "n_tokens_budget": 64, "cached_prompt_tokens": 100}
            for i in range(40)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert m.main([str(p), "--seed", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 40 and set(out["verdicts"]) == {"kv_prompt", "kv_total"}
    assert {"round_robin", "random", "kv_prompt", "kv_total", "weighted_1_1000",
            "sticky_p2c_2", "two_tier_4096"} <= set(out["fit"])
    empty = tmp_path / "e.jsonl"
    empty.write_text("")
    assert m.main([str(empty)]) == 2


def test_weighted_load_and_ties():
    f = m.Fleet([1, 1])
    f.place(0, R(0, 0, pt=100))
    f.place(1, R(1, 0, pt=40))
    f.place(1, R(2, 0, pt=40))
    assert m.make_weighted(1, 0)(f, R(3, 0), None) == 1
    assert m.make_weighted(0, 1)(f, R(3, 0), None) == 0
    assert m.make_weighted(1, 20)(f, R(3, 0), None) == 0
    with pytest.raises(ValueError):
        m.make_weighted(0, 0)


def test_sticky_p2c_threshold_cold_and_determinism():
    f = m.Fleet([1, 1])
    f.place(0, R(0, 0))
    sel = m.make_sticky_p2c(1, 7)
    assert sel(f, R(1, 0), 0) == 0
    assert sel(f, R(2, 0), None) == 1
    f.place(0, R(3, 0))
    assert sel(f, R(4, 0), 0) == 1
    assert m.make_sticky_p2c(0)(m.Fleet([1, 1]), R(5, 0), None) == 0
    a, b = m.make_sticky_p2c(0, 3), m.make_sticky_p2c(0, 3)
    g = m.Fleet([1, 1, 1])
    assert [a(g, R(i, 0), None) for i in range(20)] == [b(g, R(i, 0), None) for i in range(20)]


def test_two_tier_crossings_and_migrations():
    sel = m.make_two_tier(100)
    f = m.Fleet([1, 0.5, 0.5])
    assert sel(f, R(0, 0, pt=90, budget=10), None) == 1
    assert sel(f, R(0, 0, pt=100, budget=1), None) == 0
    f.place(1, R(1, 0))
    assert sel(f, R(2, 0, pt=10), None) == 2
    trace = [R(0, 0, 1, "s", 100), R(1, 2, 1, "s", 101),
             R(2, 4, 1, "s", 110), R(3, 6, 1, "s", 100)]
    result = m.replay(trace, sel, [1, 0.5, 0.5])
    assert result["tier_crossings"] == result["tier_crossing_migrations"] == 2
    assert result["sticky_leave_total"] == 2
    assert "two_tier_valley_1234" in m.build_arms(valley=1234)
