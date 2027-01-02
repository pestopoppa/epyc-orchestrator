"""DM-LoRA v7 utility router: calibration math, live latency, selectors, default-OFF."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from src.typed_decisions import utility_router_v7 as v7
from src.typed_decisions.mobius_client import MobiusDecisionClient, MobiusQuestionResult

S4_SUMMARY = Path("/mnt/raid0/llm/tmp/s4_mobius_v7_work/dataset_v7/summary.json")
MEDIANS = {
    "worker_fast": {"short": 25.0, "med": 270.0, "long": 823.0, "xlong": 2867.0},
    "frontdoor": {"short": 21.0, "med": 278.0, "long": 776.0, "xlong": 3087.5},
    "coder_escalation": {"short": 100.0, "med": 319.0, "long": 975.5, "xlong": 2146.5},
    "architect_general": {"short": 50.5, "med": 305.5, "long": 966.0, "xlong": 2377.0},
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for n in (v7.ENV_DM_V7_UTILITY_ROUTER, v7.ENV_DM_V7_CALIBRATION_PATH, v7.ENV_DM_V7_LAMBDA,
              v7.ENV_DM_V7_ESCALATION_MARGIN, "ORCHESTRATOR_STOPHARM_ALPHA"):
        monkeypatch.delenv(n, raising=False)
    # hermetic: no live calibration => v7 default-off, lambda default 0.002
    monkeypatch.setenv(v7.ENV_DM_V7_CALIBRATION_PATH, str(tmp_path / "absent_cal.json"))


def cal_dict(platt=None, temps=None):
    return {
        "temperatures": temps or {},
        "platt": platt or {},
        "head_options": {h: list(v7.head_options(h)) for h in v7.DM_V7_HEADS},
        "cost_bucket_medians": MEDIANS,
    }


def make_cal(**kw):
    return v7._parse_calibration(cal_dict(**kw), "x")


def qr(opts, logits, temp=1.0):
    lg = dict(zip(opts, logits))
    m = max(lg.values())
    e = {k: math.exp(x - m) for k, x in lg.items()}
    z = sum(e.values())
    p = {k: x / z for k, x in e.items()}
    return MobiusQuestionResult("q", max(p, key=p.get), p, p, logits=lg)


def yes(p):  # logits giving P(yes)=p at T=1, no platt
    return qr(("yes", "no"), (math.log(p / (1 - p)), 0.0))


def cost(bucket):
    i = v7.DM_V7_COST_BUCKETS.index(bucket)
    return qr(v7.DM_V7_COST_BUCKETS, [12.0 if j == i else 0.0 for j in range(4)])


def pre_results(p_pass, buckets=None):
    buckets = buckets or {r: "med" for r in v7.DM_V7_ROLES}
    out = {f"cap_{r}": yes(p_pass[r]) for r in v7.DM_V7_ROLES}
    out.update({f"cost_{r}": cost(buckets[r]) for r in v7.DM_V7_ROLES})
    return out


# ------------------------------------------------------------------ contract
def test_head_contract_15():
    assert len(v7.DM_V7_HEADS) == 15
    assert len(v7.build_questions(v7.EDGE_PRE)) == 8
    assert len(v7.build_questions(v7.EDGE_POST_FD)) == 4
    assert len(v7.build_questions(v7.EDGE_POST_SPEC)) == 3
    assert v7.head_options("post_specialist.post_specialist") == ("accept", "reinvestigate")


def test_state_builders_sorted_compact_and_no_oracle():
    s = v7.build_post_specialist_state("p", "coder_escalation", "a")
    assert s == '{"answer":"a","executing_role":"coder_escalation","prompt":"p"}'
    assert json.loads(v7.build_pre_routing_state("hi", prompt_chars=2))["prompt_chars"] == 2
    for bad in v7.FORBIDDEN_FEATURES:
        with pytest.raises(ValueError):
            v7._compact({"prompt": "p", bad: 1})


# ------------------------------------------------------------------ calibration math
def test_platt_and_cost_math_exact():
    a, b = 0.7, -0.3
    r = qr(("yes", "no"), (2.0, -1.0))
    cal = make_cal(platt={"pre_routing_cap_cost.cap_frontdoor": {"a": a, "b": b}})
    want = 1 / (1 + math.exp(-(a * 3.0 + b)))
    assert abs(v7.calibrated_binary_first_prob(r, "pre_routing_cap_cost.cap_frontdoor", cal) - want) < 1e-9
    assert abs(v7.platt_prob_first(1000, 0, 1, 0) - 1 / (1 + math.exp(-60))) < 1e-12
    # temperature path (no platt)
    cal2 = make_cal(temps={"pre_routing_cap_cost.cap_worker_fast": 2.0})
    e0, e1 = math.exp(1.0), math.exp(-0.5)
    assert abs(v7.calibrated_binary_first_prob(r, "pre_routing_cap_cost.cap_worker_fast", cal2) - e0 / (e0 + e1)) < 1e-9
    # probs-only fallback
    rp = MobiusQuestionResult("q", "yes", {"yes": .6, "no": .4}, {"yes": .6, "no": .4})
    assert v7.calibrated_binary_first_prob(rp, "pre_routing_cap_cost.cap_frontdoor", cal) == 0.6
    # cost softmax with T
    lg = (1.0, 2.0, 0.5, -1.0)
    rc = qr(v7.DM_V7_COST_BUCKETS, lg)
    cal3 = make_cal(temps={"pre_routing_cap_cost.cost_frontdoor": 1.7})
    got = v7.calibrated_cost_probs(rc, "pre_routing_cap_cost.cost_frontdoor", cal3)
    ex = [math.exp(x / 1.7) for x in lg]
    assert all(abs(g - e / sum(ex)) < 1e-9 for g, e in zip(got, ex))


def test_expected_tokens_with_s4_summary_medians():
    if not S4_SUMMARY.exists():
        pytest.skip("S4 summary absent")
    med = json.loads(S4_SUMMARY.read_text())["cost_bucket_medians"]
    assert med == MEDIANS
    probs = (0.1, 0.4, 0.3, 0.2)
    want = 0.1 * 21.0 + 0.4 * 278.0 + 0.3 * 776.0 + 0.2 * 3087.5
    assert abs(v7.expected_output_tokens(probs, med["frontdoor"]) - want) < 1e-9


def test_calibration_loader_cache_and_errors(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cal_dict()))
    c1 = v7.load_mobius_v7_calibration(p)
    assert v7.load_mobius_v7_calibration(p) is c1
    bad = cal_dict(platt={"h": {"a": float("nan"), "b": 0.0}})
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        v7.load_mobius_v7_calibration(p)
    p.write_text("{not json")
    with pytest.raises(ValueError):
        v7.load_mobius_v7_calibration(p)
    with pytest.raises(ValueError):
        v7.load_mobius_v7_calibration(tmp_path / "missing.json")


# ------------------------------------------------------------------ latency / StopHarm
def test_latency_formula_and_queue():
    hw = v7.DEFAULT_V151_HARDWARE["frontdoor"]
    t = v7.predict_live_latency_s("frontdoor", 3200, 190.0)
    assert abs(t - (0.35 + 800 / 3200.0 + 1.0)) < 1e-9
    snap = v7.LiveHardwareSnapshot(inflight={"frontdoor": 4})
    assert abs(v7.predict_live_latency_s("frontdoor", 3200, 190.0, live_state=snap) - 1.25 * t) < 1e-9
    snap = v7.LiveHardwareSnapshot(inflight={"frontdoor": 9}, queue_wait_s={"frontdoor": 0.5})
    assert abs(v7.predict_live_latency_s("frontdoor", 3200, 190.0, live_state=snap) - (t + 0.5)) < 1e-9
    assert hw.slots == 4


def test_stopharm_gamma_values(monkeypatch):
    assert v7.stopharm_gamma("coder_escalation") == 1.0
    monkeypatch.setenv("ORCHESTRATOR_STOPHARM_ALPHA", "0.05")
    assert v7.stopharm_gamma("coder_escalation") == 0.56
    assert v7.stopharm_gamma("frontdoor") == 1.0
    assert v7.stopharm_gamma("coder_escalation", "0.02") == 0.94
    monkeypatch.setenv("ORCHESTRATOR_STOPHARM_ALPHA", "garbage")
    assert v7.stopharm_gamma("coder_escalation") == 1.0


def test_stopharm_flips_frontdoor_to_27b(monkeypatch):
    cal = make_cal()
    res = pre_results(
        {"worker_fast": 0.1, "frontdoor": 0.70, "coder_escalation": 0.75, "architect_general": 0.2},
        {r: "xlong" for r in v7.DM_V7_ROLES},
    )
    kw = dict(prompt_chars=400, lam=0.02, available_roles=("frontdoor", "coder_escalation"))
    monkeypatch.setenv("ORCHESTRATOR_STOPHARM_ALPHA", "off")
    assert v7.select_pre_routing_utility(res, cal, **kw).role == "frontdoor"
    monkeypatch.setenv("ORCHESTRATOR_STOPHARM_ALPHA", "0.05")
    assert v7.select_pre_routing_utility(res, cal, **kw).role == "coder_escalation"


# ------------------------------------------------------------------ selector behaviour
P = {"worker_fast": 0.4, "frontdoor": 0.7, "coder_escalation": 0.8, "architect_general": 0.95}


def test_lambda_sweep_tradeoff():
    cal = make_cal()
    res = pre_results(P, {r: "long" for r in v7.DM_V7_ROLES})
    assert v7.select_pre_routing_utility(res, cal, prompt_chars=100, lam=0.0).role == "architect_general"
    roles = [v7.select_pre_routing_utility(res, cal, prompt_chars=100, lam=lm).role
             for lm in (0.0, 0.01, 0.05, 0.3, 2.0)]
    lat = {r: v7.predict_live_latency_s(r, 100, 0.0) for r in v7.DM_V7_ROLES}
    order = sorted(v7.DM_V7_ROLES, key=lambda r: lat[r])
    assert roles[-1] == "worker_fast"
    # latency of the chosen role is non-increasing in lambda
    chosen_lat = [v7.select_pre_routing_utility(res, cal, prompt_chars=100, lam=lm).expected_latency_s[ro]
                  for lm, ro in zip((0.0, 0.01, 0.05, 0.3, 2.0), roles)]
    assert chosen_lat == sorted(chosen_lat, reverse=True)
    assert order[0] == "worker_fast"


def test_queue_pressure_and_unhealthy_exclusion():
    cal = make_cal()
    res = pre_results({"worker_fast": 0.1, "frontdoor": 0.5, "coder_escalation": 0.55, "architect_general": 0.6},
                      {r: "long" for r in v7.DM_V7_ROLES})
    kw = dict(prompt_chars=100, lam=0.03)
    base = v7.select_pre_routing_utility(res, cal, **kw).role
    sat = v7.LiveHardwareSnapshot(inflight={base: 40}, queued={base: 20})
    assert v7.select_pre_routing_utility(res, cal, live_state=sat, **kw).role != base
    dead = v7.LiveHardwareSnapshot(unhealthy_roles=frozenset({base}))
    assert v7.select_pre_routing_utility(res, cal, live_state=dead, **kw).role != base
    allbad = v7.LiveHardwareSnapshot(unhealthy_roles=frozenset(v7.DM_V7_ROLES))
    with pytest.raises(ValueError):
        v7.select_pre_routing_utility(res, cal, live_state=allbad, **kw)
    with pytest.raises(ValueError):
        v7.select_pre_routing_utility(res, cal, available_roles=("worker_vision",), **kw)


def test_lambda_clamped(monkeypatch):
    assert v7.resolve_dm_v7_lambda() == v7.DEFAULT_DM_V7_LAMBDA
    monkeypatch.setenv(v7.ENV_DM_V7_LAMBDA, "99")
    assert v7.resolve_dm_v7_lambda() == 2.0
    monkeypatch.setenv(v7.ENV_DM_V7_LAMBDA, "-3")
    assert v7.resolve_dm_v7_lambda() == 0.0


def test_post_frontdoor_and_specialist():
    cal = make_cal()
    res = {"verdict_correct": yes(0.3), "post_frontdoor": qr(("accept", "escalate"), (0, 1)),
           "rescue_coder_escalation": yes(0.7), "rescue_architect_general": yes(0.9)}
    d = v7.decide_post_frontdoor_utility(res, cal, prompt_chars=400, lam=0.001)
    assert d.should_escalate and d.target_role == "architect_general"
    assert abs(d.p_verdict_correct - 0.3) < 1e-9
    d = v7.decide_post_frontdoor_utility(res, cal, prompt_chars=400, lam=0.5)
    assert not d.should_escalate and d.target_role == "frontdoor"
    d = v7.decide_post_frontdoor_utility(
        res, cal, prompt_chars=400, lam=0.001,
        live_state=v7.LiveHardwareSnapshot(unhealthy_roles=frozenset({"architect_general"})))
    assert d.target_role == "coder_escalation"
    sres = {"verdict_correct": yes(0.4), "post_specialist": qr(("accept", "reinvestigate"), (0, 1)),
            "rescue_architect_general": yes(0.8)}
    d = v7.decide_post_specialist_utility(sres, cal, prompt_chars=400, executing_role="coder_escalation", lam=0.001)
    assert d.should_escalate and d.target_role == "architect_general"
    d = v7.decide_post_specialist_utility(sres, cal, prompt_chars=400, executing_role="coder_escalation",
                                          lam=0.001, margin=0.9)
    assert not d.should_escalate
    d = v7.decide_post_specialist_utility(sres, cal, prompt_chars=400, executing_role="coder_escalation",
                                          available_roles=())
    assert not d.should_escalate


# ------------------------------------------------------------------ client glue
class _Resp:
    status_code = 200

    def __init__(self, body):
        self._b = body

    def json(self):
        return self._b


def fake_client(calls, drop=None):
    def post(url, json=None, timeout=None):  # noqa: A002
        calls.append(json)
        results = {}
        for q in json["questions"]:
            if q["id"] == drop:
                continue
            opts = q["options"]
            hi = 0
            if q["id"].startswith("cost_"):
                lg = [0.0, 6.0, 0.0, 0.0]
            elif q["id"].startswith("cap_"):
                lg = [3.0 if q["id"] == "cap_worker_fast" else 0.0, 0.0]
            else:
                lg = [1.0 if i == hi else 0.0 for i in range(len(opts))]
            results[q["id"]] = {"logits": dict(zip(opts, lg))}
        return _Resp({"results": results})
    return MobiusDecisionClient(base_url="http://x", http_post=post)


def test_default_off_zero_http(tmp_path):
    calls = []
    assert v7.evaluate_v7_pre_routing("p", client=fake_client(calls)) is None
    assert v7.evaluate_v7_post_frontdoor("p", "a", client=fake_client(calls)) is None
    assert v7.evaluate_v7_post_specialist("p", "coder_escalation", "a", client=fake_client(calls)) is None
    assert calls == []


def test_enabled_single_batched_call_and_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setenv(v7.ENV_DM_V7_UTILITY_ROUTER, "1")
    cp = tmp_path / "c.json"
    cp.write_text(json.dumps(cal_dict()))
    calls = []
    d = v7.evaluate_v7_pre_routing("solve", client=fake_client(calls), calibration_path=cp)
    assert d is not None and d.role == "worker_fast"
    assert len(calls) == 1 and len(calls[0]["questions"]) == 8 and calls[0]["adapted"] is True
    assert json.loads(calls[0]["state"])["prompt"] == "solve"
    # healthy-role restriction
    d = v7.evaluate_v7_pre_routing("solve", client=fake_client([]), calibration_path=cp,
                                   available_roles=("frontdoor", "architect_general"))
    assert d.role in ("frontdoor", "architect_general")
    # missing head
    assert v7.evaluate_v7_pre_routing("p", client=fake_client([], drop="cost_frontdoor"),
                                      calibration_path=cp) is None
    # missing / corrupt calibration
    assert v7.evaluate_v7_pre_routing("p", client=fake_client([]), calibration_path=tmp_path / "no.json") is None
    cp.write_text("garbage")
    assert v7.evaluate_v7_pre_routing("p", client=fake_client([]), calibration_path=cp) is None
    # transport error
    def boom(*a, **k):
        raise OSError("down")
    cp.write_text(json.dumps(cal_dict()))
    assert v7.evaluate_v7_pre_routing(
        "p", client=MobiusDecisionClient(base_url="http://x", http_post=boom), calibration_path=cp) is None
    # no healthy roles
    snap = v7.LiveHardwareSnapshot(unhealthy_roles=frozenset(v7.DM_V7_ROLES))
    assert v7.evaluate_v7_pre_routing("p", client=fake_client([]), calibration_path=cp, live_state=snap) is None
    # post edges
    assert v7.evaluate_v7_post_frontdoor("p", "a", client=fake_client([]), calibration_path=cp) is not None
    assert v7.evaluate_v7_post_specialist("p", "coder_escalation", "a", client=fake_client([]),
                                          calibration_path=cp) is not None


# ------------------------------------------------------------------ autopilot
def test_autopilot_surface_registered():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.autopilot.config_applicator import ENV_PARAMS, classify_params
    from scripts.autopilot.species.numeric_swarm import SURFACES

    assert ENV_PARAMS["dm_v7"]["lambda"] == "ORCHESTRATOR_DM_V7_LAMBDA"
    spec = SURFACES["dm_v7.lambda"][0]
    assert (spec.low, spec.high, spec.param_type) == (0.0, 0.25, "float")
    assert "dm_v7.lambda" in classify_params({"dm_v7.lambda": 0.01})["env_restart"]
