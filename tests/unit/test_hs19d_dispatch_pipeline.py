"""HS-19d P3: gate, plan, select, aggregate, full 5-stage run, flags-off wiring."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from src.dispatch import pipeline as dp
from src.dispatch import scheduler as ds

LONG = "x" * 300
ROLES = dp.RoleMap(
    urls={
        "frontdoor": "http://f",
        "worker_general": "http://w",
        "coder_escalation": "http://c",
        "architect_general": "http://a",
    }
)


def req(**kw):
    base = dict(prompt=LONG, force_mode=None, scouts=None)
    base.update(kw)
    return SimpleNamespace(**base)


def sub(i, typ="read", deps=(), **kw):
    s = {
        "id": f"S{i}",
        "type": typ,
        "instruction": f"task {i}",
        "inputs": [{"kind": "request"}],
        "depends_on": list(deps),
        "expects": {"format": "text", "max_chars": 1000},
    }
    s.update(kw)
    return s


def plan(*subs):
    return {
        "schema": "epyc.dispatch_plan.v1",
        "objective": "o",
        "subtasks": list(subs or (sub(1), sub(2))),
        "aggregate": {"instruction": "merge them"},
    }


def FREE(u):
    return (8, 0)


# ── gate ──
@pytest.mark.parametrize(
    "r,kw,why",
    [
        (req(force_mode="direct"), {}, "force_mode"),
        (req(x_force_role="a"), {}, "x_force"),
        (req(scouts=object()), {}, "existing_scouts"),
        (req(), {"dispatch_depth": 1}, "depth_refused"),
        (req(), {"flag_on": False}, "flag_off"),
        (req(prompt="short"), {}, "prefilter_short"),
    ],
)
def test_gate_skips_without_model_call(r, kw, why):
    called = []
    g = dp.run_gate(r, decide=lambda q, o: called.append(1), **kw)
    assert g.mode == "direct" and g.outcome == "skipped" and g.reason == why and not called


def test_gate_menu_and_threshold():
    seen = {}

    def d(q, o):
        seen["o"] = o
        return ("decompose", 0.9)

    g = dp.run_gate(req(), decide=d)
    assert (
        seen["o"] == ("direct", "scout", "decompose", "decompose_consult") and g.mode == "decompose"
    )
    low = dp.run_gate(req(), decide=lambda q, o: ("decompose", 0.49))
    assert low.mode == "direct" and low.outcome == "low_confidence"
    assert dp.run_gate(req(), decide=lambda q, o: ("decompose", 0.5)).mode == "decompose"
    assert dp.run_gate(req(), decide=lambda q, o: ("decompose", None)).outcome == "low_confidence"


def test_gate_parse_failure_is_direct():
    pf = SimpleNamespace(reason="no_json")
    g = dp.run_gate(req(), decide=lambda q, o: pf)
    assert g.mode == "direct" and g.outcome == "parse_failure" and g.reason == "no_json"

    def boom(q, o):
        raise RuntimeError("x")

    assert dp.run_gate(req(), decide=boom).outcome == "parse_failure"
    assert dp.run_gate(req(), decide=lambda q, o: ("bogus", 0.9)).outcome == "parse_failure"


def test_gate_shadow_records_but_acts_direct():
    g = dp.run_gate(req(), decide=lambda q, o: ("decompose", 0.9), shadow=True)
    assert g.mode == "direct" and g.outcome == "shadow" and g.reason == "shadow:decompose"


# ── plan ──
def planner_returning(*replies, log=None):
    it = iter(replies)

    def call(role, prompt, fmt):
        if log is not None:
            log.append((role, prompt, fmt))
        return next(it)

    return call


def test_plan_frontdoor_for_decompose_consult_for_consult():
    log = []
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        call_planner=planner_returning(json.dumps(plan()), log=log),
        slots_reader=FREE,
    )
    assert po.plan and po.planner_role == "frontdoor" and po.plan_sha256 and po.task_ir_sha256
    log.clear()
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose_consult", "acted", 0.9),
        roles=ROLES,
        call_planner=planner_returning(json.dumps(plan()), log=log),
        slots_reader=FREE,
    )
    assert po.planner_role == "architect_general" and po.fallback is None


def test_plan_consultant_saturation_falls_back_to_frontdoor():
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose_consult", "acted", 0.9),
        roles=ROLES,
        call_planner=planner_returning(json.dumps(plan())),
        slots_reader=FREE,
        consultant_saturated=lambda r: True,
    )
    assert po.planner_role == "frontdoor" and po.fallback == "consultant_saturated"


def test_plan_prompt_states_budget_no_model_names_and_maxitems():
    log = []
    dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        call_planner=planner_returning(json.dumps(plan()), log=log),
        slots_reader=FREE,
    )
    _, prompt, fmt = log[0]
    assert "At most 8 subtasks; at most 4 start immediately" in prompt
    for n in ("frontdoor", "worker_general", "architect_general", "coder_escalation"):
        assert n not in prompt
    assert fmt["json_schema"]["schema"]["properties"]["subtasks"]["maxItems"] == 8


def test_plan_capacity_handoff_uses_n_now():
    log = []
    dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=lambda u: (2, 0),
        call_planner=planner_returning(json.dumps(plan()), log=log),
    )
    assert "at most 3 start immediately" in log[0][1]  # 3 eligible servers x (2 free - 1 reserve)


def test_plan_one_corrective_retry_then_ok():
    log = []
    bad = plan(sub(1, deps=["S2"]), sub(2, deps=["S1"]))
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning(json.dumps(bad), json.dumps(plan()), log=log),
    )
    assert po.plan and po.attempts == 2 and "graph_invalid" in log[1][1]


def test_plan_two_rejects_go_direct():
    bad = json.dumps(plan(sub(1, deps=["S2"]), sub(2, deps=["S1"])))
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning(bad, bad),
    )
    assert po.plan is None and po.reject_reason == "graph_invalid" and po.attempts == 2


def test_plan_single_subtask_no_retry_and_no_json():
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning(json.dumps(plan(sub(1)))),
    )
    assert po.plan is None and po.reject_reason == "single_subtask" and po.attempts == 1
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning("nonsense", "still not"),
    )
    assert po.reject_reason == "no_json"


def test_plan_fenced_json_is_fished():
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning("```json\n" + json.dumps(plan()) + "\n```"),
    )
    assert po.plan is not None


def test_plan_unknown_capacity_is_direct():
    called = []
    po = dp.plan_stage(
        "q",
        dp.GateResult("decompose", "acted", 0.9),
        roles=ROLES,
        slots_reader=lambda u: None,
        call_planner=lambda *a: called.append(1),
    )
    assert (
        po.plan is None
        and po.reject_reason == "size_unavailable"
        and po.size_source == "unavailable"
        and not called
    )


def test_scout_plan_read_search_only_and_targets():
    p = plan(sub(1, inputs=[{"kind": "path", "value": "a.py"}]), sub(2, "search"))
    po = dp.plan_stage(
        "q",
        dp.GateResult("scout", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning(json.dumps(p)),
    )
    assert po.plan and [t.file for t in dp.derive_scout_targets(po.plan)] == ["a.py"]
    po = dp.plan_stage(
        "q",
        dp.GateResult("scout", "acted", 0.9),
        roles=ROLES,
        slots_reader=FREE,
        call_planner=planner_returning(*[json.dumps(plan(sub(1, "code"), sub(2)))] * 2),
    )
    assert po.plan is None and po.reject_reason == "bad_type"


# ── select ──
@pytest.mark.parametrize("typ", ["read", "search", "summarize", "code", "reason"])
def test_select_grunt_and_reason_never_consultant(typ):
    for hard in ("routine", "hard"):
        s = dp.select_candidates(sub(1, typ, hints={"difficulty": hard}), roles=ROLES)
        assert "architect_general" not in [c.role for c in s.candidates]


def test_select_table_order():
    def cand(t, **k):
        return [c.role for c in dp.select_candidates(sub(1, t, **k), roles=ROLES).candidates]

    assert cand("read") == ["worker_general", "frontdoor"]
    assert cand("code") == ["coder_escalation", "frontdoor"]
    assert cand("reason") == ["frontdoor"] and cand("verify") == ["frontdoor"]


def test_select_consultant_only_verify_hard():
    s = dp.select_candidates(sub(1, "verify", hints={"difficulty": "hard"}), roles=ROLES)
    assert [c.role for c in s.candidates] == ["architect_general", "frontdoor"]


def test_select_saturation_skip_and_receipt():
    s = dp.select_candidates(sub(1, "read"), roles=ROLES, saturated=lambda r: r == "worker_general")
    assert s.candidates[0].role == "frontdoor" and s.receipt["skipped_saturated"] == [
        "worker_general"
    ]
    assert s.receipt["selected_role"] == "frontdoor" and s.receipt["subtask_id"] == "S1"
    s = dp.select_candidates(sub(1, "reason"), roles=ROLES, saturated=lambda r: True)
    assert [c.role for c in s.candidates] == ["frontdoor"]


def test_select_force_subtask_role_eval_only():
    s = dp.select_candidates(sub(1, "read"), roles=ROLES, force_subtask_role="coder_escalation")
    assert (
        s.receipt.get("force_refused") == "not_eval_mode"
        and s.candidates[0].role == "worker_general"
    )
    s = dp.select_candidates(
        sub(1, "read"), roles=ROLES, force_subtask_role="coder_escalation", eval_mode=True
    )
    assert s.receipt["forced"] and [c.role for c in s.candidates] == ["coder_escalation"]


# ── aggregate ──
def outcome_for(p, **res):
    out = ds.DispatchOutcome(
        {s["id"]: ds.SubtaskResult(s["id"], s["type"]) for s in p["subtasks"]},
        [s["id"] for s in p["subtasks"]],
    )
    for k, (status, text, err) in res.items():
        r = out.results[k]
        r.status, r.result, r.error = status, text, err
    return out


def test_aggregate_lists_failed_and_skipped_with_reason():
    p = plan(sub(1), sub(2), sub(3))
    b = dp.aggregate_block(
        p,
        outcome_for(
            p,
            S1=("done", "alpha", None),
            S2=("failed", None, "boom"),
            S3=("skipped", None, "upstream_failed"),
        ),
    )
    assert (
        "alpha" in b
        and "S2 [read] status=failed: boom" in b
        and "status=skipped: upstream_failed" in b
    )


def test_aggregate_truncation_markers_and_budget():
    p = plan(sub(1), sub(2))
    out = outcome_for(p, S1=("done", "a" * 5000, None), S2=("done", "b" * 5000, None))
    b = dp.aggregate_block(p, out)
    assert "…[truncated 4,000 chars]" in b  # per-subtask clip to max_chars=1000
    big = plan(*[sub(i, expects={"format": "text", "max_chars": 4000}) for i in range(1, 7)])
    out = outcome_for(big, **{f"S{i}": ("done", "z" * 4000, None) for i in range(1, 7)})
    b = dp.aggregate_block(big, out)
    assert len(b) <= 16000 + 40 and "…[truncated" in b


def test_aggregate_partial_flag():
    p = plan()
    out = outcome_for(p, S1=("done", "x", None), S2=("skipped", None, "deadline"))
    out.partial, out.reason = True, "deadline"
    assert "partial=true" in dp.aggregate_block(p, out)


def test_json_expects_corrective_retry_then_schema_fail():
    js = {"type": "object", "required": ["a"]}
    p = plan(sub(1, expects={"format": "json", "max_chars": 500, "json_schema": js}), sub(2))
    out = outcome_for(p, S1=("done", "not json", None), S2=("done", "ok", None))
    dp.enforce_expects(p, out, lambda s, txt, why: '{"a": 1}')
    assert out.results["S1"].status == "done" and out.results["S1"].result == '{"a": 1}'
    out = outcome_for(p, S1=("done", "not json", None), S2=("done", "ok", None))
    calls = []
    dp.enforce_expects(p, out, lambda s, t, w: calls.append(1) or "{}")  # retry still invalid
    assert (
        out.results["S1"].status == "failed"
        and out.results["S1"].error == "schema"
        and len(calls) == 1
    )
    out = outcome_for(p, S1=("done", '{"a":1}', None), S2=("done", "ok", None))
    dp.enforce_expects(p, out, lambda *a: pytest.fail("no retry for valid json"))
    assert out.results["S1"].status == "done"


# ── full pipeline ──
def full(**kw):
    p = plan(
        sub(1, "read"),
        sub(2, "code"),
        sub(3, "summarize", deps=["S1", "S2"], inputs=[{"kind": "subtask", "ref": "S1"}]),
    )
    calls = []

    def transport(role, s, inp, cancel):
        calls.append((s["id"], role))
        return f"out-{s['id']}"

    args = dict(
        roles=ROLES,
        decide=lambda q, o: ("decompose", 0.9),
        call_planner=planner_returning(json.dumps(p)),
        transport=transport,
        slots_reader=FREE,
        pool=ds.SlotReservationPool(),
        poll_s=0.01,
    )
    args.update(kw)
    return dp.run_pipeline(req(), LONG, **args), calls


def test_full_five_stage_run():
    r, calls = full()
    assert r.acted and r.gate.mode == "decompose" and r.plan.plan
    assert dict(calls) == {"S1": "worker_general", "S2": "coder_escalation", "S3": "worker_general"}
    assert "out-S1" in r.block and "out-S3" in r.block
    assert [x["selected_role"] for x in r.selections] == [
        "worker_general",
        "coder_escalation",
        "worker_general",
    ]
    assert all(x["status"] == "done" and x["final_role"] for x in r.selections)
    assert r.record["plan"]["plan_sha256"] and r.record["dispatch"]["counts"] == {"done": 3}


def test_pipeline_flag_variants_never_act():
    r, calls = full(plan_on=False, shadow_on=True)
    assert not r.acted and not calls and r.gate.outcome == "shadow"
    r, calls = full(plan_on=False, shadow_on=False)
    assert not r.acted and not calls and r.gate.reason == "flag_off"
    r, calls = full(scheduler_on=False)
    assert not r.acted and not calls and r.record["fallback"] == "scheduler_off"


def test_pipeline_gate_direct_makes_no_plan_call():
    pl = []
    r, calls = full(decide=lambda q, o: ("direct", 0.9), call_planner=lambda *a: pl.append(1))
    assert not r.acted and not pl and not calls


def test_pipeline_bad_plan_falls_back_direct():
    r, calls = full(call_planner=planner_returning("junk", "junk"))
    assert not r.acted and not calls and r.record["plan"]["reject"] == "no_json"


def test_pipeline_subtask_failure_listed_in_block():
    def tr(role, s, inp, cancel):
        if s["id"] == "S1":
            raise ValueError("kaboom")
        return "fine"

    r, _ = full(transport=tr)
    assert r.acted and "S1 [read] status=failed" in r.block and "upstream_failed" in r.block


def test_pipeline_x_force_subtask_role_refused_without_eval():
    rq = req(x_force_subtask_role="architect_general")
    # x_force_* also skips the gate entirely (§5)
    r = dp.run_pipeline(
        rq,
        LONG,
        roles=ROLES,
        decide=lambda q, o: pytest.fail("no gate"),
        call_planner=None,
        transport=None,
        slots_reader=FREE,
    )
    assert not r.acted and r.gate.reason == "x_force"


def test_pipeline_cancel_event_partial():
    cancel = threading.Event()
    cancel.set()
    r, calls = full(cancel_event=cancel)
    assert r.acted and r.outcome.partial and "partial=true" in r.block and not calls


# ── wiring: flags off => byte-identical ──
def test_features_default_off():
    from src.features import Features

    f = Features()
    assert not (
        f.dispatch_scheduler or f.dispatch_gate_shadow or f.dispatch_plan or f.dispatch_scout
    )


def _proactive_with(monkeypatch, **flags):
    from src.api.routes.chat_pipeline import proactive_stage as ps

    fake = SimpleNamespace(
        dispatch_plan=False,
        dispatch_gate_shadow=False,
        dispatch_scheduler=False,
        dispatch_scout=False,
        parallel_execution=False,
    )
    for k, v in flags.items():
        setattr(fake, k, v)
    monkeypatch.setattr(ps, "features", lambda: fake)
    hit = []

    async def spy(*a, **k):
        hit.append(1)
        return None

    monkeypatch.setattr(ps, "_execute_dispatch", spy)
    r = asyncio.run(
        ps._execute_proactive(
            req(real_mode=True, force_role=None, allow_delegation=None), None, None, None, 0.0
        )
    )
    return r, hit


def test_wiring_flags_off_never_touches_dispatch(monkeypatch):
    r, hit = _proactive_with(monkeypatch)
    assert r is None and hit == []


@pytest.mark.parametrize("flag", ["dispatch_plan", "dispatch_gate_shadow"])
def test_wiring_flag_on_enters_dispatch_and_falls_through(monkeypatch, flag):
    r, hit = _proactive_with(monkeypatch, **{flag: True})
    assert r is None and hit == [1]


def test_execute_dispatch_error_degrades_to_none(monkeypatch):
    from src.api.routes.chat_pipeline import proactive_stage as ps

    async def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(ps, "_execute_dispatch_inner", boom)
    assert asyncio.run(ps._execute_dispatch(req(real_mode=True), None, None, None, 0.0)) is None
    assert asyncio.run(ps._execute_dispatch(req(real_mode=False), None, None, None, 0.0)) is None
