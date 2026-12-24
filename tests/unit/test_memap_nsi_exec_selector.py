"""Offline CPU-only probes for MemAP-lite selector + NSI workflow-graph merge gate."""

from __future__ import annotations

import random

import pytest

from orchestration.repl_memory import memap_selector as ms
from orchestration.repl_memory import muse_engram_cmd_recall as muse
from orchestration.repl_memory import nsi_workflow_graph as nsi
from orchestration.repl_memory import swm_lite
from orchestration.repl_memory.memap_selector import Context, MemAPSelector, canonical_action
from orchestration.repl_memory.nsi_workflow_graph import (
    CheckOp,
    DataOp,
    Demo,
    FactState,
    GraphError,
    LoopOp,
    PrimitiveOp,
    TerminalOp,
    WorkflowGraph,
)

FLAGS = (ms.ENABLE_ENV, nsi.ENABLE_ENV, swm_lite.FLAG_ENV, muse.ENABLE_ENV)


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)


def ctx(build="h1", ents=(("file", "a.py"), ("test", "test_a")), preds=("failing_test",)):
    return Context.make("/repo", build, ents, preds)


def on(**kw):
    return MemAPSelector(enabled=True, **kw)


# ---------------------------------------------------------------- disabled
def test_disabled_is_passthrough_everywhere():
    sel = MemAPSelector()
    assert not sel.enabled
    sel.add_record(ctx(), "pytest a", 0.0, False)
    cands = ["pytest a", "ruff check", "go test"]
    dec = sel.select(ctx(), cands)
    assert (dec.enabled, dec.chosen, dec.order, dec.mode) == (False, "pytest a", cands, "passthrough")
    assert dec.receipts == [] and len(sel.log) == 0
    assert sel.record_outcome(ctx(), dec, 1.0, True) is None
    assert sel.select(ctx(), []).outcome == "no_candidates"
    assert swm_lite.make_memap_verifier("def pre(c):\n    return False\n") is None
    from orchestration.repl_memory.skill_bank import Skill, skill_to_memap_record

    sk = Skill(id="gen_001", title="t", skill_type="general", principle="p", when_to_apply="w")
    assert skill_to_memap_record(sk) is None
    assert skill_to_memap_record(sk, enabled=True)["action"] == "skill:gen_001"
    d = nsi.merge_learned_rule(sel, _branch_graph(), _demos())
    assert d.reason == "gate_disabled" and sel.rules is None


def test_env_flag_enables(monkeypatch):
    monkeypatch.setenv(ms.ENABLE_ENV, "1")
    assert MemAPSelector().enabled


# ---------------------------------------------------------------- admissibility
def test_canonical_action_drops_transient_handles():
    assert canonical_action("pytest  /tmp/x1/t.py  pid=42") == canonical_action("pytest /tmp/zz/t.py pid=7")
    assert canonical_action("git show deadbeefcafe") == "git show <h>"


def test_failure_excludes_only_in_identical_context():
    sel = on()
    bad = sel.add_record(ctx(), "pytest a", 0.0, False)
    d = sel.select(ctx(), ["pytest a", "pytest b"])
    assert d.chosen == "pytest b"
    rej = d.rejected()
    assert [(r.action, r.reason, r.record_ids) for r in rej] == [("pytest a", "inadmissible_in_context", (bad.record_id,))]
    # changed build, changed predicate, changed entity value -> not excluded
    for c in (ctx(build="h2"), ctx(preds=("failing_test", "deps_updated")), ctx(ents=(("file", "b.py"),))):
        assert sel.select(c, ["pytest a"]).chosen == "pytest a"
    # repair: relabel restores admissibility
    assert sel.relabel(bad.record_id, True)
    assert sel.select(ctx(), ["pytest a"]).chosen == "pytest a"


def test_all_filtered_bounded_reproposal_and_abstain():
    sel = on(max_reproposals=2)
    for a in ("x0", "x1", "x2", "x3"):
        sel.add_record(ctx(), a, 0.0, False)
    calls = []

    def proposer(c, rnd, seen):
        calls.append((rnd, set(seen)))
        return [f"x{rnd}", "x3"]

    d = sel.select(ctx(), proposer=proposer)
    assert d.chosen is None and d.mode == "abstain" and d.outcome == "all_filtered"
    assert d.rounds == 3 and len(calls) == 3
    assert {r.action for r in d.rejected()} == {"x0", "x1", "x2", "x3"}
    assert sel.log[-1] is d
    # fresh valid proposal on round 1 succeeds
    d2 = sel.select(ctx(), proposer=lambda c, rnd, seen: ["x0"] if rnd == 0 else ["ok"])
    assert d2.chosen == "ok" and d2.rounds == 2


# ---------------------------------------------------------------- scoring
def test_value_novelty_formulas_and_exploit_explore():
    sel = on(min_transfer=0.0, exploit_threshold=0.5)
    full = ctx()
    half = Context.make("/repo", "h1", [("file", "z.py")], ["failing_test", "other"])  # 2/4 overlap... structure
    sim_half = sel.transfer.similarity(half, full)
    sel.add_record(full, "a", 1.0, True)
    sel.add_record(half, "a", 0.0, True)
    v, n, ids = sel.score("a", sel.retrieve(full))
    assert v == pytest.approx((1.0 * 1.0 + sim_half * 0.0) / 2)  # denominator = record count
    assert n == pytest.approx(-(1.0 + sim_half) / 2)
    assert sel.score("zzz", sel.retrieve(full)) == (0.0, 0.0, ())
    d = sel.select(full, ["zzz", "a"])
    assert (d.chosen, d.mode) == ("a", "exploit")  # 0.5 >= threshold
    sel.exploit_threshold = 0.9
    d = sel.select(full, ["a", "zzz"])
    assert (d.chosen, d.mode) == ("zzz", "explore")  # unsupported novelty 0 > negative


def test_stale_build_records_never_retrieved():
    sel = on(min_transfer=0.0)
    sel.add_record(ctx(build="old"), "a", 1.0, True)
    assert sel.retrieve(ctx()) == []


def test_ground_and_verify_rejections_keep_provenance():
    sel = on(min_transfer=0.0, exploit_threshold=0.1)
    for a, r in (("rm -rf build", 1.0), ("make clean", 0.9), ("pytest", 0.5)):
        sel.add_record(ctx(), a, r, True)
    verifier = swm_lite.make_memap_verifier(
        "def pre(c):\n    return not c['action'].startswith('make')\n", enabled=True)
    d = sel.select(ctx(), ["pytest", "make clean", "rm -rf build"],
                   grounder=lambda a, c: None if a.startswith("rm") else a + " --x", verifier=verifier)
    assert d.chosen == "pytest" and d.grounded == "pytest --x"
    st = {r.action: (r.stage, r.reason) for r in d.receipts}
    assert st["rm -rf build"] == ("ungrounded", "ground_failed")
    assert st["make clean"] == ("unverified", "verify_failed")
    assert d.order == ["rm -rf build", "make clean", "pytest"]
    rec = sel.record_outcome(ctx(), d, 1.0, True)
    assert rec.action == "pytest" and rec.source.startswith("decision:")
    # sandbox error fails closed
    bad = swm_lite.make_memap_verifier("import os\n", enabled=True)
    assert bad("x", ctx()) is False


# ---------------------------------------------------------------- planted-gold crowding
TYPES = ["file", "test", "doc", "branch", "service", "config", "image", "table"]
PREDS = ["failing_test", "dirty_tree", "deps_updated", "flaky", "lint_error", "timeout", "oom", "merge_conflict"]


def _crowding_trial(rng, size):
    q = Context.make("/repo", "h", [("file", "src/router.py"), ("test", "test_router")],
                     ["failing_test", "dirty_tree"])
    sel = on(min_transfer=0.0)
    gold = sel.add_record(Context.make("/repo", "h", [("file", "lib/cache.py"), ("test", "test_cache")],
                                       ["failing_test", "dirty_tree"]), "pytest {test}", 1.0, True)
    for _ in range(size):
        ents = [("file", "src/router.py"), ("test", "test_router")][: rng.randint(1, 2)]
        ents += [(rng.choice(TYPES[2:]), "src/router.py")]  # surface-identical, structurally different
        preds = rng.sample(PREDS, rng.randint(1, 3))
        sel.add_record(Context.make("/repo", "h", ents, preds), f"cmd{rng.random():.6f}", 1.0, True)
    top_struct = [r.record_id for _, r in sel.retrieve(q)[:5]]

    def lex(c):
        return {v for _, v in c.entities} | set(c.predicates)

    qt = lex(q)
    lexical = sorted(sel.records, key=lambda r: (-len(qt & lex(r.context)) / len(qt | lex(r.context)), r.record_id))
    top_lex = [r.record_id for r in lexical[:5]]
    return gold.record_id in top_struct, gold.record_id in top_lex


def test_planted_gold_distractor_crowding_probe():
    rng = random.Random(1234)
    res = {}
    for size in (10, 100, 1000):
        hits = [_crowding_trial(rng, size) for _ in range(20)]
        res[size] = (sum(h[0] for h in hits) / 20, sum(h[1] for h in hits) / 20)
    for size, (struct, _) in res.items():
        assert struct >= 0.95, (size, res)
    assert res[1000][1] < res[1000][0]
    assert res[1000][1] <= res[10][1]


# ---------------------------------------------------------------- 5-arm frozen trace
R, R2, H, H2 = "/repo/main", "/repo/other", "b1", "b2"
EVENTS = [
    muse.CmdEvent("pytest -q tests/unit/test_router.py", "pytest", R, H, 1.0),
    muse.CmdEvent("ruff check orchestration/router.py", "ruff", R, H, 2.0),
    muse.CmdEvent("cargo test --workspace", "cargo", R, H, 3.0),
    muse.CmdEvent("npm run lint", "npm", R, H, 4.0),
]
CASES = [
    muse.TraceCase("paraphrased", "rerun router unit test via pytest", R, H, EVENTS[0].command),
    muse.TraceCase("paraphrased", "cargo workspace test again", R, H, EVENTS[2].command),
    muse.TraceCase("absent", "deploy the kubernetes cluster", R, H, None),
    muse.TraceCase("swapped", "rerun router unit test via pytest", R2, H, None),
    muse.TraceCase("stale", "cargo workspace test again", R, H2, None),
    muse.TraceCase("changed_condition", "ruff check router after refactor", R, H, None),
    muse.TraceCase("scoped_failure", "ruff check orchestration router", R, H, EVENTS[1].command),
]
FAILURES = [(EVENTS[1].command, R, H, "ruff check router after refactor")]


def _trace():
    return muse.Trace(list(EVENTS), list(CASES))


def _skillbank(q):
    return ["Run the relevant tests before committing"]  # textual principle, not a command


def test_five_arm_frozen_trace_comparison(monkeypatch):
    monkeypatch.setenv(muse.ENABLE_ENV, "1")
    arm = ms.make_muse_arm(FAILURES)
    base = muse.evaluate(_trace(), _skillbank)
    full = muse.evaluate(_trace(), _skillbank, memap=arm)
    assert tuple(base) == muse.ARMS and tuple(full) == muse.ARMS + ("memap_lite",)
    assert {k: full[k] for k in muse.ARMS} == base  # zero regression for incumbent arms
    m = full["memap_lite"]
    assert m["overall"] == 1.0, full
    for name in muse.ARMS:
        assert m["overall"] > full[name]["overall"], (name, full)
    assert full["catalogue"]["changed_condition"] == 0.0  # recall cannot enforce negative scope
    assert m["changed_condition"] == 1.0 and m["scoped_failure"] == 1.0
    assert m["absent"] == m["stale"] == m["swapped"] == 1.0


def test_evaluate_signature_backward_compatible():
    assert tuple(muse.evaluate(_trace())) == muse.ARMS


# ---------------------------------------------------------------- NSI graph
def _linear_graph():
    return WorkflowGraph.build("d", {
        "d": DataOp("t", ("failing", "?"), "run"),
        "run": PrimitiveOp("pytest {t}", "end"),
        "end": TerminalOp(True),
    })


def _branch_graph():
    return WorkflowGraph.build("d", {
        "d": DataOp("t", ("failing", "?"), "chk"),
        "chk": CheckOp(("fact", "has_fixture", "$t"), "run", "mk"),
        "mk": PrimitiveOp("make_fixture {t}", "run"),
        "run": PrimitiveOp("pytest {t}", "end"),
        "end": TerminalOp(True),
    })


def _demos():
    s1 = FactState.of([("failing", "t1"), ("has_fixture", "t1")])
    s2a = FactState.of([("failing", "t2")])
    s2b = FactState.of([("failing", "t2"), ("has_fixture", "t2")])
    return [Demo("d1", ((s1, "pytest t1"),)), Demo("d2", ((s2a, "make_fixture t2"), (s2b, "pytest t2")))]


def test_interpreter_fixtures():
    g = _branch_graph()
    tr = nsi.execute(g, FactState.of([("failing", "t9")]))
    assert tr.status == "success" and tr.primitives == ["make_fixture t9", "pytest t9"]
    assert [k for k, _, _ in tr.steps].count("think") == 2
    assert nsi.execute(g, FactState.of([], unknown={"failing"})).diagnosis == "unknown_fact:failing"
    assert nsi.execute(g, FactState.of([])).diagnosis == "empty_selection:d"
    unk = nsi.execute(g, FactState.of([("failing", "t")], unknown={"has_fixture"}))
    assert unk.status == "fallback" and unk.primitives == []
    bad = WorkflowGraph.build("p", {"p": PrimitiveOp("pytest {x}", "e"), "e": TerminalOp(True)})
    assert nsi.execute(bad, FactState.of()).diagnosis == "unbound_var:x"
    loop = WorkflowGraph.build("d", {
        "d": DataOp("t", ("pending", "?"), "l"),
        "l": LoopOp(("fact", "pending", "$t"), "p", "e", max_iter=3),
        "p": PrimitiveOp("retry {t}", "l"),
        "e": TerminalOp(True),
    })
    pend = FactState.of([("pending", "j")])
    assert nsi.execute(loop, pend).diagnosis == "loop_bound:l"
    tr = nsi.execute(loop, lambda k: pend if k < 2 else FactState.of([("done", "j")]))
    assert tr.status == "success" and tr.primitives == ["retry j", "retry j"]
    cmpg = WorkflowGraph.build("c", {
        "c": CheckOp(("cmp", ">", ("retries", "?"), 2), "y", "n"),
        "y": TerminalOp(False, "give_up"), "n": TerminalOp(True)})
    assert nsi.execute(cmpg, FactState.of([("retries", 3)])).diagnosis == "give_up"
    assert nsi.execute(cmpg, FactState.of([])).status == "fallback"


@pytest.mark.parametrize("nodes", [
    {"a": PrimitiveOp("x", "missing")},
    {"a": DataOp("v", ("p", "x"), "a")},
    {"a": CheckOp(("cmp", ">", ("n", "?"), True), "a", "a")},
    {"a": CheckOp(("xor", ("fact", "p")), "a", "a")},
    {"a": LoopOp(("fact", "p"), "a", "a", max_iter=0)},
])
def test_malformed_graphs_rejected(nodes):
    with pytest.raises(GraphError):
        WorkflowGraph.build("a", nodes)


def test_trace_consistency_and_merge_gate():
    demos = _demos()
    lin, br = _linear_graph(), _branch_graph()
    c = nsi.trace_consistency(lin, demos)
    assert c.covered == {("d1", 0)} and c.consistent == {"d1"}
    c = nsi.trace_consistency(br, demos)
    assert c.covered == {("d1", 0), ("d2", 0), ("d2", 1)} and c.consistent == {"d1", "d2"}
    d = nsi.merge_gate(lin, br, demos)
    assert d.accept and d.gained == {("d2", 0), ("d2", 1)} and not d.lost
    assert nsi.merge_gate(br, lin, demos).reason == "coverage_regression"
    assert nsi.merge_gate(br, br, demos).reason == "no_strict_expansion"
    always_mk = WorkflowGraph.build("d", {
        "d": DataOp("t", ("failing", "?"), "mk"),
        "mk": PrimitiveOp("make_fixture {t}", "run"),
        "run": PrimitiveOp("pytest {t}", "end"), "end": TerminalOp(True)})
    assert nsi.merge_gate(lin, always_mk, demos).reason == "coverage_regression"
    unbound = WorkflowGraph.build("d", {
        "d": DataOp("t", ("failing", "?"), "run"),
        "run": PrimitiveOp("pytest {zz}", "end"), "end": TerminalOp(True)})
    assert nsi.merge_gate(None, unbound, demos).reason == "invalid_binding"
    assert nsi.merge_gate(None, lin, demos).accept


def test_merge_learned_rule_feeds_selector_proposals():
    sel = on()
    assert nsi.merge_learned_rule(sel, _linear_graph(), _demos(), enabled=True).accept
    assert not nsi.merge_learned_rule(sel, _linear_graph(), _demos(), enabled=True).accept
    assert nsi.merge_learned_rule(sel, _branch_graph(), _demos(), enabled=True).accept
    assert sel.rules is not None
    facts = [("failing", "t9")]
    assert sel.rule_proposals(facts) == ["make_fixture t9"]
    d = sel.select(ctx(), proposer=lambda c, rnd, seen: sel.rule_proposals(facts))
    assert d.chosen == "make_fixture t9"
