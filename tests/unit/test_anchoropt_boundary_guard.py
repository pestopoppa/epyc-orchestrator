import hashlib
import sqlite3
from types import SimpleNamespace

from src.autopilot_core import anchoropt_boundary_guard as g
from src.graph.decision_gates import TurnAction, decide_after_turn


def _ctx(turns=1, max_turns=4):
    st = SimpleNamespace(
        turns=turns, max_turns=max_turns, artifacts={}, escalation_count=0,
        role_history=["frontdoor"], current_role="frontdoor", last_output="", last_error="",
        consecutive_failures=0, consecutive_nudges=0, think_harder_attempted=False,
        think_harder_succeeded=None,
    )
    return SimpleNamespace(state=st, deps=SimpleNamespace(repl=None))


def _final(ctx, a):
    return decide_after_turn(ctx, a, None, True, {}, escalate_to=None)


def test_counters_active(monkeypatch):
    monkeypatch.delenv(g.MODE_ENV, raising=False)
    g.RAW_TOOL_GUARD.reset()
    c = _ctx()
    assert _final(c, "[STDERR] x").action == TurnAction.RETRY
    assert _final(c, "[STDERR] x").action == TurnAction.END_OK  # already_sent
    assert _final(_ctx(4, 4), "[STDERR] x").action == TurnAction.END_OK  # budget
    assert _final(_ctx(), "fine").action == TurnAction.END_OK  # passed
    s = g.RAW_TOOL_GUARD.snapshot()
    assert (s["eligible"], s["fired"], s["executed"]) == (4, 1, 1)
    o = s["outcomes"]
    assert (o["retry_emitted"], o["already_sent"], o["budget_exhausted"], o["passed"]) == (1, 1, 1, 1)
    assert c.state.artifacts["_anchoropt_raw_tool_guard"]["eligible"] >= 1


def test_noop_control(monkeypatch):
    monkeypatch.setenv(g.MODE_ENV, "noop")
    g.RAW_TOOL_GUARD.reset()
    c = _ctx()
    assert _final(c, "[STDERR] x").action == TurnAction.END_OK
    s = g.RAW_TOOL_GUARD.snapshot()
    assert (s["fired"], s["executed"], s["outcomes"]["noop_bypassed"]) == (1, 0, 1)
    assert not c.state.artifacts.get("_raw_tool_final_nudge_sent")


def test_marginal_value():
    r = g.evaluate_boundary_marginal_value(
        {"a": True, "b": True, "c": False, "d": True}, {"a": False, "b": True, "c": True, "d": True},
        active_extra_retries=2,
    )
    assert (r["marginal_gains"], r["regressions"], r["net_gain"]) == (1, 1, 0)
    assert r["overhead_extra_retries"] == 2 and r["n_matched"] == 4


def test_copied_store_eval_source_unchanged(tmp_path):
    db = tmp_path / "episodic.db"
    g.make_fixture_db(db, 120)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    r = g.evaluate_copied_store_write_controller(db)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert r["isolation"]["source_unchanged"] and r["n_heldout"] > 0
    assert r["n_construction"] + r["n_heldout"] == r["n_rows"]
    sqlite3.connect(db).close()


def test_missing_source_falls_back_to_fixture(tmp_path):
    r = g.evaluate_copied_store_write_controller(tmp_path / "nope.db")
    assert r["source"] == "fixture" and r["isolation"]["source_unchanged"]
