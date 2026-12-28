"""Hermetic tests: bounded events, reactive guards, staged proposals."""

import pytest

from src.cua import linux_sandbox_harness as h
from src.cua.bounded_events_guards import (
    BoundedExecutionEnvelope,
    DriftConflictError,
    ReactiveGuardRegistry,
    StagedProposalManager,
    StagingError,
    tree_hash,
)

OK = {"ok": True}


def _env(fn, **kw):
    return BoundedExecutionEnvelope(fn, **kw)


def test_completion_and_predicate_hit():
    r = _env(lambda s: {"ok": True, "n": s["n"]}).run([{"n": 1}, {"n": 2}])
    assert r.completed and r.types() == ["completion"]
    r = _env(lambda s: {"ok": True, "n": s["n"]}, predicate=lambda o: o["n"] == 2).run(
        [{"n": 1}, {"n": 2}, {"n": 3}]
    )
    assert r.types() == ["predicate_hit"] and len(r.results) == 2 and not r.completed


def test_timeout_scope_stall_rejection():
    t = iter([0.0, 0.0, 10.0])
    r = _env(lambda s: OK, timeout_s=1.0, clock=lambda: next(t)).run([{}, {}])
    assert r.types() == ["timeout"]
    r = _env(lambda s: OK, allowed_scopes=["a"]).run([{"scope": "b"}])
    assert r.types() == ["scope_violation"]
    r = _env(lambda s: OK, stall_limit=2).run([{}, {}, {}])
    assert r.types() == ["stall"]
    assert _env(lambda s: {"ok": False}).run([{}]).types() == ["rejection"]

    def boom(s):
        raise RuntimeError("x")

    assert _env(boom).run([{}]).types() == ["rejection"]


@pytest.mark.parametrize(
    "exc",
    [h.ForbiddenCuaToolError, h.StaleScreenGenerationError, h.CaptchaChallengeRefusedError],
)
def test_fail_closed_reraised(exc):
    def boom(s):
        raise exc("closed")

    seen = []
    with pytest.raises(exc):
        _env(boom).run([{}])
    with pytest.raises(exc):
        h.execute_action_plan([{}], boom, event_hook=lambda *a: seen.append(a[0]))
    assert seen == ["rejection"]


def test_harness_default_unchanged_and_hook_completion():
    seen = []
    out = h.execute_action_plan([{}], lambda s: OK, event_hook=lambda *a: seen.append(a[0]))
    assert out["completed"] and seen == ["completion"]
    assert h.execute_action_plan([{}], lambda s: OK)["completed"]


def _tree(*children):
    return {"role": "frame", "name": "app", "children": list(children)}


def test_guards_stuck_dialog_escalation_sub_20ms():
    reg = ReactiveGuardRegistry.with_builtins(stuck_threshold=3, expected_dialogs=["Save"])
    reg.on_event("unexpected_dialog", lambda ev: "halt")
    wide = _tree(*[{"role": "button", "name": f"b{i}", "children": []} for i in range(200)])
    for _ in range(2):
        assert reg.tick(wide) == []
    hits = reg.tick(wide)
    assert [x.guard for x in hits] == ["stuck_screen"] and reg.last_tick_ms < 20
    dlg = _tree({"role": "dialog", "name": "Update now?", "children": []})
    hits = reg.tick(dlg)
    assert hits[0].guard == "unexpected_dialog" and hits[0].escalation == "halt"
    assert reg.last_tick_ms < 20
    assert reg.tick(_tree({"role": "dialog", "name": "Save", "children": []})) == []


def test_envelope_guard_triggered_halts():
    reg = ReactiveGuardRegistry.with_builtins()
    reg.on_event("unexpected_dialog", lambda ev: "halt")
    tree = _tree({"role": "alert", "name": "Boo", "children": []})
    r = _env(lambda s: {"ok": True, "tree": tree}, guards=reg).run([{}, {}])
    assert r.types() == ["guard_triggered"] and len(r.results) == 1


def test_staged_apply_drift_discard():
    applied = []
    m = StagedProposalManager(applied.append)
    snap = tree_hash({"a": 1})
    m.stage({"edit": 1}, snap, scopes=["doc"])
    assert applied == [] and m.pending
    m.trace.record("doc", "write")
    with pytest.raises(PermissionError):
        m.trace.record("other", "write")
    assert m.apply(snap) is None and applied == [{"edit": 1}] and not m.pending
    m.stage({"edit": 2}, snap)
    with pytest.raises(DriftConflictError):
        m.apply(tree_hash({"a": 2}))
    assert applied == [{"edit": 1}] and m.pending
    m.discard()
    assert applied == [{"edit": 1}] and not m.pending
    with pytest.raises(StagingError):
        m.apply(snap)


def test_forbidden_names_immutable():
    assert h.FORBIDDEN_TOOL_NAMES == frozenset({"run_shell", "js", "eval", "exec", "shell"})
    with pytest.raises(AttributeError):
        h.FORBIDDEN_TOOL_NAMES.add("x")  # type: ignore[attr-defined]
