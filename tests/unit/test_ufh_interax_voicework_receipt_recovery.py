from src.cua.interax_work_facade import (
    InteraxWorkFacade,
    TaskHandle,
    run_fault_stress,
)

STEPS = [("a", "one"), ("b", "two"), ("c", "three")]


def _run(h):
    while not h.done:
        h.step()


def test_idempotent_duplicate_message_id():
    f = InteraxWorkFacade()
    h = f.submit("m1", "t", STEPS)
    _run(h)
    r = f.submit("m1", "t", STEPS)
    assert isinstance(r, dict) and r["status"] == "completed"
    assert f.executions == 3


def test_artifact_hash_diff_and_monotonic_revision():
    f = InteraxWorkFacade()
    s0 = f.snapshot()
    h = f.submit("m1", "t", STEPS)
    revs = []
    while not h.done:
        h.step()
        revs.append(f.snapshot().revision)
    assert revs == sorted(set(revs))
    d = s0.diff(f.snapshot())
    assert d["added"] == ["a", "b", "c"] and not d["changed"]
    h2 = f.redirect("t", "m2", [("a", "new")])
    h2.step()
    assert s0.diff(f.snapshot())["added"] == ["a", "b", "c"]
    assert f.snapshot().artifacts["a"] != s0.artifacts.get("a")


def test_snapshot_detached_immutable():
    f = InteraxWorkFacade()
    s = f.snapshot()
    try:
        s.artifacts["x"] = "y"  # type: ignore[index]
        raise AssertionError("mutable")
    except TypeError:
        pass


def test_zero_late_write_redirect_cancel_close():
    for action in ("redirect", "cancel", "close"):
        f = InteraxWorkFacade()
        h = f.submit("m1", "t", STEPS)
        h.step()
        rev = f.snapshot().revision
        if action == "redirect":
            f.redirect("t", "m2", [("z", "z")])
        elif action == "cancel":
            f.cancel("t")
        else:
            f.close()
        assert h.step() is False and h.step() is False
        assert f.snapshot().revision == rev and f.late_writes == 0
        assert "c" not in f.snapshot().artifacts


def test_conjugacy_checkpoint_recovery_across_restart(tmp_path):
    db = str(tmp_path / "r.db")
    f = InteraxWorkFacade(db, "s")
    h = f.submit("m1", "t", STEPS)
    h.step()
    h.step()
    blob = f.checkpoint()
    f.db.close()
    f2 = InteraxWorkFacade.restore(blob, db, "s")
    h2 = f2.resume("m1", "t", STEPS)
    assert isinstance(h2, TaskHandle)
    _run(h2)
    assert f2.executions == 1  # only the missing step ran
    assert f2.receipt("m1")["status"] == "completed"
    assert f2.snapshot().revision == 3


def test_stress_1000_trials_all_pass(tmp_path):
    r = run_fault_stress(1000)
    assert r["trials"] >= 1000 and r["passed"] == r["trials"], r["failed"]
