"""HS-19d P2: admission, reservation pool, readiness dispatcher (fake /slots + fake transport)."""

from __future__ import annotations

import threading
import time

from src.dispatch import scheduler as ds
from src.dispatch.scheduler import Candidate, TransportError

URL = "http://w"


def st(i, typ="read", deps=()):
    return {"id": f"S{i}", "type": typ, "depends_on": list(deps)}


def reader(total=8, busy=0):
    box = {"v": (total, busy)}
    return (lambda url: box["v"]), box


def run(subs, transport, *, cands=None, slots=None, **kw):
    kw.setdefault("poll_s", 0.01)
    return ds.run_dispatch(
        subs,
        candidates=cands or (lambda s: [Candidate("r1", URL)]),
        transport=transport,
        slots_reader=slots or reader()[0],
        pool=kw.pop("pool", ds.SlotReservationPool()),
        **kw,
    )


def test_pool_try_reserve_release():
    p = ds.SlotReservationPool()
    t1 = p.try_reserve(URL, free=3, reserve=1)
    t2 = p.try_reserve(URL, free=3, reserve=1)
    assert t1 and t2 and p.try_reserve(URL, free=3, reserve=1) is None  # 3-1-2 == 0
    assert p.release(t1) and not p.release(t1) and not p.release(None)
    assert p.try_reserve(URL, free=3, reserve=1)


def test_pool_thread_safe_no_overgrant():
    p = ds.SlotReservationPool()
    got = []
    ts = [
        threading.Thread(target=lambda: got.append(p.try_reserve(URL, free=5, reserve=1)))
        for _ in range(20)
    ]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(1 for g in got if g) == 4


def test_admit_live_unavailable_and_in_process():
    p = ds.SlotReservationPool()
    a = ds.admit(URL, slots_reader=lambda u: (4, 1), pool=p)
    assert a.granted and a.free == 3 and a.source == "live_slots"
    u = ds.admit(URL, slots_reader=lambda u: None, pool=p)
    assert not u.granted and u.source == "unavailable"
    assert ds.admit("", slots_reader=lambda u: (4, 0), pool=p).source == "no_url"
    ds.admit(URL, slots_reader=lambda u: (4, 1), pool=p)  # 3-1-1 > 0 -> granted
    full = ds.admit(URL, slots_reader=lambda u: (4, 1), pool=p)  # 3-1-2 == 0
    assert not full.granted and full.reserved_in_process == 2 and full.source == "live_slots"
    boom = ds.admit(URL, slots_reader=lambda u: 1 / 0, pool=p)
    assert boom.source == "unavailable"


def test_capacity_now():
    p = ds.SlotReservationPool()
    assert ds.capacity_now({"a": URL}, slots_reader=lambda u: (8, 0), pool=p) == (4, "live_slots")
    assert ds.capacity_now({"a": URL, "b": URL}, slots_reader=lambda u: (3, 0), pool=p)[0] == 2
    assert ds.capacity_now({"a": URL}, slots_reader=lambda u: None, pool=p) == (None, "unavailable")


def test_readiness_no_wave_barrier():
    """S3 depends only on fast S1; it must start while slow S2 (same wave as S1) still runs."""
    started = {}
    gate = threading.Event()

    def tr(role, s, inp, cancel):
        started[s["id"]] = time.monotonic()
        if s["id"] == "S2":
            gate.wait(2)
        if s["id"] == "S3":
            gate.set()
        return s["id"]

    out = run([st(1), st(2), st(3, deps=["S1"])], tr)
    assert {r.status for r in out.results.values()} == {"done"} and gate.is_set()


def test_dependency_result_passed_downstream():
    seen = {}

    def tr(role, s, inp, cancel):
        seen[s["id"]] = inp
        return f"res-{s['id']}"

    out = run([st(1), st(2, deps=["S1"])], tr)
    assert "res-S1" in seen["S2"] and out.results["S2"].result == "res-S2"


def test_max_inflight_per_plan_and_plan_order():
    lock = threading.Lock()
    cur = [0]
    peak = [0]
    order = []

    def tr(role, s, inp, cancel):
        with lock:
            cur[0] += 1
            peak[0] = max(peak[0], cur[0])
            order.append(s["id"])
        time.sleep(0.03)
        with lock:
            cur[0] -= 1
        return "ok"

    out = run([st(i) for i in range(1, 8)], tr, max_inflight=2)
    assert peak[0] <= 2 and order[:2] == ["S1", "S2"] and len(out.counts()) == 1


def test_queue_waits_when_no_slot_then_runs():
    rd, box = reader(2, 1)  # free=1, reserve=1 -> not grantable

    def tr(role, s, inp, cancel):
        return "ok"

    def release_later():
        time.sleep(0.05)
        box["v"] = (4, 0)

    threading.Thread(target=release_later).start()
    out = run([st(1)], tr, slots=rd)
    assert (
        out.results["S1"].status == "done" and out.results["S1"].admission["source"] == "live_slots"
    )


def test_unavailable_capacity_fails_not_guesses():
    out = run([st(1)], lambda *a: "x", slots=lambda u: None)
    assert (
        out.results["S1"].status == "failed" and out.results["S1"].error == "capacity_unavailable"
    )


def test_saturation_skip_to_later_candidate():
    def slots(u):
        return (2, 1) if u == "http://a" else (8, 0)

    seen = []

    def tr(role, s, inp, cancel):
        seen.append(role)
        return "ok"

    run(
        [st(1)],
        tr,
        cands=lambda s: [Candidate("a", "http://a"), Candidate("b", "http://b")],
        slots=slots,
    )
    assert seen == ["b"]


def test_upstream_failure_skips_dependents_siblings_finish():
    def tr(role, s, inp, cancel):
        if s["id"] == "S1":
            raise ValueError("bad content")
        time.sleep(0.02)
        return "ok"

    out = run([st(1), st(2), st(3, deps=["S1"]), st(4, deps=["S3"])], tr)
    r = out.results
    assert r["S1"].status == "failed" and r["S2"].status == "done"
    assert r["S3"].status == "skipped" and r["S3"].error == "upstream_failed"
    assert r["S4"].status == "skipped" and r["S4"].error == "upstream_failed"


def test_transport_error_retries_once_on_next_candidate():
    calls = []

    def tr(role, s, inp, cancel):
        calls.append(role)
        if role == "r1":
            raise TransportError("conn reset")
        return "ok"

    out = run([st(1)], tr, cands=lambda s: [Candidate("r1", URL), Candidate("r2", URL)])
    r = out.results["S1"]
    assert (
        calls == ["r1", "r2"] and r.status == "done" and r.retried and r.roles_tried == ["r1", "r2"]
    )


def test_transport_error_only_one_retry():
    calls = []

    def tr(role, s, inp, cancel):
        calls.append(role)
        raise TransportError("x")

    out = run([st(1)], tr, cands=lambda s: [Candidate(f"r{i}", URL) for i in range(3)])
    assert len(calls) == 2 and out.results["S1"].status == "failed"


def test_content_failure_no_retry():
    calls = []

    def tr(role, s, inp, cancel):
        calls.append(role)
        raise RuntimeError("bad")

    out = run([st(1)], tr, cands=lambda s: [Candidate("r1", URL), Candidate("r2", URL)])
    assert calls == ["r1"] and out.results["S1"].status == "failed"


def test_deadline_skips_queued_cancels_running_partial():
    now = [0.0]

    def clock():
        return now[0]

    def tr(role, s, inp, cancel):
        now[0] = 100.0  # blows the budget while S1 runs
        cancel.wait(2)
        return "stopped" if cancel.is_set() else "ok"

    out = run(
        [st(1), st(2, deps=["S1"])], tr, deadline_s=50.0, aggregate_reserve_s=10.0, clock=clock
    )
    assert out.partial and out.reason == "deadline" and not out.cancelled
    assert out.results["S2"].status == "skipped" and out.results["S2"].error == "deadline"
    assert out.results["S1"].status == "done"  # worker was awaited (R2)


def test_client_cancel_awaits_all_threads():
    cancel = threading.Event()
    finished = []

    def tr(role, s, inp, c):
        cancel.set()
        c.wait(2)
        time.sleep(0.05)
        finished.append(s["id"])
        return "x"

    out = run([st(1), st(2), st(3, deps=["S1"])], tr, cancel_event=cancel)
    assert out.cancelled and out.partial and "S1" in finished  # joined before return
    assert out.results["S3"].status == "skipped" and out.results["S3"].error == "cancelled"
    assert not any(t.name.startswith("dispatch-") for t in threading.enumerate())


def test_reservations_released_after_run():
    p = ds.SlotReservationPool()
    run([st(1), st(2)], lambda *a: "ok", pool=p)
    assert p.reserved(URL) == 0
    run([st(1)], lambda *a: 1 / 0, pool=p)
    assert p.reserved(URL) == 0


def test_two_plans_share_pool_cannot_overspend():
    p = ds.SlotReservationPool()
    peak = [0]
    cur = [0]
    lock = threading.Lock()

    def tr(role, s, inp, cancel):
        with lock:
            cur[0] += 1
            peak[0] = max(peak[0], cur[0])
        time.sleep(0.05)
        with lock:
            cur[0] -= 1
        return "ok"

    def slots(u):
        return (3, 0)  # free=3, reserve=1 -> 2 grantable across both plans

    ts = [
        threading.Thread(target=lambda: run([st(i) for i in range(1, 5)], tr, slots=slots, pool=p))
        for _ in range(2)
    ]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak[0] <= 2
