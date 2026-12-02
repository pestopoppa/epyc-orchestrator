"""B2-13/B2-06: drain pollers driven purely via injected http_get/clock/sleep."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower as et  # noqa: E402


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def _slots_get(active_seq):
    """http_get returning /slots with the next `active` count per call."""
    calls: list[tuple[str, dict]] = []
    seq = list(active_seq)

    def get(url, **kw):
        calls.append((url, kw))
        a = seq.pop(0) if len(seq) > 1 else seq[0]
        return _Resp([{"is_processing": bool(a)}])

    get.calls = calls  # type: ignore[attr-defined]
    return get


def _live_get(active_unresolved_seq, batch_id="b1"):
    calls: list[str] = []
    seq = list(active_unresolved_seq)

    def get(url, **kw):
        calls.append(url)
        a = seq.pop(0) if len(seq) > 1 else seq[0]
        return _Resp({"event_sequence": 1, "batches": {batch_id: {"active_unresolved": a}}})

    get.calls = calls  # type: ignore[attr-defined]
    return get


def test_backend_drain_immediate():
    c = _Clock()
    get = _slots_get([0])
    r = et._wait_for_eval_backend_drain(
        timeout_s=10,
        stable_s=0,
        urls=["http://x:1"],
        http_get=get,
        clock=c,
        sleep=c.sleep,
    )
    assert r["success"] and r["reason"] == "stable_idle"
    assert c.sleeps == []


def test_backend_drain_timeout_multi_poll():
    c = _Clock()
    get = _slots_get([1])
    r = et._wait_for_eval_backend_drain(
        timeout_s=2,
        stable_s=0,
        poll_interval_s=0.5,
        urls=["http://x:1"],
        http_get=get,
        clock=c,
        sleep=c.sleep,
    )
    assert not r["success"] and r["reason"] == "backend_drain_timeout"
    assert r["polls"] >= 4 and len(c.sleeps) >= 3


def test_api_lifecycle_immediate_and_timeout():
    c = _Clock()
    ok = et._wait_for_eval_api_lifecycle_drain(
        api_url="http://a",
        batch_id="b1",
        timeout_s=5,
        stable_s=0,
        http_get=_live_get([0]),
        clock=c,
        sleep=c.sleep,
    )
    assert ok["success"] and ok["reason"] == "stable_api_lifecycle_idle"
    c2 = _Clock()
    bad = et._wait_for_eval_api_lifecycle_drain(
        api_url="http://a",
        batch_id="b1",
        timeout_s=2,
        stable_s=0,
        poll_interval_s=0.5,
        http_get=_live_get([3]),
        clock=c2,
        sleep=c2.sleep,
    )
    assert not bad["success"] and bad["reason"] == "api_lifecycle_drain_timeout"
    assert bad["polls"] >= 4


def test_api_lifecycle_drains_after_several_polls():
    c = _Clock()
    get = _live_get([2, 1, 0])
    r = et._wait_for_eval_api_lifecycle_drain(
        api_url="http://a",
        batch_id="b1",
        timeout_s=10,
        stable_s=0,
        http_get=get,
        clock=c,
        sleep=c.sleep,
    )
    assert r["success"] and len(get.calls) == 3 and len(c.sleeps) == 2


def test_quiescence_threads_seams_to_both_helpers(monkeypatch):
    monkeypatch.setattr(et, "_configured_eval_backend_urls", lambda: ["http://m:9"])
    c = _Clock()
    calls: list[str] = []

    def get(url, **kw):
        calls.append(url)
        if url.endswith("/dashboard/api/live_activity"):
            return _Resp({"event_sequence": 1, "batches": {"b1": {"active_unresolved": 0}}})
        return _Resp([{"is_processing": False}])

    # stable window of 0 so the injected clock alone drives completion
    monkeypatch.setattr(et, "_eval_backend_drain_stable_s", lambda: 0.0)
    r = et._wait_for_eval_quiescence(
        api_url="http://a",
        batch_id="b1",
        timeout_s=10,
        http_get=get,
        clock=c,
        sleep=c.sleep,
    )
    assert r["success"] and r["reason"] == "stable_api_and_backend_idle"
    assert any(u.endswith("/live_activity") for u in calls)
    assert any(u.endswith("/slots") for u in calls)


def test_quiescence_timeout_with_injected_clock(monkeypatch):
    monkeypatch.setattr(et, "_eval_backend_drain_stable_s", lambda: 0.0)
    c = _Clock()
    r = et._wait_for_eval_quiescence(
        api_url="http://a",
        batch_id="b1",
        timeout_s=1,
        http_get=_live_get([5]),
        clock=c,
        sleep=c.sleep,
    )
    assert not r["success"] and r["reason"] == "api_lifecycle_drain_timeout"


def test_shared_keepalive_client_used_when_unpatched(monkeypatch):
    opened: list[int] = []
    gets: list[str] = []

    class _FakeClient:
        def __init__(self, *a, **kw):
            opened.append(1)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, **kw):
            gets.append(url)
            if url.endswith("/slots"):
                return _Resp([{"is_processing": False}])
            return _Resp({"event_sequence": 1, "batches": {"b1": {"active_unresolved": 0}}})

    assert httpx.get is et._ORIG_HTTPX_GET
    monkeypatch.setattr(et.httpx, "Client", _FakeClient)
    monkeypatch.setattr(et, "_configured_eval_backend_urls", lambda: ["http://m:1", "http://m:2"])
    monkeypatch.setattr(et, "_eval_backend_drain_stable_s", lambda: 0.0)
    c = _Clock()
    r = et._wait_for_eval_quiescence(
        api_url="http://a", batch_id="b1", timeout_s=10, clock=c, sleep=c.sleep
    )
    assert r["success"]
    assert opened == [1]  # ONE client for lifecycle + both backends
    assert len(gets) >= 3
