"""A4-18: per-ticket state is fully cleaned after release/abandon; cancel_check failure is logged."""

import logging

from src.scheduling.kv_pool_admission import SharedKVPoolAdmission

URL = "http://127.0.0.1:8099"
POOL = 196_000


def _pool():
    return SharedKVPoolAdmission(occupancy=lambda u: None)


def _empty(pool):
    return all(v == 0 for v in pool._ticket_state_sizes().values())


def test_state_empty_after_acquire_release():
    pool = _pool()
    t = pool.acquire(URL, 1000, POOL, timeout_s=0)
    assert t is not None
    pool.release(URL, t)
    assert _empty(pool)


def test_state_empty_after_abandoned_acquire():
    pool = _pool()
    first = pool.acquire(URL, 40_000, POOL, timeout_s=0)
    assert first is not None
    assert pool.acquire(URL, 40_000, POOL, timeout_s=0.05, poll_s=0.01) is None
    pool.release(URL, first)
    assert _empty(pool)


def test_cancel_check_failure_logged_once(caplog):
    pool = _pool()
    first = pool.acquire(URL, 40_000, POOL, timeout_s=0)
    calls = []

    def bad():
        calls.append(1)
        raise RuntimeError("boom")

    with caplog.at_level(logging.WARNING):
        assert pool.acquire(URL, 40_000, POOL, timeout_s=0.1, poll_s=0.01,
                            cancel_check=bad) is None
    assert len(calls) > 1
    assert sum("cancel_check raised" in r.message for r in caplog.records) == 1
    pool.release(URL, first)
