"""TD-1d.2b: GPU islands use a shared lock (e194e9f8d, EIR@981fd8b8f); CPU stays exclusive."""

import fcntl
import threading
import time

import pytest

from src.runtime import inference_lock as il


@pytest.fixture
def locks(tmp_path, monkeypatch):
    monkeypatch.setattr(il, "_gpu_island_for_role", lambda r: "ROCm0" if r == "gpu" else None)
    monkeypatch.setattr(il, "_gpu_island_lock_path", lambda d: tmp_path / "gpu.lock")
    monkeypatch.setattr(il, "_lock_path", lambda r: tmp_path / "heavy.lock")
    monkeypatch.setattr(il, "_is_heavy_role", lambda r: True)
    modes = []
    real = il._acquire_lock_with_timeout

    def spy(fd, lock_type, **kw):
        modes.append(lock_type)
        return real(fd, lock_type, **kw)

    monkeypatch.setattr(il, "_acquire_lock_with_timeout", spy)
    return modes


def _run(role, n, hold=0.3):
    active, peak, mu = [0], [0], threading.Lock()

    def work():
        with il.inference_lock(role, max_hold_s=0):
            with mu:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(hold)
            with mu:
                active[0] -= 1

    ts = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return peak[0]


def test_gpu_role_runs_concurrently_with_lock_sh(locks):
    assert _run("gpu", 4) == 4
    assert set(locks) == {fcntl.LOCK_SH}


def test_cpu_role_is_mutually_exclusive_with_lock_ex(locks):
    assert _run("cpu", 3, hold=0.1) == 1
    assert set(locks) == {fcntl.LOCK_EX}
