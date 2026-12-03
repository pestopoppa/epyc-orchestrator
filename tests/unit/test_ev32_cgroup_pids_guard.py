"""EV-32: cgroup v2 pids.max guard with RLIMIT_NPROC fallback."""

from __future__ import annotations

import os
from pathlib import Path
import resource
import sys

import pytest

from src.runtime import cgroup_pids_guard as g
from src.runtime.cgroup_pids_guard import (
    BACKEND_CGROUP,
    BACKEND_RLIMIT,
    CgroupPidsGuard,
    CgroupPidsGuardError,
    PidsLimitSpec,
)


def _fake_cgroup(tmp_path: Path, controllers: str = "cpuset cpu memory pids", subtree: str = "") -> tuple[Path, Path]:
    root = tmp_path / "cg"
    root.mkdir()
    (root / "cgroup.controllers").write_text(controllers + "\n")
    parent = root / "delegated"
    parent.mkdir()
    (parent / "cgroup.controllers").write_text(controllers + "\n")
    (parent / "cgroup.subtree_control").write_text(subtree + "\n")
    return root, parent


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("v", [1, 64, g.PIDS_MAX_CEILING])
def test_pids_max_valid(v):
    assert g.validate_pids_max(v) == v


@pytest.mark.parametrize("v", [0, -1, g.PIDS_MAX_CEILING + 1, True, "64", 1.5, None])
def test_pids_max_invalid(v):
    with pytest.raises(CgroupPidsGuardError) as ei:
        g.validate_pids_max(v)
    assert ei.value.code == "BAD_PIDS_MAX"


def test_parse_cpuset():
    assert g.parse_cpuset("112-119") == tuple(range(112, 120))
    assert g.parse_cpuset("1,3-4,3") == (1, 3, 4)
    assert g.parse_cpuset(" 7 ") == (7,)


@pytest.mark.parametrize("bad", ["", "a", "1-", "-1", "5-3", "1,,2", "1 2"])
def test_parse_cpuset_invalid(bad):
    with pytest.raises(CgroupPidsGuardError) as ei:
        g.parse_cpuset(bad)
    assert ei.value.code == "BAD_CPUSET"


def test_parse_memory_max():
    assert g.parse_memory_max(None) is None
    assert g.parse_memory_max(4096) == 4096
    assert g.parse_memory_max("2G") == 2 << 30
    assert g.parse_memory_max("512m") == 512 << 20
    for bad in (0, -5, "x", "1P", True, "0K"):
        with pytest.raises(CgroupPidsGuardError):
            g.parse_memory_max(bad)


def test_spec_defaults_and_writes():
    s = PidsLimitSpec()
    assert s.pids_max == g.DEFAULT_PIDS_MAX and s.cpuset_cpus == "112-119"
    assert s.required_controllers() == ("pids", "cpuset")
    assert s.cgroup_writes() == [("pids.max", "64"), ("cpuset.cpus", "112-119")]
    s2 = PidsLimitSpec(pids_max=8, cpuset_cpus=None, memory_max="1M")
    assert s2.required_controllers() == ("pids", "memory")
    assert s2.cgroup_writes() == [("pids.max", "8"), ("memory.max", str(1 << 20))]


def test_spec_rejects_bad_fields():
    with pytest.raises(CgroupPidsGuardError):
        PidsLimitSpec(pids_max=0)
    with pytest.raises(CgroupPidsGuardError):
        PidsLimitSpec(cpuset_cpus="9-1")
    with pytest.raises(CgroupPidsGuardError):
        PidsLimitSpec(memory_max="huge")


def test_thread_env_caps_blas_pool():
    env = PidsLimitSpec().thread_env()
    assert env["OPENBLAS_NUM_THREADS"] == "8" and env["OMP_NUM_THREADS"] == "8"
    assert PidsLimitSpec(pids_max=3).thread_env()["MKL_NUM_THREADS"] == "3"
    assert PidsLimitSpec(cpuset_cpus=None).thread_env()["NUMEXPR_NUM_THREADS"] == "1"


# ---------------------------------------------------------------- planning


def test_plan_unset_parent_falls_back(tmp_path):
    root, _ = _fake_cgroup(tmp_path)
    plan = g.plan_guard(env={}, cgroup_root=root)
    assert plan.backend == BACKEND_RLIMIT and not plan.uses_cgroup
    assert g.CGROUP_PARENT_ENV in plan.reason


def test_plan_no_cgroup2_falls_back(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    plan = g.plan_guard(env={g.CGROUP_PARENT_ENV: str(parent)}, cgroup_root=tmp_path / "nope")
    assert plan.backend == BACKEND_RLIMIT and "not mounted" in plan.reason


def test_plan_uses_env_parent(tmp_path):
    root, parent = _fake_cgroup(tmp_path)
    plan = g.plan_guard(env={g.CGROUP_PARENT_ENV: str(parent)}, cgroup_root=root)
    assert plan.backend == BACKEND_CGROUP and plan.parent == parent


def test_plan_explicit_parent_overrides_env(tmp_path):
    root, parent = _fake_cgroup(tmp_path)
    plan = g.plan_guard(parent=parent, env={g.CGROUP_PARENT_ENV: "/nonexistent"}, cgroup_root=root)
    assert plan.uses_cgroup


def test_plan_missing_parent(tmp_path):
    root, _ = _fake_cgroup(tmp_path)
    plan = g.plan_guard(parent=tmp_path / "missing", cgroup_root=root)
    assert plan.backend == BACKEND_RLIMIT and "missing" in plan.reason


def test_plan_parent_not_cgroup_dir(tmp_path):
    root, _ = _fake_cgroup(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    plan = g.plan_guard(parent=plain, cgroup_root=root)
    assert plan.backend == BACKEND_RLIMIT and "not a cgroup v2" in plan.reason


def test_plan_missing_pids_controller(tmp_path):
    root, parent = _fake_cgroup(tmp_path, controllers="cpuset memory")
    plan = g.plan_guard(parent=parent, cgroup_root=root)
    assert plan.backend == BACKEND_RLIMIT
    assert plan.missing_controllers == ("pids",)


def test_plan_missing_cpuset_only_when_requested(tmp_path):
    root, parent = _fake_cgroup(tmp_path, controllers="pids")
    assert g.plan_guard(PidsLimitSpec(), parent=parent, cgroup_root=root).missing_controllers == ("cpuset",)
    assert g.plan_guard(PidsLimitSpec(cpuset_cpus=None), parent=parent, cgroup_root=root).uses_cgroup


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses DAC")
def test_plan_unwritable_parent(tmp_path):
    root, parent = _fake_cgroup(tmp_path)
    parent.chmod(0o555)
    try:
        plan = g.plan_guard(parent=parent, cgroup_root=root)
    finally:
        parent.chmod(0o755)
    assert plan.backend == BACKEND_RLIMIT and "not writable" in plan.reason


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses DAC")
def test_plan_subtree_control_not_writable(tmp_path):
    root, parent = _fake_cgroup(tmp_path, subtree="")
    (parent / "cgroup.subtree_control").chmod(0o444)
    plan = g.plan_guard(parent=parent, cgroup_root=root)
    assert plan.backend == BACKEND_RLIMIT and "subtree_control" in plan.reason


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses DAC")
def test_plan_subtree_readonly_but_already_enabled(tmp_path):
    root, parent = _fake_cgroup(tmp_path, subtree="cpuset pids")
    (parent / "cgroup.subtree_control").chmod(0o444)
    assert g.plan_guard(parent=parent, cgroup_root=root).uses_cgroup


# ---------------------------------------------------------------- cgroup lifecycle (fake fs)


def test_guard_create_writes_limits_and_enables_controllers(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    guard = CgroupPidsGuard(parent, PidsLimitSpec(pids_max=16, memory_max="1G"), name="run1")
    path = guard.create()
    assert path == parent / "run1"
    assert (path / "pids.max").read_text() == "16"
    assert (path / "cpuset.cpus").read_text() == "112-119"
    assert (path / "memory.max").read_text() == str(1 << 30)
    assert (parent / "cgroup.subtree_control").read_text() == "+pids +cpuset +memory"
    guard.destroy()
    assert not path.exists() and not guard.created


def test_guard_skips_enabling_already_enabled(tmp_path):
    _, parent = _fake_cgroup(tmp_path, subtree="pids cpuset")
    with CgroupPidsGuard(parent, PidsLimitSpec(), name="r"):
        pass
    assert (parent / "cgroup.subtree_control").read_text().strip() == "pids cpuset"


def test_guard_existing_dir_raises(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    (parent / "dup").mkdir()
    with pytest.raises(CgroupPidsGuardError) as ei:
        CgroupPidsGuard(parent, PidsLimitSpec(), name="dup").create()
    assert ei.value.code == "CGROUP_EXISTS"
    assert (parent / "dup").exists()  # not ours -> untouched


@pytest.mark.parametrize("bad", ["..", ".", "a/b", "", "x" * 65, "sp ace"])
def test_guard_rejects_bad_names(tmp_path, bad):
    with pytest.raises(CgroupPidsGuardError) as ei:
        CgroupPidsGuard(tmp_path, PidsLimitSpec(), name=bad)
    assert ei.value.code == "BAD_NAME"


def test_guard_default_name_unique(tmp_path):
    a = CgroupPidsGuard(tmp_path, PidsLimitSpec())
    b = CgroupPidsGuard(tmp_path, PidsLimitSpec())
    assert a.path != b.path and a.path.name.startswith("ev32-")


def test_guard_verify_failure_tears_down(tmp_path, monkeypatch):
    _, parent = _fake_cgroup(tmp_path)
    guard = CgroupPidsGuard(parent, PidsLimitSpec(), name="v")

    def bad_verify(self):
        raise CgroupPidsGuardError("CGROUP_VERIFY_FAILED", "x")

    monkeypatch.setattr(CgroupPidsGuard, "verify", bad_verify)
    with pytest.raises(CgroupPidsGuardError):
        guard.create()
    assert not (parent / "v").exists()


def test_verify_detects_mismatch_and_normalized_cpuset(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    guard = CgroupPidsGuard(parent, PidsLimitSpec(cpuset_cpus="112,113-119"), name="m")
    guard.create()
    (guard.path / "cpuset.cpus").write_text("112-119\n")  # kernel normalizes
    guard.verify()
    (guard.path / "pids.max").write_text("max\n")
    with pytest.raises(CgroupPidsGuardError) as ei:
        guard.verify()
    assert ei.value.code == "CGROUP_VERIFY_FAILED"
    guard.destroy()


def test_attach_kill_and_counters(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    guard = CgroupPidsGuard(parent, PidsLimitSpec(), name="k")
    guard.create()
    guard.attach(1234)
    assert (guard.path / "cgroup.procs").read_text() == "1234"
    assert guard.pids_current() is None and guard.pids_events_max() == 0
    (guard.path / "pids.current").write_text("5\n")
    (guard.path / "pids.events").write_text("max 3\n")
    assert guard.pids_current() == 5 and guard.pids_events_max() == 3
    (guard.path / "cgroup.kill").write_text("")
    guard.kill()
    assert (guard.path / "cgroup.kill").read_text() == "1"
    guard.destroy()
    assert not guard.path.exists()


def test_destroy_idempotent_and_noop_when_not_created(tmp_path):
    guard = CgroupPidsGuard(tmp_path, PidsLimitSpec(), name="n")
    guard.destroy()
    guard.kill()
    assert not guard.path.exists()


def test_preexec_fails_closed_without_procs_file(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    with CgroupPidsGuard(parent, PidsLimitSpec(), name="q") as guard:
        with pytest.raises(FileNotFoundError):
            guard.preexec()()
        assert not (guard.path / "cgroup.procs").exists()


def test_preexec_writes_zero(tmp_path):
    _, parent = _fake_cgroup(tmp_path)
    with CgroupPidsGuard(parent, PidsLimitSpec(), name="p") as guard:
        (guard.path / "cgroup.procs").write_text("")  # kernel-provided on real cgroupfs
        guard.preexec()()
        assert (guard.path / "cgroup.procs").read_text() == "0"


# ---------------------------------------------------------------- rlimit fallback


def test_compute_rlimit_nproc():
    inf = resource.RLIM_INFINITY
    assert g.compute_rlimit_nproc(10, 100, inf) == 110
    assert g.compute_rlimit_nproc(10, 100, 50) == 50
    assert g.compute_rlimit_nproc(10, -3, inf) == 10
    with pytest.raises(CgroupPidsGuardError):
        g.compute_rlimit_nproc(0, 1, inf)


def test_count_user_tasks_fake_proc(tmp_path):
    for pid, uid, threads in [("1", 0, 1), ("20", 1000, 4), ("21", 1000, 2), ("22", 1001, 9)]:
        d = tmp_path / pid
        d.mkdir()
        (d / "status").write_text(f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nThreads:\t{threads}\n")
    (tmp_path / "self").mkdir()
    (tmp_path / "99").mkdir()  # vanished process: no status
    assert g.count_user_tasks(1000, proc=tmp_path) == 6
    assert g.count_user_tasks(0, proc=tmp_path) == 1
    assert g.count_user_tasks(5, proc=tmp_path / "missing") == 0


def test_count_user_tasks_live_includes_self():
    assert g.count_user_tasks() >= 1


def test_rlimit_preexec_applies_in_child():
    out = g.run_bounded(
        [sys.executable, "-c", "import resource;print(resource.getrlimit(resource.RLIMIT_NPROC)[0])"],
        plan=g.GuardPlan(BACKEND_RLIMIT, PidsLimitSpec(pids_max=50), "test"),
        task_counter=lambda: 1000,
        timeout=30,
    )
    assert out.backend == BACKEND_RLIMIT and out.returncode == 0
    _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    expected = 1050 if hard == resource.RLIM_INFINITY else min(1050, hard)
    assert int(out.stdout.strip()) == expected == out.limit


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores RLIMIT_NPROC")
def test_rlimit_fallback_actually_bounds_threads():
    code = (
        "import threading,time\n"
        "n=0\n"
        "try:\n"
        "    for _ in range(200):\n"
        "        threading.Thread(target=time.sleep,args=(2,),daemon=True).start(); n+=1\n"
        "except RuntimeError:\n"
        "    print('DENIED',n)\n"
        "else:\n"
        "    print('OK',n)\n"
    )
    res = g.run_bounded(
        [sys.executable, "-c", code],
        plan=g.GuardPlan(BACKEND_RLIMIT, PidsLimitSpec(pids_max=4, cpuset_cpus=None), "test"),
        timeout=60,
    )
    assert res.stdout.startswith("DENIED"), (res.stdout, res.stderr)
    assert int(res.stdout.split()[1]) < 200


def test_run_bounded_sets_thread_env_without_overriding(tmp_path):
    code = "import os;print(os.environ['OPENBLAS_NUM_THREADS'],os.environ['OMP_NUM_THREADS'])"
    res = g.run_bounded(
        [sys.executable, "-c", code],
        plan=g.GuardPlan(BACKEND_RLIMIT, PidsLimitSpec(), "t"),
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        task_counter=lambda: 10_000,
        timeout=30,
    )
    assert res.stdout.split() == ["8", "2"]


def test_run_bounded_timeout():
    res = g.run_bounded(
        [sys.executable, "-c", "import time;time.sleep(30)"],
        plan=g.GuardPlan(BACKEND_RLIMIT, PidsLimitSpec(), "t"),
        task_counter=lambda: 10_000,
        timeout=0.5,
    )
    assert res.timed_out and res.returncode == -9


# ---------------------------------------------------------------- cgroup wrapper (fake fs)


def test_run_bounded_cgroup_backend_fake(tmp_path, monkeypatch):
    root, parent = _fake_cgroup(tmp_path)
    plan = g.plan_guard(PidsLimitSpec(pids_max=12), parent=parent, cgroup_root=root)
    assert plan.uses_cgroup
    seen: list[Path] = []
    real_create = CgroupPidsGuard.create

    def spy_create(self):
        p = real_create(self)
        (p / "pids.events").write_text("max 2\n")
        (p / "cgroup.procs").write_text("")
        seen.append(p)
        return p

    monkeypatch.setattr(CgroupPidsGuard, "create", spy_create)
    res = g.run_bounded([sys.executable, "-c", "print('hi')"], plan=plan, timeout=30)
    assert res.backend == BACKEND_CGROUP and res.returncode == 0 and res.stdout.strip() == "hi"
    assert res.limit == 12 and res.pids_denials == 2
    assert seen and not seen[0].exists()  # torn down


def test_run_bounded_default_plan_from_env(monkeypatch):
    monkeypatch.delenv(g.CGROUP_PARENT_ENV, raising=False)
    res = g.run_bounded([sys.executable, "-c", "print(1)"], PidsLimitSpec(), task_counter=lambda: 10_000, timeout=30)
    assert res.backend == BACKEND_RLIMIT and g.CGROUP_PARENT_ENV in res.reason
