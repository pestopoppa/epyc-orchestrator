"""Fail-closed tests for the CoW feasibility prototype."""

import errno
import subprocess

import pytest

from src.repl_environment import cow_fork


def test_refuses_without_mutating_base(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    target = base / "file"
    target.write_text("original")
    status = cow_fork.CowStatus(False, "userns", errno.EPERM, "blocked")
    monkeypatch.setattr(cow_fork, "probe_cow_fork", lambda: status)
    with pytest.raises(cow_fork.CowForkUnavailable) as exc:
        with cow_fork.CowFork(base):
            target.write_text("unsafe")
    assert exc.value.status == status
    assert target.read_text() == "original"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base"]


def test_userns_policy_error_is_structured(monkeypatch):
    monkeypatch.setattr(cow_fork.shutil, "which", lambda _: "/usr/bin/unshare")
    monkeypatch.setattr(
        cow_fork.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "Operation not permitted"),
    )
    status = cow_fork.probe_cow_fork()
    assert not status.available and status.stage == "userns" and status.errno == errno.EPERM


def test_successful_userns_still_refuses_unverified_containment(monkeypatch):
    monkeypatch.setattr(cow_fork.shutil, "which", lambda _: "/usr/bin/unshare")
    monkeypatch.setattr(
        cow_fork.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", "")
    )
    status = cow_fork.probe_cow_fork()
    assert not status.available and status.stage == "containment"


def test_memfd_failure_is_structured(monkeypatch):
    def fail(*args):
        raise OSError(errno.ENOSYS, "unavailable")

    monkeypatch.setattr(cow_fork.os, "memfd_create", fail)
    status = cow_fork.probe_cow_fork()
    assert not status.available and status.stage == "memfd" and status.errno == errno.ENOSYS
