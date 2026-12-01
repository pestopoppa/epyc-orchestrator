"""A2-19: env-flag registry agrees with the launcher; A2-17: one /proc/locks read."""

import re
from pathlib import Path

from src.runtime import cpu_region_lock as crl
from src.runtime_env_flags import ENV_FLAGS, env_flag, flag_report

ROOT = Path(__file__).resolve().parents[2]


def test_registry_prod_defaults_match_launcher():
    stack = (ROOT / "scripts/server/orchestrator_stack.py").read_text()
    launched = dict(re.findall(r'env\.setdefault\("(ORCHESTRATOR_[A-Z0-9_]+)", "(\d+)"\)', stack))
    for name, flag in ENV_FLAGS.items():
        if flag.prod_default is None:
            assert name not in launched or launched[name] != "1", name
        else:
            assert launched.get(name) == ("1" if flag.prod_default else "0"), name


def test_env_flag_default_and_override(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_REVERSE_MIGRATION", raising=False)
    assert env_flag("ORCHESTRATOR_REVERSE_MIGRATION") is False
    monkeypatch.setenv("ORCHESTRATOR_REVERSE_MIGRATION", "yes")
    assert env_flag("ORCHESTRATOR_REVERSE_MIGRATION") is True
    assert {r["name"] for r in flag_report()} == set(ENV_FLAGS)


def test_no_inline_truthy_sets_in_scope():
    pat = re.compile(r'in \{\s*"1",\s*"true"')
    for sub in ("src/backends", "src/llm_primitives", "src/graph"):
        for f in (ROOT / sub).rglob("*.py"):
            assert not pat.search(f.read_text()), f


def test_one_proc_locks_read_per_snapshot(tmp_path, monkeypatch):
    lock = tmp_path / "a.lock"
    lock.write_text("x")
    ino = lock.stat().st_ino
    proc = tmp_path / "locks"
    proc.write_text(f"1: FLOCK ADVISORY WRITE 4242 08:01:{ino} 0 EOF\n")
    reads = []
    real_open = open

    def fake_open(path, *a, **k):
        if path == "/proc/locks":
            reads.append(path)
            return real_open(proc, *a, **k)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    snap = crl.read_lock_owner_snapshot()
    assert crl._current_lock_owner_pids(lock, snap) == ["4242"]
    assert crl._current_lock_owner_pids(lock, snap) == ["4242"]
    assert len(reads) == 1
    assert crl._current_lock_owner_pids(lock) == ["4242"]  # no snapshot -> own scan
    assert len(reads) == 2
