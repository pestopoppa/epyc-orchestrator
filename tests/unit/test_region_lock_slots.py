"""Static slot partitioning, port bands, --pin and worktree exec/mutate exclusion for region-lock."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from src.runtime import region_lock_cli as cli
from src.runtime.partition_slots import (
    STATIC_SLOTS,
    WorktreeLockTimeout,
    find_free_port,
    get_slot,
    worktree_lock,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHILD_ENV_DUMP = "import os,json;print(json.dumps(dict(os.environ)))"


def _env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("ORCHESTRATOR_PATHS_TMP_DIR", "FILLER_SMOKE", "FILLER_DRYRUN"):
        env.pop(k, None)
    env["ORCHESTRATOR_TMP_DIR"] = str(tmp_path)
    return env


def _rl(tmp_path: Path, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "src.runtime.region_lock_cli", *args],
        cwd=REPO_ROOT, env=_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _hold(tmp_path: Path, slot: str, marker: str, secs: int = 6) -> subprocess.Popen:
    p = _rl(tmp_path, "run", "--no-preflight", "--slot", slot, "--timeout-s", "3", "--",
            "bash", "-c", f"touch {tmp_path / marker}; sleep {secs}")
    return p


def _wait_for(path: Path, secs: float = 10) -> None:
    end = time.time() + secs
    while time.time() < end and not path.exists():
        time.sleep(0.05)
    assert path.exists()


def _cpus(spec: str) -> set[int]:
    out: set[int] = set()
    for tok in spec.split(","):
        a, _, b = tok.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def test_all_six_slots_resolve() -> None:
    assert sorted(STATIC_SLOTS) == sorted(
        ["mi210-run", "node0-build", "node1-24t", "nodes23-48t", "fullbox-96t", "orch-light"])
    for name in STATIC_SLOTS:
        s = get_slot(name)
        assert s.name == name and s.env["EPYC_SLOT"] == name
        assert s.port_min <= s.port_max
    with pytest.raises(ValueError):
        get_slot("nope")
    with pytest.raises(Exception):
        STATIC_SLOTS["mi210-run"].cpu_list = "1"  # type: ignore[misc]


def test_hip_visibility_by_slot() -> None:
    assert get_slot("mi210-run").env["HIP_VISIBLE_DEVICES"] == "0"
    for name in STATIC_SLOTS:
        if name != "mi210-run":
            assert get_slot(name).env["HIP_VISIBLE_DEVICES"] == "-1"


def test_four_disjoint_slots_held_simultaneously(tmp_path: Path) -> None:
    names = ["mi210-run", "node0-build", "node1-24t", "nodes23-48t"]
    sets = [_cpus(get_slot(n).cpu_list) for n in names]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not sets[i] & sets[j]
    procs = [_hold(tmp_path, n, f"m{i}") for i, n in enumerate(names)]
    for i in range(4):
        _wait_for(tmp_path / f"m{i}")
    for p in procs:
        assert p.wait(20) == 0, p.stderr.read()


@pytest.mark.parametrize("holder", ["node0-build", "nodes23-48t"])
def test_fullbox_blocks_when_overlapping_slot_held(tmp_path: Path, holder: str) -> None:
    h = _hold(tmp_path, holder, "held")
    _wait_for(tmp_path / "held")
    full = _rl(tmp_path, "run", "--no-preflight", "--slot", "fullbox-96t", "--timeout-s", "1", "--", "true")
    assert full.wait(20) == 75
    assert h.wait(20) == 0


@pytest.mark.parametrize("slot", ["mi210-run", "node0-build", "node1-24t"])
def test_env_injected_into_child_not_parent(tmp_path: Path, slot: str) -> None:
    p = _rl(tmp_path, "run", "--no-preflight", "--slot", slot, "--timeout-s", "5", "--",
            sys.executable, "-c", CHILD_ENV_DUMP)
    out, err = p.communicate(timeout=30)
    assert p.returncode == 0, err
    env = json.loads(out.strip().splitlines()[-1])
    spec = get_slot(slot)
    for k, v in spec.env.items():
        assert env[k] == v
    assert env["HIP_VISIBLE_DEVICES"] == ("0" if slot == "mi210-run" else "-1")
    assert os.environ.get("EPYC_SLOT") != slot


@pytest.mark.parametrize("slot", sorted(STATIC_SLOTS))
def test_port_command_returns_port_in_band(tmp_path: Path, slot: str) -> None:
    p = _rl(tmp_path, "port", "--slot", slot)
    out, err = p.communicate(timeout=30)
    assert p.returncode == 0, err
    s = get_slot(slot)
    assert s.port_min <= int(out.strip()) <= s.port_max
    assert s.port_min <= find_free_port(slot) <= s.port_max


def test_slots_subcommand_json_and_table(tmp_path: Path) -> None:
    out = subprocess.run([sys.executable, "-m", "src.runtime.region_lock_cli", "slots", "--json"],
                         cwd=REPO_ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=30)
    assert out.returncode == 0
    rows = json.loads(out.stdout)
    assert len(rows) == 6
    assert {r["name"] for r in rows} == set(STATIC_SLOTS)
    assert {"cpu_list", "gpu_mode", "port_band", "pin_cmd"} <= set(rows[0])
    tbl = subprocess.run([sys.executable, "-m", "src.runtime.region_lock_cli", "slots"],
                         cwd=REPO_ROOT, env=_env(tmp_path), capture_output=True, text=True, timeout=30)
    assert tbl.returncode == 0 and "18300-18399" in tbl.stdout


def test_worktree_lock_exec_shared_mutate_exclusive(tmp_path: Path) -> None:
    with worktree_lock(tmp_path, "exec", 1):
        with worktree_lock(tmp_path, "exec", 1):  # concurrent runners coexist
            with pytest.raises(WorktreeLockTimeout):
                with worktree_lock(tmp_path, "mutate", 0.2):
                    pass
    with worktree_lock(tmp_path, "mutate", 1):
        with pytest.raises(WorktreeLockTimeout):
            with worktree_lock(tmp_path, "exec", 0.2):
                pass
    with pytest.raises(ValueError):
        with worktree_lock(tmp_path, "bogus", 1):
            pass


def test_worktree_mutate_waits_for_release(tmp_path: Path) -> None:
    got: list[float] = []

    def mutator() -> None:
        t0 = time.monotonic()
        with worktree_lock(tmp_path, "mutate", 5):
            got.append(time.monotonic() - t0)

    with worktree_lock(tmp_path, "exec", 1):
        t = threading.Thread(target=mutator)
        t.start()
        time.sleep(0.4)
        assert not got
    t.join(5)
    assert got and got[0] >= 0.35


def test_cli_worktree_exec_blocks_build_mutator(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    runner = _rl(tmp_path, "run", "--no-preflight", "--slot", "node1-24t", "--worktree", str(wt), "--",
                 "bash", "-c", f"touch {tmp_path / 'r'}; sleep 5")
    _wait_for(tmp_path / "r")
    builder = _rl(tmp_path, "run", "--no-preflight", "--slot", "node0-build", "--worktree", str(wt),
                  "--timeout-s", "1", "--", "true")  # role=build -> mutate
    assert builder.wait(20) == 75
    assert runner.wait(20) == 0


def test_pin_prepends_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(cli, "_spawn", lambda cmd, env=None: calls.append((cmd, env)) or 0)
    monkeypatch.setattr(cli.shutil, "which", lambda b: f"/usr/bin/{b}")

    def ns(slot: str, pin: bool) -> argparse.Namespace:
        a = argparse.Namespace(slot=slot, pin=pin, command=["echo", "hi"])
        a._slot_env = dict(get_slot(slot).env)
        return a

    cli._spawn_args(ns("node0-build", True))
    cli._spawn_args(ns("orch-light", True))
    cli._spawn_args(ns("node1-24t", False))
    cli._spawn_args(ns("fullbox-96t", True))
    assert calls[0][0] == ["numactl", "--physcpubind=16-23", "--membind=0", "echo", "hi"]
    assert calls[1][0] == ["taskset", "-c", "20-23", "echo", "hi"]
    assert calls[2][0] == ["echo", "hi"]
    assert calls[3][0] == ["echo", "hi"]  # empty pin_cmd
    assert calls[0][1]["EPYC_SLOT"] == "node0-build"


def test_pin_missing_binary_runs_unpinned(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "_spawn", lambda cmd, env=None: calls.append(cmd) or 0)
    monkeypatch.setattr(cli.shutil, "which", lambda b: None)
    a = argparse.Namespace(slot="orch-light", pin=True, command=["x"])
    a._slot_env = dict(get_slot("orch-light").env)
    cli._spawn_args(a)
    assert calls == [["x"]]


def test_explicit_flags_override_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    args = cli.build_parser().parse_args(
        ["run", "--slot", "mi210-run", "--role", "bench", "--gpu-quiet", "none", "--cpu-list", "1-2", "--", "x"])
    cli._apply_slot(args)
    assert args.cpu_list == "1-2" and args.role == "bench" and args.gpu_quiet == "none"
    args = cli.build_parser().parse_args(["run", "--slot", "mi210-run", "--", "x"])
    cli._apply_slot(args)
    assert (args.cpu_list, args.role, args.gpu_quiet) == ("0-15", "bench", "exclusive")
