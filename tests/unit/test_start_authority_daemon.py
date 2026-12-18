from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "autopilot" / "start_authority_daemon.py"
spec = importlib.util.spec_from_file_location("start_authority_daemon", SCRIPT)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_authority_env_forces_required_flags() -> None:
    env = launcher.authority_env(
        {
            "AUTOPILOT_TOOL_SENTINELS": "0",
            "AUTOPILOT_PLANNER_HINTS": "0",
            "KEEP": "value",
        }
    )

    assert env["KEEP"] == "value"
    assert env["AUTOPILOT_TOOL_SENTINELS"] == "1"
    assert env["AUTOPILOT_PLANNER_HINTS"] == "1"
    # Derived, not restated. The invariant is that the wrapper ENFORCES the authority
    # env, not that a particular switch is on: AUTOPILOT_SEQ_VERDICT is an operator
    # control (set to "0" on 2026-08-04 while SEQ-B was unreachable). Pinning the
    # literal made a deliberate operator flip look like a regression. A wrapper that
    # DROPS the key still fails here, which is what this test is for.
    assert env["AUTOPILOT_SEQ_VERDICT"] == launcher.AUTHORITY_ENV["AUTOPILOT_SEQ_VERDICT"]
    assert env["AUTOPILOT_SEQ_P0_2_BRIDGE"] == launcher.AUTHORITY_ENV["AUTOPILOT_SEQ_P0_2_BRIDGE"]
    assert env["AUTOPILOT_W6_AUDIT_BLOCK"] == "1"
    assert env["AUTOPILOT_PLANNER_TIMEOUT"] == "600"
    # The planner runs on local models by default; forcing the spend breaker on
    # has historically stopped AutoPilot even when no cloud spend was at risk.
    assert env["AUTOPILOT_PLANNER_SPEND_BREAKER"] == "0"


def test_authority_env_pins_the_ap55_gate_mode() -> None:
    """AP-55: the launcher pins the gate mode and the seed re-run knob, so an inherited
    shell variable can neither arm nor disarm them. Derived from AUTHORITY_ENV (the
    AP-55-ARM flip edits that dict), and both values must be ones the loop understands."""
    env = launcher.authority_env(
        {"AUTOPILOT_AP55_PROMOTION_GATE": "strict", "AUTOPILOT_AP55_SEED_RERUN": "yes"}
    )
    mode = launcher.AUTHORITY_ENV["AUTOPILOT_AP55_PROMOTION_GATE"]
    rerun = launcher.AUTHORITY_ENV["AUTOPILOT_AP55_SEED_RERUN"]
    assert env["AUTOPILOT_AP55_PROMOTION_GATE"] == mode
    assert env["AUTOPILOT_AP55_SEED_RERUN"] == rerun
    assert mode in {"shadow", "enforce", "strict"}
    assert rerun in {"0", "1"}


def test_authority_env_pins_ap3_role_restart_scoped() -> None:
    """DP-4 = (A): the spin-up environment runs the AP3 role-restart gate SCOPED. An
    inherited unscoped "1" or an empty value cannot change it, the value is the one the
    applicator recognises as scoped, and the daemon's boot check requires the key."""
    import config_applicator
    import autopilot

    for inherited in (
        {"AUTOPILOT_AP3_ROLE_RESTART_ENABLE": "1"},
        {"AUTOPILOT_AP3_ROLE_RESTART_ENABLE": ""},
        {},
    ):
        env = launcher.authority_env(inherited)
        assert env["AUTOPILOT_AP3_ROLE_RESTART_ENABLE"] == "scoped"
    assert launcher.AUTHORITY_ENV["AUTOPILOT_AP3_ROLE_RESTART_ENABLE"] == (
        config_applicator.AP3_SCOPED_ENABLE_VALUE
    )
    assert autopilot.AUTOPILOT_REQUIRED_GATE_ENV["AUTOPILOT_AP3_ROLE_RESTART_ENABLE"] == "scoped"


def test_authority_env_enforces_sealed_two_codex_zero_claude_roster() -> None:
    env = launcher.authority_env(
        {
            "AUTOPILOT_PLANNER_PRIMARY": "claude",
            "AUTOPILOT_PLANNER_MODE": "single",
            "AUTOPILOT_LOCAL_PLANNER_MAX_TOKENS": "4096",
        }
    )

    assert env["AUTOPILOT_PLANNER_PRIMARY"] == "codex"
    assert env["AUTOPILOT_PLANNER_CRITIC"] == "codex_critic"
    assert env["AUTOPILOT_PLANNER_CRITIC_FALLBACK"] == "none"
    assert env["AUTOPILOT_PLANNER_MODE"] == "draft_critique"
    assert env["AUTOPILOT_PLANNER_CRITIQUE_POLICY"] == "always"
    assert env["AUTOPILOT_CODEX_MODEL"] == "gpt-6.1-terra"
    assert env["AUTOPILOT_CODEX_EFFORT"] == "low"
    assert env["AUTOPILOT_CODEX_CRITIC_MODEL"] == "gpt-6.1-sol"
    assert env["AUTOPILOT_CODEX_CRITIC_EFFORT"] == "medium"
    assert env["AUTOPILOT_PLANNER_ROSTER_POLICY_ACTIVE"] == "1"
    assert len(env["AUTOPILOT_PLANNER_ROSTER_SHA256"]) == 64
    assert env["AUTOPILOT_PLANNER_SPEND_BREAKER_PRIMARY"] == "local_frontdoor"
    assert env["AUTOPILOT_PLANNER_SPEND_BREAKER_CRITIC"] == "local_ingest"
    assert env["AUTOPILOT_LOCAL_PLANNER_ROLE"] == "ingest_long_context"
    assert env["AUTOPILOT_LOCAL_PLANNER_MODEL"] == "ingest_long_context"
    assert env["AUTOPILOT_LOCAL_PLANNER_TEMPERATURE"] == "0"
    assert env["AUTOPILOT_LOCAL_PLANNER_MAX_TOKENS"] == "4096"

    default_env = launcher.authority_env({})
    assert default_env["AUTOPILOT_PLANNER_PRIMARY"] == "codex"
    assert default_env["AUTOPILOT_PLANNER_CRITIC"] == "codex_critic"


def test_authority_env_sets_latest_repo_readiness_pickup(
    monkeypatch,
    tmp_path,
) -> None:
    older = tmp_path / "repo_readiness_autopilot_pickup_2026-07-03.json"
    newer = tmp_path / "repo_readiness_autopilot_pickup_2026-07-05.json"
    older.write_text("{}", encoding="utf-8")
    newer.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(launcher, "DEFAULT_REPO_READINESS_DIRS", (tmp_path,))

    env = launcher.authority_env({})

    assert env["AUTOPILOT_REPO_READINESS_PICKUP"] == str(newer)


def test_authority_env_preserves_explicit_repo_readiness_pickup(
    monkeypatch,
    tmp_path,
) -> None:
    generated = tmp_path / "repo_readiness_autopilot_pickup_2026-07-05.json"
    generated.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(launcher, "DEFAULT_REPO_READINESS_DIRS", (tmp_path,))

    env = launcher.authority_env({"AUTOPILOT_REPO_READINESS_PICKUP": "/custom/pickup.json"})

    assert env["AUTOPILOT_REPO_READINESS_PICKUP"] == "/custom/pickup.json"


def test_build_command_uses_autopilot_start_and_default_trials(monkeypatch) -> None:
    monkeypatch.setattr(launcher, "python_executable", lambda: "/venv/bin/python3")

    command = launcher.build_command(3000)

    assert command == [
        "/venv/bin/python3",
        "scripts/autopilot/autopilot.py",
        "start",
        "--max-trials",
        "3000",
    ]


def test_build_supervisor_command_wraps_autopilot_child(monkeypatch) -> None:
    monkeypatch.setattr(launcher, "python_executable", lambda: "/venv/bin/python3")
    child = launcher.build_command(3000)

    command = launcher.build_supervisor_command(
        child,
        max_restarts=2,
        restart_delay_s=5.0,
    )

    assert command == [
        "/venv/bin/python3",
        "scripts/autopilot/autopilot_supervisor.py",
        "--max-restarts",
        "2",
        "--restart-delay-s",
        "5.0",
        "--",
        *child,
    ]


def test_dry_run_prints_authority_payload(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(launcher, "python_executable", lambda: "/venv/bin/python3")
    monkeypatch.setattr(launcher, "live_autopilot_processes", lambda: ["123 live"])

    rc = launcher.main(["--dry-run", "--log-dir", str(tmp_path), "--max-trials", "1234"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["child_command"] == [
        "/venv/bin/python3",
        "scripts/autopilot/autopilot.py",
        "start",
        "--max-trials",
        "1234",
    ]
    assert payload["command"] == [
        "/venv/bin/python3",
        "scripts/autopilot/autopilot_supervisor.py",
        "--max-restarts",
        "3",
        "--restart-delay-s",
        "30.0",
        "--",
        *payload["child_command"],
    ]
    assert payload["supervised"] is True
    assert payload["env"]["AUTOPILOT_TOOL_SENTINELS"] == "1"
    assert (
        payload["env"]["AUTOPILOT_SEQ_VERDICT"] == launcher.AUTHORITY_ENV["AUTOPILOT_SEQ_VERDICT"]
    )
    assert (
        payload["env"]["AUTOPILOT_SEQ_P0_2_BRIDGE"]
        == launcher.AUTHORITY_ENV["AUTOPILOT_SEQ_P0_2_BRIDGE"]
    )
    assert payload["env"]["AUTOPILOT_PLANNER_PRIMARY"] == "codex"
    assert payload["env"]["AUTOPILOT_PLANNER_CRITIC"] == "codex_critic"
    assert payload["env"]["AUTOPILOT_PLANNER_MODE"] == "draft_critique"
    assert payload["env"]["AUTOPILOT_PLANNER_CRITIQUE_POLICY"] == "always"
    assert payload["env"]["AUTOPILOT_CODEX_MODEL"] == "gpt-6.1-terra"
    assert payload["env"]["AUTOPILOT_CODEX_CRITIC_MODEL"] == "gpt-6.1-sol"
    assert len(payload["env"]["AUTOPILOT_PLANNER_ROSTER_SHA256"]) == 64
    assert payload["env"]["AUTOPILOT_PLANNER_ROSTER_PATH"].endswith(
        "codex2_v13p1_20261213.json"
    )
    assert payload["pid"] is None


def test_preflight_prints_restart_advice_without_starting(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(
        launcher,
        "build_command",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not build")),
    )

    class FakeAdvisor:
        @staticmethod
        def build_restart_advice(report, *, max_trials):
            return {
                "advisor_version": "autopilot_restart_advisor.v1",
                "ok": True,
                "status": "restart_recommended",
                "restart_needed": True,
                "safe_to_restart_now": True,
                "reason": "unit",
                "blockers": [],
                "phase": report["phase"],
                "max_trials": max_trials,
                "pid_age_verified_landed": False,
            }

    class FakePhase:
        @staticmethod
        def build_phase_health_report(**kwargs):
            return {"phase": "loop_start", "require_current_code": kwargs["require_current_code"]}

    monkeypatch.setitem(sys.modules, "autopilot_restart_advisor", FakeAdvisor)
    monkeypatch.setitem(sys.modules, "phase_status", FakePhase)

    rc = launcher.main(["--preflight", "--log-dir", str(tmp_path), "--max-trials", "1234"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "restart_recommended"
    assert payload["phase"] == "loop_start"
    assert payload["max_trials"] == 1234


def test_preflight_exits_zero_only_for_pid_age_verified_landed(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    class FakeAdvisor:
        @staticmethod
        def build_restart_advice(report, *, max_trials):
            return {
                "advisor_version": "autopilot_restart_advisor.v1",
                "ok": True,
                "status": "no_action",
                "restart_needed": False,
                "safe_to_restart_now": False,
                "reason": "current",
                "blockers": [],
                "phase": report["phase"],
                "max_trials": max_trials,
                "pid_age_verified_landed": True,
            }

    class FakePhase:
        @staticmethod
        def build_phase_health_report(**kwargs):
            return {
                "phase": "planner_prompt_build",
                "require_current_code": kwargs["require_current_code"],
            }

    monkeypatch.setitem(sys.modules, "autopilot_restart_advisor", FakeAdvisor)
    monkeypatch.setitem(sys.modules, "phase_status", FakePhase)

    rc = launcher.main(["--preflight", "--log-dir", str(tmp_path), "--max-trials", "1234"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "no_action"
    assert payload["pid_age_verified_landed"] is True


# ---- Wave BK-1: --replace (all os.kill mocked; tmp proc_root) ----
import fcntl  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

SUP = ["/v/bin/python3", "scripts/autopilot/autopilot_supervisor.py", "--", "x"]
AP = ["/v/bin/python3", "/r/scripts/autopilot/autopilot.py", "start", "--max-trials", "6"]


def _proc(root: Path, pid: int, argv: list[str], ppid: int = 1) -> None:
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "cmdline").write_bytes(b"\x00".join(a.encode() for a in argv) + b"\x00")
    (d / "stat").write_text(f"{pid} (py) with) S {ppid} 0 0\n")


def test_find_classification(tmp_path: Path) -> None:
    _proc(tmp_path, 100, SUP)
    _proc(tmp_path, 101, AP)
    _proc(tmp_path, 102, ["/v/python3", "scripts/autopilot/autopilot.py", "status"])
    _proc(tmp_path, 103, ["bash", "-c", "python scripts/autopilot/autopilot.py start"])
    _proc(tmp_path, 104, ["vim", "scripts/autopilot/autopilot_supervisor.py"])
    assert launcher.find_live_autopilot_pids(tmp_path) == {
        "supervisor": [100],
        "autopilot": [101],
    }


def test_find_excludes_self_and_ancestors(tmp_path: Path) -> None:
    me = os.getpid()
    _proc(tmp_path, me, AP, ppid=200)
    _proc(tmp_path, 200, SUP, ppid=1)
    _proc(tmp_path, 300, AP)
    assert launcher.find_live_autopilot_pids(tmp_path) == {
        "supervisor": [],
        "autopilot": [300],
    }


def test_supervisor_first_sigterm(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(launcher.os, "kill", lambda p, s: calls.append((p, s)))
    # proc entries absent => both treated as gone
    ok, rem, held = launcher.stop_and_wait_autopilot(
        {"supervisor": [100], "autopilot": [101]},
        lock_path=tmp_path / "lock", timeout_s=1, poll_interval_s=0.01, proc_root=tmp_path,
    )
    assert (ok, rem, held) == (True, [], False)
    assert calls == [(100, signal.SIGTERM)]


def test_standalone_autopilot_sigterm(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(launcher.os, "kill", lambda p, s: calls.append((p, s)))
    ok, *_ = launcher.stop_and_wait_autopilot(
        {"supervisor": [], "autopilot": [101]},
        lock_path=tmp_path / "lock", timeout_s=1, poll_interval_s=0.01, proc_root=tmp_path,
    )
    assert ok and calls == [(101, signal.SIGTERM)]


def test_pid_reuse_counts_as_gone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.os, "kill", lambda p, s: None)
    _proc(tmp_path, 100, ["/usr/bin/python3", "unrelated.py"])
    ok, rem, _ = launcher.stop_and_wait_autopilot(
        {"supervisor": [100], "autopilot": []},
        lock_path=tmp_path / "lock", timeout_s=1, poll_interval_s=0.01, proc_root=tmp_path,
    )
    assert ok and rem == []


def test_lock_held_blocks_until_released(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.os, "kill", lambda p, s: None)
    lock = tmp_path / "lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    threading.Timer(0.3, lambda: (fcntl.flock(fd, fcntl.LOCK_UN), os.close(fd))).start()
    t0 = time.monotonic()
    ok, rem, held = launcher.stop_and_wait_autopilot(
        {"supervisor": [100], "autopilot": []},
        lock_path=lock, timeout_s=5, poll_interval_s=0.05, proc_root=tmp_path,
    )
    assert ok and not held and time.monotonic() - t0 >= 0.25


def test_timeout_returns_false(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.os, "kill", lambda p, s: None)
    _proc(tmp_path, 100, SUP)
    ok, rem, held = launcher.stop_and_wait_autopilot(
        {"supervisor": [100], "autopilot": []},
        lock_path=tmp_path / "lock", timeout_s=0.1, poll_interval_s=0.02, proc_root=tmp_path,
    )
    assert not ok and rem == [100] and not held


def _main_env(monkeypatch, tmp_path, found, stop):
    monkeypatch.setattr(launcher, "find_live_autopilot_pids", lambda *a, **k: found)
    monkeypatch.setattr(launcher, "stop_and_wait_autopilot", stop)
    monkeypatch.setattr(launcher, "live_autopilot_processes", lambda: [])
    monkeypatch.setattr(launcher, "authority_env", lambda **k: {})

    def no_popen(*a, **k):
        raise AssertionError("must not launch")

    monkeypatch.setattr(launcher.subprocess, "Popen", no_popen)


def test_main_replace_timeout_exit_76(tmp_path: Path, monkeypatch) -> None:
    _main_env(monkeypatch, tmp_path, {"supervisor": [9], "autopilot": []},
              lambda *a, **k: (False, [9], True))
    rc = launcher.main(["--replace", "--log-dir", str(tmp_path)])
    assert rc == 76


def test_main_dry_run_replace_never_kills(tmp_path: Path, monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("no signal/stop on dry-run")

    _main_env(monkeypatch, tmp_path, {"supervisor": [9], "autopilot": []}, boom)
    monkeypatch.setattr(launcher.os, "kill", boom)
    assert launcher.main(["--replace", "--dry-run", "--log-dir", str(tmp_path)]) == 0
