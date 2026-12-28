#!/usr/bin/env python3
"""Start AutoPilot with the Fable authority/restart environment.

This wrapper exists because the daemon's authority/tool telemetry state is
process-environment gated. A bare ``autopilot.py start`` can look healthy while
silently dropping sequential verdicts, W6 audit accrual, planner hints, or tool
sentinels from the live process.
"""

from __future__ import annotations

import argparse
import fcntl
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from planner_roster import (
    DEFAULT_ROSTER, ROSTER_ENV_KEYS, apply_roster, validate_active_environment,
)


SCRIPT_DIR = Path(__file__).resolve().parent
ORCH_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_LOG_DIR = Path("/mnt/raid0/llm/tmp")
LIVE_PROCESS_PATTERN = "scripts/autopilot/autopilot.py start"
LIVE_SUPERVISOR_PATTERN = "scripts/autopilot/autopilot_supervisor.py"
RUNNING_REFUSAL_EXIT = 75
REPLACE_TIMEOUT_EXIT = 76
LOCK_PATH = ORCH_ROOT / "orchestration" / ".autopilot.lock"
_SUPERVISOR_SCRIPT = "scripts/autopilot/autopilot_supervisor.py"
_AUTOPILOT_SCRIPT = "scripts/autopilot/autopilot.py"
REPO_READINESS_PICKUP_ENV = "AUTOPILOT_REPO_READINESS_PICKUP"
REPO_READINESS_DIR_ENV = "AUTOPILOT_REPO_READINESS_DIR"
DEFAULT_REPO_READINESS_DIRS = (
    Path("/mnt/raid0/llm/epyc-root/data/repo_readiness"),
    Path("/workspace/repos/epyc-root/data/repo_readiness"),
)
REPO_READINESS_PICKUP_GLOB = "repo_readiness_autopilot_pickup_*.json"
T4_RESEARCH_ROOT_ENV = "ORCHESTRATOR_T4_RESEARCH_ROOT"
EXPLICIT_PARENT_ID_ENV = "AUTOPILOT_EXPLICIT_PARENT_ID"

# AP-63(b): OP-41 lane arbiter is an external operator sequence, never a daemon.
LANE_ARBITER_CONTRACT: dict[str, Any] = {
    "policy": "op41_external_sequence",
    "broker_daemon_allowed": False,
    "requires": ["champion_finalised", "production_promotion", "host_reboot"],
}

AUTHORITY_ENV: dict[str, str] = {
    T4_RESEARCH_ROOT_ENV: "/mnt/raid0/llm/views/epyc-inference-research-main",
    # 2026-08-04 OPERATOR UNBLOCK — the sequential gate is UNREACHABLE, so leaving it
    # armed means AutoPilot cannot ratchet a baseline at all. Measured over the whole
    # journal (1,362 seq rows, 396 sequenced trials):
    #
    #     E_quality                     max  11.5507   (bar 20.0)
    #     E_rate_noninf                 max   1.1100   (bar 20.0)   <- never accumulates
    #     baseline_promotion_required_E max 100.0000   (a SECOND, 5x higher bar)
    #     confirmed                       0 of 396
    #
    # Promotion needs `E_quality >= confirm_e AND E_rate_noninf >= confirm_e`. The rate
    # e-process sits at its initial wealth of ~1.0 forever, so the conjunction is
    # unsatisfiable by construction — no configuration, however good, can promote. The
    # quality arm reached 11.55 and could never have mattered. This is SEQ-B, filed
    # 2026-07-28 in autopilot-sequential-allocation.md and open since.
    #
    # Turning it OFF drops to the legacy promotion path, which is NOT ungated: the
    # absolute quality floor, the reliability floor, same-tier regression, per-suite
    # regression, the MAD noise band, the throughput floor, the routing-diversity cap
    # and the consecutive-failure breaker all still bind. What is lost is the
    # anytime-valid confirmation on top of them — a gate that has said "no" to
    # everything for its entire life.
    #
    # RESTORE TO "1" once E_rate_noninf is fixed. The bug is in the EVIDENCE, not the
    # threshold: an e-process pinned at 1.0 is multiplying a likelihood ratio of ~1
    # every step, meaning the alternative is mis-specified or the rate statistic is not
    # being fed. Lowering confirm_e instead would let unconfirmed configs promote, which
    # is precisely what this gate exists to prevent.
    #
    # ── 2026-08-04, SEQ-B ROOT-CAUSED AND FIXED (uncommitted; awaiting operator) ──
    # The diagnosis above was right that the EVIDENCE was broken, and wrong about which
    # part. The rate statistic WAS being fed — with a mismatched pair of numbers:
    #
    #   `EvalTower._aggregate_decision_partitions` returns an EvalResult whose
    #   `n_questions` counts only the DECISION partition (55) while `eval_wall_s` is the
    #   FULL batch's wall clock (65 questions), and the incumbent comparator counted the
    #   full 65. Candidate rate = 55/wall, incumbent rate = 65/wall, on the SAME trial.
    #   An unchanged config therefore measured 0.846x its own throughput => z_rate =
    #   -0.208 every trial => `next_lambda` clipped the negative running mean to 0 =>
    #   the wealth factor became EXACTLY 1.0 and froze. That is the "likelihood ratio of
    #   ~1 every step" — not a mis-specified alternative, a mis-paired measurement.
    #
    # Fixed in tier_specs.seq_task_rate_qph_* (one measurement, both sides), a median +
    # validity-floor incumbent comparator, a skip-don't-fabricate guard for unmeasured
    # rates, and a Ville-validity repair to `rate_noninferiority_z`. NO THRESHOLD WAS
    # CHANGED. Historical replay of all 396 sequenced trials: z_rate at its clip floor
    # drops 50% -> 0%, positive-evidence trials 8% -> 69%, three candidates cross
    # E_rate = 20 and one reaches 222, ZERO false confirms (nothing confirms — the
    # QUALITY axis, max 11.55, is now the binding constraint).
    #
    # RE-ARMING IS AN OPERATOR DECISION, deliberately left un-flipped here: it changes
    # what counts as a promotion, which is human-amendment-only per MEASUREMENT.md.
    # Two coupled switches:
    #   * AUTOPILOT_SEQ_VERDICT "0" -> "1"  re-arms the sequential gate.
    #   * AUTOPILOT_SEQ_P0_2_BRIDGE "1" -> "0" makes the rate axis BINDING again
    #     (it is currently advisory, a bridge added while the axis was dead).
    "AUTOPILOT_SEQ_VERDICT": "0",
    "AUTOPILOT_SEQ_P0_2_BRIDGE": "1",
    "AUTOPILOT_W6_AUDIT_BLOCK": "1",
    "AUTOPILOT_W6_AUDIT_N": "10",
    "AUTOPILOT_W6_AUDIT_EVERY_N_TRIALS": "1",
    "AUTOPILOT_W6_AUDIT_SHADOW_ONLY": "1",
    "AUTOPILOT_PLANNER_TIMEOUT": "600",
    "AUTOPILOT_PLANNER_SPEND_BREAKER": "0",
    "AUTOPILOT_PLANNER_HINTS": "1",
    "AUTOPILOT_TOOL_SENTINELS": "1",
    "EPYC_EMBEDDING_TRUNCATE_DIM": "256",
    "ORCHESTRATOR_EPD3_CANONICAL_EMBEDDING_TEXT": "1",
    "AUTOPILOT_STEPPING_STONES": "1",
    # Temporary operator policy: Claude weekly tokens are exhausted. The
    # content-hashed roster supplies exactly two Codex planner roles and no
    # Claude fallback; the daemon validates the seal again at process boot.
    "AUTOPILOT_PLANNER_ROSTER_POLICY_ACTIVE": "1",
    # staged-multitier-v1: T1 screens; matched T2/T3 evidence is binding
    # before the final fresh T1 baseline-promotion draw.
    "AUTOPILOT_MULTITIER_PROMOTION": "1",
    # AP-55 (b)+(c) promotion gate — operator decision 2026-09-16, mode A: the next
    # AutoPilot run is SHADOW (legs recorded, never binding). Pinned here so an
    # inherited shell variable cannot arm it silently.
    #
    # AP-55-ARM (pre-approved by the operator for AFTER one shadow run): first run
    #     python3 scripts/autopilot/ap55_shadow_review.py --since <shadow-run start ISO ts>
    # and report its would-hold numbers, then flip exactly these two lines:
    #   * AUTOPILOT_AP55_PROMOTION_GATE "shadow" -> "enforce"
    #   * AUTOPILOT_AP55_SEED_RERUN     "0"      -> "1"
    # and restart AutoPilot through this wrapper. The flip takes effect at restart only.
    "AUTOPILOT_AP55_PROMOTION_GATE": "enforce",
    "AUTOPILOT_AP55_SEED_RERUN": "1",
    # DP-4 = (A), operator 2026-10-21 (root vidya-belief-substrate-program.md
    # VB-AP-SPINUP-AP3-SCOPED): during the belief-kernel trial the AP3 role-restart gate
    # runs SCOPED -- only the `spec_draft` and `kv_profile` knob families on
    # architect_critic / frontdoor / worker_general may restart a role
    # (`config_applicator.AP3_SCOPED_*`). Pinned here so an inherited "1" cannot widen it
    # to the unscoped gate and an unset shell cannot silently turn it off; autopilot.py's
    # `_required_gate_env` checks the live process carries it before the first trial.
    "AUTOPILOT_AP3_ROLE_RESTART_ENABLE": "scoped",
}

LOCAL_PLANNER_DEFAULT_ENV: dict[str, str] = {
    "AUTOPILOT_PLANNER_PRIMARY": "claude",
    "AUTOPILOT_PLANNER_CRITIC": "codex_critic",
    "AUTOPILOT_PLANNER_CRITIC_FALLBACK": "claude",
    "AUTOPILOT_PLANNER_SPEND_BREAKER_PRIMARY": "local_frontdoor",
    "AUTOPILOT_PLANNER_SPEND_BREAKER_CRITIC": "local_ingest",
    "AUTOPILOT_LOCAL_PLANNER_ROLE": "ingest_long_context",
    "AUTOPILOT_LOCAL_PLANNER_MODEL": "ingest_long_context",
    "AUTOPILOT_LOCAL_PLANNER_TEMPERATURE": "0",
    "AUTOPILOT_LOCAL_PLANNER_MAX_TOKENS": "2048",
}

# W-21 opt-in flags. Never defaulted or guessed: inherited from the shell (or
# --w21 KEY=VALUE) only when explicitly set; blank/unset means "not active".
W21_ENV_KEYS: tuple[str, ...] = (
    "AUTOPILOT_SELECTOR_MENU_CAPTURE",
    "AUTOPILOT_SELECTOR_HOLDOUT_ID",
    "AUTOPILOT_SELECTOR_HOLDOUT_DECLARED_AT",
    "AUTOPILOT_SELECTOR_PLANNER_PROPOSAL_MENU",
    "AUTOPILOT_MUTATION_REQUIRE_SCREEN",
    "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS",
    "AUTOPILOT_PLANNER_NUMERIC_TELL",
    "AUTOPILOT_SELECTION_MODE",
)
W21_SELECTION_MODES = ("lexicographic",)


def w21_active(env: dict[str, str]) -> dict[str, str]:
    """Return the W-21 flags that are set (non-blank) in ``env``."""
    return {k: env[k].strip() for k in W21_ENV_KEYS if env.get(k, "").strip()}


def validate_w21_env(env: dict[str, str]) -> dict[str, str]:
    """Fail closed on inconsistent W-21 flags; returns the active subset."""
    active = w21_active(env)
    if "AUTOPILOT_SELECTOR_HOLDOUT_ID" in active and (
        "AUTOPILOT_SELECTOR_HOLDOUT_DECLARED_AT" not in active
    ):
        raise ValueError(
            "AUTOPILOT_SELECTOR_HOLDOUT_ID is set without "
            "AUTOPILOT_SELECTOR_HOLDOUT_DECLARED_AT; refusing to guess a declaration time"
        )
    raw = active.get("AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS")
    if raw is not None:
        try:
            val = float(raw)
        except ValueError:
            val = float("nan")
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS must be a finite number > 0, "
                f"got {raw!r}"
            )
    mode = active.get("AUTOPILOT_SELECTION_MODE")
    if mode is not None and mode not in W21_SELECTION_MODES:
        raise ValueError(
            f"AUTOPILOT_SELECTION_MODE must be one of {W21_SELECTION_MODES}, got {mode!r}"
        )
    return active


def w21_report(env: dict[str, str]) -> dict[str, Any]:
    active = w21_active(env)
    return {
        "active": active,
        "unset": [k for k in W21_ENV_KEYS if k not in active],
    }


def apply_w21_overrides(env: dict[str, str], overrides: list[str] | None) -> dict[str, str]:
    """Apply ``KEY=VALUE`` CLI overrides (W-21 keys only) then validate."""
    env = dict(env)
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep or key not in W21_ENV_KEYS:
            raise ValueError(f"--w21 expects KEY=VALUE with KEY in {W21_ENV_KEYS}, got {item!r}")
        env[key] = value
    validate_w21_env(env)
    return env


def authority_env(
    base: dict[str, str] | None = None,
    *,
    planner_roster: str | Path = DEFAULT_ROSTER,
) -> dict[str, str]:
    """Return an environment with required Fable authority keys enforced."""
    env = dict(os.environ if base is None else base)
    for key, value in AUTHORITY_ENV.items():
        if key == T4_RESEARCH_ROOT_ENV:
            env.setdefault(key, value)
        else:
            env[key] = value
    for key, value in LOCAL_PLANNER_DEFAULT_ENV.items():
        env.setdefault(key, value)
    # AP-63: mirror the production wave for a daemon started outside the API stack.
    env.setdefault(EXPLICIT_PARENT_ID_ENV, "1")
    env = apply_roster(env, planner_roster)
    validate_active_environment(env)
    if REPO_READINESS_PICKUP_ENV not in env:
        pickup = latest_repo_readiness_pickup(env)
        if pickup is not None:
            env[REPO_READINESS_PICKUP_ENV] = str(pickup)
    return env


def _repo_readiness_dirs(env: dict[str, str]) -> list[Path]:
    raw_override = env.get(REPO_READINESS_DIR_ENV, "").strip()
    if raw_override:
        return [Path(raw_override).expanduser()]
    return list(DEFAULT_REPO_READINESS_DIRS)


def latest_repo_readiness_pickup(env: dict[str, str] | None = None) -> Path | None:
    """Return the newest passive repo-readiness pickup artifact, if present."""
    env = dict(os.environ if env is None else env)
    candidates: list[Path] = []
    for data_dir in _repo_readiness_dirs(env):
        if data_dir.exists():
            candidates.extend(data_dir.glob(REPO_READINESS_PICKUP_GLOB))
    if not candidates:
        return None
    return sorted(candidates)[-1]


def python_executable() -> str:
    venv_python = ORCH_ROOT / ".venv" / "bin" / "python3"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def build_command(max_trials: int, extra_args: list[str] | None = None) -> list[str]:
    command = [
        python_executable(),
        "scripts/autopilot/autopilot.py",
        "start",
        "--max-trials",
        str(max_trials),
    ]
    if extra_args:
        command.extend(extra_args)
    return command


def build_supervisor_command(
    child_command: list[str],
    *,
    max_restarts: int = 3,
    restart_delay_s: float = 30.0,
) -> list[str]:
    """Return the bounded supervisor command for a child AutoPilot command."""
    return [
        python_executable(),
        "scripts/autopilot/autopilot_supervisor.py",
        "--max-restarts",
        str(max_restarts),
        "--restart-delay-s",
        str(restart_delay_s),
        "--",
        *child_command,
    ]


def live_autopilot_processes() -> list[str]:
    live: list[str] = []
    for pattern in (LIVE_PROCESS_PATTERN, LIVE_SUPERVISOR_PATTERN):
        result = subprocess.run(
            ["pgrep", "-af", pattern],
            cwd=ORCH_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        live.extend(line.strip() for line in result.stdout.splitlines() if line.strip())
    return sorted(set(live))


def _matches_script(tok: str, script: str) -> bool:
    return tok == script or tok.endswith("/" + script)


def _classify_argv(argv: list[str]) -> str | None:
    """Return "supervisor", "autopilot" or None for a decoded argv."""
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return None
    if any(_matches_script(t, _SUPERVISOR_SCRIPT) for t in argv[1:]):
        return "supervisor"
    for i in range(1, len(argv)):
        if _matches_script(argv[i], _AUTOPILOT_SCRIPT) and "start" in argv[i + 1:]:
            return "autopilot"
    return None


def _read_argv(pid: int, proc_root: Path) -> list[str] | None:
    """argv of pid, or None when the process is gone."""
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]


def _self_and_ancestors(proc_root: Path) -> set[int]:
    seen: set[int] = set()
    pid = os.getpid()
    while pid > 0 and pid not in seen:
        seen.add(pid)
        try:
            stat = (proc_root / str(pid) / "stat").read_text(errors="replace")
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
        if pid == 1:
            seen.add(1)
            break
    return seen


def find_live_autopilot_pids(proc_root: Path = Path("/proc")) -> dict[str, list[int]]:
    """Scan proc_root for live supervisor/autopilot python processes (no pgrep)."""
    excluded = _self_and_ancestors(proc_root)
    found: dict[str, list[int]] = {"supervisor": [], "autopilot": []}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) in excluded:
            continue
        pid = int(entry.name)
        try:
            argv = _read_argv(pid, proc_root)
        except OSError:
            continue
        kind = _classify_argv(argv or [])
        if kind:
            found[kind].append(pid)
    for pids in found.values():
        pids.sort()
    return found


def _lock_held(lock_path: Path) -> bool:
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def stop_and_wait_autopilot(
    pids: dict[str, list[int]],
    *,
    lock_path: Path,
    timeout_s: float = 600.0,
    poll_interval_s: float = 2.0,
    proc_root: Path = Path("/proc"),
) -> tuple[bool, list[int], bool]:
    """SIGTERM supervisor(s) (else autopilot) and wait for exit + lock release.

    Returns (ok, remaining_pids, lock_held). Never uses SIGKILL/killpg.
    """
    tracked = sorted(set(pids.get("supervisor", [])) | set(pids.get("autopilot", [])))
    targets = pids.get("supervisor") or pids.get("autopilot") or []
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            return False, tracked, _lock_held(lock_path)
    deadline = time.monotonic() + timeout_s
    while True:
        remaining: list[int] = []
        for pid in tracked:
            try:
                argv = _read_argv(pid, proc_root)
            except PermissionError:
                return False, [pid], _lock_held(lock_path)
            if argv is None or _classify_argv(argv) is None:
                continue
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except PermissionError:
                return False, [pid], _lock_held(lock_path)
            remaining.append(pid)
        held = _lock_held(lock_path)
        if not remaining and not held:
            return True, [], False
        if time.monotonic() >= deadline:
            return False, remaining, held
        time.sleep(poll_interval_s)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _env_subset(env: dict[str, str]) -> dict[str, str]:
    keys = set(AUTHORITY_ENV)
    keys.update(LOCAL_PLANNER_DEFAULT_ENV)
    keys.add(EXPLICIT_PARENT_ID_ENV)
    keys.add(REPO_READINESS_PICKUP_ENV)
    keys.update(W21_ENV_KEYS)
    keys.update(ROSTER_ENV_KEYS)
    return {key: env[key] for key in sorted(keys) if key in env}


def _payload(
    *,
    command: list[str],
    env: dict[str, str],
    log_path: Path,
    pid: int | None = None,
    child_command: list[str] | None = None,
    supervised: bool = False,
) -> dict[str, Any]:
    return {
        "pid": pid,
        "cwd": str(ORCH_ROOT),
        "command": command,
        "child_command": child_command or command,
        "supervised": supervised,
        "log_path": str(log_path),
        "env": _env_subset(env),
        "w21": w21_report(env),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start AutoPilot with the Fable authority/tool-sentinel env."
    )
    parser.add_argument("--max-trials", type=int, default=3000)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Do not refuse when a live autopilot.py start process is detected.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command/env payload without starting a process.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        default=False,
        help="SIGTERM verified live supervisor/autopilot PIDs, wait for exit + lock release.",
    )
    parser.add_argument(
        "--replace-timeout-s",
        type=float,
        default=600.0,
        help="Max seconds to wait for --replace drain before exit 76.",
    )
    parser.add_argument(
        "--no-supervisor",
        action="store_true",
        help="Start autopilot.py directly without the bounded supervisor/death ledger.",
    )
    parser.add_argument("--supervisor-max-restarts", type=int, default=3)
    parser.add_argument("--supervisor-restart-delay-s", type=float, default=30.0)
    parser.add_argument(
        "--planner-roster",
        type=Path,
        default=DEFAULT_ROSTER,
        help="Sealed planner provider/model/effort roster for this full launch.",
    )
    parser.add_argument(
        "--w21",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Opt-in W-21 env flag (repeatable); see W21_ENV_KEYS. Unset = inactive.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help=(
            "Print read-only stale-daemon restart advice and exit nonzero "
            "unless the live PID is age-verified against current code."
        ),
    )
    parser.add_argument(
        "autopilot_args",
        nargs=argparse.REMAINDER,
        help="Additional args appended after 'autopilot.py start --max-trials N'.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.preflight:
        from autopilot_restart_advisor import (  # type: ignore
            build_restart_advice,
        )
        from phase_status import build_phase_health_report  # type: ignore

        advice = build_restart_advice(
            build_phase_health_report(require_current_code=True),
            max_trials=args.max_trials,
        )
        print(json.dumps(advice, indent=2, sort_keys=True))
        return 0 if advice.get("pid_age_verified_landed") else 1

    try:
        env = apply_w21_overrides(
            authority_env(planner_roster=args.planner_roster), args.w21
        )
    except ValueError as exc:
        print(f"W-21 env refused: {exc}", file=sys.stderr)
        return 2
    extra_args = list(args.autopilot_args or [])
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    child_command = build_command(args.max_trials, extra_args)
    command = (
        child_command
        if args.no_supervisor
        else build_supervisor_command(
            child_command,
            max_restarts=args.supervisor_max_restarts,
            restart_delay_s=args.supervisor_restart_delay_s,
        )
    )
    log_path = args.log_dir / f"autopilot_authority_{_timestamp()}.log"

    if args.replace:
        found = find_live_autopilot_pids()
        if args.dry_run:
            print(
                "--replace --dry-run: would SIGTERM " + json.dumps(found, sort_keys=True),
                file=sys.stderr,
            )
        elif found["supervisor"] or found["autopilot"]:
            ok, remaining, held = stop_and_wait_autopilot(
                found, lock_path=LOCK_PATH, timeout_s=args.replace_timeout_s
            )
            if not ok:
                print(
                    f"--replace timed out: live pids={remaining} lock_held={held}",
                    file=sys.stderr,
                )
                return REPLACE_TIMEOUT_EXIT

    live = live_autopilot_processes()
    if live and not args.allow_existing and not args.dry_run:
        print(
            "Refusing to start another AutoPilot; live process(es):\n" + "\n".join(live),
            file=sys.stderr,
        )
        return RUNNING_REFUSAL_EXIT

    supervised = not args.no_supervisor
    payload = _payload(
        command=command,
        child_command=child_command,
        supervised=supervised,
        env=env,
        log_path=log_path,
    )
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("ab", buffering=0)
    try:
        proc = subprocess.Popen(
            command,
            cwd=ORCH_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()

    print(
        json.dumps(
            _payload(
                command=command,
                child_command=child_command,
                supervised=supervised,
                env=env,
                log_path=log_path,
                pid=proc.pid,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
