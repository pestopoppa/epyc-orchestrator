#!/usr/bin/env python3
"""W-31: verify every uvicorn API worker has the same stack-relevant environment.

Usage (after a stack relaunch):  python3 scripts/server/uvicorn_env_parity.py

Reads ``/proc/<pid>/environ``, which is the environment each worker was exec'd
with. Later in-process ``os.environ`` mutations are not visible there.
Exit status: 0 on parity, 1 on any failure, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

# Catalogued from start_orchestrator() in orchestrator_stack.py.
DEFAULT_PREFIXES: tuple[str, ...] = (
    "ORCHESTRATOR_",
    "EPYC_",
    "HF_",
    "LLAMA_",
    "FRONTDOOR_VERIFIER_",
    "AUTOPILOT_",
    "OMP_",
    "KMP_",
)
DEFAULT_EXACT_KEYS: tuple[str, ...] = (
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "TMPDIR",
    "PATH",
    "LD_LIBRARY_PATH",
)
DEFAULT_EXPECTED_WORKERS = 6
APP_SPEC = "src.api:app"
_SECRET_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY")


def parse_proc_environ(raw: bytes) -> dict[str, str]:
    """Parse NUL-delimited environ bytes, skipping entries without ``KEY=``."""
    env: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        key, sep, value = entry.partition(b"=")
        if key and sep:
            # First occurrence wins, matching getenv().
            env.setdefault(
                key.decode("utf-8", "surrogateescape"),
                value.decode("utf-8", "surrogateescape"),
            )
    return env


def _display(key: str, value: str | None) -> str | None:
    """Replace secret values with a digest so reports stay safe to paste."""
    secret = any(marker in key.upper() for marker in _SECRET_MARKERS)
    # HF_TOKEN_PATH and TOKEN_BUDGET names hold paths/limits, not credentials.
    if value is None or not secret or key.endswith(("_PATH", "_BUDGET", "_BUDGET_CAP")):
        return value
    digest = hashlib.sha256(value.encode("utf-8", "surrogateescape")).hexdigest()[:12]
    return f"<redacted sha256:{digest}>"


def check_worker_env_parity(
    envs_by_pid: Mapping[int, Mapping[str, str]],
    *,
    prefixes: tuple[str, ...] = DEFAULT_PREFIXES,
    exact_keys: tuple[str, ...] = DEFAULT_EXACT_KEYS,
    expected_workers: int | None = None,
    unreadable_pids: Iterable[int] = (),
) -> dict[str, Any]:
    """Compare stack-relevant keys across workers; fail closed.

    ``ok`` is False if there are no workers, no keys to compare, any unreadable
    PID, a worker-count mismatch, or any differing or missing key.
    """
    unreadable = sorted(set(unreadable_pids))
    readable = sorted(set(envs_by_pid) - set(unreadable))
    checked = sorted(
        {
            key
            for pid in readable
            for key in envs_by_pid[pid]
            if key in exact_keys or key.startswith(prefixes)
        }
    )
    diffs: dict[str, dict[int, str | None]] = {}
    for key in checked:
        values = {pid: envs_by_pid[pid].get(key) for pid in readable}
        if len(set(values.values())) > 1:
            diffs[key] = {pid: _display(key, value) for pid, value in values.items()}
    count = len(readable) + len(unreadable)
    return {
        "ok": bool(checked)
        and not diffs
        and not unreadable
        and (expected_workers is None or count == expected_workers),
        "worker_count": count,
        "expected_workers": expected_workers,
        "checked_keys": checked,
        "diffs": diffs,
        "unreadable_pids": unreadable,
    }


def _cmdline(proc_root: Path, pid: int) -> list[str]:
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _ppid(proc_root: Path, pid: int) -> int | None:
    try:
        stat = (proc_root / str(pid) / "stat").read_bytes()
        # comm may contain spaces or ')', so split after the last ')'.
        return int(stat.rpartition(b")")[2].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def discover_uvicorn_worker_pids(
    master_pid: int | None = None, proc_root: Path = Path("/proc")
) -> list[int]:
    """Return PIDs of the uvicorn master's multiprocessing-spawn children.

    The resource tracker and other subprocesses are not workers. Without
    ``master_pid``, the single ``uvicorn src.api:app`` process is used; none
    yields ``[]`` and more than one raises ``RuntimeError``.
    """
    pids = sorted(int(p.name) for p in proc_root.iterdir() if p.name.isdigit())
    if master_pid is None:
        masters = []
        for pid in pids:
            args = _cmdline(proc_root, pid)
            # Match whole argv items so a shell quoting the command is ignored.
            if APP_SPEC in args and any(Path(a).name == "uvicorn" for a in args):
                masters.append(pid)
        if len(masters) > 1:
            raise RuntimeError(f"multiple uvicorn masters {masters}; pass --master-pid")
        if not masters:
            return []
        master_pid = masters[0]
    return [
        pid
        for pid in pids
        if _ppid(proc_root, pid) == master_pid
        and any("spawn_main" in arg for arg in _cmdline(proc_root, pid))
    ]


def read_worker_envs(
    pids: Iterable[int], proc_root: Path = Path("/proc")
) -> tuple[dict[int, dict[str, str]], list[int]]:
    """Return ``(envs_by_pid, unreadable_pids)``; an empty environ is unreadable."""
    envs: dict[int, dict[str, str]] = {}
    unreadable: list[int] = []
    for pid in pids:
        try:
            env = parse_proc_environ((proc_root / str(pid) / "environ").read_bytes())
        except OSError:
            env = {}
        if env:
            envs[pid] = env
        else:
            unreadable.append(pid)
    return envs, unreadable


def _format_report(result: Mapping[str, Any]) -> str:
    lines = [
        f"W-31 env parity: {'PASS' if result['ok'] else 'FAIL'}",
        f"workers: {result['worker_count']} (expected {result['expected_workers']})",
        f"checked keys: {len(result['checked_keys'])}",
    ]
    if result.get("error"):
        lines.append(f"error: {result['error']}")
    if result["unreadable_pids"]:
        lines.append(f"unreadable pids: {result['unreadable_pids']}")
    for key, values in result["diffs"].items():
        lines.append(f"DIFF {key}")
        lines.extend(
            f"  pid {pid}: {'<missing>' if value is None else repr(value)}"
            for pid, value in values.items()
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, proc_root: Path = Path("/proc")) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--pids", type=int, nargs="+", help="worker PIDs to compare")
    target.add_argument("--master-pid", type=int, help="uvicorn master PID")
    parser.add_argument("--expected-workers", type=int, default=DEFAULT_EXPECTED_WORKERS)
    parser.add_argument("--prefixes", nargs="+", default=DEFAULT_PREFIXES)
    parser.add_argument("--json", action="store_true", help="emit the result as JSON")
    args = parser.parse_args(argv)

    error = None
    pids: list[int] = []
    try:
        pids = (
            sorted(set(args.pids))
            if args.pids
            else discover_uvicorn_worker_pids(args.master_pid, proc_root)
        )
    except (OSError, RuntimeError) as exc:
        error = str(exc)
    if not pids and error is None:
        error = "no uvicorn workers found"
    envs, unreadable = read_worker_envs(pids, proc_root)
    result = check_worker_env_parity(
        envs,
        prefixes=tuple(args.prefixes),
        expected_workers=args.expected_workers,
        unreadable_pids=unreadable,
    )
    if error:
        result["error"] = error
    print(json.dumps(result, indent=2) if args.json else _format_report(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
