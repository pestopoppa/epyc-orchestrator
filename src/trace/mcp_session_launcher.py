"""Per-session MCP stdio launcher binding ``ORCHESTRATOR_MCP_SESSION_ID`` (UTM-B1-MCP-SESSION).

The ``ms.*`` trace-navigation tools read their session from the launch environment, never from
a client argument. This module is the launch side: it resolves exactly one valid session id
(explicit, session file, trace-writer env, or an explicitly requested fresh one), fails closed
otherwise, and pins the id in the child environment. It never opens or mutates any trace DB.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.trace.mcp_tools import BOUND_SESSION_ENV

TRACE_SESSION_ENV = "ORCHESTRATOR_TRACE_SESSION_ID"
TRACE_DB_ENV = "ORCHESTRATOR_TRACE_DB_PATH"
NAVIGATION_FLAG_ENV = "ORCHESTRATOR_TRACE_NAVIGATION_TOOLS"
SERVER_MODULE = "src.mcp_server"
REPO_ROOT = Path(__file__).resolve().parents[2]

_MAX_LEN = 128
_VALID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")


class SessionBindingError(ValueError):
    """No valid session could be bound; the launcher refuses to start."""


def validate_session_id(value: object) -> str:
    """Return the stripped id or raise: non-empty, bounded, no control chars or path syntax."""
    if not isinstance(value, str):
        raise SessionBindingError("session id must be a string")
    sid = value.strip()
    if not sid:
        raise SessionBindingError("session id is empty; refusing to launch an unbound MCP server")
    if any(ord(c) < 32 or ord(c) == 127 for c in sid):
        raise SessionBindingError("session id contains control characters")
    if len(sid) > _MAX_LEN:
        raise SessionBindingError(f"session id longer than {_MAX_LEN} characters")
    if ".." in sid or "/" in sid or "\\" in sid:
        raise SessionBindingError("session id contains path-traversal syntax")
    if not _VALID.match(sid):
        raise SessionBindingError("session id has characters outside [A-Za-z0-9._:-]")
    return sid


def new_session_id() -> str:
    return f"mcp-{uuid.uuid4().hex}"


def _read_session_file(path: Path | str) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SessionBindingError(f"cannot read session file {path}: {exc}") from exc
    return validate_session_id(text)


def resolve_session_id(
    *,
    session_id: str | None = None,
    session_file: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    new_session: bool = False,
    write_session_file: Path | str | None = None,
) -> str:
    """Pick the session by precedence: explicit > file > trace env > (only if asked) fresh."""
    env = os.environ if env is None else env
    if session_id is not None:
        sid = validate_session_id(session_id)
    elif session_file is not None:
        sid = _read_session_file(session_file)
    elif new_session:
        sid = new_session_id()
    elif TRACE_SESSION_ENV in env:
        sid = validate_session_id(env[TRACE_SESSION_ENV])
    else:
        raise SessionBindingError(
            f"no session bound: pass --session-id/--session-file, set {TRACE_SESSION_ENV}, "
            "or request --new-session"
        )
    if write_session_file is not None:
        path = Path(write_session_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sid + "\n", encoding="utf-8")
    return sid


def build_session_mcp_config(
    session_id: str,
    *,
    server_name: str = "orchestrator",
    trace_db_path: Path | str | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """A ``.mcp.json``-compatible ``{server_name: entry}`` mapping with the session pinned."""
    sid = validate_session_id(session_id)
    if not isinstance(server_name, str) or not server_name.strip():
        raise SessionBindingError("server name must be non-empty")
    env: dict[str, str] = {
        "PYTHONPATH": str(REPO_ROOT),
        NAVIGATION_FLAG_ENV: "1",
        BOUND_SESSION_ENV: sid,
    }
    if trace_db_path is not None:
        env[TRACE_DB_ENV] = str(trace_db_path)
    return {
        server_name: {
            "command": python_executable or sys.executable,
            "args": ["-m", SERVER_MODULE],
            "env": env,
        }
    }


def build_session_mcp_launch_spec(
    session_id: str,
    *,
    server_name: str = "orchestrator",
    trace_db_path: Path | str | None = None,
    python_executable: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Exact spawn spec: ``argv``, full child ``env`` (bound id always wins), and ``cwd``."""
    entry = build_session_mcp_config(
        session_id,
        server_name=server_name,
        trace_db_path=trace_db_path,
        python_executable=python_executable,
    )[server_name]
    env = dict(os.environ if base_env is None else base_env)
    env.update(entry["env"])
    return {
        "argv": [entry["command"], *entry["args"]],
        "env": env,
        "cwd": str(REPO_ROOT),
        "session_id": entry["env"][BOUND_SESSION_ENV],
    }


def launch_session_mcp(
    session_id: str,
    *,
    server_name: str = "orchestrator",
    trace_db_path: Path | str | None = None,
    python_executable: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any] | int:
    """Dry run: return the public spec (child env limited to the pinned keys). Else run the
    server on inherited stdio and return its exit code."""
    spec = build_session_mcp_launch_spec(
        session_id,
        server_name=server_name,
        trace_db_path=trace_db_path,
        python_executable=python_executable,
    )
    if dry_run:
        entry = build_session_mcp_config(
            session_id,
            server_name=server_name,
            trace_db_path=trace_db_path,
            python_executable=python_executable,
        )[server_name]
        return {
            "argv": spec["argv"],
            "cwd": spec["cwd"],
            "env": entry["env"],
            "session_id": spec["session_id"],
            "mcpServers": {server_name: entry},
        }
    return subprocess.call(spec["argv"], env=spec["env"], cwd=spec["cwd"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id")
    parser.add_argument("--session-file")
    parser.add_argument("--new-session", action="store_true")
    parser.add_argument("--write-session-file")
    parser.add_argument("--server-name", default="orchestrator")
    parser.add_argument("--trace-db-path")
    parser.add_argument("--python-executable")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        sid = resolve_session_id(
            session_id=args.session_id,
            session_file=args.session_file,
            new_session=args.new_session,
            write_session_file=args.write_session_file,
        )
        result = launch_session_mcp(
            sid,
            server_name=args.server_name,
            trace_db_path=args.trace_db_path,
            python_executable=args.python_executable,
            dry_run=args.dry_run,
        )
    except SessionBindingError as exc:
        print(f"mcp_session_launcher: refusing to launch: {exc}", file=sys.stderr)
        return 2
    if isinstance(result, dict):
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    return result


if __name__ == "__main__":
    raise SystemExit(main())
