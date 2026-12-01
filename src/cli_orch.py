#!/usr/bin/env python3
"""Unified orchestration CLI.

Routes to various subcommand modules:
  orch sessions ...  -> Session management
  orch run ...       -> Run tasks
  orch stack ...     -> Server stack management
  orch status        -> Quick status

Usage:
    orch sessions list [--status STATUS]
    orch sessions search QUERY
    orch sessions resume SESSION_ID
    orch run "task description"
    orch status
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from src.registry.stack_priors import (
    live_stack_default_launch_role_records,
    stack_prior_primary_port,
    stack_prior_serving,
)
from src.roles import Role

logger = logging.getLogger(__name__)

DEFAULT_STACK_PRIORS_PATH = Path(__file__).parent.parent / "orchestration" / "derived" / "stack_priors.yaml"

# Lazy-loaded manifest tables (A5-03: avoid top-level src -> scripts.server import).
# Kept as module attributes so unit tests can monkeypatch them directly.
HOT_SERVERS: list[dict] | None = None
WARM_SERVERS: list[dict] | None = None
ROLE_LAUNCH_META: dict[str, dict] | None = None


def _get_role_launch_meta() -> dict[str, dict]:
    if ROLE_LAUNCH_META is not None:
        return ROLE_LAUNCH_META
    from scripts.server.stack_manifest import ROLE_LAUNCH_META as manifest_meta

    return manifest_meta


def _get_manifest_servers() -> list[dict]:
    hot = HOT_SERVERS
    warm = WARM_SERVERS
    if hot is None or warm is None:
        from scripts.server.stack_manifest import (
            HOT_SERVERS as manifest_hot,
            WARM_SERVERS as manifest_warm,
        )

        if hot is None:
            hot = manifest_hot
        if warm is None:
            warm = manifest_warm
    return list(hot) + list(warm)


def _fallback_status_role_mode(role: str) -> str | None:
    canonical = Role.from_string(role) or role
    launch_meta = _get_role_launch_meta().get(str(canonical))
    if not isinstance(launch_meta, dict):
        return None
    mode = launch_meta.get("mode")
    return mode if isinstance(mode, str) else None


def _fallback_status_includes_role(role: str) -> bool:
    return _fallback_status_role_mode(role) != "embedding"


def _fallback_status_targets() -> list[tuple[str, int]]:
    names_by_port: dict[int, list[str]] = {}
    for server in _get_manifest_servers():
        if not isinstance(server, dict):
            continue
        port = server.get("port")
        roles = server.get("roles")
        if not isinstance(port, int) or not isinstance(roles, list):
            continue
        visible_roles = [
            str(Role.from_string(role) or role)
            for role in roles
            if isinstance(role, str) and _fallback_status_includes_role(role)
        ]
        if not visible_roles:
            continue
        names_by_port.setdefault(port, []).extend(visible_roles)
    return [
        ("/".join(sorted(set(names))), port)
        for port, names in sorted(names_by_port.items())
    ]


def _stack_status_targets(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS_PATH,
) -> list[tuple[str, int]]:
    roles = live_stack_default_launch_role_records(stack_priors_path)
    if not roles:
        return _fallback_status_targets()

    names_by_port: dict[int, list[str]] = {}
    for role, record in roles.items():
        serving = stack_prior_serving(record)
        port = stack_prior_primary_port(serving)
        if port is None:
            continue
        names_by_port.setdefault(port, []).append(role)

    if not names_by_port:
        return _fallback_status_targets()
    return [
        ("/".join(sorted(names)), port)
        for port, names in sorted(names_by_port.items())
    ]


def main() -> int:
    """Main entry point for orch CLI."""
    parser = argparse.ArgumentParser(
        prog="orch",
        description="Hierarchical orchestration CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Subcommands:
  sessions    Manage conversation sessions
  run         Execute orchestration tasks
  stack       Manage server stack
  status      Show system status

Examples:
  orch sessions list --status active
  orch sessions resume abc123
  orch run "Write a Python function"
  orch status
        """,
    )

    parser.add_argument(
        "subcommand",
        nargs="?",
        choices=["sessions", "run", "stack", "status", "help"],
        help="Subcommand to run",
    )

    parser.add_argument(
        "args",
        nargs="*",
        help="Arguments for subcommand",
    )

    # Parse just the first argument to determine subcommand
    args, remaining = parser.parse_known_args()

    if not args.subcommand or args.subcommand == "help":
        parser.print_help()
        return 0

    # Combine args.args and remaining (for different parsing behaviors)
    subcommand_args = (args.args or []) + remaining

    # Route to subcommand
    if args.subcommand == "sessions":
        from src.cli_sessions import main as sessions_main

        # Reconstruct sys.argv for the subcommand
        sys.argv = ["orch sessions"] + subcommand_args
        return sessions_main()

    elif args.subcommand == "run":
        from src.cli import main as cli_main

        sys.argv = ["orch run"] + subcommand_args
        return cli_main()

    elif args.subcommand == "stack":
        # Delegate to orchestrator_stack.py
        script_path = Path(__file__).parent.parent / "scripts" / "server" / "orchestrator_stack.py"
        if script_path.exists():
            cmd = [sys.executable, str(script_path)] + subcommand_args
            return subprocess.run(cmd).returncode
        else:
            print(f"Stack script not found: {script_path}", file=sys.stderr)
            return 1

    elif args.subcommand == "status":
        return cmd_status()

    return 1


def cmd_status() -> int:
    """Show quick system status."""
    import urllib.request
    import urllib.error

    print()
    print("=" * 50)
    print("ORCHESTRATOR STATUS")
    print("=" * 50)
    print()

    # Check orchestrator API
    try:
        with urllib.request.urlopen("http://localhost:8000/health", timeout=3) as resp:
            if resp.status == 200:
                print("  Orchestrator API:  \033[92m● Running\033[0m (port 8000)")
            else:
                print("  Orchestrator API:  \033[91m✗ Error\033[0m")
    except (urllib.error.URLError, TimeoutError):
        print("  Orchestrator API:  \033[90m○ Offline\033[0m")

    # Check llama-server ports from generated stack priors.
    for name, port in _stack_status_targets():
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    print(f"  {name:<20} \033[92m● Running\033[0m (port {port})")
        except (urllib.error.URLError, TimeoutError):
            pass  # Don't show offline servers

    print()

    # Check session store
    try:
        from src.session import SQLiteSessionStore

        store = SQLiteSessionStore()
        sessions = store.list_sessions(limit=5)
        active = sum(1 for s in sessions if s.status.value == "active")
        total = len(sessions)

        print(f"  Sessions:          {active} active / {total} recent")
    except Exception as e:
        logger.debug("Session store error: %s", e)
        print(f"  Sessions:          \033[91m✗ Error\033[0m ({e})")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
