"""Shared Claude CLI subprocess runner for AutoPilot species (B4-06).

Passes prompts over stdin (avoiding Linux MAX_ARG_STRLEN / E2BIG at 128 KiB),
starts the child in its own process group, kills the entire group and reaps it
on timeout, and turns OSError (including FileNotFoundError and E2BIG) into a
logged empty-string skip.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import signal
import subprocess

log = logging.getLogger(__name__)


def _kill_and_reap(proc: subprocess.Popen[str]) -> None:
    """Terminate the child's process group (falling back to proc.kill) and reap."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, AttributeError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.communicate(timeout=5)
    except Exception:
        pass


def run_claude(
    prompt: str,
    *,
    allowed_tools: str,
    timeout: int,
    session_id: str | None = None,
    cwd: Path | str | None = None,
) -> tuple[str, str | None]:
    """Invoke ``claude -p`` with ``prompt`` passed on stdin.

    Returns ``(response_text, session_id)``. On failure, timeout, or OSError,
    returns ``("", session_id)``.
    """
    cmd = [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--allowedTools",
        allowed_tools,
    ]
    if session_id:
        cmd.extend(["--resume", session_id])

    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            cwd=str(cwd) if cwd is not None else None,
        )
        stdout, stderr = proc.communicate(input=prompt, timeout=timeout)

        if proc.returncode != 0:
            log.error(
                "Claude CLI failed (rc=%d): %s",
                proc.returncode,
                (stderr or "")[:500],
            )
            return "", session_id

        try:
            response = json.loads(stdout)
            new_session_id = response.get("session_id", session_id)
            return response.get("result", stdout), new_session_id
        except json.JSONDecodeError:
            return stdout, session_id

    except subprocess.TimeoutExpired:
        if proc is not None:
            _kill_and_reap(proc)
        log.error("Claude CLI timed out after %ds", timeout)
        return "", session_id
    except FileNotFoundError:
        log.error("Claude CLI not found. Ensure 'claude' is on PATH.")
        return "", session_id
    except OSError as exc:
        log.error("Claude CLI invocation failed with OSError: %s", exc)
        return "", session_id
