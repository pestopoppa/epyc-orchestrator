"""Stdlib-only durable I/O and strict-JSON helpers for autopilot (B3-19).

Centralizes:
- ``json_sanitize`` / ``strict_dumps`` (replaces NaN/±Inf with None, allow_nan=False)
- ``atomic_write_text`` / ``atomic_write_json`` (per-pid temp file, flush, fsync, os.replace)
- ``repair_torn_tail`` / ``append_jsonl_durable`` (torn-tail repair + flock + fsync append)
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("autopilot.durable_io")


def json_sanitize(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN / ±Inf) with None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(value) for value in obj]
    return obj


def strict_dumps(
    obj: Any,
    *,
    indent: int | None = None,
    default: Any = None,
    sort_keys: bool = False,
) -> str:
    """Serialize ``obj`` as strict JSON (no bare NaN/Infinity tokens)."""
    return json.dumps(
        json_sanitize(obj),
        indent=indent,
        default=default,
        sort_keys=sort_keys,
        allow_nan=False,
    )


def atomic_write_text(path: Path, text: str, *, fsync: bool = True) -> None:
    """Atomically write UTF-8 text via a per-PID sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        if fsync:
            os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    indent: int = 2,
    default: Any = str,
    trailing_newline: bool = False,
    fsync: bool = True,
) -> None:
    """Atomically write strict JSON via ``atomic_write_text``."""
    text = strict_dumps(payload, indent=indent, default=default)
    if trailing_newline:
        text += "\n"
    atomic_write_text(path, text, fsync=fsync)


def repair_torn_tail(path: Path) -> bool:
    """Truncate a torn/incomplete final line from a JSONL file if present.

    Returns True if a torn tail was detected and truncated, False otherwise.
    Only touches the final line; mid-file corruption is left untouched for
    readers to surface explicitly.
    """
    if not path.exists():
        return False
    size = path.stat().st_size
    if size == 0:
        return False
    with open(path, "r+b") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            if end == 0:
                return False
            # Read backwards to find the last newline before EOF.
            fh.seek(max(0, end - 1))
            last_byte = fh.read(1)
            if last_byte == b"\n":
                # Check whether the last complete line is valid JSON.
                pos = end - 2
                while pos >= 0:
                    fh.seek(pos)
                    if fh.read(1) == b"\n":
                        break
                    pos -= 1
                line_start = pos + 1
                fh.seek(line_start)
                tail = fh.read(end - line_start).strip()
                if not tail:
                    return False
                try:
                    json.loads(tail.decode("utf-8"))
                    return False
                except (UnicodeDecodeError, json.JSONDecodeError):
                    log.warning("Repairing malformed trailing line in %s (offset %d)", path, line_start)
                    fh.truncate(line_start)
                    fh.flush()
                    os.fsync(fh.fileno())
                    return True
            # No trailing newline: find start of the unterminated line.
            pos = end - 1
            while pos >= 0:
                fh.seek(pos)
                if fh.read(1) == b"\n":
                    break
                pos -= 1
            line_start = pos + 1
            fh.seek(line_start)
            tail = fh.read(end - line_start).strip()
            if tail:
                try:
                    json.loads(tail.decode("utf-8"))
                    # Complete JSON line missing its trailing newline — append '\n'.
                    fh.seek(0, os.SEEK_END)
                    fh.write(b"\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                    return False
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
            log.warning("Truncating torn tail in %s (offset %d -> %d)", path, line_start, end)
            fh.truncate(line_start)
            fh.flush()
            os.fsync(fh.fileno())
            return True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def append_jsonl_durable(path: Path, line: str) -> None:
    """Repair any torn tail, then append a single JSONL line under flock + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_torn_tail(path)
    payload = line if line.endswith("\n") else line + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
