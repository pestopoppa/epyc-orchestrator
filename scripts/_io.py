"""Shared I/O helpers for scripts/ (A5-13 JSONL reader, A5-14 atomic writes).

Stdlib-only leaf module so any script under ``scripts/`` can import it without
pulling in ``src`` or launcher state.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal


def read_jsonl(
    path: Path,
    *,
    missing_ok: bool = False,
    non_object: Literal["raise", "skip", "keep"] = "raise",
    allow_empty: bool = True,
    annotate_line: bool = False,
    errors: str = "strict",
    error_cls: type[BaseException] = ValueError,
) -> list[Any]:
    """Read a JSONL file with explicit, behavior-preserving semantics.

    Parameters
    ----------
    path:
        Path to the ``.jsonl`` file.
    missing_ok:
        When True, return ``[]`` if ``path`` does not exist.
    non_object:
        How to handle parsed JSON values that are not ``dict`` instances:
        ``"raise"`` raises ``error_cls``, ``"skip"`` ignores them, ``"keep"``
        appends them unchanged.
    allow_empty:
        When False, raise ``error_cls(f"{path}: no rows")`` if no rows were read.
    annotate_line:
        When True, set ``row["_source_line"] = lineno`` on each dict row.
    errors:
        Text decoding error handler passed to ``path.open`` (e.g. ``"strict"``
        or ``"replace"``).
    error_cls:
        Exception class raised for validation errors (default ``ValueError``;
        callers may pass ``SystemExit`` to preserve CLI exit behavior).
    """
    if missing_ok and not path.exists():
        return []
    rows: list[Any] = []
    with path.open("r", encoding="utf-8", errors=errors) as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise error_cls(f"{path}:{line_number}: invalid JSONL row: {exc}") from exc
            if not isinstance(raw, dict):
                if non_object == "raise":
                    raise error_cls(f"{path}:{line_number}: row must be an object")
                if non_object == "skip":
                    continue
            elif annotate_line:
                raw["_source_line"] = line_number
            rows.append(raw)
    if not allow_empty and not rows:
        raise error_cls(f"{path}: no rows")
    return rows


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    fsync: bool = True,
    fsync_dir: bool = False,
    mode: int | None = None,
) -> None:
    """Write ``data`` to ``path`` atomically using a PID+UUID temp file.

    Cleans up the temp file if writing or replacing fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
        if fsync_dir:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(
    path: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = True,
    fsync_dir: bool = False,
    mode: int | None = None,
) -> None:
    """Write text to ``path`` atomically using a PID+UUID temp file."""
    atomic_write_bytes(
        path,
        content.encode(encoding),
        fsync=fsync,
        fsync_dir=fsync_dir,
        mode=mode,
    )


def atomic_write_json(
    path: Path,
    payload: Mapping[str, Any] | list[Any],
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    trailing_newline: bool = True,
    fsync: bool = True,
    fsync_dir: bool = False,
    mode: int | None = None,
) -> None:
    """Serialize ``payload`` as JSON and write it to ``path`` atomically."""
    text = json.dumps(payload, indent=indent, sort_keys=sort_keys)
    if trailing_newline:
        text += "\n"
    atomic_write_text(
        path,
        text,
        fsync=fsync,
        fsync_dir=fsync_dir,
        mode=mode,
    )
