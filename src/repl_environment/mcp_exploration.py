"""Bounded MCP exploration adapters over shared REPL exploration primitives.

Unifies the orchestrator MCP server's ``code_search``, ``peek``/``read_range``,
``grep``, and ``peek_grep`` tools with ``exploration_core``, ``code_search``, and
``task_root.resolve_task_path`` using the autokernel seat's bounded byte/line caps.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any

from src.repl_environment import exploration_core, knowledge_fence, safe_regex
from src.repl_environment.code_search import (
    COLGREP_BIN,
    COLGREP_DEFAULT_ALPHA,
    lexical_code_search,
)
from src.repl_environment.task_root import (
    get_task_root,
    request_scope,
    resolve_task_path,
    task_root_active,
)

# Seat-aligned output and traversal bounds (matching autokernel actor defaults).
MAX_FILE_BYTES = exploration_core.MAX_FILE_BYTES
READ_DEFAULT_LINES = 120
READ_MAX_LINES = exploration_core.READ_MAX_LINES
READ_MAX_LINE_CHARS = exploration_core.READ_MAX_LINE_CHARS
PEEK_DEFAULT_CHARS = 500
PEEK_MAX_CHARS = 12_000
GREP_DEFAULT_HITS = 40
GREP_MAX_HITS = exploration_core.GREP_MAX_HITS
GREP_MAX_CONTEXT = 3
GREP_MAX_LINE_CHARS = exploration_core.GREP_MAX_LINE_CHARS
CODE_SEARCH_DEFAULT_K = 6
CODE_SEARCH_MAX_K = 10
CODE_SEARCH_TIMEOUT_S = 20
MAX_OUTPUT_LINES = 250
MAX_OUTPUT_BYTES = 12_000
MAX_GREP_ENTRIES = 4096
MAX_GREP_TOTAL_BYTES = 16 * 1024 * 1024

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".cache",
    }
)


def _inside(child_real: str, parent_real: str) -> bool:
    try:
        return os.path.commonpath((child_real, parent_real)) == parent_real
    except ValueError:
        return False


def _clamp_int(value: Any, lo: int, hi: int, name: str, notes: list[str]) -> int:
    if isinstance(value, bool):
        raise exploration_core.ExplorationError(f"{name} must be an integer, got {value!r}")
    try:
        v = int(value)
    except (TypeError, ValueError) as exc:
        raise exploration_core.ExplorationError(f"{name} must be an integer, got {value!r}") from exc
    if v > hi:
        notes.append(f"[{name} clamped from {v} to max {hi}]")
        return hi
    if v < lo:
        notes.append(f"[{name} raised from {v} to min {lo}]")
        return lo
    return v


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _cap_output(
    text: str,
    *,
    max_bytes: int = MAX_OUTPUT_BYTES,
    max_lines: int = MAX_OUTPUT_LINES,
) -> str:
    """Enforce hard line and UTF-8 byte caps on MCP tool text output."""
    lines = text.splitlines()
    truncated_reason: str | None = None
    if len(lines) > max_lines:
        keep = max(1, max_lines - 1)
        lines = lines[:keep]
        truncated_reason = f"max_lines={max_lines}"
        text = "\n".join(lines)

    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes and truncated_reason is None:
        return text

    reason = truncated_reason or f"max_bytes={max_bytes}"
    notice = f"[truncated: output capped at {reason}]"
    if len(encoded) > max_bytes:
        notice = f"[truncated: output capped at max_bytes={max_bytes}]"
        notice_bytes = ("\n" + notice).encode("utf-8")
        budget = max(0, max_bytes - len(notice_bytes))
        if budget == 0:
            return notice.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
        clipped = encoded[:budget].decode("utf-8", errors="ignore")
        if "\n" in clipped and len(lines) > 1:
            clipped = clipped.rsplit("\n", 1)[0]
        return f"{clipped}\n{notice}" if clipped else notice
    return f"{text}\n{notice}"


def _resolve_root(root: str) -> str:
    """Resolve ``root`` fail-closed through ``task_root.resolve_task_path``."""
    if not isinstance(root, str) or not root.strip() or "\x00" in root:
        raise exploration_core.ExplorationError("root must be a non-empty directory path")
    raw = root.strip()
    resolved = resolve_task_path(raw)
    scope = request_scope()
    if scope is not None:
        denial = scope.read_denial(resolved)
        if denial is not None:
            raise exploration_core.ExplorationError(denial)
    elif task_root_active():
        active_root = os.path.realpath(str(get_task_root()))
        if not _inside(resolved, active_root):
            raise exploration_core.ExplorationError(
                f"root {raw!r} resolves outside active task_root {active_root}; refused"
            )
    fence_denial = knowledge_fence.check_path(resolved)
    if fence_denial is not None:
        raise exploration_core.ExplorationError(fence_denial)
    if not os.path.isdir(resolved):
        raise exploration_core.ExplorationError(f"root is not an existing directory: {raw!r}")
    return resolved


def _ensure_non_binary_file(real: str, display_path: str) -> None:
    """Verify ``real`` is a regular, <=4 MiB, non-binary file without blocking on FIFOs."""
    fd = os.open(real, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise exploration_core.ExplorationError("bounded exploration requires a regular file")
        if st.st_size > MAX_FILE_BYTES:
            raise exploration_core.ExplorationError(
                f"file exceeds {MAX_FILE_BYTES} byte exploration limit"
            )
        with os.fdopen(fd, "rb", closefd=False) as handle:
            head = handle.read(8192)
        if b"\x00" in head:
            raise exploration_core.ExplorationError(f"{display_path!r} looks binary; refused")
    finally:
        os.close(fd)


def _resolve_target(resolved_root: str, path: str, *, allow_dir: bool = False) -> str:
    """Resolve ``path`` strictly inside ``resolved_root``, refusing escapes and binaries."""
    if not isinstance(path, str) or "\x00" in path:
        raise exploration_core.ExplorationError("path must be a valid string")
    real = exploration_core.resolve_in_root(resolved_root, path)
    scope = request_scope()
    if scope is not None:
        denial = scope.read_denial(real)
        if denial is not None:
            raise exploration_core.ExplorationError(denial)
    fence_denial = knowledge_fence.check_path(real)
    if fence_denial is not None:
        raise exploration_core.ExplorationError(fence_denial)
    if os.path.isdir(real):
        if not allow_dir:
            raise exploration_core.ExplorationError(
                f"{path!r} is a directory; specify a file path"
            )
        return real
    _ensure_non_binary_file(real, path)
    return real


def _is_binary_fast(real: str) -> bool:
    try:
        fd = os.open(real, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return True
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return True
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return b"\x00" in handle.read(8192)
    except OSError:
        return True
    finally:
        os.close(fd)


def mcp_read_range(
    root: str,
    path: str,
    start_line: int = 1,
    num_lines: int = READ_DEFAULT_LINES,
) -> str:
    """Read a bounded numbered line range under ``root``."""
    try:
        resolved_root = _resolve_root(root)
        real = _resolve_target(resolved_root, path, allow_dir=False)
        notes: list[str] = []
        start = _clamp_int(start_line, 1, 10**9, "start_line", notes)
        count = _clamp_int(num_lines, 1, READ_MAX_LINES, "num_lines", notes)
        rendered = exploration_core.read_range(
            resolved_root, real, start_line=start, num_lines=count, max_bytes=MAX_FILE_BYTES
        )
        if notes:
            head, *tail = rendered.splitlines()
            rendered = "\n".join([head, *notes, *tail])
        return _cap_output(rendered)
    except (exploration_core.ExplorationError, FileNotFoundError, IsADirectoryError, OSError, ValueError) as exc:
        return f"ERROR: {exc}"


def mcp_peek(
    root: str,
    path: str,
    n: int = PEEK_DEFAULT_CHARS,
    offset: int = 0,
    start_line: int | None = None,
    num_lines: int = READ_DEFAULT_LINES,
) -> str:
    """Read a bounded character page (or line range when ``start_line`` is set) under ``root``."""
    if start_line is not None:
        return mcp_read_range(root, path, start_line=start_line, num_lines=num_lines)
    try:
        resolved_root = _resolve_root(root)
        _resolve_target(resolved_root, path, allow_dir=False)
        notes: list[str] = []
        chars = _clamp_int(n, 1, PEEK_MAX_CHARS, "n", notes)
        if isinstance(offset, bool):
            raise exploration_core.ExplorationError(f"offset must be an integer, got {offset!r}")
        try:
            off = int(offset)
        except (TypeError, ValueError) as exc:
            raise exploration_core.ExplorationError(f"offset must be an integer, got {offset!r}") from exc
        page = exploration_core.read_file_page(
            resolved_root, path, n=chars, offset=off, max_bytes=MAX_FILE_BYTES
        )
        if "\x00" in page:
            raise exploration_core.ExplorationError(f"{path!r} looks binary; refused")
        if notes:
            page = "\n".join([*notes, page])
        return _cap_output(page)
    except (exploration_core.ExplorationError, FileNotFoundError, IsADirectoryError, OSError, ValueError) as exc:
        return f"ERROR: {exc}"


def _format_grep_matches(
    rel: str,
    result: exploration_core.GrepResult,
    *,
    context: int,
    shown_budget: int,
) -> tuple[list[str], int, int]:
    """Render structured GrepResult matches using ``file:line: text`` format."""
    lines_out: list[str] = []
    shown = 0
    for match in result.matches:
        if shown >= shown_budget:
            break
        start = max(1, match.line_num - context)
        before: list[str] = []
        after: list[str] = []
        for lineno, ctx_line in enumerate(match.context_lines, start):
            if lineno == match.line_num:
                continue
            rendered = f"{rel}:{lineno}- {_cut(ctx_line, GREP_MAX_LINE_CHARS)}"
            if lineno < match.line_num:
                before.append(rendered)
            else:
                after.append(rendered)
        lines_out.extend(before)
        lines_out.append(f"{rel}:{match.line_num}: {_cut(match.line, GREP_MAX_LINE_CHARS)}")
        lines_out.extend(after)
        shown += 1
    return lines_out, result.total, shown


def mcp_grep(
    root: str,
    pattern: str,
    path: str = ".",
    max_hits: int = GREP_DEFAULT_HITS,
    context: int = 0,
    ignore_case: bool = False,
) -> str:
    """Bounded regex search over a file or directory tree under ``root``."""
    try:
        if not isinstance(pattern, str) or not pattern:
            raise exploration_core.ExplorationError("pattern must be non-empty")
        safe_regex.compile(pattern)
        notes: list[str] = []
        mh = _clamp_int(max_hits, 1, GREP_MAX_HITS, "max_hits", notes)
        ctx = _clamp_int(context, 0, GREP_MAX_CONTEXT, "context", notes)
        resolved_root = _resolve_root(root)
        target = _resolve_target(resolved_root, path, allow_dir=True)
        rel_target = os.path.relpath(target, resolved_root)
        rel_target = "." if rel_target == "." else rel_target

        out = [f"grep /{pattern}/ in {rel_target} [python-re]"] + notes
        pending: list[Path] = [Path(target)]
        entries = charged = total = shown = skipped = 0
        partial = False
        is_single_file = os.path.isfile(target)

        while pending:
            current = pending.pop(0)
            try:
                cur_real = exploration_core.resolve_in_root(resolved_root, str(current))
            except (exploration_core.ExplorationError, FileNotFoundError, OSError):
                if is_single_file:
                    raise
                skipped += 1
                continue

            if os.path.isdir(cur_real):
                try:
                    dir_entries = sorted(os.scandir(cur_real), key=lambda e: e.name)
                except OSError:
                    skipped += 1
                    continue
                for entry in dir_entries:
                    entries += 1
                    if entries > MAX_GREP_ENTRIES:
                        partial = True
                        break
                    if entry.name.startswith(".") or entry.is_symlink():
                        skipped += 1
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name in _SKIP_DIRS or entry.name.startswith("build"):
                            continue
                        pending.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        pending.append(Path(entry.path))
                if partial:
                    break
                continue

            try:
                info = os.stat(cur_real)
            except OSError:
                if is_single_file:
                    raise
                skipped += 1
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                if is_single_file:
                    raise exploration_core.ExplorationError(
                        "grep requires a regular file of at most 4 MiB"
                    )
                skipped += 1
                continue
            if _is_binary_fast(cur_real):
                if is_single_file:
                    raise exploration_core.ExplorationError(f"{path!r} looks binary; refused")
                skipped += 1
                continue
            remaining = MAX_GREP_TOTAL_BYTES - charged
            if info.st_size > remaining:
                partial = True
                break
            charged += info.st_size
            rel = os.path.relpath(cur_real, resolved_root)
            res = exploration_core.grep_file(
                resolved_root,
                rel,
                pattern,
                context_lines=ctx,
                max_hits=max(1, mh - shown),
                max_line_chars=GREP_MAX_LINE_CHARS,
                max_context_chars=7 * GREP_MAX_LINE_CHARS,
                max_bytes=min(info.st_size, remaining, MAX_FILE_BYTES),
                ignore_case=ignore_case,
                splitlines=True,
            )
            rendered, file_total, file_shown = _format_grep_matches(
                rel, res, context=ctx, shown_budget=max(0, mh - shown)
            )
            total += file_total
            out.extend(rendered)
            shown += file_shown
            if shown >= mh:
                # Count remaining hits up to a cap or report truncated.
                if total > shown or pending:
                    partial = True
                break

        if total == 0:
            out.append("no matches")
        elif partial or total > mh:
            total_str = f"{total}+" if partial and pending else str(total)
            out.append(
                f"[truncated: showing {min(mh, shown)} of {total_str} matches "
                f"(max_hits cap {GREP_MAX_HITS}); narrow the pattern or path]"
            )
        else:
            out.append(f"[{total} match(es)]")
        if skipped:
            out.append(f"[skipped {skipped} entries]")
        return _cap_output("\n".join(out))
    except (
        exploration_core.ExplorationError,
        FileNotFoundError,
        IsADirectoryError,
        OSError,
        ValueError,
        re.error,
    ) as exc:
        return f"ERROR: {exc}"


def mcp_peek_grep(
    root: str,
    path: str,
    pattern: str,
    context: int = 3,
    max_hits: int = GREP_DEFAULT_HITS,
    ignore_case: bool = False,
) -> str:
    """Read one rooted file and grep it with context in a single bounded call."""
    try:
        if not isinstance(pattern, str) or not pattern:
            raise exploration_core.ExplorationError("pattern must be non-empty")
        safe_regex.compile(pattern)
        notes: list[str] = []
        ctx = _clamp_int(context, 0, GREP_MAX_CONTEXT, "context", notes)
        mh = _clamp_int(max_hits, 1, GREP_MAX_HITS, "max_hits", notes)
        resolved_root = _resolve_root(root)
        real = _resolve_target(resolved_root, path, allow_dir=False)
        rel = os.path.relpath(real, resolved_root)
        res = exploration_core.grep_file(
            resolved_root,
            rel,
            pattern,
            context_lines=ctx,
            max_hits=mh,
            max_line_chars=GREP_MAX_LINE_CHARS,
            max_context_chars=7 * GREP_MAX_LINE_CHARS,
            max_bytes=MAX_FILE_BYTES,
            ignore_case=ignore_case,
            splitlines=True,
        )
        out = [f"peek_grep /{pattern}/ in {rel} [python-re]"] + notes
        rendered, file_total, shown = _format_grep_matches(
            rel, res, context=ctx, shown_budget=mh
        )
        if file_total == 0:
            out.append("no matches")
        else:
            out.extend(rendered)
            if res.truncated or file_total > shown:
                out.append(
                    f"[truncated: showing {shown} of {file_total} matches "
                    f"(max_hits cap {GREP_MAX_HITS})]"
                )
            else:
                out.append(f"[{file_total} match(es)]")
        return _cap_output("\n".join(out))
    except (
        exploration_core.ExplorationError,
        FileNotFoundError,
        IsADirectoryError,
        OSError,
        ValueError,
        re.error,
    ) as exc:
        return f"ERROR: {exc}"


def _colgrep_bin() -> str | None:
    b = os.environ.get("REPL_COLGREP_BIN", COLGREP_BIN)
    if os.path.isfile(b) and os.access(b, os.X_OK):
        return b
    return shutil.which(b) if not os.path.isabs(b) else None


def _colgrep_index_ready(bin_path: str, root_real: str) -> tuple[bool, str]:
    """Read-only probe; never auto-builds a ColGREP index."""
    env = {**os.environ, "NEXT_PLAID_FORCE_CPU": "1"}
    try:
        proc = subprocess.run(
            [bin_path, "status", root_real],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"colgrep status failed: {exc}"
    combined = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 or "no index" in combined.lower():
        return False, "no ColGREP index"
    return True, ""


def mcp_code_search(root: str, query: str, k: int = CODE_SEARCH_DEFAULT_K) -> str:
    """Bounded code search under ``root`` (ColGREP when indexed, lexical fallback otherwise)."""
    try:
        if not isinstance(query, str) or not query.strip() or len(query) > 1024:
            raise exploration_core.ExplorationError(
                "query must contain 1..1024 characters including non-whitespace"
            )
        notes: list[str] = []
        kk = _clamp_int(k, 1, CODE_SEARCH_MAX_K, "k", notes)
        resolved_root = _resolve_root(root)

        colgrep = _colgrep_bin()
        if colgrep:
            ready, _why = _colgrep_index_ready(colgrep, resolved_root)
            if ready:
                alpha = os.environ.get("REPL_COLGREP_ALPHA", COLGREP_DEFAULT_ALPHA)
                env = {**os.environ, "NEXT_PLAID_FORCE_CPU": "1"}
                try:
                    proc = subprocess.run(
                        [
                            colgrep,
                            "search",
                            query,
                            "-k",
                            str(kk),
                            "--alpha",
                            alpha,
                            "--json",
                            resolved_root,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=CODE_SEARCH_TIMEOUT_S,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        check=False,
                    )
                    if proc.returncode == 0:
                        raw = json.loads(proc.stdout) if proc.stdout.strip() else []
                        if isinstance(raw, list):
                            out = [f"code_search {query!r} (top {kk}) [colgrep]"] + notes
                            n = 0
                            for item in raw:
                                if n >= kk:
                                    break
                                unit = item.get("unit", {}) if isinstance(item, dict) else {}
                                fp = unit.get("file", "")
                                if not fp:
                                    continue
                                cand = fp if os.path.isabs(fp) else os.path.join(resolved_root, fp)
                                real = os.path.realpath(cand)
                                if not _inside(real, resolved_root):
                                    continue
                                try:
                                    score = round(float(item.get("score", 0.0)), 3)
                                except (TypeError, ValueError):
                                    score = 0.0
                                rel = os.path.relpath(real, resolved_root)
                                out.append(
                                    f"{rel}  lines {unit.get('line', '?')}-"
                                    f"{unit.get('end_line', '?')}  score {score}"
                                )
                                n += 1
                            if n == 0:
                                out.append("no results")
                            out.append("[paths + line ranges only; read with read_range or peek]")
                            return _cap_output("\n".join(out))
                except (OSError, subprocess.TimeoutExpired, ValueError):
                    pass  # Fall back cleanly to bounded index-free lexical search.

        hits = lexical_code_search(
            resolved_root,
            query,
            limit=kk,
            max_file_bytes=MAX_FILE_BYTES,
            max_entries=MAX_GREP_ENTRIES,
            max_total_bytes=MAX_GREP_TOTAL_BYTES,
            skip_binary=True,
            skip_build_dirs=True,
        )
        out = [f"code_search {query!r} (top {kk}) [root-lexical]"] + notes
        for hit in hits:
            out.append(
                f"{hit['path']}  lines {hit['start_line']}-{hit['end_line']}  "
                f"score {round(float(hit['score']), 3)}"
            )
        if not hits:
            out.append("no results")
        out.append("[paths + line ranges only; read with read_range or peek]")
        return _cap_output("\n".join(out))
    except (exploration_core.ExplorationError, FileNotFoundError, OSError, ValueError) as exc:
        return f"ERROR: {exc}"
