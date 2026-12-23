"""Compact line ranges for completed file changes."""

from collections.abc import Iterable
from difflib import SequenceMatcher


def _line_range(start: int, end: int) -> str:
    if start == end:
        return "—"
    return str(end) if start + 1 == end else f"{start + 1}–{end}"


def describe_edit(path: str, before: str | None, after: str | None) -> str:
    """Report up to four changed ranges, using one-based old and new line numbers."""
    display_path = repr(path)
    if len(display_path) > 240:
        display_path = f"{display_path[:118]}…{display_path[-118:]}"
    if before == after:
        return f"{display_path}: no changes"
    action = "created" if before is None else "deleted" if after is None else "modified"
    old = (before or "").splitlines(keepends=True)
    new = (after or "").splitlines(keepends=True)

    start = 0
    limit = min(len(old), len(new))
    while start < limit and old[start] == new[start]:
        start += 1
    old_end, new_end = len(old), len(new)
    while old_end > start and new_end > start and old[old_end - 1] == new[new_end - 1]:
        old_end -= 1
        new_end -= 1

    matcher = SequenceMatcher(
        None,
        old[start:old_end],
        new[start:new_end],
        autojunk=(old_end - start) * (new_end - start) > 1_000_000,
    )
    ranges = []
    added = removed = 0
    for kind, a, b, c, d in matcher.get_opcodes():
        if kind == "equal":
            continue
        removed += b - a
        added += d - c
        if len(ranges) < 4:
            ranges.append(
                f"-{_line_range(a + start, b + start)}/+{_line_range(c + start, d + start)}"
            )
        elif len(ranges) == 4:
            ranges.append("…")
    locations = f" ({', '.join(ranges)})" if ranges else ""
    return f"{display_path}: {action}, +{added}/-{removed} lines{locations}"


def describe_edits(changes: Iterable[tuple[str, str | None, str | None]]) -> str:
    receipts = []
    omitted = 0
    for path, before, after in changes:
        if len(receipts) < 8:
            receipts.append(describe_edit(path, before, after))
        else:
            omitted += 1
    if omitted:
        receipts.append(f"… {omitted} more path(s)")
    return "\n".join(receipts)
