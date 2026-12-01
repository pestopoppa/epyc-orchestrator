"""Comment-only and comment-ratio rescue/nudge helper for _execute_turn (A2-07)."""

from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger(__name__)


def rescue_or_nudge_comments(
    code: str,
    *,
    state: Any,
    is_comment_only_fn: Callable[[str], bool],
    extract_prose_fn: Callable[[str], str | None],
    nudge_fn: Callable[..., str],
) -> tuple[str | None, str | None, bool, str | None]:
    """Merge comment-only and high-comment-ratio rescue/nudge handling.

    Returns:
        (updated_code_or_None, nudge_or_None, bep_trace_flag, bep_trace_kind)
        - When rescued: (f'FINAL("{answer}")', None, False, None)
        - When nudged:  (None, nudge_text, bep_flag, kind)
        - When neither guard fires: (code, None, False, None)
    """
    if is_comment_only_fn(code):
        comment_text = "\n".join(
            ln.strip().lstrip("#").strip()
            for ln in code.split("\n")
            if ln.strip().startswith("#")
        )
        prose_answer = extract_prose_fn(comment_text)
        if prose_answer:
            log.info(
                "Comment-only rescue (turn %d): extracted %r from comments",
                state.turns,
                prose_answer[:50],
            )
            return f'FINAL("{prose_answer}")', None, False, None
        log.info("Comment-only code detected (turn %d), nudging model", state.turns)
        return None, nudge_fn(state), False, "comment_only"

    code_lines = [ln for ln in code.split("\n") if ln.strip()]
    if code_lines:
        comment_lines = sum(1 for ln in code_lines if ln.strip().startswith("#"))
        ratio = comment_lines / len(code_lines)
        if ratio > 0.6 and len(code_lines) > 5 and "FINAL(" not in code:
            comment_text = "\n".join(
                ln.strip().lstrip("#").strip()
                for ln in code_lines
                if ln.strip().startswith("#")
            )
            prose_answer = extract_prose_fn(comment_text)
            if prose_answer:
                log.info(
                    "Comment-ratio rescue (turn %d, %.0f%% comments): extracted %r",
                    state.turns,
                    ratio * 100,
                    prose_answer[:50],
                )
                return f'FINAL("{prose_answer}")', None, False, None
            log.info(
                "High comment ratio (%.0f%%, turn %d), nudging to commit",
                ratio * 100,
                state.turns,
            )
            return None, nudge_fn(state, comment_ratio=ratio), True, "comment_ratio"

    return code, None, False, None
