"""Post-REPL guard constants and predicates for _execute_turn (A2-07)."""

from __future__ import annotations

STATUS_PHRASES: frozenset[str] = frozenset({
    "code execution complete",
    "execution complete",
    "done",
    "complete",
    "completed",
    "implemented",
    "implementation complete",
    "finished",
    "success",
    "task complete",
    "task completed",
    "code complete",
    # Template placeholder echoes
    "answer",
    "your answer",
    "your_answer",
    "your answer here",
    "your_answer_here",
    "result",
    "the answer",
    "the result",
    "your_computed_value",
    "your computed value",
    # Prompt-echo artifacts
    "code",
    "explanation of code or reasoning",
    "code execution complete. check output",
})

STATUS_KEYWORDS: frozenset[str] = frozenset({
    "implemented",
    "completed",
    "successfully",
    "finished",
    "executed",
})

CODE_MARKERS: frozenset[str] = frozenset({
    "def ",
    "class ",
    "import ",
    "return ",
    "print(",
    "for ",
    "while ",
    "if ",
    "= ",
})


def is_status_only_final(final_answer: str, *, edit_finish_sanctioned: bool = False) -> bool:
    """Return True when a FINAL(...) payload is a status phrase rather than an actual answer."""
    normalized = final_answer.strip().rstrip(".!").lower()
    if edit_finish_sanctioned and normalized == "done":
        return False
    if normalized in STATUS_PHRASES:
        return True
    has_status_kw = any(kw in normalized for kw in STATUS_KEYWORDS)
    has_code = any(m in final_answer for m in CODE_MARKERS)
    return has_status_kw and not has_code and len(normalized.split()) < 12
