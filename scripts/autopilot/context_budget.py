"""Line-aware token-budget truncation helpers for AutoPilot (B3-17).

Production callers (``actions.py``, ``mutation_author_capture.py``,
``stm_generated_view.py``) use ``chars_for_tokens`` and ``truncate_to_budget``
to bound prompt/context blocks while preserving Markdown line boundaries.
"""

from __future__ import annotations

# Approximate-tokens-per-character ratio. Using 4 chars/token keeps us safely
# under any tokenizer's true count for English-heavy prompts.
_CHARS_PER_TOKEN = 4


def chars_for_tokens(tokens: int) -> int:
    """Return the approximate character budget for a given token count."""
    return tokens * _CHARS_PER_TOKEN


def truncate_to_budget(text: str, budget_tokens: int, marker: str = "…") -> str:
    """Truncate ``text`` to fit within ``budget_tokens`` (≈ chars * 4).

    Preserves complete lines so the result is still well-formed Markdown.
    Appends a single ``…`` marker line indicating how many lines were
    dropped, so the caller can see that truncation happened.
    """
    max_chars = chars_for_tokens(budget_tokens)
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    char_count = 0
    # Reserve ~40 chars for the truncation marker line.
    reserve = 40
    for line in lines:
        if char_count + len(line) + 1 > max_chars - reserve:
            break
        kept.append(line)
        char_count += len(line) + 1
    dropped = len(lines) - len(kept)
    if dropped > 0:
        kept.append(f"  {marker} ({dropped} lines truncated to fit {budget_tokens}-token budget)")
    return "\n".join(kept)
