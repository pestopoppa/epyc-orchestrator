"""Pure answer-extraction helpers for graph execution."""

from __future__ import annotations

import re
from collections.abc import Callable

from src.env_parsing import env_bool as _env_bool


def _repl_prose_rescue_enabled() -> bool:
    """Gate raw-prose FINAL rescue behind an env flag for safe rollout."""
    return _env_bool("ORCHESTRATOR_REPL_PROSE_RESCUE", True)


def _looks_like_prompt_echo(text: str) -> bool:
    """Detect echoed prompt/instruction text that should never be rescued."""
    hay = (text or "").lower()
    markers = (
        "answer with the letter only",
        "answer with the",
        "question:",
        "options:",
        "choose the correct",
        "select the best",
        "respond with",
        "you are given",
        "instruction:",
    )
    return any(m in hay for m in markers)


_PLAN_LINE_RE = re.compile(
    r"^\s*(?:[-*>\d.)\s]*)(?:"
    r"i\s+will\b|i'll\b|i\s+am\s+going\s+to\b|i'm\s+going\s+to\b|i\s+need\s+to\b|i\s+should\b|"
    r"let\s+me\b|let's\b|let\s+us\b|"
    r"next,?\s+i\b|now,?\s+i\b|"
    r"first,|first\s+i\b|then,?\s+i\b|"
    r"plan\s*:|my\s+plan\b|step\s*1\b"
    r")",
    re.IGNORECASE,
)


_INLINE_ANSWER_RE = re.compile(
    r"\b(?:final\s+|correct\s+)?answer\s+is\b|\bI\s+(?:choose|select|pick)\b", re.IGNORECASE
)


def _looks_like_plan_narration(text: str) -> bool:
    """Conservative: True when prose only narrates a plan/intent (no explicit answer).

    A line opening with a plan/intent marker ("I will", "Let me", "Next I", "First,",
    "Plan:") makes the text plan-shaped, UNLESS it also states an explicit answer
    ("The answer is B", "I will go with B", "I choose C", ...), which is a real answer.
    """
    if not text or not text.strip() or "```" in text:
        return False
    if _PROSE_ANSWER_RE.search(text) or _INLINE_ANSWER_RE.search(text):
        return False
    return any(_PLAN_LINE_RE.match(line) for line in text.splitlines() if line.strip())


def _should_attempt_prose_rescue(raw_output: str, extracted_code: str) -> bool:
    """Allow prose rescue only for short, answer-like outputs."""
    if not _repl_prose_rescue_enabled():
        return False
    if not raw_output or not raw_output.strip():
        return False
    if "FINAL(" in extracted_code:
        return False
    if "```" in raw_output:
        return False
    if _looks_like_prompt_echo(raw_output):
        return False
    if len(raw_output) > 220:
        return False
    return True


_FINAL_RE = re.compile(
    r"""FINAL\(\s*(?:'{3}(.+?)'{3}|"{3}(.+?)"{3}|(?!'{2}|"{2})["'](.+?)["']|(-?[\d.]+(?:e[+-]?\d+)?|True|False|None))\s*\)""",
    re.DOTALL,
)

# Streaming early-stop twin of _FINAL_RE (A2-M1). Its single-quote alternatives cannot
# start at a triple quote or cross a newline, so an unclosed FINAL('''...''') body that
# contains ``split(' ')`` etc. never fires early. Ends in ')' (see A2-03 triggers).
_FINAL_STOP_RE = re.compile(
    r"""FINAL\(\s*(?:'''.*?'''|\"\"\".*?\"\"\"|'(?!'')[^'\n]*'|\"(?!\"\")[^\"\n]*\"|"""
    r"""-?[\d.]+(?:e[+-]?\d+)?|True|False|None)\s*\)""",
    re.DOTALL,
)


def repl_early_stop_predicate(*patterns: "re.Pattern[str]") -> "Callable[[str], bool]":
    """Early-stop predicate: True once any pattern matches the streamed text.

    Every pattern must be append-only and end in ')' (no lookahead / '$'), so a NEW
    match can only complete in a chunk containing ')'. ``triggers`` lets the stream
    observer skip the predicate for other chunks (A2-03) with identical results.
    """

    def _stop(text: str) -> bool:
        return any(p.search(text) for p in patterns)

    _stop.triggers = ")"  # type: ignore[attr-defined]
    return _stop


_PROSE_ANSWER_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"[Tt]he\s+(?:correct\s+)?answer\s+is[:\s]+|"
    r"[Aa]nswer[:\s]+|"
    r"[Tt]herefore[,:\s]+(?:the\s+answer\s+is[:\s]+)?|"
    r"[Ss]o\s+the\s+answer\s+is[:\s]+|"
    r"[Ss]o,?\s+I\s+will\s+go\s+with[:\s]+|"
    r"I(?:'ll|\s+will)\s+go\s+with[:\s]+|"
    r"I\s+(?:choose|select|pick)[:\s]+|"
    r"[Mm]y\s+answer\s+is[:\s]+|"
    r"[Tt]he\s+correct\s+(?:option|choice)\s+is[:\s]+"
    r")(.+)",
    re.DOTALL,
)


def _extract_final_from_raw(text: str) -> str | None:
    """Extract answer from FINAL("answer") in raw LLM output."""
    m = _FINAL_RE.search(text)
    if m:
        return m.group(1) or m.group(2) or m.group(3) or m.group(4) or ""
    return None


def _extract_prose_answer(text: str) -> str | None:
    """Extract answer from prose LLM output that lacks FINAL()."""
    m = _PROSE_ANSWER_RE.search(text)
    if m:
        conclusion = m.group(1).strip()
        if re.search(r"[=$]|[∑∫√]", conclusion):
            return conclusion
        token = conclusion.split()[0].rstrip(".)").strip()
        if _valid_rescued_token(token):
            return token
    bare = re.search(r"(?:^|\n)\s*([A-H])\s*(?:\n|$)", text)
    return bare.group(1) if bare else None


_PROSE_STOPWORDS = frozenset(
    "the a an is are was were it this that we they for of to in by as at on so "
    "thus here let with from".split()
)


def _valid_rescued_token(token: str) -> bool:
    if re.fullmatch(r"[A-H]", token):
        return True
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?", token):
        return True
    return len(token) >= 2 and token[0].isalpha() and token.casefold() not in _PROSE_STOPWORDS


def _rescue_from_last_output(text: str) -> str | None:
    """Try to extract a usable answer from the last LLM output."""
    if not text or not text.strip():
        return None
    final_answer = _extract_final_from_raw(text)
    if final_answer is not None:
        return final_answer
    prose_answer = _extract_prose_answer(text)
    if prose_answer is not None:
        return prose_answer
    code_block = re.search(r"```(?:\w*\n)?(.*?)```", text, re.DOTALL)
    if code_block:
        code_content = code_block.group(1).strip()
        if len(code_content) > 20:
            return code_content
    return None


def _resolve_answer(output: str, tool_outputs: list) -> str:
    """Extract the best answer from REPL output and tool outputs."""
    if output and output.strip():
        return output.strip()
    if tool_outputs:
        return "\n".join(str(t) for t in tool_outputs if t)
    return ""
