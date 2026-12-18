"""Format constraint detection and output formalizer prompts."""

from __future__ import annotations

import re

from src.prompt_builders.resolver import resolve_prompt
from src.security.control_tokens import neutralise_control_tokens as _ct_neutralise

_FORMALIZER_FALLBACK = (
    "Reformat the following answer to strictly satisfy this format constraint: {format_spec}\n\n"
    "Original question: {prompt}\n\n"
    "Original answer:\n{answer}\n\n"
    "Output ONLY the reformatted answer. Do not add explanations or preamble."
)


# Patterns that indicate format constraints in a prompt
_PREP = r"(?:in|as|into|formatted\s+as)\s+(?:a\s+)?"
_LIST_PREP = r"(?:as\s+a\s+|in\s+a\s+|give\s+(?:me\s+)?a\s+|provide\s+a\s+)?"
_FORMAT_CONSTRAINT_PATTERNS = [
    (r"\bexactly\s+(\d+)\s+words?\b", "exactly {0} words"),
    (r"\bin\s+(\d+)\s+words?\s+or\s+(?:fewer|less)\b", "at most {0} words"),
    (r"\bno\s+more\s+than\s+(\d+)\s+words?\b", "at most {0} words"),
    (r"\b" + _PREP + r"JSON(?:\s+format)?\b", "JSON format"),
    (r"\b" + _LIST_PREP + r"numbered\s+list\b", "numbered list"),
    (r"\b" + _LIST_PREP + r"bullet(?:ed)?\s+list\b", "bullet list"),
    (r"\bcomma[- ]separated\b(?!\s+values?\b)", "comma-separated list"),
    (r"\b(?:all|in)\s+(?:all\s+)?upper\s*case\b", "uppercase"),
    (r"\b(?:all|in)\s+(?:all\s+)?lower\s*case\b", "lowercase"),
    (r"\b(?:in|as|into)\s+(?:a\s+)?one\s+(?:single\s+)?sentence\b", "one sentence"),
    (r"\b(?:in|as|into)\s+(?:a\s+)?single\s+paragraph\b", "single paragraph"),
    (r"\b" + _PREP + r"(?:markdown\s+)?table\b", "table format"),
    (r"\b" + _PREP + r"YAML(?:\s+format)?\b", "YAML format"),
    (r"\b" + _PREP + r"XML(?:\s+format)?\b", "XML format"),
]

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|avoid|never|don't|do\s+not)\s+"
    r"(?:wrap(?:ping)?\s+)?(?:format(?:ting)?\s+)?(?:output(?:ting)?\s+)?"
    r"(?:in\s+)?(?:as\s+)?(?:a\s+)?$",
    re.IGNORECASE,
)


def _directive_window(prompt: str) -> str:
    """Directives live at the head/tail of long prompts, never the pasted middle."""
    if len(prompt) <= 4000:
        return prompt
    return prompt[:1000] + "\n" + prompt[-1000:]


def detect_format_constraints(prompt: str) -> list[str]:
    """Detect format constraints in a prompt.

    Args:
        prompt: The user's prompt text.

    Returns:
        List of detected format constraint descriptions (empty if none).
    """
    text = _directive_window(prompt)
    constraints = []
    for pattern, template in _FORMAT_CONSTRAINT_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if _NEGATION_PREFIX_RE.search(text[max(0, match.start() - 32):match.start()]):
                continue
            try:
                desc = template.format(*match.groups())
            except (IndexError, KeyError):
                desc = template
            constraints.append(desc)
            break
    return constraints


def build_formalizer_prompt(answer: str, prompt: str, format_spec: str) -> str:
    """Build a prompt for the output formalizer.

    Args:
        answer: The original answer to reformat.
        prompt: The original user prompt (for context).
        format_spec: Description of the format constraint to satisfy.

    Returns:
        Formatted formalizer prompt string.
    """
    # CT-12.3c: the answer being reformatted and the user prompt are untrusted.
    return _ct_neutralise(resolve_prompt(
        "formalizer", _FORMALIZER_FALLBACK,
        format_spec=format_spec,
        prompt=prompt[:500],
        answer=answer,
    ))
