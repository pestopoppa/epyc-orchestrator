"""Shared intent checks for self-contained code and tool-output requests."""

from __future__ import annotations

import re

_FENCED_BLOCK_RE = re.compile(
    r"(?ms)^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>[^\r\n]*)\r?\n"
    r"(?P<body>.*?)^ {0,3}(?P=fence)[ \t]*\r?$"
)
_CODE_CONTEXT_RE = re.compile(
    r"(?m)^\s*(?:"
    r"(?:async\s+)?def\s+\w+\s*\(|class\s+\w+\s*[:({]|"
    r"(?:export\s+)?function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|"
    r"\w+\s*=\s*\S|#include\s*[<\"])"
)
_SOURCE_PATH_RE = re.compile(
    r"(?<![\w/])(?:[\w.-]+/)*[\w.-]+\."
    r"(?:py|pyi|js|jsx|mjs|cjs|ts|tsx|go|rs|rb|sh|java|kt|scala|cs|c|h|cc|cpp|hpp|"
    r"swift|php|sql|vue|svelte|lua|ex|exs)\b",
    re.IGNORECASE,
)
_CODE_FENCE_TAGS = frozenset(
    "python py javascript js typescript ts tsx jsx go rust rs ruby rb bash sh shell "
    "java kotlin scala cs c cpp c++ swift php sql lua elixir".split()
)
_PATCH_REQUEST_RE = re.compile(
    r"\b(?:return|output|emit|provide|produce|write|generate|show|give|respond\s+with|must\s+be)\s+"
    r"(?:(?:only|the|a|an|single|valid|complete|minimal|git)\s+){0,6}"
    r"[`*]*(?:(?:unified|multi-file)[- ]+)?(?:diff|patch)\b|"
    r"\b(?:as|in)\s+(?:(?:the|a|an|git|unified)\s+){0,4}"
    r"(?:diff|patch)(?:\s+format)?\b|\bunified[- ]diff\s+(?:only|required)\b",
    re.IGNORECASE,
)
_EXTERNAL_ACTION_RE = re.compile(
    r"\b(?:run|execute|invoke|call|use|using)\s+(?:(?:the|a|an|any)\s+)?"
    r"(?:(?:repo(?:sitory)?\s+)?tools?\b|commands?\b|shell\b|git\s+|grep\b|rg\b|pytest\b|tests?\b)|"
    r"\b(?:inspect|search|open|read|scan|browse)\s+(?:(?:the|this|local)\s+){0,2}"
    r"(?:repo(?:sitory)?|codebase|workspace|filesystem|working tree)\b",
    re.IGNORECASE,
)
_NEGATED_ACTION_RE = re.compile(r"(?:\b(?:do not|don't|never|without|avoid|no))\s+$", re.IGNORECASE)

_COMPACTION_RE = re.compile(
    r"\b(?:compact|compress|summari[sz]e|condense|shorten)\b[^.!?;]{0,120}"
    r"\b(?:outputs?|logs?|stdout|stderr|traces?|transcripts?|(?:tool|command)\s+results?)\b",
    re.IGNORECASE,
)
_OUTPUT_LIMIT_RE = re.compile(
    r"(?:<=|≤|<|\b(?:under|below|within|at\s+most|no\s+more\s+than|"
    r"less\s+than|max(?:imum)?(?:\s+of)?|limit(?:ed)?\s+to)\s*)"
    r"\s*(?P<limit>[1-9]\d{0,8})\s*(?P<unit>tokens?|words?)\b",
    re.IGNORECASE,
)
_CODE_CHANGE_REQUEST_RE = re.compile(
    r"\b(?:fix\s+(?:only\s+)?(?:the\s+)?bugs?|implement|refactor|"
    r"(?:write|edit|modify|change|update|rewrite|patch|add)\s+"
    r"(?:(?:the|this|a|an|new|existing|source|Python|JavaScript|TypeScript|Java|Rust|Go)\s+){0,3}"
    r"(?:code|files?|scripts?|programs?|functions?|classes?|methods?|tests?))\b",
    re.IGNORECASE,
)
_AUDIT_ACTION_RE = re.compile(
    r"\b(?:audit|list|enumerate|identify|report|find|trace|map|review|"
    r"which|what|what's)\b",
    re.IGNORECASE,
)
_AUDIT_TARGET_RE = re.compile(
    r"\b(?:(?:affected|impacted|dependent|changed)\s+"
    r"(?:(?:production|test|source|repository|and)\s+){0,4}(?:files|symbols|modules|tests)|"
    r"callers?|call[- ]?sites?|references|dependencies|blast radius|"
    r"impact\s+(?:of|on)|(?:files|symbols|modules|tests)\b[^.!?;\n]{0,70}"
    r"\b(?:affected|impacted|change|need\s+(?:edits?|updates?)))\b",
    re.IGNORECASE,
)
_CHANGE_CONTEXT_RE = re.compile(
    r"\b(?:diff|patch|refactor\w*|renam\w*|migration|signature|"
    r"(?:code|API|breaking|proposed|architectural|structural|design|this|these|following)\s+changes?)\b",
    re.IGNORECASE,
)
_DIFF_INPUT_RE = re.compile(r"(?m)^--- [^\r\n]+\r?\n\+\+\+ [^\r\n]+\r?\n@@ -\d")
_NUMBERED_LINE_EXCERPT_RE = re.compile(r"(?:^|\n|\\n|\"\s*)\s*1:\s+\S")

CODE_IMPACT_AUDIT_HINT = (
    "Include both production and test callers and files (including tests/), "
    "and follow the exact requested output schema verbatim."
)
INLINE_PATCH_ROLES = frozenset({"coder_escalation", "architect_critic"})


def _requests_external_action(directive: str) -> bool:
    return any(
        not _NEGATED_ACTION_RE.search(directive[max(0, match.start() - 24) : match.start()])
        for match in _EXTERNAL_ACTION_RE.finditer(directive)
    )


def _is_inline_patch_prompt(prompt: str, context: str | None = None) -> bool:
    """Recognize requests to generate a patch from supplied source."""
    directive = _FENCED_BLOCK_RE.sub("\n", prompt)
    if not _PATCH_REQUEST_RE.search(directive) or _requests_external_action(directive):
        return False
    text = f"{prompt}\n{context or ''}"
    if _CODE_CONTEXT_RE.search(text) or _DIFF_INPUT_RE.search(text):
        return True
    if _SOURCE_PATH_RE.search(text) and (
        bool(context and context.strip())
        or _NUMBERED_LINE_EXCERPT_RE.search(text)
    ):
        return True
    for block in _FENCED_BLOCK_RE.finditer(text):
        if not block["body"].strip():
            continue
        tag = block["info"].strip().lower().split()
        if (tag and tag[0] in _CODE_FENCE_TAGS) or _SOURCE_PATH_RE.search(directive):
            return True
    return False


def _strict_compaction_limit(prompt: str) -> tuple[int, str] | None:
    directive = _FENCED_BLOCK_RE.sub("\n", prompt)
    match = _OUTPUT_LIMIT_RE.search(directive)
    if (
        match
        and _COMPACTION_RE.search(directive)
        and not _PATCH_REQUEST_RE.search(directive)
        and not _CODE_CHANGE_REQUEST_RE.search(directive)
        and not _requests_external_action(directive)
    ):
        return int(match["limit"]), match["unit"].lower().rstrip("s")
    return None


def _is_strict_budget_compaction_prompt(prompt: str) -> bool:
    return _strict_compaction_limit(prompt) is not None


def _is_code_impact_audit_prompt(prompt: str) -> bool:
    directive = _FENCED_BLOCK_RE.sub("\n", prompt)
    return bool(
        _AUDIT_ACTION_RE.search(directive)
        and _AUDIT_TARGET_RE.search(directive)
        and (_CHANGE_CONTEXT_RE.search(directive) or _DIFF_INPUT_RE.search(prompt))
        and not _PATCH_REQUEST_RE.search(directive)
        and not _is_strict_budget_compaction_prompt(prompt)
    )


def _has_diff_or_dense_source_paths(text: str) -> bool:
    return bool(
        _DIFF_INPUT_RE.search(text)
        or re.search(r"\bunified[- ]diff\b", text, re.IGNORECASE)
        or len(set(_SOURCE_PATH_RE.findall(text))) >= 3
    )
