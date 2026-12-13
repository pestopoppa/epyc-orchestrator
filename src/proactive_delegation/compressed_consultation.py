"""Structured, verbatim-preserving briefs for model escalation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field


@dataclass
class StructuredConsultationBrief:
    problem_statement: str = ""
    verbatim_identifiers: list[str] = field(default_factory=list)
    verbatim_flags_and_paths: list[str] = field(default_factory=list)
    verbatim_fault_lines: list[str] = field(default_factory=list)
    question_for_architect: str = ""
    backfilled_anchors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def render_for_architect(self, max_chars: int = 1200) -> str:
        """Render a deterministic compact brief within the caller's character budget."""
        if max_chars <= 0:
            return ""
        parts = [
            ("Problem", [self.problem_statement]),
            ("Question", [self.question_for_architect]),
            ("Identifiers", self.verbatim_identifiers),
            ("Flags/paths", self.verbatim_flags_and_paths),
            ("Faults", self.verbatim_fault_lines),
        ]
        lines = []
        for label, values in parts:
            values = [value for value in values if value]
            if values:
                lines.append(f"{label}: {'; '.join(values)}")
        rendered = "\n".join(lines)
        if len(rendered) <= max_chars:
            return rendered
        return rendered[: max_chars - 1].rstrip() + "…"


def build_distillation_prompt(raw_context: str, question: str, max_tokens: int = 250) -> str:
    return (
        "Produce ONLY one JSON object with exactly these five keys: "
        '"problem_statement" (string), "verbatim_identifiers" (array of strings), '
        '"verbatim_flags_and_paths" (array of strings), "verbatim_fault_lines" '
        '(array of strings), "question_for_architect" (string). '
        "Copy exact identifiers, filenames, symbols, model and branch IDs, commit SHAs, "
        "CLI flags, filesystem paths, environment variables, errors and fault lines "
        f"verbatim; never paraphrase anchors. Limit output to {max_tokens} tokens.\n"
        f"Context:\n{raw_context}\nQuestion:\n{question}"
    )


_PATH = re.compile(
    r"(?<![\w/])(?:/(?:[\w.+@~-]+/)*[\w.+@~-]+/?|"
    r"(?:\./|\.\./)?(?:[\w@~-]+/)*[\w@~-]+\.(?:py|sh|json|ya?ml|gguf|toml|log|md|so|cpp|h))\b"
)
_FLAG_ENV = re.compile(
    r"(?<![\w-])(?:--[\w][\w-]*(?:=[^\s'\"`]+)?|"
    r"-D[A-Za-z_][\w]*(?:=[^\s'\"`]+)?|"
    r"-[A-Za-z]+(?:\s+[^\s'\"`]+)?|"
    r"[A-Z_][A-Z0-9_]*=[^\s'\"`]+)"
)
_IDENTIFIER = re.compile(
    r"\b(?:GLIBC_\d+(?:\.\d+)+|[A-Za-z0-9_]+(?:-[A-Za-z0-9_.]+)+)\b"
    r"|(?<=@)[0-9a-fA-F]{7,40}\b"
    r"|(?i:(?<=commit\s)|(?<=sha\s))[0-9a-fA-F]{7,40}\b"
)
_FAULT = re.compile(
    r"\b(?:error|fail(?:ed|ure)?|eperm|http\s+\d{3}|glibc_\S+|traceback|"
    r"oom|exit\s+(?:code|status)|mismatch|segmentation fault)\b", re.I
)


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def extract_fallback_anchors(raw_context: str, question: str = "") -> dict[str, list[str]]:
    text = "\n".join((raw_context, question))
    paths = [match.group().rstrip(".,;:)") for match in _PATH.finditer(text)]
    flags = [match.group().rstrip(".,;:)") for match in _FLAG_ENV.finditer(text)]
    identifiers = [match.group() for match in _IDENTIFIER.finditer(text)]
    # Avoid recording path components and flags as separate identifiers.
    identifiers = [item for item in identifiers if not any(item in x for x in paths + flags)]
    faults = [line.strip()[:300].rstrip() for line in text.splitlines() if _FAULT.search(line)]
    return {
        "verbatim_identifiers": _unique(identifiers),
        "verbatim_flags_and_paths": _unique(
            [m.group().rstrip(".,;:)") for m in sorted(
                [*_PATH.finditer(text), *_FLAG_ENV.finditer(text)], key=lambda m: m.start()
            )]
        ),
        "verbatim_fault_lines": _unique(faults),
    }


def parse_and_validate_brief(
    raw_llm_output: str, raw_context: str, question: str, max_chars: int = 1200
) -> StructuredConsultationBrief:
    output = raw_llm_output.strip()
    output = re.sub(r"^```(?:json)?\s*", "", output, flags=re.I)
    output = re.sub(r"\s*```\s*$", "", output)
    try:
        data = json.loads(output)
    except (ValueError, TypeError):
        data = {}
    if not isinstance(data, dict):
        data = {}

    def string(key: str, fallback: str = "") -> str:
        value = data.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else fallback

    def strings(key: str) -> list[str]:
        value = data.get(key)
        return _unique([item for item in value if isinstance(item, str) and item]) if isinstance(value, list) else []

    brief = StructuredConsultationBrief(
        problem_statement=string("problem_statement", raw_context.strip()),
        question_for_architect=string("question_for_architect", question.strip()),
        **{key: strings(key) for key in (
            "verbatim_identifiers", "verbatim_flags_and_paths", "verbatim_fault_lines"
        )},
    )
    for key, anchors in extract_fallback_anchors(raw_context, question).items():
        values = getattr(brief, key)
        for anchor in anchors:
            if anchor not in values:
                values.append(anchor)
                if anchor not in brief.backfilled_anchors:
                    brief.backfilled_anchors.append(anchor)
    # Rendering applies the requested bound without discarding recovered evidence.
    brief.render_for_architect(max_chars)
    return brief


def should_escalate_to_tier3(
    brief: StructuredConsultationBrief,
    tier2_answer: str | None = None,
    tier2_confidence: float | None = None,
) -> bool:
    """Escalate absent, uncertain or explicitly unresolved Tier-2 answers."""
    if not tier2_answer or not tier2_answer.strip():
        return True
    if tier2_confidence is not None and not 0.7 <= tier2_confidence <= 1:
        return True
    return bool(re.search(
        r"\b(?:uncertain|unsure|unresolved|cannot (?:solve|determine|resolve)|"
        r"can't (?:solve|determine|resolve)|need(?:s)? (?:an? )?(?:architect|escalation)|"
        r"escalat(?:e|ion))\b", tier2_answer, re.I
    ))
