"""Structured, verbatim-preserving briefs for model escalation."""

from __future__ import annotations

import json
import re
from collections import Counter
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
        parts = [(label, [v for v in values if v]) for label, values in parts]
        parts = [(label, values) for label, values in parts if values]
        if not parts:
            return ""
        overhead = sum(len(label) + 2 for label, _ in parts) + len(parts) - 1
        if overhead >= max_chars:
            return "\n".join(f"{label}: {'; '.join(values)}" for label, values in parts)[:max_chars]
        remaining = max_chars - overhead
        lines = []
        for index, (label, values) in enumerate(parts):
            budget = remaining // (len(parts) - index)
            if label == "Problem":
                budget = min(budget, 320)
            value = "; ".join(values)
            if len(value) > budget:
                value = value[: max(0, budget - 1)].rstrip() + "…" if budget else ""
            remaining -= len(value)
            lines.append(f"{label}: {value}")
        return "\n".join(lines)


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
    r"|\b_[a-z][a-z0-9_]{3,}\b"
    r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b"
    r"|\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,}\b"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]+\b"
)
_FAULT = re.compile(
    r"\b(?:error|fail(?:ed|ure)?|eperm|http\s+\d{3}|glibc_\S+|traceback|"
    r"oom|exit\s+(?:code|status)|mismatch|segmentation fault)\b", re.I
)
_SYMBOL = re.compile(r"\b(?:[A-Z][a-z]+(?:[A-Z][A-Za-z0-9]*)+|[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+)\b|(?<!\w)_[a-zA-Z][\w]*_[\w]+\b")


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def extract_fallback_anchors(raw_context: str, question: str = "") -> dict[str, list[str]]:
    lines = raw_context.splitlines()
    counts = Counter(lines)
    preferred = "\n".join([line for line in lines if counts[line] <= 2] + [question])
    all_text = "\n".join((raw_context, question))

    def extract(text: str) -> dict[str, list[str]]:
        return _extract_anchors(text)

    preferred_anchors = extract(preferred)
    all_anchors = extract(all_text)
    return {key: values or all_anchors[key] for key, values in preferred_anchors.items()}


def _extract_anchors(text: str) -> dict[str, list[str]]:
    paths = [match.group().rstrip(".,;:)") for match in _PATH.finditer(text)]
    flags = [match.group().rstrip(".,;:)") for match in _FLAG_ENV.finditer(text)]
    identifiers = [match.group() for match in _IDENTIFIER.finditer(text)]
    identifiers += [match.group() for line in text.splitlines() if _FAULT.search(line)
                    for match in _SYMBOL.finditer(line)]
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
    data = {}
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw_llm_output):
        try:
            candidate, _ = decoder.raw_decode(raw_llm_output[match.start():])
        except ValueError:
            continue
        if isinstance(candidate, dict):
            data = candidate
            break

    def string(key: str, fallback: str = "") -> str:
        value = data.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else fallback

    def strings(key: str) -> list[str]:
        value = data.get(key)
        return _unique([item for item in value if isinstance(item, str) and item]) if isinstance(value, list) else []

    lines = [line.strip() for line in raw_context.splitlines() if line.strip()]
    counts = Counter(lines)
    summary = next((line for line in lines if counts[line] <= 2 and _FAULT.search(line)), "")
    summary = summary or question.strip() or next((line for line in lines if counts[line] <= 2), "")
    brief = StructuredConsultationBrief(
        problem_statement=string("problem_statement", summary[:240]),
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
