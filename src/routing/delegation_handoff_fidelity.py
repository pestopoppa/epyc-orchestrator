"""DCP-13: Delegation hand-off fidelity validator.

Checks that a delegation hand-off (architect -> specialist brief, or
specialist report -> user-facing answer) preserves the load-bearing content
of its source without silent truncation:

    * architect **decisions** (``DECISION:`` lines, ``D|...`` verdicts),
    * **constraints** (``MUST`` / ``MUST NOT`` / ``NEVER`` / ``Constraint:``),
    * **file pointers** (``src/foo/bar.py`` with optional ``:line[-line]``),
    * **symbol pointers** (backticked identifiers, ``name()`` calls,
      ``Class.method`` dotted references).

It also detects the DCP-13 failure modes observed in ``chat_delegation.py``:
a user-facing return that carries only a ``[REPORT_HANDLE ...]`` + summary
instead of the full report, hand-offs that are a strict prefix of the source,
explicit truncation markers, and report handles whose ``chars`` / ``sha16``
do not match the delivered body (same digest as
``orchestration.delegation_reports.store_report``).

Pure, deterministic, dependency-free; no runtime wiring (zero-compute).
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "HandoffFacts",
    "HandoffPacket",
    "FidelityIssue",
    "FidelityReport",
    "extract_handoff_facts",
    "parse_report_handle",
    "report_digest",
    "detect_truncation",
    "validate_handoff_packet",
    "check_handoff_fidelity",
    "Obs2ActRecord",
    "obs2act_enabled",
    "render_obs2act_handoff",
    "handoff_token_cut",
]

# ── Patterns ─────────────────────────────────────────────────────────────

_DECISION_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:DECISION|Decision|decision)(?:\*\*)?\s*[:\-]\s*(?P<body>.+?)\s*$",
    re.MULTILINE,
)
_VERDICT_RE = re.compile(r"^\s*(?P<body>[DI]\|.+?)\s*$", re.MULTILINE)
_CONSTRAINT_LABEL_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:CONSTRAINT|Constraint|constraint)s?(?:\*\*)?\s*[:\-]\s*(?P<body>.+?)\s*$",
    re.MULTILINE,
)
_CONSTRAINT_KEYWORD_RE = re.compile(
    r"\b(?:MUST(?:\s+NOT)?|SHALL(?:\s+NOT)?|NEVER|DO\s+NOT|DON'T|REQUIRED|ONLY)\b"
)
_FILE_RE = re.compile(
    r"(?<![\w/.-])(?P<path>(?:\.{0,2}/)?(?:[\w.-]+/)*[\w.-]+\."
    r"(?:py|pyi|md|json|jsonl|yaml|yml|toml|txt|sh|cfg|ini|rs|go|ts|tsx|js|c|cc|cpp|h|hpp|sql))"
    r"(?::(?P<line>\d+)(?:-(?P<end>\d+))?)?(?![\w/])"
)
_BACKTICK_RE = re.compile(r"`([^`\n]{1,200})`")
_IDENT_RE = re.compile(r"^[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*(?:\(\))?$")
_CALL_RE = re.compile(r"(?<![\w.])(?P<sym>[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*)\(\)")
_DOTTED_RE = re.compile(r"(?<![\w.])(?P<sym>[A-Z][\w]*\.[a-z_][\w]*)(?![\w(])")

_HANDLE_RE = re.compile(
    r"\[REPORT_HANDLE\s+id=(?P<id>\S+)\s+chars=(?P<chars>\S+)\s+sha16=(?P<sha16>[^\]\s]+)\]"
)
_TRUNC_MARKER_RE = re.compile(
    r"(?:\[(?:\.\.\.\s*)?truncated[^\]]*\]|<truncated>|\(truncated\)|\[\s*\.\.\.\s*\]"
    r"|\.\.\.\s*\(\d+\s+(?:more\s+)?(?:chars|characters|tokens|lines)[^)]*\)"
    r"|…\s*$|\.\.\.\s*$)",
    re.IGNORECASE,
)
_TERMINAL_RE = re.compile(r"[.!?:;)\]}`\"'>*|]\s*$|^\s*$")

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    """Whitespace/case/markdown-insensitive normal form for containment tests."""
    text = text.replace("**", "").replace("__", "")
    return _WS_RE.sub(" ", text).strip().lower()


def _dedupe(items: Iterable[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for it in items:
        it = it.strip()
        if it and it not in seen:
            seen[it] = None
    return tuple(seen)


# ── Data model ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HandoffFacts:
    """Load-bearing items extracted from a hand-off text."""

    decisions: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    file_pointers: tuple[str, ...] = ()
    symbol_pointers: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return (
            len(self.decisions)
            + len(self.constraints)
            + len(self.file_pointers)
            + len(self.symbol_pointers)
        )

    def as_dict(self) -> dict[str, list[str]]:
        return {
            "decisions": list(self.decisions),
            "constraints": list(self.constraints),
            "file_pointers": list(self.file_pointers),
            "symbol_pointers": list(self.symbol_pointers),
        }


@dataclass(frozen=True)
class HandoffPacket:
    """Structured hand-off; explicit fields win over text extraction."""

    source_role: str
    target_role: str
    brief: str
    decisions: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    file_pointers: tuple[str, ...] = ()
    symbol_pointers: tuple[str, ...] = ()
    user_facing: bool = False


@dataclass(frozen=True)
class FidelityIssue:
    code: str
    severity: str  # "error" | "warning"
    message: str
    item: str = ""


@dataclass
class FidelityReport:
    source_facts: HandoffFacts
    delivered_facts: HandoffFacts
    missing: dict[str, list[str]] = field(default_factory=dict)
    issues: list[FidelityIssue] = field(default_factory=list)
    truncated: bool = False
    handle_only: bool = False
    char_ratio: float = 1.0

    @property
    def preserved_fraction(self) -> float:
        total = self.source_facts.total
        if total == 0:
            return 1.0
        lost = sum(len(v) for v in self.missing.values())
        return max(0.0, (total - lost) / total)

    @property
    def errors(self) -> list[FidelityIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "preserved_fraction": round(self.preserved_fraction, 4),
            "truncated": self.truncated,
            "handle_only": self.handle_only,
            "char_ratio": round(self.char_ratio, 4),
            "missing": {k: list(v) for k, v in self.missing.items()},
            "issues": [
                {"code": i.code, "severity": i.severity, "message": i.message, "item": i.item}
                for i in self.issues
            ],
        }


# ── Extraction ───────────────────────────────────────────────────────────


def _extract_symbols(text: str) -> list[str]:
    out: list[str] = []
    for m in _BACKTICK_RE.finditer(text):
        tok = m.group(1).strip()
        if _FILE_RE.fullmatch(tok):
            continue
        if _IDENT_RE.match(tok):
            out.append(tok[:-2] if tok.endswith("()") else tok)
    stripped = _BACKTICK_RE.sub(" ", text)
    for m in _CALL_RE.finditer(stripped):
        out.append(m.group("sym"))
    for m in _DOTTED_RE.finditer(stripped):
        sym = m.group("sym")
        if not _FILE_RE.fullmatch(sym):
            out.append(sym)
    return out


def extract_handoff_facts(text: str) -> HandoffFacts:
    """Extract decisions, constraints, file and symbol pointers from *text*."""
    text = text or ""
    decisions = [m.group("body") for m in _DECISION_RE.finditer(text)]
    decisions += [m.group("body") for m in _VERDICT_RE.finditer(text)]

    constraints = [m.group("body") for m in _CONSTRAINT_LABEL_RE.finditer(text)]
    labelled = {_norm(c) for c in constraints} | {_norm(d) for d in decisions}
    for line in text.splitlines():
        body = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if not body or _CONSTRAINT_LABEL_RE.match(line) or _DECISION_RE.match(line):
            continue
        if _CONSTRAINT_KEYWORD_RE.search(body) and _norm(body) not in labelled:
            constraints.append(body)

    files = []
    for m in _FILE_RE.finditer(text):
        files.append(m.group(0))

    return HandoffFacts(
        decisions=_dedupe(decisions),
        constraints=_dedupe(constraints),
        file_pointers=_dedupe(files),
        symbol_pointers=_dedupe(_extract_symbols(text)),
    )


# ── Report handles & truncation ──────────────────────────────────────────


def report_digest(text: str) -> dict[str, str]:
    """Return ``{"chars", "sha16"}`` exactly as ``store_report`` computes them."""
    body = (text or "").strip()
    return {
        "chars": str(len(body)),
        "sha16": hashlib.sha256(body.encode()).hexdigest()[:16],
    }


def parse_report_handle(text: str) -> dict[str, str] | None:
    m = _HANDLE_RE.search(text or "")
    if not m:
        return None
    return {"id": m.group("id"), "chars": m.group("chars"), "sha16": m.group("sha16")}


def detect_truncation(source: str, delivered: str) -> list[FidelityIssue]:
    """Detect explicit and silent truncation of *delivered* relative to *source*."""
    issues: list[FidelityIssue] = []
    src = (source or "").strip()
    dst = (delivered or "").strip()
    if not dst:
        if src:
            issues.append(FidelityIssue("empty_handoff", "error", "delivered text is empty"))
        return issues
    src_marked = bool(_TRUNC_MARKER_RE.search(src))
    if _TRUNC_MARKER_RE.search(dst) and not src_marked:
        issues.append(
            FidelityIssue("truncation_marker", "error", "delivered text carries a truncation marker")
        )
    if len(dst) < len(src) and src.startswith(dst):
        issues.append(
            FidelityIssue(
                "silent_prefix_truncation",
                "error",
                f"delivered text is a strict prefix of the source ({len(dst)}/{len(src)} chars)",
            )
        )
    elif (
        not _TERMINAL_RE.search(dst)
        and _TERMINAL_RE.search(src)
        and len(dst) < len(src)
        and not any(i.code == "truncation_marker" for i in issues)
    ):
        issues.append(
            FidelityIssue(
                "mid_sentence_end", "warning", "delivered text ends mid-sentence (possible cut)"
            )
        )
    return issues


# ── Validation ───────────────────────────────────────────────────────────


def _contains(haystack_norm: str, item: str) -> bool:
    return _norm(item) in haystack_norm


def _file_preserved(haystack: str, pointer: str) -> bool:
    """A file pointer survives if path *and* any line anchor survive verbatim."""
    return pointer in haystack


def _symbol_preserved(haystack: str, symbol: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(symbol)}(?![\w])", haystack) is not None


def validate_handoff_packet(packet: HandoffPacket) -> list[FidelityIssue]:
    """Structural checks on a :class:`HandoffPacket`.

    Explicit decisions/constraints/pointers declared on the packet must appear
    in its ``brief`` (otherwise the receiving role never sees them).
    """
    issues: list[FidelityIssue] = []
    if not packet.source_role.strip():
        issues.append(FidelityIssue("missing_source_role", "error", "source_role is empty"))
    if not packet.target_role.strip():
        issues.append(FidelityIssue("missing_target_role", "error", "target_role is empty"))
    if not (packet.brief or "").strip():
        issues.append(FidelityIssue("empty_brief", "error", "brief is empty"))
        return issues
    norm = _norm(packet.brief)
    for d in packet.decisions:
        if not _contains(norm, d):
            issues.append(FidelityIssue("decision_not_in_brief", "error", "decision absent", d))
    for c in packet.constraints:
        if not _contains(norm, c):
            issues.append(FidelityIssue("constraint_not_in_brief", "error", "constraint absent", c))
    for f in packet.file_pointers:
        if not _file_preserved(packet.brief, f):
            issues.append(FidelityIssue("file_not_in_brief", "error", "file pointer absent", f))
    for s in packet.symbol_pointers:
        if not _symbol_preserved(packet.brief, s):
            issues.append(FidelityIssue("symbol_not_in_brief", "error", "symbol pointer absent", s))
    if packet.user_facing and parse_report_handle(packet.brief):
        issues.append(
            FidelityIssue(
                "handle_in_user_facing",
                "error",
                "user-facing hand-off contains a REPORT_HANDLE instead of the full report",
            )
        )
    return issues


def check_handoff_fidelity(
    source: str,
    delivered: str,
    *,
    user_facing: bool = False,
    required: HandoffFacts | None = None,
    min_char_ratio: float = 0.0,
) -> FidelityReport:
    """Compare *delivered* against *source* and report what was lost.

    Args:
        source: Original text (architect brief or full specialist report).
        delivered: Text actually handed to the next role / user.
        user_facing: If True, a ``REPORT_HANDLE`` with only a summary is an
            error (DCP-13: users must receive the full report).
        required: Extra must-survive facts merged with those extracted from
            *source*.
        min_char_ratio: If > 0, flag a ``low_char_ratio`` warning when
            ``len(delivered)/len(source)`` falls below it.
    """
    source = source or ""
    delivered = delivered or ""
    src_facts = extract_handoff_facts(source)
    if required is not None:
        src_facts = HandoffFacts(
            decisions=_dedupe(src_facts.decisions + required.decisions),
            constraints=_dedupe(src_facts.constraints + required.constraints),
            file_pointers=_dedupe(src_facts.file_pointers + required.file_pointers),
            symbol_pointers=_dedupe(src_facts.symbol_pointers + required.symbol_pointers),
        )
    dst_facts = extract_handoff_facts(delivered)
    dst_norm = _norm(delivered)

    missing: dict[str, list[str]] = {
        "decisions": [d for d in src_facts.decisions if not _contains(dst_norm, d)],
        "constraints": [c for c in src_facts.constraints if not _contains(dst_norm, c)],
        "file_pointers": [
            f for f in src_facts.file_pointers if not _file_preserved(delivered, f)
        ],
        "symbol_pointers": [
            s for s in src_facts.symbol_pointers if not _symbol_preserved(delivered, s)
        ],
    }
    missing = {k: v for k, v in missing.items() if v}

    issues: list[FidelityIssue] = []
    codes = {
        "decisions": "decision_lost",
        "constraints": "constraint_lost",
        "file_pointers": "file_pointer_lost",
        "symbol_pointers": "symbol_pointer_lost",
    }
    for cat, items in missing.items():
        for it in items:
            issues.append(FidelityIssue(codes[cat], "error", f"{cat[:-1]} not preserved", it))

    trunc = detect_truncation(source, delivered)
    issues.extend(trunc)
    truncated = any(i.code in {"truncation_marker", "silent_prefix_truncation"} for i in trunc)

    handle_only = False
    handle = parse_report_handle(delivered)
    if handle is not None:
        digest = report_digest(source)
        if handle["sha16"] != digest["sha16"] or handle["chars"] != digest["chars"]:
            issues.append(
                FidelityIssue(
                    "handle_digest_mismatch",
                    "error",
                    f"handle chars/sha16 ({handle['chars']}/{handle['sha16']}) do not match "
                    f"source ({digest['chars']}/{digest['sha16']})",
                    handle["id"],
                )
            )
        body = _HANDLE_RE.sub("", delivered)
        handle_only = _norm(source) not in _norm(body)
        if user_facing and handle_only:
            issues.append(
                FidelityIssue(
                    "handle_only_user_return",
                    "error",
                    "user-facing return carries a report handle + summary, not the full report",
                    handle["id"],
                )
            )

    src_len = len(source.strip())
    ratio = (len(delivered.strip()) / src_len) if src_len else 1.0
    if min_char_ratio > 0 and ratio < min_char_ratio:
        issues.append(
            FidelityIssue(
                "low_char_ratio",
                "warning",
                f"delivered/source char ratio {ratio:.3f} < {min_char_ratio:.3f}",
            )
        )

    return FidelityReport(
        source_facts=src_facts,
        delivered_facts=dst_facts,
        missing=missing,
        issues=issues,
        truncated=truncated,
        handle_only=handle_only,
        char_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Obs2Act typed per-subtask handoff records (ORCH-OBS2ACT-HANDOFF-AND-SKILL-PROMOTE-GATE-1)
# ---------------------------------------------------------------------------
OBS2ACT_MAX_RECORDS = 8


def obs2act_enabled() -> bool:
    """Default-off feature flag."""
    return os.environ.get("ORCH_OBS2ACT_HANDOFF", "0").lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Obs2ActRecord:
    goal: str
    key_observations: tuple[str, ...] = ()
    decision: str = ""
    actions: tuple[str, ...] = ()
    verification_outcome: str = ""

    def render(self, max_items: int = 5, max_chars: int = 160) -> str:
        def clip(s: str) -> str:
            s = " ".join(str(s).split())
            return s if len(s) <= max_chars else s[: max_chars - 1] + "…"

        lines = [f"GOAL: {clip(self.goal)}"]
        lines += [f"OBS: {clip(o)}" for o in self.key_observations[:max_items]]
        if self.decision:
            lines.append(f"DECISION: {clip(self.decision)}")
        lines += [f"ACT: {clip(a)}" for a in self.actions[:max_items]]
        if self.verification_outcome:
            lines.append(f"VERIFY: {clip(self.verification_outcome)}")
        return "\n".join(lines)


def render_obs2act_handoff(
    records: Iterable[Obs2ActRecord], max_records: int = OBS2ACT_MAX_RECORDS, max_chars: int = 2000
) -> str:
    """Bounded compact rendering passed downstream instead of raw transcripts
    (delegation and CUA duplex episodes)."""
    out = "\n---\n".join(r.render() for r in list(records)[-max_records:])
    return out if len(out) <= max_chars else out[: max_chars - 1] + "…"


def handoff_token_cut(raw_transcript: str, records: Iterable[Obs2ActRecord]) -> float:
    """Fraction of whitespace-tokens removed vs raw transcript (replay fixture metric)."""
    raw = len(raw_transcript.split())
    if raw == 0:
        return 0.0
    return 1.0 - len(render_obs2act_handoff(records).split()) / raw
