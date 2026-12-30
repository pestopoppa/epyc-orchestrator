"""Deterministic verbatim-literal anchors for strict-budget compaction prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EXIT = re.compile(r"\bexited with code \d+\b|\brc=\d+\b|\bexit_code=\d+\b")
_URL = re.compile(r"https?://[^\s\"'<>)\]]+")
_ABS = re.compile(r"(?<![A-Za-z0-9_:/])/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+")
_REL = re.compile(r"(?<![A-Za-z0-9_/.])\.?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+\.[A-Za-z0-9]{1,8}")
_ARXIV = re.compile(r"\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b", re.I)
_HEX = re.compile(r"\b[0-9a-f]{7,12}\b")
_KV = re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]{1,24}\s*=\s*-?\d+(?:\.\d+)?%?")
_DATE = re.compile(r"^\d{1,4}([/-]\d{1,4}){1,2}$")
_TRAIL = ".,;:'\")}]"


def _uniq(items: list[str], cap: int) -> list[str]:
    out: list[str] = []
    for i in items:
        if i and i not in out:
            out.append(i)
        if len(out) >= cap:
            break
    return out


def extract_compaction_anchors(
    text: str, *, max_items: int = 24, max_chars: int = 820
) -> list[str]:
    if not text:
        return []
    exits = _uniq([m.group(0) for m in _EXIT.finditer(text)], 3)
    arxiv = _uniq([m.group(0) for m in _ARXIV.finditer(text)], 4)
    urls = _uniq([m.group(0).rstrip(_TRAIL) for m in _URL.finditer(text)], 3)
    abs_paths: list[str] = []
    rel_paths: list[str] = []
    for rx, bucket in ((_ABS, abs_paths), (_REL, rel_paths)):
        for m in rx.finditer(text):
            p = m.group(0).rstrip(_TRAIL)
            if p.startswith("//") or _DATE.match(p):
                continue
            if any(p in u for u in urls):
                continue
            bucket.append(p)
    paths = _uniq(abs_paths, 6) + _uniq(rel_paths, 8)
    shas = _uniq(
        [
            m.group(0)
            for m in _HEX.finditer(text)
            if re.search(r"\d", m.group(0)) and re.search(r"[a-f]", m.group(0))
        ],
        6,
    )
    kvs = _uniq([m.group(0) for m in _KV.finditer(text)], 10)
    out: list[str] = []
    used = 0
    for item in exits + urls + arxiv + paths + shas + kvs:
        if item in out or len(out) >= max_items:
            continue
        if any(item in o for o in out if len(o) > len(item)):
            continue
        if used + len(item) + 2 > max_chars:
            continue
        out.append(item)
        used += len(item) + 2
    return out


def format_compaction_hint(limit: int, unit: str, source_text: str) -> str:
    if unit == "token":
        length = (
            f"Stay strictly within {limit} tokens and at most {int(limit * 3.2)} characters "
            "(paths, hashes and punctuation tokenize densely)."
        )
    else:
        length = f"Stay strictly within {limit} words and use as few characters as possible."
    hint = (
        "Write telegraphic plain text lines only: no Markdown headers or fences, no narrative filler. "
        "NEVER brace-collapse paths (e.g. dir/{a,b}); write each path in full. Preserve file paths verbatim, "
        'plus hashes, short hex IDs, URLs, key=value metrics, and exact "exited with code N" verbatim. '
        + length
    )
    anchors = extract_compaction_anchors(
        source_text or "", max_items=24, max_chars=min(820, max(180, int(limit * 3.2)))
    )
    if anchors:
        hint += (
            "\nKey verbatim literals from input (keep exact spelling for relevant ones): "
            + "; ".join(anchors)
        )
    return hint


def estimate_compaction_length(text: str, unit: str) -> int:
    if unit == "token":
        return max(len(text.split()), (len(text) + 3) // 4)
    return len(text.split())


@dataclass(frozen=True)
class CompactionCheckResult:
    within_budget: bool
    estimated_length: int
    limit: int
    unit: str
    missing_anchors: tuple[str, ...]
    truncated_tail: bool


def check_compaction_output(
    answer: str,
    source_text: str,
    limit: int,
    unit: str,
    *,
    completion_reason: str | None = None,
) -> CompactionCheckResult:
    answer = answer or ""
    est = estimate_compaction_length(answer, unit)
    anchors = extract_compaction_anchors(source_text or "", max_items=18, max_chars=640)
    missing = tuple(a for a in anchors if a not in answer)
    stripped = answer.rstrip()
    truncated = completion_reason == "length"
    if not truncated and stripped and est >= int(limit * 0.9):
        last = stripped.split()[-1]
        truncated = stripped[-1] in ",;:(-/=" or (
            stripped[-1].isalpha() and len(last) <= 2 and not stripped.endswith(".")
        )
    return CompactionCheckResult(est <= limit, est, limit, unit, missing, truncated)


def build_compaction_repair_prompt(
    base_prompt: str, previous_answer: str, check: CompactionCheckResult
) -> str:
    unit = "tokens" if check.unit == "token" else "words"
    rule = f"must be <= {check.limit} {unit}"
    if check.unit == "token":
        rule += f" and <= {check.limit * 4} chars"
    parts = [
        base_prompt,
        "",
        f"Your draft was {check.estimated_length}/{check.limit} {unit} ({rule}).",
    ]
    if check.missing_anchors:
        parts.append(
            "Include these exact verbatim literals without dropping existing ones: "
            + "; ".join(check.missing_anchors)
        )
    if check.truncated_tail:
        parts.append("The draft ended abruptly; finish every line.")
    parts.append("Rewrite as plain telegraphic lines only, no Markdown, no filler.")
    parts += ["", "Previous draft:", previous_answer]
    return "\n".join(parts)


def select_best_compaction(
    orig: str,
    retry: str,
    source_text: str,
    limit: int,
    unit: str,
    *,
    orig_completion_reason: str | None = None,
    retry_completion_reason: str | None = None,
) -> str:
    orig = orig or ""
    retry = retry or ""
    if not retry.strip() or retry.lstrip().startswith("[ERROR"):
        return orig if orig.strip() else (retry or orig)
    if not orig.strip():
        return retry

    def key(a: str, completion_reason: str | None) -> tuple[int, int, int]:
        c = check_compaction_output(
            a, source_text, limit, unit, completion_reason=completion_reason
        )
        if c.within_budget and not c.missing_anchors and not c.truncated_tail:
            tier = 0
        elif c.within_budget and not c.truncated_tail:
            tier = 1
        elif c.within_budget:
            tier = 2
        else:
            tier = 3
        return (tier, len(c.missing_anchors), max(0, c.estimated_length - limit))

    return retry if key(retry, retry_completion_reason) < key(orig, orig_completion_reason) else orig
