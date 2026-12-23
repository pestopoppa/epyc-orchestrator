"""Deterministic verbatim-literal anchors for strict-budget compaction prompts."""

from __future__ import annotations

import re

_EXIT = re.compile(r"\bexited with code \d+\b|\brc=\d+\b|\bexit_code=\d+\b")
_URL = re.compile(r"https?://[^\s\"'<>)\]]+")
_ABS = re.compile(r"(?<![A-Za-z0-9_:/])/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+")
_REL = re.compile(r"(?<![A-Za-z0-9_/.])\.?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+\.[A-Za-z0-9]{1,8}")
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
    text: str, *, max_items: int = 14, max_chars: int = 480
) -> list[str]:
    if not text:
        return []
    exits = _uniq([m.group(0) for m in _EXIT.finditer(text)], 2)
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
    paths = _uniq(abs_paths, 4) + _uniq(rel_paths, 4)
    shas = _uniq(
        [
            m.group(0)
            for m in _HEX.finditer(text)
            if re.search(r"\d", m.group(0)) and re.search(r"[a-f]", m.group(0))
        ],
        4,
    )
    kvs = _uniq([m.group(0) for m in _KV.finditer(text)], 4)
    out: list[str] = []
    used = 0
    for item in exits + urls + paths + shas + kvs:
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
            f"Stay strictly within {limit} tokens and at most {int(limit * 2.5)} characters "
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
        source_text or "", max_items=14, max_chars=min(480, max(180, int(limit * 2.2)))
    )
    if anchors:
        hint += (
            "\nKey verbatim literals from input (keep exact spelling for relevant ones): "
            + "; ".join(anchors)
        )
    return hint
