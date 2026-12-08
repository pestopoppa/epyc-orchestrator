"""REPL-EMB-3.1: extractive spill summary (no worker call).

Replaces the 512-token worker summary of ``REPLEnvironment._spill_output`` with
verbatim material only: head, tail, and the top-k chunks most relevant to the
task query (lexical token overlap, IDF-weighted over the output's own chunks).
Pure and deterministic; nothing here talks to a model or an embedder.

Default OFF behind the ``spill_extractive_summary`` feature flag.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}|\d{2,}")


def detect_spill_shape_header(output: str) -> str | None:
    """Describe recognisable structures without interpreting their content."""
    if re.search(
        r"(?m)^(?:diff --git |@@ |\*\*\* (?:Begin|Update|Add|Delete)|--- [ab]/|\+\+\+ [ab]/)",
        output,
    ):
        return None
    stripped = output.strip()
    if not stripped:
        return None
    if stripped[0] in "[{":
        try:
            value = json.loads(stripped)
        except (ValueError, RecursionError):
            return None
        if isinstance(value, dict):
            keys = list(value)
            shown = ", ".join(repr(k) for k in keys[:10])
            suffix = ", ..." if len(keys) > 10 else ""
            return f"[Shape: JSON object; {len(keys)} keys: {shown}{suffix}]"
        if isinstance(value, list):
            return f"[Shape: JSON array; {len(value)} items]"
        return None
    lines = output.splitlines()
    summary = [
        line.strip()
        for line in lines
        if re.search(r"\b\d+ (?:passed|failed|error|errors|skipped|xfailed|xpassed)\b", line, re.I)
    ]
    evidence = [
        line.strip()
        for line in lines
        if re.search(
            r"^(?:FAILED\b|ERROR\b|(?:E\s+)?AssertionError\b|Traceback \(most recent call last\):)",
            line.strip(),
            re.I,
        )
    ]
    if summary or evidence:
        return "[Shape: test/traceback log; " + " | ".join(summary[:1] + evidence[:5]) + "]"
    for delimiter, name in (("\t", "TSV"), (",", "CSV")):
        if delimiter not in lines[0]:
            continue
        try:
            rows = list(
                csv.reader(io.StringIO(output, newline=""), delimiter=delimiter, strict=True)
            )
        except csv.Error:
            continue
        if (
            len(rows) >= 2
            and len(rows[0]) >= 2
            and all(rows[0])
            and all(len(row) == len(rows[0]) for row in rows)
            and all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ .-]*", col) for col in rows[0])
        ):
            cols = ", ".join(rows[0][:10]) + (", ..." if len(rows[0]) > 10 else "")
            return f"[Shape: {name} table; columns: {cols}; {len(rows) - 1} rows]"
    try:
        tree = ast.parse(output)
    except (SyntaxError, ValueError, RecursionError):
        return None
    symbols = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if symbols:
        shown = ", ".join(symbols[:10]) + (", ..." if len(symbols) > 10 else "")
        return f"[Shape: Python code; symbols: {shown}]"
    return None


def verify_spill_quotes(
    full_spill: str,
    quotes: list[str],
    *,
    exit_status: int | None = None,
    summary_text: str | None = None,
) -> dict:
    """Verify verbatim excerpts and signal when a caller must use a fallback."""
    spill_bytes = full_spill.encode("utf-8")
    verified = [quote for quote in quotes if quote and quote.encode("utf-8") in spill_bytes]
    reasons = []
    if len(verified) != len(quotes):
        reasons.append("One or more quotes are empty or do not match the spill.")
    if summary_text is not None and (
        not summary_text.strip() or len(summary_text.encode("utf-8")) >= len(spill_bytes)
    ):
        reasons.append("Summary must be non-empty and shorter than the spill.")
    if (
        exit_status is not None
        and exit_status != 0
        and not any(
            re.search(r"error|fail|exception|traceback|assert", quote, re.I) for quote in verified
        )
    ):
        reasons.append("Failed execution requires a verified failure-evidence quote.")
    return {
        "ok": not reasons,
        "verified_quotes": verified,
        "reasons": reasons,
        "fallback_required": bool(reasons),
    }


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def split_chunks(text: str, chunk_chars: int) -> list[tuple[int, str]]:
    """Split on line boundaries into ~chunk_chars chunks. Returns (start_offset, text)."""
    chunks: list[tuple[int, str]] = []
    cur_start = 0
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len and cur_len + len(line) > chunk_chars:
            chunks.append((cur_start, text[cur_start : cur_start + cur_len]))
            cur_start += cur_len
            cur_len = 0
        cur_len += len(line)
    if cur_len:
        chunks.append((cur_start, text[cur_start : cur_start + cur_len]))
    return chunks


def top_k_chunks(
    output: str,
    query: str,
    *,
    k: int,
    chunk_chars: int,
    exclude_before: int = 0,
    exclude_after: int | None = None,
) -> list[tuple[int, str, float]]:
    """Rank chunks of ``output`` by IDF-weighted overlap with ``query``.

    Chunks that start before ``exclude_before`` or at/after ``exclude_after`` (already shown
    verbatim as head/tail) are skipped. Zero-score chunks are never returned.
    Result is ordered by offset, not score, so it reads in document order.
    """
    q = set(_tokens(query))
    if not q or k <= 0:
        return []
    chunks = split_chunks(output, chunk_chars)
    n = len(chunks)
    if n == 0:
        return []
    chunk_toks = [set(_tokens(c)) for _, c in chunks]
    df: Counter[str] = Counter()
    for toks in chunk_toks:
        df.update(toks & q)
    scored: list[tuple[float, int]] = []
    for i, (off, _c) in enumerate(chunks):
        if off < exclude_before:
            continue
        if exclude_after is not None and off >= exclude_after:
            continue
        s = sum(math.log(1.0 + n / df[t]) for t in chunk_toks[i] & q)
        if s > 0:
            scored.append((s, i))
    scored.sort(key=lambda p: (-p[0], p[1]))
    picked = sorted(scored[:k], key=lambda p: p[1])
    return [(chunks[i][0], chunks[i][1], s) for s, i in picked]


def extractive_summary(
    output: str,
    query: str,
    *,
    head_chars: int = 600,
    tail_chars: int = 400,
    top_k: int = 3,
    chunk_chars: int = 400,
) -> str:
    """Head + tail + top-k task-relevant chunks, all verbatim, with char offsets."""
    n = len(output)
    if n <= head_chars + tail_chars:
        return output
    head = output[:head_chars]
    tail = output[-tail_chars:]
    parts = [head, f"...[{n - head_chars - tail_chars} chars omitted]..."]
    hits = top_k_chunks(
        output,
        query,
        k=top_k,
        chunk_chars=chunk_chars,
        exclude_before=head_chars,
        exclude_after=n - tail_chars,
    )
    if hits:
        parts.append(f"[{len(hits)} task-relevant excerpt(s)]")
        for off, text, _score in hits:
            parts.append(f"[@char {off}]\n{text.rstrip()}")
        parts.append("...")
    parts.append(tail)
    body = "\n".join(parts)
    shape = detect_spill_shape_header(output)
    if shape and len(shape) + 1 + len(body) < n:
        body = shape + "\n" + body
    if len(body) >= n:
        budget = max(0, n - 2)
        head_budget = min(head_chars, (budget + 1) // 2)
        tail_budget = min(tail_chars, budget - head_budget)
        body = output[:head_budget] + "\n" + (output[-tail_budget:] if tail_budget else "")
    return body
