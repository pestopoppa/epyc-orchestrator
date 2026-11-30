"""Zero-LLM SAG-Wiki citation anchor relocator & SAG2 1-hop FTS5 expansion.

Implements ``UTM-SAG-CITATOR-AND-EXPANSION-1`` behind the default-off
``sag_citation_and_fts_expand`` feature flag without duplicating
``step_events.py`` storage or introducing any vector index / LLM call:

1. **SAG-Wiki Anchor Relocator** (ported from ``Zleap-AI/SAG-Wiki`` ``notes.rs``
   and ``store_notes.rs``):
   - Fast-path: SHA-256 hash match + byte-range verification -> ``"intact"``
     (zero tokenization, zero LCS).
   - Exact normalized match nearest original byte offset -> ``"moved"``
     (cleanly relocated, ``stale=False``).
   - Seed-line + token-overlap fallback + exact word-level LCS similarity
     (``2 * LCS / (|A| + |B|)``) against ``CHANGED_THRESHOLD = 0.6``:
     - ``similarity >= 0.6`` -> ``"changed"`` (relocated byte/line span, flagged
       ``stale=True`` for review).
     - ``similarity < 0.6`` -> ``"missing"`` (unrelocatable, ``stale=True``).

2. **SAG2 1-Hop Rare-Term Interleaved FTS5 Expansion** (ported from
   ``Zleap-AI/SAG-Wiki`` ``retrieval.rs`` / ``arXiv:2610.22588v2`` §3):
   - Extracts capitalized multi-word ``name_phrase``s and non-stopword single
     tokens from top hop-0 seed rows, scoring each by
     ``(1 + ln(tf)) * IDF(t) * (1 + sentence_query_overlap_IDF) * (0.5 + 0.5 * s/max_s)``.
   - Queries SQLite FTS5 separately per activated rare term (preserving caller
     session scope) and round-robin interleaves results so single-bridge-term
     next-hop events are never buried behind multi-term OR hits.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# SAG-Wiki constants (verbatim from Zleap-AI/SAG-Wiki core/src/notes.rs)
# ---------------------------------------------------------------------------

CHANGED_THRESHOLD: float = 0.6
SEED_LINES: int = 3
SEED_MIN_CHARS: int = 12
SEED_MAX_HITS: int = 50
MAX_TOKENS: int = 4000

DEFAULT_SEED_K: int = 5
DEFAULT_PROTECTED_F: int = 5
DEFAULT_EXPANSION_TERMS: int = 12
DEFAULT_HOP1_LIMIT: int = 10

# Stopwords ported from SAG-Wiki core/src/text.rs:28-30 plus common trace boilerplate.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "的", "了", "是", "在", "和", "与", "或", "哪", "什么", "哪个", "哪些",
        "如何", "怎么", "为什么", "是否", "这", "那", "一个", "一种", "请",
        "我", "你", "他", "它", "吗", "呢", "吧", "地", "得",
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
        "is", "are", "was", "were", "be", "been", "being", "by", "with",
        "from", "which", "what", "who", "how", "when", "where", "does", "do",
        "did", "that", "this", "these", "those", "it", "its", "as", "into",
        "not", "no", "but", "if", "then", "than", "so", "such", "can", "may",
        "will", "would", "should", "could", "have", "has", "had",
        "true", "false", "null", "none",
    }
)

# Sentence boundary regex preserving English initials (e.g. "J. R. Smith").
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\b[A-Z])[.!?]\s+|[。！？]+\s*|\n+")

# Capitalized multi-word name phrases (e.g. "FlashStates Engine", "J. R. Smith").
_NAME_PHRASE_RE = re.compile(
    r"(?<![0-9A-Za-z_])"
    r"(?:[A-Z]\.|[A-Z][A-Za-z0-9]*(?:[-'][A-Z][A-Za-z0-9]*)*)"
    r"(?:[ \t]+(?:[A-Z]\.|[A-Z][A-Za-z0-9]*(?:[-'][A-Z][A-Za-z0-9]*)*))+"
    r"(?![0-9A-Za-z_])"
)

# Identifier/word token extractor for SAG2 term activation.
_TERM_WORD_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z_\-\.]*[0-9A-Za-z]|[0-9A-Za-z]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+")


# ===========================================================================
# Part 1: SAG-Wiki Zero-LLM SHA-256 + Byte-Range + Word-LCS Anchor Relocator
# ===========================================================================


@dataclass(frozen=True, slots=True)
class CitationAnchor:
    """Content-addressed citation anchor (path + SHA-256 + byte range + text)."""

    path: str
    sha256: str
    start_byte: int
    end_byte: int
    text: str
    start_line: int = 1
    end_line: int = 1


@dataclass(frozen=True, slots=True)
class RelocationResult:
    """Outcome of verifying / relocating a citation anchor without an LLM."""

    state: str  # "intact" | "moved" | "changed" | "missing" | "unverified"
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    similarity: float | None
    change_ratio: float | None
    current_sha256: str | None
    fast_path: bool = False
    relocated: bool = False
    stale: bool = False
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "similarity": round(self.similarity, 6) if self.similarity is not None else None,
            "change_ratio": round(self.change_ratio, 6) if self.change_ratio is not None else None,
            "current_sha256": self.current_sha256,
            "fast_path": self.fast_path,
            "relocated": self.relocated,
            "stale": self.stale,
            "reason": self.reason,
        }


def sha256_bytes(raw: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw file bytes."""
    return hashlib.sha256(raw).hexdigest()


def span_of_bytes(raw: bytes, start_byte: int, end_byte: int) -> tuple[int, int]:
    """Return 1-based inclusive ``(start_line, end_line)`` for a byte range."""
    n = len(raw)
    s = max(0, min(start_byte, n))
    e = max(s, min(end_byte, n))
    start_line = raw[:s].count(b"\n") + 1
    if e == s:
        return (start_line, start_line)
    # Exclude a trailing newline at exact range end from incrementing end_line.
    span_slice = raw[s:e]
    inner_newlines = span_slice[:-1].count(b"\n") if span_slice.endswith(b"\n") else span_slice.count(b"\n")
    end_line = start_line + inner_newlines
    return (start_line, end_line)


def make_anchor(path: str | Path, raw: bytes, start_byte: int, end_byte: int) -> CitationAnchor:
    """Build a verified ``CitationAnchor`` from file bytes and byte bounds."""
    n = len(raw)
    if start_byte < 0 or end_byte < start_byte or end_byte > n:
        raise ValueError(f"invalid byte range [{start_byte}, {end_byte}] for {n} bytes")
    start_line, end_line = span_of_bytes(raw, start_byte, end_byte)
    text = raw[start_byte:end_byte].decode("utf-8", errors="replace")
    return CitationAnchor(
        path=str(path),
        sha256=sha256_bytes(raw),
        start_byte=start_byte,
        end_byte=end_byte,
        text=text,
        start_line=start_line,
        end_line=end_line,
    )


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xAC00 <= cp <= 0xD7AF
        or 0xF900 <= cp <= 0xFAFF
    )


def anchor_tokens(text: str) -> list[str]:
    """Tokenize text for word-level LCS (SAG-Wiki ``notes.rs:426-441``)."""
    out: list[str] = []
    start: int | None = None
    for i, ch in enumerate(text):
        cjk = _is_cjk(ch)
        is_word = ch.isalnum() and not cjk
        if is_word:
            if start is None:
                start = i
        else:
            if start is not None:
                out.append(text[start:i].lower())
                start = None
                if len(out) >= MAX_TOKENS:
                    return out
            if cjk:
                out.append(ch)
                if len(out) >= MAX_TOKENS:
                    return out
    if start is not None and len(out) < MAX_TOKENS:
        out.append(text[start:].lower())
    return out


def word_lcs_similarity(a: str, b: str) -> float:
    """Exact word-level LCS similarity in ``[0.0, 1.0]``: ``2 * LCS / (|a| + |b|)``.

    Uses Hunt-Szymanski patience indexing (provably exact LCS length in
    ``O(M log L)`` instead of ``O(|a| * |b|)``).
    """
    toks_a = anchor_tokens(a)
    toks_b = anchor_tokens(b)
    la = len(toks_a)
    lb = len(toks_b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0

    # Iterate over shorter/indexed side cleanly for fast exact LCS.
    pos_b: dict[str, list[int]] = {}
    for j, tok in enumerate(toks_b):
        lst = pos_b.get(tok)
        if lst is None:
            pos_b[tok] = [j]
        else:
            lst.append(j)
    # Descending index order enforces strictly increasing subsequence across tokens of a.
    for lst in pos_b.values():
        lst.reverse()

    tails: list[int] = []
    for tok in toks_a:
        positions = pos_b.get(tok)
        if positions is None:
            continue
        for j in positions:
            idx = bisect_left(tails, j)
            if idx == len(tails):
                tails.append(j)
            else:
                tails[idx] = j

    return (2.0 * len(tails)) / (la + lb)


@dataclass(slots=True)
class _NormalizedText:
    """LF-normalized text (no trailing line spaces) + map to source UTF-8 bytes."""

    text: str
    origin_bytes: list[int]

    def byte_span(self, start_char: int, end_char: int) -> tuple[int, int]:
        max_idx = len(self.origin_bytes) - 1
        s = self.origin_bytes[min(max(0, start_char), max_idx)]
        e = self.origin_bytes[min(max(0, end_char), max_idx)]
        return (s, e)


def _normalize_with_byte_map(source: str) -> _NormalizedText:
    """Normalize line endings to LF & strip line-end whitespace while tracking UTF-8 bytes."""
    norm_chars: list[str] = []
    origin: list[int] = []

    raw_len = len(source.encode("utf-8"))
    # Split lines preserving exact raw byte start/end of each line.
    lines_with_ends = source.splitlines(keepends=True)
    if not lines_with_ends and source == "":
        return _NormalizedText(text="", origin_bytes=[0])

    byte_cursor = 0
    last_trimmed_end_byte = 0
    num_lines = len(lines_with_ends)
    for idx, raw_line in enumerate(lines_with_ends):
        line_bytes_len = len(raw_line.encode("utf-8"))
        # Strip line ending (\r\n, \n, \r) first, then trailing whitespace.
        content = raw_line.rstrip("\r\n")
        trimmed = content.rstrip()

        ch_byte = byte_cursor
        for ch in trimmed:
            origin.append(ch_byte)
            norm_chars.append(ch)
            ch_byte += len(ch.encode("utf-8"))
        last_trimmed_end_byte = ch_byte

        # Preserve line break between lines; map newline slot to trimmed end byte
        # so slices ending at this line exclude trailing spaces and CR/LF.
        if idx + 1 < num_lines:
            origin.append(ch_byte)
            norm_chars.append("\n")

        byte_cursor += line_bytes_len

    origin.append(last_trimmed_end_byte if norm_chars else raw_len)
    return _NormalizedText(text="".join(norm_chars), origin_bytes=origin)


def relocate_anchor(
    anchor: CitationAnchor,
    current_text: str,
    *,
    current_sha256: str | None = None,
    threshold: float = CHANGED_THRESHOLD,
) -> RelocationResult:
    """Relocate ``anchor`` inside ``current_text`` with zero LLM calls.

    Port of ``SAG-Wiki/core/src/notes.rs::relocate``:
    - Exact normalized substring match -> ``"moved"`` (nearest ``anchor.start_byte``).
    - Longest seed lines -> token-overlap fallback -> word-LCS window search:
      - ``similarity >= threshold (0.6)`` -> ``"changed"`` (relocated, ``stale=True``).
      - ``similarity < threshold (0.6)`` -> ``"missing"`` (``stale=True``).
    """
    raw_bytes = current_text.encode("utf-8")
    digest = current_sha256 if current_sha256 is not None else sha256_bytes(raw_bytes)

    wanted_norm = _normalize_with_byte_map(anchor.text)
    wanted_text = wanted_norm.text.strip("\n")
    have = _normalize_with_byte_map(current_text)

    if not wanted_text:
        return RelocationResult(
            state="missing",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=digest,
            fast_path=False,
            relocated=False,
            stale=True,
            reason="empty anchor text",
        )

    # Stage 1: Exact normalized match -> "moved" (pick hit nearest original byte offset).
    best_exact: tuple[int, int] | None = None
    search_from = 0
    have_text = have.text
    have_len = len(have_text)
    while search_from <= have_len:
        at = have_text.find(wanted_text, search_from)
        if at == -1:
            break
        hit_byte, _ = have.byte_span(at, at + len(wanted_text))
        dist = abs(hit_byte - anchor.start_byte)
        if best_exact is None or dist < best_exact[1]:
            best_exact = (at, dist)
        search_from = at + 1

    if best_exact is not None:
        pos = best_exact[0]
        s_byte, e_byte = have.byte_span(pos, pos + len(wanted_text))
        s_line, e_line = span_of_bytes(raw_bytes, s_byte, e_byte)
        return RelocationResult(
            state="moved",
            start_byte=s_byte,
            end_byte=e_byte,
            start_line=s_line,
            end_line=e_line,
            similarity=1.0,
            change_ratio=0.0,
            current_sha256=digest,
            fast_path=False,
            relocated=True,
            stale=False,
            reason=None,
        )

    # Stage 2: Fuzzy relocation via longest seed lines (notes.rs:493-529).
    wanted_lines = wanted_text.splitlines()
    line_count = max(1, len(wanted_lines))
    seeds = [
        line
        for line in wanted_lines
        if sum(1 for ch in line if not ch.isspace()) >= SEED_MIN_CHARS
    ]
    seeds.sort(key=len, reverse=True)
    seeds = seeds[:SEED_LINES]
    if not seeds:
        seeds = [line for line in wanted_lines if line.strip()][:SEED_LINES]

    # Map normalized lines to (char_offset, line_text).
    have_lines: list[tuple[int, str]] = []
    offset = 0
    for chunk in have_text.splitlines(keepends=True):
        have_lines.append((offset, chunk.rstrip("\n")))
        offset += len(chunk)

    candidates: list[int] = []
    candidate_set: set[int] = set()
    pad = line_count // 4 + 1

    for seed in seeds:
        seed_stripped = seed.strip()
        if not seed_stripped:
            continue
        hits = 0
        for idx, (_, line) in enumerate(have_lines):
            if seed_stripped in line:
                hits += 1
                start_lo = max(0, idx - (line_count + pad))
                for cand in range(start_lo, idx + 1):
                    if cand not in candidate_set:
                        candidate_set.add(cand)
                        candidates.append(cand)
                if hits >= SEED_MAX_HITS:
                    break

    # Stage 3: Token-overlap line fallback when no line survived intact (notes.rs:530-562).
    if not candidates:
        wanted_line_tokens = [
            set(anchor_tokens(line))
            for line in wanted_lines
        ]
        wanted_line_tokens = [toks for toks in wanted_line_tokens if toks]
        if wanted_line_tokens:
            scored_lines: list[tuple[int, int]] = []
            for idx, (_, line) in enumerate(have_lines):
                line_toks = set(anchor_tokens(line))
                if not line_toks:
                    continue
                best_shared = 0
                for wt in wanted_line_tokens:
                    shared = len(wt & line_toks)
                    if shared * 2 >= len(wt) and shared > best_shared:
                        best_shared = shared
                if best_shared > 0:
                    scored_lines.append((best_shared, idx))
            scored_lines.sort(key=lambda item: (-item[0], item[1]))
            for _, idx in scored_lines[:SEED_MAX_HITS]:
                start_lo = max(0, idx - (line_count + pad))
                for cand in range(start_lo, idx + 1):
                    if cand not in candidate_set:
                        candidate_set.add(cand)
                        candidates.append(cand)

    # Stage 4: Evaluate candidate windows with exact word-level LCS similarity.
    lengths = (
        line_count,
        line_count + line_count // 4 + 1,
        max(1, line_count - line_count // 4),
    )
    best_window: tuple[float, int, int, int] | None = None
    num_have_lines = len(have_lines)
    for start in candidates:
        for length in lengths:
            end = min(start + length, num_have_lines)
            if end <= start:
                continue
            # Trim leading/trailing blank lines so ties never pad relocated spans.
            s_idx = start
            e_idx = end
            while s_idx < e_idx and not have_lines[s_idx][1].strip():
                s_idx += 1
            while e_idx > s_idx and not have_lines[e_idx - 1][1].strip():
                e_idx -= 1
            if e_idx <= s_idx:
                continue
            s_char = have_lines[s_idx][0]
            e_char = have_lines[e_idx - 1][0] + len(have_lines[e_idx - 1][1])
            window = have_text[s_char:e_char]
            score = word_lcs_similarity(wanted_text, window)
            span_len = e_char - s_char
            if best_window is None or score > best_window[0] or (
                score == best_window[0] and span_len < best_window[3]
            ):
                best_window = (score, s_char, e_char, span_len)

    # Stage 5: Apply CHANGED_THRESHOLD = 0.6 decision boundary (notes.rs:576-583).
    if best_window is not None and best_window[0] >= threshold:
        score, s_char, e_char, _ = best_window
        s_byte, e_byte = have.byte_span(s_char, e_char)
        s_line, e_line = span_of_bytes(raw_bytes, s_byte, e_byte)
        return RelocationResult(
            state="changed",
            start_byte=s_byte,
            end_byte=e_byte,
            start_line=s_line,
            end_line=e_line,
            similarity=score,
            change_ratio=1.0 - score,
            current_sha256=digest,
            fast_path=False,
            relocated=True,
            stale=True,
            reason=None,
        )

    low_score = best_window[0] if best_window is not None else None
    return RelocationResult(
        state="missing",
        start_byte=0,
        end_byte=0,
        start_line=0,
        end_line=0,
        similarity=low_score,
        change_ratio=(1.0 - low_score) if low_score is not None else None,
        current_sha256=digest,
        fast_path=False,
        relocated=False,
        stale=True,
        reason="cited passage not found above similarity threshold",
    )


def verify_anchor_bytes(
    anchor: CitationAnchor,
    raw_bytes: bytes,
    *,
    threshold: float = CHANGED_THRESHOLD,
) -> RelocationResult:
    """Verify ``anchor`` against current raw bytes using SHA-256 fast-path first."""
    current_hash = sha256_bytes(raw_bytes)
    n = len(raw_bytes)
    if anchor.sha256 and current_hash == anchor.sha256:
        if 0 <= anchor.start_byte <= anchor.end_byte <= n:
            sliced = raw_bytes[anchor.start_byte : anchor.end_byte].decode(
                "utf-8", errors="replace"
            )
            if (
                not anchor.text
                or sliced == anchor.text
                or sliced.replace("\r\n", "\n").strip() == anchor.text.replace("\r\n", "\n").strip()
            ):
                s_line, e_line = span_of_bytes(raw_bytes, anchor.start_byte, anchor.end_byte)
                return RelocationResult(
                    state="intact",
                    start_byte=anchor.start_byte,
                    end_byte=anchor.end_byte,
                    start_line=s_line,
                    end_line=e_line,
                    similarity=1.0,
                    change_ratio=0.0,
                    current_sha256=current_hash,
                    fast_path=True,
                    relocated=True,
                    stale=False,
                    reason=None,
                )
    current_text = raw_bytes.decode("utf-8", errors="replace")
    return relocate_anchor(
        anchor,
        current_text,
        current_sha256=current_hash,
        threshold=threshold,
    )


def _path_in_roots(path: Path, allowed_roots: Sequence[Path | str]) -> bool:
    resolved = path.expanduser().resolve()
    for root in allowed_roots:
        try:
            resolved.relative_to(Path(root).expanduser().resolve())
            return True
        except ValueError:
            continue
    return False


def verify_anchor_file(
    anchor: CitationAnchor,
    *,
    allowed_roots: Sequence[Path | str] | None = None,
    threshold: float = CHANGED_THRESHOLD,
    max_bytes: int = 2 * 1024 * 1024,
) -> RelocationResult:
    """Verify/relocate a file-backed citation anchor (fail-closed outside allowed roots)."""
    path = Path(anchor.path)
    if allowed_roots is not None and not _path_in_roots(path, allowed_roots):
        return RelocationResult(
            state="unverified",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=None,
            fast_path=False,
            relocated=False,
            stale=True,
            reason="anchor path is outside allowed read roots",
        )
    if not path.exists():
        return RelocationResult(
            state="missing",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=None,
            fast_path=False,
            relocated=False,
            stale=True,
            reason="source file not found",
        )
    if not path.is_file():
        return RelocationResult(
            state="unverified",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=None,
            fast_path=False,
            relocated=False,
            stale=True,
            reason="anchor path is not a regular file",
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return RelocationResult(
            state="unverified",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=None,
            fast_path=False,
            relocated=False,
            stale=True,
            reason=f"failed to read source file: {exc}",
        )
    if len(raw) > max_bytes:
        return RelocationResult(
            state="unverified",
            start_byte=0,
            end_byte=0,
            start_line=0,
            end_line=0,
            similarity=None,
            change_ratio=None,
            current_sha256=None,
            fast_path=False,
            relocated=False,
            stale=True,
            reason=f"source file exceeds max_bytes ({max_bytes})",
        )
    return verify_anchor_bytes(anchor, raw, threshold=threshold)


def extract_anchor_from_record(record: Mapping[str, Any]) -> CitationAnchor | None:
    """Extract a ``CitationAnchor`` from a trace record dict, if present."""
    payload: Mapping[str, Any] | None = None
    detail_raw = record.get("detail_json")
    if isinstance(detail_raw, str) and detail_raw.strip().startswith("{"):
        try:
            parsed = json.loads(detail_raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            for key in ("citation_anchor", "anchor", "source_anchor"):
                candidate = parsed.get(key)
                if isinstance(candidate, Mapping):
                    payload = candidate
                    break
            if payload is None and {"sha256", "start_byte", "end_byte"} <= set(parsed):
                payload = parsed
    elif isinstance(detail_raw, Mapping):
        for key in ("citation_anchor", "anchor", "source_anchor"):
            candidate = detail_raw.get(key)
            if isinstance(candidate, Mapping):
                payload = candidate
                break

    if payload is None:
        return None

    path = payload.get("path") or record.get("source_path")
    sha = payload.get("sha256") or payload.get("hash") or ""
    text = payload.get("text") or payload.get("cited_text") or ""
    if "bytes" in payload and isinstance(payload["bytes"], (list, tuple)) and len(payload["bytes"]) == 2:
        start_byte, end_byte = payload["bytes"]
    else:
        start_byte = payload.get("start_byte")
        end_byte = payload.get("end_byte")
    if not isinstance(path, str) or not path.strip():
        return None
    if not isinstance(start_byte, int) or not isinstance(end_byte, int):
        return None
    if not isinstance(sha, str) or not isinstance(text, str):
        return None
    start_line = payload.get("start_line")
    end_line = payload.get("end_line")
    if "lines" in payload and isinstance(payload["lines"], (list, tuple)) and len(payload["lines"]) == 2:
        start_line, end_line = payload["lines"]
    return CitationAnchor(
        path=path,
        sha256=sha,
        start_byte=start_byte,
        end_byte=end_byte,
        text=text,
        start_line=start_line if isinstance(start_line, int) else 1,
        end_line=end_line if isinstance(end_line, int) else 1,
    )


# ===========================================================================
# Part 2: SAG2 1-Hop Rare-Term Interleaved FTS5 Expansion
# ===========================================================================


@dataclass(frozen=True, slots=True)
class ExpansionTerm:
    """An activated SAG2 rare/bridge expansion term."""

    term: str
    score: float
    kind: str  # "name_phrase" | "word"


def quote_fts_term(term: str) -> str:
    """Safely quote a term/phrase for SQLite FTS5 ``MATCH`` queries."""
    cleaned = " ".join(term.strip().split())
    if not cleaned:
        return '""'
    escaped = cleaned.replace('"', '""')
    return f'"{escaped}"'


def _sag2_tokenize(text: str) -> list[str]:
    """Tokenize text into normalized content tokens (excluding stopwords)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for m in _TERM_WORD_RE.finditer(normalized):
        tok = m.group(0).strip(".-_")
        if not tok or tok in _STOPWORDS:
            continue
        if tok.isdigit():
            continue
        if len(tok) == 1 and tok.isascii():
            continue
        tokens.append(tok)
    return tokens


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    end = 0
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        seg = text[end : m.start()].strip()
        if seg:
            parts.append(seg)
        end = m.end()
    tail = text[end:].strip()
    if tail:
        parts.append(tail)
    return parts


def extract_name_phrases(sentence: str) -> list[tuple[int, int, str]]:
    """Extract capitalized multi-word name phrases (``retrieval.rs:29-37``)."""
    out: list[tuple[int, int, str]] = []
    for m in _NAME_PHRASE_RE.finditer(sentence):
        phrase_toks = _sag2_tokenize(m.group(0))
        if len(phrase_toks) >= 2:
            out.append((m.start(), m.end(), " ".join(phrase_toks)))
    return out


def _record_text(row: Mapping[str, Any]) -> str:
    """Extract searchable natural/code text from a trace event row."""
    chunks: list[str] = []
    summary = row.get("summary")
    if isinstance(summary, str) and summary.strip():
        chunks.append(summary.strip())
    detail_raw = row.get("detail_json")
    if isinstance(detail_raw, str) and detail_raw.strip():
        stripped = detail_raw.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                chunks.append(stripped)
            else:
                _collect_json_strings(parsed, chunks)
        else:
            chunks.append(stripped)
    elif isinstance(detail_raw, (Mapping, list)):
        _collect_json_strings(detail_raw, chunks)
    return "\n".join(chunks)


def _collect_json_strings(obj: Any, out: list[str], *, depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            # Skip raw SHA digests / anchor plumbing from polluting expansion terms.
            if k in ("sha256", "hash", "citation_anchor", "anchor", "source_anchor"):
                continue
            _collect_json_strings(v, out, depth=depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_strings(item, out, depth=depth + 1)


def extract_expansion_terms(
    query: str,
    seeds: Sequence[Mapping[str, Any]],
    *,
    df_lookup: Callable[[Sequence[str]], Mapping[str, int]] | None = None,
    total_docs: int | None = None,
    limit: int = DEFAULT_EXPANSION_TERMS,
) -> list[ExpansionTerm]:
    """SAG2 dynamic rare-term activation (``retrieval.rs:49-146``).

    Scores every candidate single term and capitalized ``name_phrase`` in the
    top hop-0 seeds by::

        score(t) = (1 + ln(tf)) * IDF(t) * (1 + max_sentence_query_IDF)
                   * (0.5 + 0.5 * seed_score / max_seed_score)

    Terms whose constituent tokens are all already in ``query`` are excluded.
    """
    if not seeds or limit <= 0:
        return []

    query_tokens = _sag2_tokenize(query)
    query_set = set(query_tokens)

    # Parse each seed into sentences, ungrouped words, and capitalized name phrases.
    passages: list[tuple[float, list[tuple[str, list[str], list[tuple[int, int, str]]]]]] = []
    vocab: set[str] = set(query_set)
    seed_df: dict[str, int] = {}

    for rank, seed in enumerate(seeds):
        seed_score = float(seed.get("_seed_score", 1.0 / (1.0 + 0.1 * rank)))
        text = _record_text(seed)
        parts: list[tuple[str, list[str], list[tuple[int, int, str]]]] = []
        seen_in_seed: set[str] = set()
        for sentence in _split_sentences(text):
            names = extract_name_phrases(sentence)
            ungrouped_pieces: list[str] = []
            cursor = 0
            for start, stop, _ in names:
                ungrouped_pieces.append(sentence[cursor:start])
                ungrouped_pieces.append(" ")
                cursor = stop
            ungrouped_pieces.append(sentence[cursor:])
            words = _sag2_tokenize("".join(ungrouped_pieces))
            for _, _, phrase in names:
                words.append(phrase)
            vocab.update(words)
            seen_in_seed.update(words)
            # Ensure query tokens appearing in the sentence are in vocab for IDF.
            for st in _sag2_tokenize(sentence):
                if st in query_set:
                    vocab.add(st)
                    seen_in_seed.add(st)
            parts.append((sentence, words, names))
        for term in seen_in_seed:
            seed_df[term] = seed_df.get(term, 0) + 1
        passages.append((seed_score, parts))

    max_score = max((s for s, _ in passages), default=0.0)
    vocab_list = sorted(vocab)

    if df_lookup is not None:
        raw_freq = df_lookup(vocab_list)
        frequencies: dict[str, float] = {t: float(raw_freq.get(t, 0)) for t in vocab_list}
        total = float(total_docs if total_docs is not None else max(len(seeds), max(frequencies.values(), default=1.0)))
    else:
        frequencies = {t: float(seed_df.get(t, 1)) for t in vocab_list}
        total = float(total_docs if total_docs is not None else max(len(seeds) + 1, 2))

    def _idf(term: str) -> float:
        df = frequencies.get(term, 0.0)
        return math.log(1.0 + max(0.0, total - df + 0.5) / (df + 0.5))

    ranked: dict[str, ExpansionTerm] = {}
    for seed_score, parts in passages:
        weight = 0.5 + 0.5 * (seed_score / max_score if max_score > 0.0 else 0.0)
        counts: dict[str, int] = {}
        contexts: dict[str, float] = {}
        name_terms: set[str] = set()

        for sentence, words, names in parts:
            # Query-overlap IDF in the SAME sentence (retrieval.rs:99-106).
            unique_q = set()
            ctx_idf = 0.0
            for w in _sag2_tokenize(sentence):
                if w in query_set and w not in unique_q:
                    unique_q.add(w)
                    ctx_idf += _idf(w)
            for w in words:
                counts[w] = counts.get(w, 0) + 1
                prev = contexts.get(w, 0.0)
                if ctx_idf > prev:
                    contexts[w] = ctx_idf
            for _, _, phrase in names:
                name_terms.add(phrase)

        for term, tf in counts.items():
            term_toks = _sag2_tokenize(term)
            if not term_toks or all(w in query_set for w in term_toks):
                continue
            if frequencies.get(term, 0.0) <= 0.0:
                continue
            score = (1.0 + math.log(float(tf))) * _idf(term) * (1.0 + contexts.get(term, 0.0)) * weight
            existing = ranked.get(term)
            if existing is None or score > existing.score:
                ranked[term] = ExpansionTerm(
                    term=term,
                    score=score,
                    kind="name_phrase" if term in name_terms else "word",
                )

    ordered = sorted(ranked.values(), key=lambda t: (-t.score, t.term))
    return ordered[:limit]


def interleave_candidates(
    lists: Sequence[Sequence[dict[str, Any]]],
    *,
    limit: int = DEFAULT_HOP1_LIMIT,
    key: str = "id",
) -> list[dict[str, Any]]:
    """Round-robin interleave per-term candidate lists with deduplication.

    Exact port of ``SAG-Wiki/core/src/retrieval.rs:147-165``.
    """
    if limit <= 0 or not lists:
        return []
    seen: set[Any] = set()
    result: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in lists), default=0)
    for rank in range(max_len):
        for lst in lists:
            if rank < len(lst):
                row = lst[rank]
                row_id = row.get(key)
                if row_id is None or row_id in seen:
                    continue
                seen.add(row_id)
                result.append(dict(row))
                if len(result) >= limit:
                    return result
    return result


def fts5_df_lookup_from_sqlite(
    db_path: Path | str,
    terms: Sequence[str],
    *,
    session_id: str | None = None,
) -> tuple[dict[str, int], int]:
    """Read-only exact document frequency lookup on existing ``event_fts`` table."""
    path = Path(db_path)
    if not path.exists():
        return ({}, 0)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        if session_id is not None:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM event WHERE session_id = ?", (session_id,)
                ).fetchone()[0]
            )
        else:
            total = int(conn.execute("SELECT COUNT(*) FROM event").fetchone()[0])
        freqs: dict[str, int] = {}
        for term in terms:
            q = quote_fts_term(term)
            try:
                if session_id is not None:
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM event_fts JOIN event e ON e.id = event_fts.rowid "
                        "WHERE event_fts MATCH ? AND e.session_id = ?",
                        (q, session_id),
                    ).fetchone()[0]
                else:
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM event_fts WHERE event_fts MATCH ?",
                        (q,),
                    ).fetchone()[0]
                freqs[term] = int(cnt)
            except sqlite3.OperationalError:
                freqs[term] = 0
        return (freqs, total)
    finally:
        conn.close()


def sag2_one_hop_expand(
    query: str,
    hop0_rows: Sequence[dict[str, Any]],
    search_term_fn: Callable[[str], Sequence[dict[str, Any]]],
    *,
    df_lookup: Callable[[Sequence[str]], Mapping[str, int]] | None = None,
    total_docs: int | None = None,
    seed_k: int = DEFAULT_SEED_K,
    protected_f: int = DEFAULT_PROTECTED_F,
    expansion_term_limit: int = DEFAULT_EXPANSION_TERMS,
    hop1_limit: int = DEFAULT_HOP1_LIMIT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute SAG2 1-hop rare-term interleaved FTS5 expansion over hop-0 rows.

    Preserves all protected hop-0 rows (top ``protected_f`` and remaining hop-0
    matches) and appends up to ``hop1_limit`` unique interleaved 1-hop rows
    found by querying each activated rare term independently.
    """
    base_rows = [dict(r) for r in hop0_rows]
    if not base_rows:
        return base_rows, {
            "enabled": True,
            "terms": [],
            "hop0_count": 0,
            "hop1_count": 0,
        }

    seeds = base_rows[: max(1, seed_k)]
    hop0_ids = {r.get("id") for r in base_rows if r.get("id") is not None}

    # If no explicit SQLite DF lookup was provided, probe candidate terms via
    # search_term_fn once and reuse the exact returned lists for both DF and
    # Stage 4 per-term interleaved expansion (zero duplicate queries!).
    cached_hits: dict[str, list[dict[str, Any]]] = {}
    if df_lookup is None:
        prelim_terms = extract_expansion_terms(
            query,
            seeds,
            df_lookup=None,
            total_docs=total_docs,
            limit=max(expansion_term_limit * 2, 24),
        )
        probed_df: dict[str, int] = {}
        seen_corpus_ids: set[Any] = set(hop0_ids)
        for et in prelim_terms:
            q = quote_fts_term(et.term)
            try:
                hits = list(search_term_fn(q))
            except Exception:  # noqa: BLE001
                hits = []
            cached_hits[et.term] = hits
            probed_df[et.term] = len(hits)
            for h in hits:
                hid = h.get("id")
                if hid is not None:
                    seen_corpus_ids.add(hid)
        # Re-rank using the observed corpus DFs (so rare bridge terms outrank
        # high-DF background words).
        inferred_total = max(len(seen_corpus_ids) + 1, total_docs or 0, 2)
        for qt in _sag2_tokenize(query):
            probed_df.setdefault(qt, max(1, len(hop0_rows)))
        terms = extract_expansion_terms(
            query,
            seeds,
            df_lookup=lambda vocab: {t: probed_df.get(t, 0) for t in vocab},
            total_docs=inferred_total,
            limit=expansion_term_limit,
        )
    else:
        terms = extract_expansion_terms(
            query,
            seeds,
            df_lookup=df_lookup,
            total_docs=total_docs,
            limit=expansion_term_limit,
        )

    per_term_lists: list[list[dict[str, Any]]] = []
    activated_names: list[str] = []
    for et in terms:
        activated_names.append(et.term)
        if et.term in cached_hits:
            raw_hits = cached_hits[et.term]
        else:
            q = quote_fts_term(et.term)
            try:
                raw_hits = list(search_term_fn(q))
            except Exception:  # noqa: BLE001
                raw_hits = []
        novel = [
            {
                **dict(row),
                "_rank_source": "fts_sag2_hop1",
                "_expansion_term": et.term,
            }
            for row in raw_hits
            if row.get("id") not in hop0_ids
        ]
        if novel:
            per_term_lists.append(novel)

    hop1_rows = interleave_candidates(per_term_lists, limit=hop1_limit)
    # Keep protected top-F + remaining hop-0 rows intact, followed by hop-1 rows.
    _ = protected_f  # All hop-0 rows (including top-F) are preserved ahead of hop-1.
    combined = base_rows + hop1_rows
    meta = {
        "enabled": True,
        "terms": activated_names,
        "hop0_count": len(base_rows),
        "hop1_count": len(hop1_rows),
    }
    return combined, meta
