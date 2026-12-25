#!/usr/bin/env python3
"""AEI-KB-BREADCRUMB-AB offline prep: breadcrumb chunk encoder + paired A/B evaluator.

Zero inference / zero GPU. Includes a deterministic BM25 fixture harness.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

KS = (3, 5, 10)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    file_path: str
    heading_stack: tuple[str, ...]
    text: str  # raw display text
    encoded: str  # breadcrumb-prefixed text


def format_breadcrumb_chunk(file_path: str, heading_stack: list[str] | tuple[str, ...], chunk_text: str) -> str:
    """Return ``path: <p> | section: h1 > h2\\n<chunk_text>`` (raw text untouched)."""
    return f"path: {file_path} | section: {' > '.join(heading_stack)}\n{chunk_text}"


def chunk_markdown(file_path: str, markdown: str, max_chars: int = 1200) -> list[Chunk]:
    """Split by headings (fence-aware), then by paragraph to ``max_chars``.

    The heading stack is exact: a heading of level n pops everything at level >= n.
    """
    stack: list[tuple[int, str]] = []
    sections: list[tuple[tuple[str, ...], list[str]]] = [((), [])]
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
            sections.append((tuple(t for _, t in stack), []))
        else:
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for hs, lines in sections:
        paras = [p.strip() for p in "\n".join(lines).split("\n\n") if p.strip()]
        buf = ""
        pieces: list[str] = []
        for p in paras:
            if buf and len(buf) + len(p) + 2 > max_chars:
                pieces.append(buf)
                buf = p
            else:
                buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            pieces.append(buf)
        for piece in pieces:
            cid = f"{file_path}#{len(chunks)}"
            chunks.append(Chunk(cid, file_path, hs, piece, format_breadcrumb_chunk(file_path, hs, piece)))
    return chunks


def recall_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _slice_stats(
    qids: list[str], rel: dict[str, set[str]], base: dict[str, list[str]], bc: dict[str, list[str]],
    n_boot: int, seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(qids)}
    for k in KS:
        b = [recall_at_k(base.get(q, []), rel[q], k) for q in qids]
        c = [recall_at_k(bc.get(q, []), rel[q], k) for q in qids]
        d = [y - x for x, y in zip(b, c)]
        rng = random.Random(f"{seed}:{k}")
        boots = sorted(_mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(n_boot)) if d and n_boot else []
        out[f"recall@{k}"] = {
            "baseline": _mean(b), "breadcrumb": _mean(c), "delta": _mean(d),
            "wins": sum(1 for x in d if x > 1e-12), "losses": sum(1 for x in d if x < -1e-12),
            "ties": sum(1 for x in d if abs(x) <= 1e-12),
            "boot_ci95": [boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]] if boots else None,
        }
    return out


def evaluate_breadcrumb_ab(
    queries: list[dict[str, Any]],
    baseline_rankings: dict[str, list[str]],
    breadcrumb_rankings: dict[str, list[str]],
    in_doc_subset_ids: set[str] | list[str],
    min_full_delta: float = 0.02,
    min_in_doc_delta: float = 0.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """queries: [{'id': str, 'relevant': [chunk_ids]}]. Rankings: qid -> ranked ids."""
    rel = {q["id"]: set(q["relevant"]) for q in queries}
    all_ids = [q["id"] for q in queries]
    sub = set(in_doc_subset_ids)
    in_ids = [q for q in all_ids if q in sub]
    full = _slice_stats(all_ids, rel, baseline_rankings, breadcrumb_rankings, n_boot, seed)
    indoc = _slice_stats(in_ids, rel, baseline_rankings, breadcrumb_rankings, n_boot, seed)
    fd = full["recall@10"]["delta"]
    idd = indoc["recall@10"]["delta"] if in_ids else 0.0
    keep = fd >= min_full_delta - 1e-12 and idd >= min_in_doc_delta - 1e-12
    return {
        "full_pool": full, "in_document": indoc,
        "stop_rule": {"min_full_recall10_delta": min_full_delta, "min_in_doc_recall10_delta": min_in_doc_delta},
        "verdict": "keep" if keep else "drop",
    }


# ---- deterministic BM25 fixture harness (no model inference) ----
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    return _TOK.findall(s.lower())


def bm25_rank(query: str, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> list[str]:
    toks = {i: tokenize(t) for i, t in docs.items()}
    n = len(toks)
    avg = sum(len(t) for t in toks.values()) / max(n, 1) or 1.0
    df: Counter[str] = Counter()
    for t in toks.values():
        df.update(set(t))
    scores: dict[str, float] = {}
    for i, t in toks.items():
        tf = Counter(t)
        s = 0.0
        for w in tokenize(query):
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores[i] = s
    return sorted(docs, key=lambda i: (-scores[i], i))


FIXTURE_DOCS = {
    "docs/alpha.md": "# Alpha\n\n## Install\n\nRun the setup script.\n\n## Config\n\nSet the value.\n",
    "docs/beta.md": "# Beta\n\n## Install\n\nRun the setup script.\n\n## Config\n\nSet the value.\n",
    "docs/gamma.md": "# Gamma\n\n## Tuning\n\nAdjust the value carefully.\n",
}
FIXTURE_QUERIES = [
    {"id": "q1", "text": "alpha install setup", "relevant": ["docs/alpha.md#0"], "in_doc": True},
    {"id": "q2", "text": "beta config value", "relevant": ["docs/beta.md#1"], "in_doc": True},
    {"id": "q3", "text": "gamma tuning", "relevant": ["docs/gamma.md#0"], "in_doc": False},
]


def run_fixture() -> dict[str, Any]:
    chunks = [c for p, t in sorted(FIXTURE_DOCS.items()) for c in chunk_markdown(p, t)]
    raw = {c.chunk_id: c.text for c in chunks}
    enc = {c.chunk_id: c.encoded for c in chunks}
    base = {q["id"]: bm25_rank(q["text"], raw) for q in FIXTURE_QUERIES}
    bc = {q["id"]: bm25_rank(q["text"], enc) for q in FIXTURE_QUERIES}
    sub = {q["id"] for q in FIXTURE_QUERIES if q["in_doc"]}
    return evaluate_breadcrumb_ab(FIXTURE_QUERIES, base, bc, sub)


if __name__ == "__main__":
    import json

    print(json.dumps(run_fixture(), indent=2, sort_keys=True))
