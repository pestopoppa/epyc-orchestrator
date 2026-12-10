#!/usr/bin/env python3
"""REPL-EMB-LIMIT-RRF-CONTROL-1: LIMIT-small (46 docs, all C(46,2) pairs) plus synonym cell.

Non-gating stress cell; it does not replace the REPL-EMB-2.1 kill rule. BM25 and RRF run through
the shipped ``ContextSearchIndex``. The dense legs are a SYNTHETIC random-projection control,
not EmbeddingGemma 2: synonyms share a concept vector by construction (an oracle), so paraphrase
dense recall says nothing about any real model. ``--rerank`` adds a real CPU ColBERT reranker
over the RRF top-10.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.repl_environment import context_search as cs  # noqa: E402

N_DOCS = 46
KS = (2, 5, 10)
RERANK_DEPTH = 10


def _word(tag: str, i: int) -> str:
    """Deterministic pronounceable pseudo-word, unique per (tag, i)."""
    out, n = [tag], i
    for _ in range(3):
        n, r = divmod(n, 100)
        out.append("bdfgklmnprstvzhjcwxy"[r // 5] + "aeiou"[r % 5])
    return "".join(out)


def build_fixture(n_docs: int = N_DOCS) -> dict:
    pairs = list(itertools.combinations(range(n_docs), 2))
    likes: list[list[int]] = [[] for _ in range(n_docs)]
    for attr, pair in enumerate(pairs):
        for d in pair:
            likes[d].append(attr)
    names = [_word("P", d).capitalize() for d in range(n_docs)]
    docs = [f"{names[d]} likes {', '.join(_word('lo', a) for a in likes[d])}." for d in range(n_docs)]
    queries = []
    for attr, pair in enumerate(pairs):
        gold = list(pair)
        queries.append({"slice": "lexical", "text": f"Who likes {_word('lo', attr)}?",
                        "attr": attr, "gold": gold})
        queries.append({"slice": "synonym", "text": f"Which person is fond of {_word('su', attr)}?",
                        "attr": attr, "gold": gold})
    return {"docs": docs, "likes": likes, "queries": queries}


class SyntheticEmbedder:
    """Random-projection concept vectors; NOT a language model. The id carries no EG2 marker."""

    def __init__(self, fixture: dict, dim: int, seed: int = 0) -> None:
        self.model_id = f"synthetic-jl-{dim}-seed{seed}"
        n_attr = len(fixture["queries"]) // 2
        rng = np.random.default_rng(seed)
        concept = rng.standard_normal((n_attr, dim)).astype(np.float32)
        concept /= np.linalg.norm(concept, axis=1, keepdims=True)
        self._vec = {q["text"]: concept[q["attr"]] for q in fixture["queries"]}
        for text, liked in zip(fixture["docs"], fixture["likes"]):
            v = concept[liked].sum(axis=0)
            self._vec[text] = v / np.linalg.norm(v)

    def embed(self, texts, *, timeout_s, admission_wait_s):
        return cs.DenseResult(np.stack([self._vec[t] for t in texts]), self.model_id)


def build_index(fixture: dict) -> cs.ContextSearchIndex:
    sections = [SimpleNamespace(name=f"{i:02d}", text=t) for i, t in enumerate(fixture["docs"])]
    index = cs.ContextSearchIndex(sections, chunk_max_chars=4000)
    if len(index.chunks) != len(fixture["docs"]):
        raise RuntimeError("fixture documents must map one-to-one onto chunks")
    return index


def recall(ranking: list[int], gold: list[int], k: int) -> float:
    return len(set(ranking[:k]) & set(gold)) / len(gold)


def summarise(fixture: dict, rankings: list[list[int]]) -> dict:
    out = {}
    for name in ("lexical", "synonym"):
        rows = [(r, q["gold"]) for r, q in zip(rankings, fixture["queries"]) if q["slice"] == name]
        out[name] = {f"recall@{k}": round(float(np.mean([recall(r, g, k) for r, g in rows])), 4)
                     for k in KS}
    return out


def demotion(fixture: dict, bm25: list[list[int]], fused: list[list[int]]) -> dict:
    """Gold docs on exact-lexical queries that RRF ranks worse than BM25 alone does."""
    worse = total = 0
    lost = {k: 0 for k in KS}
    for q, b, f in zip(fixture["queries"], bm25, fused):
        if q["slice"] != "lexical":
            continue
        for g in q["gold"]:
            if g not in b:
                continue
            total += 1
            rb = b.index(g)
            rf = f.index(g) if g in f else len(fixture["docs"])
            worse += rf > rb
            for k in KS:
                lost[k] += rb < k <= rf
    return {"gold_bm25_hits": total, "rank_worsened": worse,
            "pushed_out_of_top_k": {str(k): v for k, v in lost.items()}}


def run_arms(fixture: dict, seed: int = 0) -> dict[str, list[list[int]]]:
    docs, queries = fixture["docs"], fixture["queries"]
    bm25 = cs.BM25Index(docs)
    rankings = {"bm25": [[i for i, _ in bm25.scores(q["text"])] for q in queries]}
    for dim in (256, 768):
        embedder = SyntheticEmbedder(fixture, dim, seed)
        doc_vecs = np.stack([embedder._vec[t] for t in docs])
        rankings[f"synthetic_dense@{dim}"] = [
            np.argsort(-(doc_vecs @ embedder._vec[q["text"]]), kind="stable").tolist()
            for q in queries]
        index = build_index(fixture)
        fused = []
        for q in queries:
            hits, meta = index.search(q["text"], cs.SEARCH_MAX_K, section=None, embedder=embedder)
            if meta["mode"] != cs.MODE_HYBRID:
                raise RuntimeError(f"expected hybrid, got {meta['mode']}")
            fused.append([int(h["section"]) for h in hits])
        rankings[f"rrf_bm25+synthetic@{dim}"] = fused
    return rankings


def colbert_rerank(fixture: dict, base: list[list[int]]) -> list[list[int]]:
    """Rerank the top RERANK_DEPTH of ``base`` with the local ONNX ColBERT on CPU."""
    from src.retrieval import colbert_encoder as ce

    if not ce.ensure_loaded():
        raise RuntimeError("ColBERT unavailable")
    d_max, q_max = ce.max_document_tokens(), ce.max_query_tokens()
    docs = [ce.encode(t, d_max, role=ce.ROLE_DOCUMENT) for t in fixture["docs"]]
    out = []
    for q, ranking in zip(fixture["queries"], base):
        qv = ce.encode(q["text"], q_max, role=ce.ROLE_QUERY)
        head = sorted(ranking[:RERANK_DEPTH], key=lambda i: -ce.maxsim(qv, docs[i]))
        out.append(head + ranking[RERANK_DEPTH:])
    return out


def build_receipt(rerank: bool = False, seed: int = 0) -> dict:
    fixture = build_fixture()
    rankings = run_arms(fixture, seed)
    rerank_note = "not_run"
    if rerank:
        from src.retrieval import colbert_encoder as ce

        base = "rrf_bm25+synthetic@256"
        rankings[f"{base}+colbert"] = colbert_rerank(fixture, rankings[base])
        d_max = ce.max_document_tokens()
        rerank_note = (f"live CPU ONNX {ce.resolve_model_dir()[0].name}, RRF top-{RERANK_DEPTH}, "
                       f"documents truncated at {d_max} tokens")
    return {
        "id": "REPL-EMB-LIMIT-RRF-CONTROL-1",
        "gating": False,
        "embeddings": "synthetic random-projection control (NOT EG2, not a live model); "
                      "synonyms share a concept vector by construction",
        "reranker": rerank_note,
        "fixture": {"docs": len(fixture["docs"]), "queries_per_slice": len(fixture["queries"]) // 2,
                    "sha256": hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest()},
        "rrf_k": cs.RRF_K,
        "seed": seed,
        "recall": {arm: summarise(fixture, r) for arm, r in rankings.items()},
        "rrf_vs_bm25_lexical": {arm: demotion(fixture, rankings["bm25"], r)
                                for arm, r in rankings.items() if arm.startswith("rrf_")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rerank", action="store_true")
    args = ap.parse_args()
    receipt = build_receipt(args.rerank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
