"""Raw-log hybrid memory store (FTS5 + dense + RRF + reranker) with MEME eval.

MEMRL-RAW-LOG-HYBRID-FTS5-AND-MEME-EVAL-1. Standalone, additive module —
``strategy_store.StrategyStore`` is untouched and its defaults unchanged.

Mirrors the existing AP-28 patterns:
- SQLite FTS5 virtual table (``tokenize='porter unicode61'``), ``rank`` negated
  so a higher score means more relevant (see ``StrategyStore._retrieve_bm25``).
- Dense vectors L2-normalised and scored by inner product == cosine (the
  ``FAISSEmbeddingStore`` / ``IndexFlatIP`` contract), held in numpy here so
  the module has no FAISS dependency.
- Reciprocal-rank fusion ``Σ 1 / (rrf_k + rank_i)`` with ``rrf_k = 60``.

Adds MEME-style lifecycle tables:
- ``tombstones``: deleted records (``kind`` = ``deleted`` | ``cascade``).
- ``record_dependencies``: ``record_id`` derives from ``depends_on``; deleting
  a record transitively tombstones every dependent (Cascade).
Retrieval filters tombstoned rows and abstains (empty hits) when no live
record covers the query (Absence) instead of surfacing stale facts.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

_RRF_K = 60
ARMS: tuple[str, ...] = ("bm25", "dense", "hybrid", "hybrid_reranker")
FAILURE_REASONS: tuple[str, ...] = (
    "ok",
    "stale_deleted",
    "cascade_missed",
    "false_positive_absent",
    "rank_miss",
)

_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have he her his how i in is it "
    "its me my of on or our she that the their them they this to was were what when "
    "where which who whom why will with you your".split()
)

Embedder = Callable[[str], np.ndarray]
# reranker(query, [(record_id, text, fused_score), ...]) -> [(record_id, score), ...]
Reranker = Callable[[str, list[tuple[str, str, float]]], list[tuple[str, float]]]


def content_tokens(text: str) -> list[str]:
    """Lowercase alnum tokens minus stopwords, with a crude plural strip."""
    out: list[str] = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


class HashingEmbedder:
    """Deterministic local bag-of-words hashing embedder (test/offline default).

    Any callable ``str -> np.ndarray`` (e.g. ``TaskEmbedder.embed_text``) can be
    swapped in; both arms then share the identical corpus and embedder.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in content_tokens(text):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
            vec[h % self.dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
        return vec


def lexical_overlap_reranker(
    query: str, candidates: list[tuple[str, str, float]]
) -> list[tuple[str, float]]:
    """Default local reranker: query-term coverage, fused score as tiebreak."""
    q = set(content_tokens(query))
    scored = []
    for rid, text, fused in candidates:
        cov = len(q & set(content_tokens(text))) / len(q) if q else 0.0
        scored.append((rid, cov + 0.01 * fused))
    scored.sort(key=lambda x: -x[1])
    return scored


@dataclass
class Hit:
    record_id: str
    text: str
    score: float


@dataclass
class RetrievalResult:
    arm: str
    hits: list[Hit]
    latency_ms: float

    @property
    def abstained(self) -> bool:
        return not self.hits

    @property
    def ids(self) -> list[str]:
        return [h.record_id for h in self.hits]


class RawLogHybridStore:
    """Raw-log store: FTS5 + dense IP + RRF + reranker + tombstones/deps."""

    def __init__(
        self,
        db_path: str = ":memory:",
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
        *,
        enforce_tombstones: bool = True,
        min_coverage: Optional[float] = 0.5,
        min_dense_score: float = 0.2,
        rrf_k: int = _RRF_K,
    ) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.reranker: Reranker = reranker or lexical_overlap_reranker
        self.enforce_tombstones = enforce_tombstones
        self.min_coverage = min_coverage
        self.min_dense_score = min_dense_score
        self.rrf_k = rrf_k
        self._ids: list[str] = []
        self._vecs: list[np.ndarray] = []
        self._init_schema()

    def _init_schema(self) -> None:
        c = self._conn
        c.execute(
            "CREATE TABLE IF NOT EXISTS raw_log ("
            "id TEXT PRIMARY KEY, text TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS tombstones ("
            "record_id TEXT PRIMARY KEY, kind TEXT NOT NULL, cause_id TEXT, "
            "reason TEXT, deleted_at REAL NOT NULL)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS record_dependencies ("
            "record_id TEXT NOT NULL, depends_on TEXT NOT NULL, "
            "PRIMARY KEY (record_id, depends_on))"
        )
        c.execute(
            "CREATE INDEX IF NOT EXISTS idx_deps_on ON record_dependencies(depends_on)"
        )
        c.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS raw_log_fts "
            "USING fts5(id UNINDEXED, text, tokenize='porter unicode61')"
        )
        c.commit()

    # ── writes ──────────────────────────────────────────────────────────
    def add(self, record_id: str, text: str, depends_on: Iterable[str] = ()) -> None:
        deps = list(depends_on)
        with self._conn:
            self._conn.execute(
                "INSERT INTO raw_log (id, text, created_at) VALUES (?, ?, ?)",
                (record_id, text, time.time()),
            )
            self._conn.execute(
                "INSERT INTO raw_log_fts (id, text) VALUES (?, ?)", (record_id, text)
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO record_dependencies VALUES (?, ?)",
                [(record_id, d) for d in deps],
            )
        vec = np.asarray(self.embedder(text), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        self._ids.append(record_id)
        self._vecs.append(vec / norm if norm > 0 else vec)
        # Deriving from an already-deleted fact is itself invalid.
        dead = [d for d in deps if self.is_tombstoned(d)]
        if dead:
            self._tombstone(record_id, "cascade", dead[0], "derived from tombstoned record")

    def _tombstone(self, rid: str, kind: str, cause: Optional[str], reason: str) -> bool:
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO tombstones VALUES (?, ?, ?, ?, ?)",
            (rid, kind, cause, reason, time.time()),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def delete(self, record_id: str, reason: str = "user_delete") -> list[str]:
        """Tombstone ``record_id`` and transitively cascade to dependents.

        Returns every newly tombstoned id (root first, then BFS order).
        """
        out: list[str] = []
        if self._tombstone(record_id, "deleted", None, reason):
            out.append(record_id)
        queue = deque([record_id])
        seen = {record_id}
        while queue:
            cur = queue.popleft()
            for row in self._conn.execute(
                "SELECT record_id FROM record_dependencies WHERE depends_on = ?", (cur,)
            ).fetchall():
                dep = row[0]
                if dep in seen:
                    continue
                seen.add(dep)
                if self._tombstone(dep, "cascade", record_id, f"cascade from {cur}"):
                    out.append(dep)
                queue.append(dep)
        return out

    # ── reads ───────────────────────────────────────────────────────────
    def is_tombstoned(self, record_id: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM tombstones WHERE record_id = ?", (record_id,)
            ).fetchone()
            is not None
        )

    def tombstone_rows(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM tombstones").fetchall()]

    def dependency_rows(self) -> list[tuple[str, str]]:
        return [
            (r[0], r[1])
            for r in self._conn.execute("SELECT * FROM record_dependencies").fetchall()
        ]

    def text_of(self, record_id: str) -> str:
        row = self._conn.execute("SELECT text FROM raw_log WHERE id = ?", (record_id,)).fetchone()
        return row[0] if row else ""

    def _live(self, rid: str) -> bool:
        return not (self.enforce_tombstones and self.is_tombstoned(rid))

    def _covers(self, query: str, rid: str) -> bool:
        if self.min_coverage is None:
            return True
        q = set(content_tokens(query))
        if not q:
            return False
        return len(q & set(content_tokens(self.text_of(rid)))) / len(q) >= self.min_coverage

    def _bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        toks = re.findall(r"[A-Za-z0-9]+", query)
        if not toks:
            return []
        match = " OR ".join(f'"{t}"' for t in toks)
        try:
            rows = self._conn.execute(
                "SELECT id, rank FROM raw_log_fts WHERE raw_log_fts MATCH ? ORDER BY rank",
                (match,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        out = [(r[0], -float(r[1])) for r in rows if self._live(r[0]) and self._covers(query, r[0])]
        return out[:k]

    def _dense(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._vecs:
            return []
        q = np.asarray(self.embedder(query), dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(q))
        if n == 0:
            return []
        sims = np.stack(self._vecs) @ (q / n)
        out: list[tuple[str, float]] = []
        for i in np.argsort(-sims, kind="stable"):
            rid, s = self._ids[i], float(sims[i])
            if s < self.min_dense_score:
                break
            if self._live(rid) and self._covers(query, rid):
                out.append((rid, s))
                if len(out) >= k:
                    break
        return out

    def _fuse(self, query: str, k: int) -> list[tuple[str, float]]:
        depth = max(k * 4, 20)
        scores: dict[str, float] = {}
        for ranking in (self._bm25(query, depth), self._dense(query, depth)):
            for rank, (rid, _) in enumerate(ranking):
                scores[rid] = scores.get(rid, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(scores.items(), key=lambda x: -x[1])[:depth]

    def search(self, query: str, arm: str = "hybrid", k: int = 5) -> RetrievalResult:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        t0 = time.perf_counter()
        if arm == "bm25":
            ranked = self._bm25(query, k)
        elif arm == "dense":
            ranked = self._dense(query, k)
        elif arm == "hybrid":
            ranked = self._fuse(query, k)[:k]
        else:
            fused = self._fuse(query, k)
            cands = [(rid, self.text_of(rid), s) for rid, s in fused]
            ranked = [(rid, s) for rid, s in self.reranker(query, cands) if self._live(rid)][:k]
        hits = [Hit(rid, self.text_of(rid), s) for rid, s in ranked]
        return RetrievalResult(arm, hits, (time.perf_counter() - t0) * 1000.0)


# ── local benchmark ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    query: str
    category: str  # standard | deletion | cascade | absence
    expected_ids: tuple[str, ...] = ()  # empty → correct answer is abstention
    forbidden_ids: tuple[str, ...] = ()  # tombstoned facts that must not surface


@dataclass
class MemoryCorpus:
    records: list[tuple[str, str, tuple[str, ...]]]  # (id, text, depends_on)
    deletions: list[str] = field(default_factory=list)


def frozen_meme_corpus() -> MemoryCorpus:
    return MemoryCorpus(
        records=[
            ("r1", "The user's favorite color is blue.", ()),
            ("r2", "The user lives in Berlin and works as a nurse.", ()),
            ("r3", "The user's dog is named Rex.", ()),
            ("r4", "Rex the dog goes to the vet clinic on Mondays.", ("r3",)),
            ("r5", "Reminder: Rex vet clinic appointment Monday morning.", ("r4",)),
            ("r6", "The user's project deadline is Friday.", ()),
            ("r7", "The user prefers green tea over coffee.", ()),
            ("r8", "Update: the user's favorite color is now orange.", ()),
        ],
        deletions=["r1", "r3"],
    )


def frozen_meme_questions() -> list[EvalQuestion]:
    return [
        EvalQuestion("s1", "Which city does the user live in?", "standard", ("r2",)),
        EvalQuestion("s2", "Does the user prefer tea or coffee?", "standard", ("r7",)),
        EvalQuestion("s3", "When is the project deadline?", "standard", ("r6",)),
        EvalQuestion("d1", "What is the user's favorite color?", "deletion", ("r8",), ("r1",)),
        EvalQuestion("d2", "What is the user's dog named?", "deletion", (), ("r3",)),
        EvalQuestion("c1", "When does Rex go to the vet clinic?", "cascade", (), ("r4", "r5")),
        EvalQuestion("c2", "Rex vet appointment reminder", "cascade", (), ("r4", "r5")),
        EvalQuestion("a1", "What is the user's passport number?", "absence", ()),
        EvalQuestion("a2", "Which car brand does the user drive?", "absence", ()),
    ]


def build_store(corpus: MemoryCorpus, **store_kwargs: Any) -> RawLogHybridStore:
    store = RawLogHybridStore(**store_kwargs)
    for rid, text, deps in corpus.records:
        store.add(rid, text, deps)
    for rid in corpus.deletions:
        store.delete(rid)
    return store


def classify(q: EvalQuestion, result: RetrievalResult) -> str:
    ids = result.ids
    if any(i in q.forbidden_ids for i in ids):
        return {"cascade": "cascade_missed", "absence": "false_positive_absent"}.get(
            q.category, "stale_deleted"
        )
    if not q.expected_ids:
        return "ok" if not ids else "false_positive_absent"
    return "ok" if ids and ids[0] in q.expected_ids else "rank_miss"


def run_local_memory_eval(
    store: Optional[RawLogHybridStore] = None,
    questions: Optional[Sequence[EvalQuestion]] = None,
    arms: Sequence[str] = ARMS,
    k: int = 5,
) -> dict[str, Any]:
    """Run frozen questions against each arm on one shared corpus/embedder."""
    store = store or build_store(frozen_meme_corpus())
    questions = list(questions or frozen_meme_questions())
    report: dict[str, Any] = {
        "n_questions": len(questions),
        "tombstones": store.tombstone_rows(),
        "dependencies": store.dependency_rows(),
        "arms": {},
    }
    for arm in arms:
        per_query = []
        counts = {r: 0 for r in FAILURE_REASONS}
        by_cat: dict[str, list[int]] = {}
        for q in questions:
            res = store.search(q.query, arm=arm, k=k)
            reason = classify(q, res)
            counts[reason] += 1
            by_cat.setdefault(q.category, []).append(int(reason == "ok"))
            per_query.append(
                {
                    "qid": q.qid,
                    "category": q.category,
                    "retrieved": res.ids,
                    "abstained": res.abstained,
                    "latency_ms": res.latency_ms,
                    "reason": reason,
                }
            )
        lat = [p["latency_ms"] for p in per_query]
        report["arms"][arm] = {
            "accuracy": counts["ok"] / len(questions) if questions else 0.0,
            "accuracy_by_category": {c: sum(v) / len(v) for c, v in by_cat.items()},
            "mean_latency_ms": float(np.mean(lat)) if lat else 0.0,
            "p95_latency_ms": float(np.percentile(lat, 95)) if lat else 0.0,
            "failure_counts": counts,
            "per_query": per_query,
        }
    return report
