"""Opt-in lexical retrieval, masked relation planning, and offline research probes."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

_INDEX_WEIGHTS = {"title": 0.75, "passage": 0.75, "full_page": 1.0}
_WORD = re.compile(r"[^\W_]+")
ConflictDecision = Literal["inject", "flag_conflict", "abstain"]


@dataclass(frozen=True)
class CirrusPage:
    page_id: str
    title: str
    passages: tuple[str, ...]
    full_page: str


@dataclass(frozen=True)
class SearchHit:
    page_id: str
    score: float


class _BM25:
    def __init__(self, documents: Iterable[tuple[str, str]]) -> None:
        self.lengths = []
        self.postings = defaultdict(list)
        self.page_ids = []
        for page_id, content in documents:
            counts = Counter(_WORD.findall(content.casefold()))
            doc = len(self.page_ids)
            self.page_ids.append(page_id)
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((doc, count))
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1) or 1.0

    def rank(self, query: str) -> list[SearchHit]:
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(_WORD.findall(query.casefold()))):
            postings = self.postings.get(term, ())
            idf = math.log1p((len(self.page_ids) - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, frequency in postings:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[doc] / self.average_length)
                scores[doc] += idf * (frequency * 2.2) / (frequency + norm)
        best: dict[str, float] = {}
        for doc, score in scores.items():
            page_id = self.page_ids[doc]
            best[page_id] = max(score, best.get(page_id, 0.0))
        return _rank_hits(best)


def _rank_hits(scores: Mapping[str, float]) -> list[SearchHit]:
    return [
        SearchHit(page_id, score)
        for page_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


class CirrusThreeIndexRRF:
    """Rank pages with three BM25 indexes, collapsing passage hits before fusion."""

    def __init__(
        self,
        pages: Iterable[CirrusPage],
        *,
        k: float = 5,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        pages = tuple(pages)
        if len({page.page_id for page in pages}) != len(pages):
            raise ValueError("page IDs must be unique")
        if not math.isfinite(k) or k < 0:
            raise ValueError("k must be finite and nonnegative")
        self.k = k
        self.weights = dict(_INDEX_WEIGHTS if weights is None else weights)
        if (
            self.weights.keys() != _INDEX_WEIGHTS.keys()
            or any(not math.isfinite(w) or w < 0 for w in self.weights.values())
            or not any(self.weights.values())
        ):
            raise ValueError("supply a finite nonnegative weight for each index with one positive")
        self._indexes = {
            "title": _BM25((page.page_id, page.title) for page in pages),
            "passage": _BM25(
                (page.page_id, passage) for page in pages for passage in page.passages
            ),
            "full_page": _BM25((page.page_id, page.full_page) for page in pages),
        }

    def search_index(self, query: str, index: str, *, limit: int = 10) -> list[SearchHit]:
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        return self._indexes[index].rank(query)[:limit]

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        scores: dict[str, float] = defaultdict(float)
        for index, lexical in self._indexes.items():
            weight = self.weights[index]
            if weight:
                for rank, hit in enumerate(lexical.rank(query), start=1):
                    scores[hit.page_id] += weight / (self.k + rank)
        return _rank_hits(scores)[:limit]


@dataclass(frozen=True)
class MaskedRelationQuery:
    subject: str
    relation: str
    object_slot: str
    object_type: str

    def retrieval_query(self, bindings: Mapping[str, str] | None = None) -> str:
        """Resolve the previous hop's entity before searching for this hop."""
        subject = self.subject
        if subject.startswith("[MASK_"):
            subject = (bindings or {})[subject]
        return f"{subject} {self.relation}"


def plan_masked_relation_queries(
    entity: str, relations: Sequence[tuple[str, str]]
) -> tuple[MaskedRelationQuery, ...]:
    """Compile caller-decomposed (relation, object type) pairs into a typed chain."""
    subject = entity.strip()
    if not subject or subject.startswith("[MASK_") or not relations:
        raise ValueError("supply a known starting entity and at least one relation")
    queries = []
    for step, (relation, object_type) in enumerate(relations, start=1):
        if not relation.strip() or not object_type.strip():
            raise ValueError("relations and object types must be nonempty")
        slot = f"[MASK_{step}]"
        queries.append(MaskedRelationQuery(subject, relation.strip(), slot, object_type.strip()))
        subject = slot
    return tuple(queries)


def detect_parametric_retrieval_conflict(
    parametric_answer: str | None,
    retrieved_answer: str | None,
    scores: Sequence[float],
    *,
    min_top_score: float,
    min_margin: float,
) -> ConflictDecision:
    """Gate injection using thresholds calibrated by the caller on held-out retrieval.

    Scores must be comparable and higher-is-better. Supply at least two scores
    for distinct candidates. Answers should be canonical values for the same
    relation, with equivalence limited here to case and whitespace normalization.
    """
    if not math.isfinite(min_top_score) or not math.isfinite(min_margin) or min_margin < 0:
        raise ValueError("thresholds must be finite and min_margin must be nonnegative")
    if len(scores) < 2 or not all(map(math.isfinite, scores)) or not retrieved_answer:
        return "abstain"
    top, runner_up = sorted(scores, reverse=True)[:2]
    retrieved = " ".join(retrieved_answer.casefold().split())
    parametric = " ".join((parametric_answer or "").casefold().split())
    if not retrieved or top < min_top_score or top - runner_up < min_margin:
        return "abstain"
    if parametric and parametric != retrieved:
        return "flag_conflict"
    return "inject"


def run_minddr_multihop_fixture(*, limit: int = 1) -> dict[str, dict[str, float]]:
    """Compare evidence recall and MRR on two offline, two-hop Wikipedia QA chains.

    The passages are authored fixture text. The next hop uses the gold bridge
    entity, so these metrics isolate retrieval quality on the same hop queries.
    MRR uses zero for evidence absent from the returned results.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    pages = (
        CirrusPage(
            "hamlet",
            "Hamlet",
            ("Shakespeare wrote the tragedy Hamlet.",),
            "Hamlet author William Shakespeare wrote the tragedy Hamlet.",
        ),
        CirrusPage(
            "shakespeare",
            "William Shakespeare",
            ("William Shakespeare was born in Stratford-upon-Avon.",),
            "William Shakespeare birthplace Stratford-upon-Avon.",
        ),
        CirrusPage(
            "pisa",
            "Leaning Tower of Pisa",
            ("The Leaning Tower of Pisa stands in Pisa.",),
            "Leaning Tower of Pisa city Pisa.",
        ),
        CirrusPage(
            "pisa-city",
            "Pisa",
            ("The municipality of Pisa belongs to Tuscany.",),
            "Pisa region Tuscany.",
        ),
        CirrusPage(
            "catalog",
            "Reference catalog",
            (
                "Hamlet author",
                "William Shakespeare birthplace",
                "Leaning Tower of Pisa city",
                "Pisa region",
            ),
            "Reference catalog entries include Hamlet author, William Shakespeare birthplace, "
            "Leaning Tower of Pisa city, and Pisa region. The catalog labels indicate fields "
            "for bibliographies, biographies, architectural studies and geographic directories.",
        ),
    )
    cases = (
        (
            "Hamlet",
            (("author", "person"), ("birthplace", "town")),
            "William Shakespeare",
            ("hamlet", "shakespeare"),
        ),
        (
            "Leaning Tower of Pisa",
            (("city", "city"), ("region", "region")),
            "Pisa",
            ("pisa", "pisa-city"),
        ),
    )
    searcher = CirrusThreeIndexRRF(pages)
    reciprocal_ranks: dict[str, list[float]] = {"passage": [], "rrf": []}
    for entity, relations, bridge, evidence in cases:
        plan = plan_masked_relation_queries(entity, relations)
        bindings = {plan[0].object_slot: bridge}
        for step, page_id in zip(plan, evidence, strict=True):
            query = step.retrieval_query(bindings)
            rankings = {
                "passage": searcher.search_index(query, "passage", limit=limit),
                "rrf": searcher.search(query, limit=limit),
            }
            for method, hits in rankings.items():
                reciprocal_ranks[method].append(
                    next(
                        (1 / rank for rank, hit in enumerate(hits, 1) if hit.page_id == page_id), 0
                    )
                )
    return {
        method: {
            "recall": sum(rank > 0 for rank in ranks) / len(ranks),
            "mrr": sum(ranks) / len(ranks),
        }
        for method, ranks in reciprocal_ranks.items()
    }


def product_key_top_k(left_scores, right_scores, top_k: int):
    """Return flat IDs and additive scores from two finite, equal-length score vectors.

    Each component outside its top k is dominated by k pairs sharing the other
    component, so only the Cartesian product of the retained components is needed.
    Equal scores inside that candidate set are ordered by flat ID.
    """
    import numpy as np

    left = np.asarray(left_scores, dtype=np.float64)
    right = np.asarray(right_scores, dtype=np.float64)
    if left.ndim != 1 or right.shape != left.shape or not 1 <= top_k <= left.size**2:
        raise ValueError("use equal-length vectors and a top_k within the product size")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("component scores must be finite")
    width = min(top_k, left.size)
    rows = np.argsort(-left, kind="stable")[:width]
    cols = np.argsort(-right, kind="stable")[:width]
    scores = (left[rows, None] + right[cols]).ravel()
    ids = (rows[:, None] * right.size + cols).ravel()
    order = np.lexsort((ids, -scores))[:top_k]
    return ids[order], scores[order]


def benchmark_product_key_lookup(
    *, sub_keys: int = 1024, top_k: int = 32, repeats: int = 100, seed: int = 0
) -> dict[str, int | float]:
    """Measure research-only lookup latency and effective score-input GB/s.

    Effective bandwidth divides the two input vectors' bytes by lookup time.
    The million combined keys are implicit, with no value-table traffic measured.
    """
    import numpy as np

    if sub_keys < 1 or repeats < 1:
        raise ValueError("sub_keys and repeats must be positive")
    rng = np.random.default_rng(seed)
    left, right = rng.standard_normal((2, sub_keys))
    product_key_top_k(left, right, top_k)
    start = perf_counter_ns()
    for _ in range(repeats):
        product_key_top_k(left, right, top_k)
    elapsed_ns = (perf_counter_ns() - start) / repeats
    return {
        "n_keys": sub_keys**2,
        "top_k": top_k,
        "repeats": repeats,
        "latency_ms": elapsed_ns / 1e6,
        "effective_bandwidth_gbps": (left.nbytes + right.nbytes) / elapsed_ns,
    }
