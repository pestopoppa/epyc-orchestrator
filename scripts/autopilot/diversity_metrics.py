"""Diversity metrics for autopilot evaluation trials (EV-8 / NIB2-42).

Thin adapter re-exporting the canonical implementation in
``src.tools.diversity.metrics``.

Public API (mirrors src.tools.diversity.metrics)
------------------------------------------------
distinct_2(texts)                                  -> float
type_token_ratio(texts)                            -> float
self_bleu(texts)                                   -> float
entropy(texts)                                     -> float
semantic_embedding_agreement(texts, embed_fn=None) -> float (math.nan when embed_fn is None)
compute_diversity(texts, embed_fn=None)            -> dict[str, float]
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.tools.diversity.metrics import (  # noqa: E402
    compute_all as _compute_all,
    distinct_n as _distinct_n,
    entropy as _entropy,
    self_bleu as _self_bleu,
    semantic_embedding_agreement as _sea,
    type_token_ratio as _ttr,
)


def distinct_2(texts: list[str]) -> float:
    """Distinct bigram ratio across all texts (higher = more surface variety)."""
    return _distinct_n(texts, n=2)


def type_token_ratio(texts: list[str]) -> float:
    """Unique tokens / total tokens across all texts (higher = more lexical variety)."""
    return _ttr(texts)


def self_bleu(texts: list[str]) -> float:
    """Mean pairwise BLEU-4 (lower = more diverse generations)."""
    return _self_bleu(texts)


def entropy(texts: list[str]) -> float:
    """Shannon entropy of token unigrams in nats (higher = more variety)."""
    return _entropy(texts)


def semantic_embedding_agreement(
    texts: list[str],
    embed_fn: Any | None = None,
) -> float:
    """Mean pairwise cosine similarity of embeddings (math.nan when embed_fn is None)."""
    return _sea(texts, embedder=embed_fn)


def compute_diversity(
    texts: list[str],
    embed_fn: Any | None = None,
) -> dict[str, float]:
    """Compute all 5 EV-8 diversity metrics in one pass."""
    return _compute_all(texts, embedder=embed_fn)
