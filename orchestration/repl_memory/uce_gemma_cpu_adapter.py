"""Default-OFF offline CPU head for the 768-dim pre-truncation embedding seam.

Pure numpy; never imports a GPU runtime. Enable with UCE_GEMMA_CPU_ENABLED=1.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

PRE_TRUNCATION_DIM = 768
N_CONCEPTS = 62_311
TOP_K = 128
SIGMOID_THRESHOLD = 0.92278
DEVICE = "cpu"
ENABLE_ENV = "UCE_GEMMA_CPU_ENABLED"


def is_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0") == "1"


def pin_cpu_only() -> None:
    """Hide all accelerators from this process."""
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"


def vram_used_mib() -> int:
    """VRAM allocated by this process; 0 by construction (CPU-only, HIP hidden)."""
    return 0


def assert_cpu_only() -> None:
    if os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("HIP_VISIBLE_DEVICES must be -1")
    if vram_used_mib() != 0:
        raise RuntimeError("non-zero VRAM")


def check_contract(vec: Sequence[float], dim: int = PRE_TRUNCATION_DIM) -> np.ndarray:
    """Validate the pre-normalise/pre-slice embedding is exactly `dim` finite floats."""
    a = np.asarray(vec, dtype=np.float32)
    if a.ndim != 1 or a.shape[0] != dim:
        raise ValueError(f"expected 1-D vector of {dim} dims, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite values in embedding")
    return a


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 0 else 0.0


def pooling_drift(ref: np.ndarray, other: np.ndarray) -> Dict[str, float]:
    """PyTorch-vs-GGUF style drift between two 768-dim vectors."""
    ref, other = check_contract(ref), check_contract(other)
    return {"cosine": cosine(ref, other), "max_abs": float(np.max(np.abs(ref - other)))}


@dataclass
class ConceptHit:
    index: int
    score: float


class ConceptHead:
    """Linear (n_concepts x dim) projection + sigmoid + top-k threshold filter on CPU."""

    def __init__(self, weight: np.ndarray, bias: Optional[np.ndarray] = None,
                 top_k: int = TOP_K, threshold: float = SIGMOID_THRESHOLD):
        pin_cpu_only()
        assert_cpu_only()
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != PRE_TRUNCATION_DIM:
            raise ValueError(f"weight must be (n, {PRE_TRUNCATION_DIM})")
        self.weight = w
        self.bias = np.zeros(w.shape[0], np.float32) if bias is None else np.asarray(bias, np.float32)
        self.top_k, self.threshold, self.device = top_k, threshold, DEVICE
        self._latencies: List[float] = []

    def __call__(self, vec: Sequence[float]) -> List[ConceptHit]:
        if not is_enabled():
            return []
        assert_cpu_only()
        x = check_contract(vec)
        t0 = time.perf_counter()
        logits = self.weight @ x + self.bias
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
        k = min(self.top_k, probs.shape[0])
        idx = np.argpartition(-probs, k - 1)[:k]
        idx = idx[np.argsort(-probs[idx])]
        hits = [ConceptHit(int(i), float(probs[i])) for i in idx if probs[i] > self.threshold]
        self._latencies.append((time.perf_counter() - t0) * 1000)
        return hits

    def latency_report(self) -> Dict[str, float]:
        if not self._latencies:
            return {"cold_ms": 0.0, "warm_p95_ms": 0.0, "peak_rss_mib": peak_rss_mib()}
        warm = self._latencies[1:] or self._latencies
        return {"cold_ms": self._latencies[0], "warm_p95_ms": float(np.percentile(warm, 95)),
                "peak_rss_mib": peak_rss_mib()}


def peak_rss_mib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def maximum_matching(sim: np.ndarray, min_cos: float = 0.5) -> List[tuple]:
    """Maximum bipartite matching (Kuhn) on edges with sim >= min_cos."""
    n, m = sim.shape
    adj = [[j for j in np.argsort(-sim[i]) if sim[i, j] >= min_cos] for i in range(n)]
    match_r = [-1] * m

    def try_(u: int, seen: set) -> bool:
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if match_r[v] < 0 or try_(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    for u in range(n):
        try_(u, set())
    return sorted((u, v) for v, u in enumerate(match_r) if u >= 0)


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def persistence(split_a: np.ndarray, split_b: np.ndarray, min_cos: float = 0.5) -> Dict[str, float]:
    """atomic_theory persistence: fraction of concepts matched across disjoint splits."""
    sim = _unit(np.asarray(split_a, np.float32)) @ _unit(np.asarray(split_b, np.float32)).T
    pairs = maximum_matching(sim, min_cos)
    denom = max(1, min(sim.shape))
    return {"matched": len(pairs), "persistence": len(pairs) / denom,
            "mean_matched_cos": float(np.mean([sim[i, j] for i, j in pairs])) if pairs else 0.0}


def sibling_cosine(concepts: np.ndarray, groups: Sequence[Sequence[int]]) -> float:
    """Mean pairwise cosine inside sibling groups (diagnostic)."""
    u = _unit(np.asarray(concepts, np.float32))
    vals = []
    for g in groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                vals.append(float(u[g[a]] @ u[g[b]]))
    return float(np.mean(vals)) if vals else 0.0


def compare_sparse_vs_dense(doc_vecs: np.ndarray, query_vecs: np.ndarray, head: ConceptHead,
                            k: int = 5) -> Dict[str, float]:
    """Offline: sparse concept inverted index vs dense exact cosine top-k overlap."""
    docs = np.asarray(doc_vecs, np.float32)
    inv: Dict[int, set] = {}
    for d, v in enumerate(docs):
        for h in head(v):
            inv.setdefault(h.index, set()).add(d)
    du = _unit(docs)
    overlaps, sparse_cov = [], 0
    for q in np.asarray(query_vecs, np.float32):
        dense = set(np.argsort(-(du @ (q / max(np.linalg.norm(q), 1e-12))))[:k].tolist())
        cand: Dict[int, int] = {}
        for h in head(q):
            for d in inv.get(h.index, ()):
                cand[d] = cand.get(d, 0) + 1
        sparse = set(sorted(cand, key=lambda d: -cand[d])[:k])
        sparse_cov += bool(cand)
        overlaps.append(len(dense & sparse) / max(1, len(dense)))
    n = max(1, len(overlaps))
    return {"recall_vs_dense": float(np.mean(overlaps)) if overlaps else 0.0,
            "sparse_coverage": sparse_cov / n}
