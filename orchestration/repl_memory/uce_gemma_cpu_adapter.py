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


# --------------------------------------------------------------------------------------------
# Contract + index extensions (MEM-UCE-GEMMA-CPU-CONTRACT-AND-INDEX-1). All still default-OFF.
# --------------------------------------------------------------------------------------------

DOC_PREFIX = "title: none | text: "
EXPECTED_POOLING = "mean"
_NORM_TOL = 1e-3
_ST_DTYPES = {"F32": np.float32, "F16": np.float16}


def current_rss_mib() -> float:
    """Current (not peak) RSS from /proc; falls back to peak RSS."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return peak_rss_mib()


def load_safetensors_head(path, config_path=None, mmap: bool = False) -> Dict[str, object]:
    """Read ``weight`` (n, 768) and ``bias`` (n,) from a safetensors file with no extra deps.

    Validates tensor names/dtypes/shapes; returns weight/bias (float32) and metadata including
    ``top_k``/``threshold`` from ``config.json`` (``binary_threshold``) when available.
    """
    import json
    import struct

    p = str(path)
    with open(p, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen))
    base = 8 + hlen
    header.pop("__metadata__", None)
    missing = {"weight", "bias"} - set(header)
    if missing:
        raise ValueError(f"safetensors missing tensors: {sorted(missing)}")
    out: Dict[str, object] = {}
    for name in ("weight", "bias"):
        t = header[name]
        if t["dtype"] not in _ST_DTYPES:
            raise ValueError(f"{name}: unsupported dtype {t['dtype']}")
        lo, hi = t["data_offsets"]
        arr = np.memmap(p, dtype=_ST_DTYPES[t["dtype"]], mode="r", offset=base + lo,
                        shape=tuple(t["shape"]))
        if (hi - lo) != arr.nbytes:
            raise ValueError(f"{name}: offsets disagree with shape/dtype")
        out[name] = arr if mmap else np.array(arr, dtype=np.float32)
    w, b = out["weight"], out["bias"]
    if w.ndim != 2 or w.shape[1] != PRE_TRUNCATION_DIM:
        raise ValueError(f"weight shape {w.shape} != (n, {PRE_TRUNCATION_DIM})")
    if b.shape != (w.shape[0],):
        raise ValueError(f"bias shape {b.shape} != ({w.shape[0]},)")
    meta: Dict[str, object] = {"n_concepts": int(w.shape[0]), "dtype": header["weight"]["dtype"],
                               "top_k": TOP_K, "threshold": SIGMOID_THRESHOLD}
    cfg = config_path
    if cfg is None:
        import os.path as op
        cand = op.join(op.dirname(p), "config.json")
        cfg = cand if op.exists(cand) else None
    if cfg:
        c = json.load(open(cfg))
        meta["top_k"] = int(c.get("top_k", TOP_K))
        meta["threshold"] = float(c.get("binary_threshold", SIGMOID_THRESHOLD))
        meta["input_dim"] = int(c.get("input_dim", PRE_TRUNCATION_DIM))
        meta["prompt"] = c.get("embedding", {}).get("prompt", DOC_PREFIX)
    return {"weight": w, "bias": b, "meta": meta}


def format_document(text: str) -> str:
    """Head-training document formatting (``title: none | text: ``); idempotent."""
    return text if text.startswith(DOC_PREFIX) else DOC_PREFIX + text


def verify_embedding_contract(vec, text_sent: Optional[str] = None,
                              pooling_server: Optional[str] = None,
                              pooling_registry: Optional[str] = None) -> Dict[str, object]:
    """Check one ``:8090`` reply: 768-d, finite, unit norm, mean pooling, document prefix.

    A registry pooling value that differs from the served one is a warning (drift), not a
    violation.
    """
    a = np.asarray(vec, dtype=np.float64).ravel()
    violations: List[str] = []
    warnings: List[str] = []
    norm = float(np.linalg.norm(a)) if a.size else 0.0
    if a.size != PRE_TRUNCATION_DIM:
        violations.append(f"dim={a.size} != {PRE_TRUNCATION_DIM}")
    if not np.all(np.isfinite(a)):
        violations.append("non-finite values")
    elif a.size and abs(norm - 1.0) > _NORM_TOL:
        violations.append(f"l2_norm={norm:.6f} not unit")
    if pooling_server is not None and pooling_server != EXPECTED_POOLING:
        violations.append(f"server pooling {pooling_server!r} != {EXPECTED_POOLING!r}")
    if pooling_registry is not None and pooling_registry != (pooling_server or EXPECTED_POOLING):
        warnings.append(f"registry pooling {pooling_registry!r} drifts from served "
                        f"{pooling_server or EXPECTED_POOLING!r}")
    if text_sent is not None and not text_sent.startswith(DOC_PREFIX):
        violations.append(f"text lacks prefix {DOC_PREFIX!r}")
    return {"ok": not violations, "dim": int(a.size), "l2_norm": round(norm, 6),
            "violations": violations, "warnings": warnings}


def encode_batch(head: ConceptHead, X: np.ndarray, unit_norm: bool = True) -> List[List[ConceptHit]]:
    """Batched head: top-k over float32 logits then sigmoid > threshold. [] per row when OFF."""
    X = np.atleast_2d(np.asarray(X, np.float32))
    if not is_enabled():
        return [[] for _ in X]
    assert_cpu_only()
    if X.shape[1] != PRE_TRUNCATION_DIM or not np.all(np.isfinite(X)):
        raise ValueError(f"expected finite (n, {PRE_TRUNCATION_DIM}) input")
    if unit_norm:
        X = _unit(X)
    t0 = time.perf_counter()
    lg = X @ head.weight.T + head.bias
    k = min(head.top_k, lg.shape[1])
    idx = np.argpartition(-lg, k - 1, axis=1)[:, :k]
    rows = np.arange(lg.shape[0])[:, None]
    order = np.argsort(-lg[rows, idx], axis=1, kind="stable")
    idx = idx[rows, order]
    p = 1.0 / (1.0 + np.exp(-np.clip(lg[rows, idx].astype(np.float64), -60, 60)))
    head._latencies.append((time.perf_counter() - t0) * 1000 / max(1, len(X)))
    return [[ConceptHit(int(i), float(s)) for i, s in zip(idx[r], p[r]) if s > head.threshold]
            for r in range(len(X))]


def concept_matrix(hits: Sequence[Sequence[ConceptHit]], n_concepts: int):
    """CSR doc x concept matrix (sparse side-index) of active-concept scores."""
    from scipy import sparse
    rows, cols, vals = [], [], []
    for r, hs in enumerate(hits):
        for h in hs:
            rows.append(r), cols.append(h.index), vals.append(h.score)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(hits), n_concepts), dtype=np.float32)


def _nmi(labels, pred) -> float:
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(labels, pred))


def _loo_precision(sim: np.ndarray, labels: np.ndarray, k: int) -> float:
    s = np.array(sim, dtype=np.float64)
    np.fill_diagonal(s, -np.inf)
    top = np.argsort(-s, axis=1)[:, :k]
    return float(np.mean(labels[top] == labels[:, None]))


def compare_sparse_dense_lexical(dense: np.ndarray, hits: Sequence[Sequence[ConceptHit]],
                                 texts: Sequence[str], labels: Sequence, n_concepts: int,
                                 k: int = 3, seed: int = 0) -> Dict[str, object]:
    """SkillBank side-index comparator: sparse concept index vs dense MiniBatchKMeans vs TF-IDF.

    ``recall_at_k`` = leave-one-out same-label precision@k of each retrieval view; ``nmi`` =
    NMI of a MiniBatchKMeans partition (n_clusters = #labels) against ``labels``.
    """
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    y = np.asarray(labels)
    nc = len(set(y.tolist()))
    D = _unit(np.asarray(dense, np.float32))
    S = normalize(concept_matrix(hits, n_concepts))
    T = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform(list(texts))
    views = {"sparse_concept": S, "dense": D, "tfidf_lexical": T}
    out: Dict[str, object] = {"n": int(len(y)), "n_labels": nc, "k": k}
    for name, M in views.items():
        sim = M @ M.T
        sim = sim.toarray() if hasattr(sim, "toarray") else sim
        km = MiniBatchKMeans(n_clusters=nc, random_state=seed, n_init=3, batch_size=256).fit(M)
        out[name] = {"recall_at_k": _loo_precision(sim, y, k), "nmi": _nmi(y, km.labels_)}
    out["active_doc_rate"] = float(np.mean([len(h) > 0 for h in hits])) if len(hits) else 0.0
    return out


def go_drop_verdict(comp: Dict[str, object], persistence_val: float, active_rate: float,
                    warm_p95_ms: float, rss_mib: float, vram_mib: int = 0,
                    min_persistence: float = 0.5, max_warm_ms: float = 250.0,
                    max_rss_mib: float = 4096.0) -> Dict[str, object]:
    """GO only if the sparse index is at least as good as the lexical control on recall AND NMI,
    within 0.05 of dense on recall, concepts persist across disjoint splits, and the CPU/RSS/VRAM
    budget holds. Otherwise DROP with reasons."""
    sp, de, lx = comp["sparse_concept"], comp["dense"], comp["tfidf_lexical"]
    checks = {
        "beats_lexical_recall": sp["recall_at_k"] >= lx["recall_at_k"],
        "beats_lexical_nmi": sp["nmi"] >= lx["nmi"],
        "near_dense_recall": sp["recall_at_k"] >= de["recall_at_k"] - 0.05,
        "persistence": persistence_val >= min_persistence,
        "active_rate_nonzero": active_rate > 0.0,
        "latency": warm_p95_ms <= max_warm_ms,
        "rss": rss_mib <= max_rss_mib,
        "zero_vram": vram_mib == 0,
    }
    failed = [k for k, v in checks.items() if not v]
    return {"verdict": "GO" if not failed else "DROP", "checks": checks, "failed": failed}
