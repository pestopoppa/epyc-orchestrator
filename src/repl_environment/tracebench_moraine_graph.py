"""Offline TraceBench closed-loop replay, Moraine trace normalization, Omega audit, HD graph index.

Pure-Python/NumPy, deterministic, no GPU, no live capture. Original implementation.
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------- 1. TraceBench replay


@dataclass(frozen=True)
class TraceRequest:
    req_id: str
    parent_id: str | None
    prefix_segments: tuple[tuple[str, int], ...]  # (segment_id, tokens) shared-prefix path
    new_tokens: int
    decode_tokens: int
    think_ms: float = 0.0  # closed loop: arrival = parent finish + think (+jitter)
    arrival_ms: float = 0.0  # used for roots


@dataclass
class TraceBenchEpisode:
    episode_id: str
    requests: list[TraceRequest]
    slo_ttft_ms: float = 2000.0


def replay_tracebench_closed_loop(
    episodes: Sequence[TraceBenchEpisode],
    *,
    prefill_ms_per_token: float = 0.05,
    decode_ms_per_token: float = 20.0,
    jitter_ms: float = 0.0,
    prefix_cache: bool = True,
    servers: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    free = [0.0] * max(1, servers)
    cache: set[tuple[str, ...]] = set()
    finish: dict[tuple[str, str], float] = {}
    pending: list[tuple[TraceBenchEpisode, TraceRequest]] = [(e, r) for e in episodes for r in e.requests]
    ttfts: list[float] = []
    met = hit_tok = tot_tok = 0
    end = 0.0
    done = 0
    while pending:
        ready = []
        for e, r in pending:
            if r.parent_id is None:
                a = r.arrival_ms
            elif (e.episode_id, r.parent_id) in finish:
                a = finish[(e.episode_id, r.parent_id)] + r.think_ms
            else:
                continue
            ready.append((a, e.episode_id, r.req_id, e, r))
        if not ready:
            raise ValueError("unresolvable parent references in episodes")
        ready.sort(key=lambda t: t[:3])
        a, _, _, e, r = ready[0]
        pending.remove((e, r))
        a += rng.uniform(0.0, jitter_ms) if jitter_ms else 0.0
        total = sum(t for _, t in r.prefix_segments)
        hit = 0
        if prefix_cache:
            path: list[str] = []
            for seg, tok in r.prefix_segments:
                path.append(seg)
                if tuple(path) in cache:
                    hit += tok
                else:
                    break
            path = []
            for seg, _ in r.prefix_segments:
                path.append(seg)
                cache.add(tuple(path))
        i = min(range(len(free)), key=free.__getitem__)
        start = max(a, free[i])
        pre = (total - hit + r.new_tokens) * prefill_ms_per_token
        ttft = start - a + pre
        fin = start + pre + r.decode_tokens * decode_ms_per_token
        free[i] = fin
        finish[(e.episode_id, r.req_id)] = fin
        ttfts.append(ttft)
        met += ttft <= e.slo_ttft_ms
        hit_tok += hit
        tot_tok += total
        end = max(end, fin)
        done += 1
    ttfts_s = sorted(ttfts)
    p95 = ttfts_s[min(len(ttfts_s) - 1, int(np.ceil(0.95 * len(ttfts_s))) - 1)] if ttfts_s else 0.0
    return {
        "n_requests": done,
        "slo_met_rate": met / done if done else 0.0,
        "goodput_qph": met / (end / 3.6e6) if end > 0 else 0.0,
        "p95_ttft_ms": float(p95),
        "prefix_hit_rate": hit_tok / tot_tok if tot_tok else 0.0,
        "makespan_ms": end,
    }


# ---------------------------------------------------------------- 2. Moraine normalization


@dataclass
class WorkstreamGraph:
    spans: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges: set[tuple[str, str, str]] = field(default_factory=set)  # (src, kind, dst)

    def add_span(self, span: dict[str, Any]) -> None:
        self.spans[span["span_id"]] = span
        if span.get("parent_span_id"):
            self.edges.add((span["parent_span_id"], "parent_of", span["span_id"]))
        for ref in span.get("refs", ()):
            self.edges.add((span["span_id"], "touches", ref))

    def workstreams(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for sid, s in self.spans.items():
            out.setdefault(s["workstream_id"], []).append(sid)
        return {k: sorted(v) for k, v in out.items()}

    def shared_refs(self) -> dict[str, list[str]]:
        """PR/issue nodes touched by >1 workstream."""
        by_ref: dict[str, set[str]] = {}
        for src, kind, dst in self.edges:
            if kind == "touches":
                by_ref.setdefault(dst, set()).add(self.spans[src]["workstream_id"])
        return {r: sorted(w) for r, w in by_ref.items() if len(w) > 1}


def normalize_cross_harness_trace(
    records: Iterable[Mapping[str, Any]], *, harness: str
) -> WorkstreamGraph:
    """Map harness-specific keys onto one span schema. workstream_id is outcome-owned
    (the PR/issue/outcome id) and is inherited by nested workers from their parent span."""
    keymap = {"id": ("span_id", "id", "uuid"), "parent": ("parent_span_id", "parent_id", "parentUuid"),
              "ws": ("workstream_id", "outcome_id"), "ts": ("event_ts", "ts", "timestamp")}

    def pick(rec: Mapping[str, Any], k: str) -> Any:
        for name in keymap[k]:
            if rec.get(name) is not None:
                return rec[name]
        return None

    raw = [dict(r) for r in records]
    parents = {str(pick(r, "id")): pick(r, "parent") for r in raw}
    ws_of = {str(pick(r, "id")): pick(r, "ws") for r in raw}

    def resolve(sid: str) -> str | None:
        seen: set[str] = set()
        while sid is not None and sid not in seen:
            seen.add(sid)
            if ws_of.get(sid):
                return ws_of[sid]
            sid = parents.get(sid)
            sid = str(sid) if sid is not None else None  # type: ignore[assignment]
        return None

    g = WorkstreamGraph()
    for r in raw:
        sid = str(pick(r, "id"))
        par = pick(r, "parent")
        ws = resolve(sid)
        if ws is None:
            raise ValueError(f"span {sid} has no outcome-owned workstream_id")
        g.add_span({
            "span_id": f"{harness}:{sid}",
            "parent_span_id": f"{harness}:{par}" if par is not None else None,
            "workstream_id": ws,
            "harness": harness,
            "event_ts": pick(r, "ts"),
            "refs": tuple(r.get("refs", ())),
            "source": r.get("source"),
        })
    return g


def audit_omega_contamination(
    rows: Iterable[Mapping[str, Any]], *, cutoff_ts: float
) -> dict[str, Any]:
    """Rows: {trajectory_id, split, event_ts, source}. Fail closed on any violation."""
    rows = list(rows)
    temporal = [r["trajectory_id"] for r in rows if r.get("event_ts") is None or r["event_ts"] > cutoff_ts]
    splits: dict[str, set[str]] = {}
    for r in rows:
        splits.setdefault(r["trajectory_id"], set()).add(r.get("split"))
    dup = sorted(t for t, s in splits.items() if len(s) > 1)
    unattributed = [r["trajectory_id"] for r in rows if not r.get("source")]
    ok = bool(rows) and not (temporal or dup or unattributed)
    return {"ok": ok, "temporal_leaks": sorted(set(temporal)), "cross_split_duplicates": dup,
            "unattributed": sorted(set(unattributed)), "n_rows": len(rows)}


# ---------------------------------------------------------------- 3. HD index vs CSR

DIM = 4096


def _csr(n: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(edges[:, 0], kind="stable")
    e = edges[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, e[:, 0] + 1, 1)
    return np.cumsum(indptr), e[:, 1].astype(np.int64)


class DirectedGraphHypervectorIndex:
    """Node hv = sign(sum_out roll(V[t],1) + sum_in roll(V[s],2)); bipolar V ~ seeded."""

    def __init__(self, n_nodes: int, edges: np.ndarray, dim: int = DIM, seed: int = 0):
        self.n, self.dim = n_nodes, dim
        edges = np.asarray(edges, dtype=np.int64)
        V = np.random.default_rng(seed).choice(np.int8([-1, 1]), size=(n_nodes, dim))
        self.base = V
        R1, R2 = np.roll(V, 1, axis=1).astype(np.float32), np.roll(V, 2, axis=1).astype(np.float32)
        acc = np.zeros((n_nodes, dim), dtype=np.float32)
        np.add.at(acc, edges[:, 0], R1[edges[:, 1]])
        np.add.at(acc, edges[:, 1], R2[edges[:, 0]])
        self.hv = np.where(acc >= 0, 1.0, -1.0).astype(np.float32)
        self.hv[(acc == 0).all(axis=1)] = 0.0
        # edge-bound graph vector: bind(source, role-permuted target)
        self.graph_vector = np.sign((V[edges[:, 0]] * np.roll(V[edges[:, 1]], 1, axis=1)).sum(0)).astype(np.int8)

    def similarity(self, q: int) -> np.ndarray:
        norms = np.linalg.norm(self.hv, axis=1)
        s = self.hv @ self.hv[q] / np.maximum(norms * max(norms[q], 1e-9), 1e-9)
        return s

    def topk(self, q: int, k: int) -> np.ndarray:
        s = self.similarity(q)
        s[q] = -np.inf
        return np.argsort(-s, kind="stable")[:k]


def csr_jaccard(n: int, edges: np.ndarray, q: int) -> np.ndarray:
    """Exact Jaccard of directed neighbourhoods (out ids and in ids kept distinct)."""
    edges = np.asarray(edges, dtype=np.int64)
    op, oi = _csr(n, edges)
    ip, ii = _csr(n, edges[:, ::-1])
    sets = [set(oi[op[v]:op[v + 1]].tolist()) | {n + x for x in ii[ip[v]:ip[v + 1]].tolist()} for v in range(n)]
    qs = sets[q]
    out = np.zeros(n)
    for v in range(n):
        u = len(qs | sets[v])
        out[v] = len(qs & sets[v]) / u if u else 0.0
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def synthetic_workstream_graph(n: int = 400, groups: int = 20, deg: int = 12, seed: int = 0) -> np.ndarray:
    """Directed graph with community structure (PR/workstream clusters)."""
    rng = np.random.default_rng(seed)
    grp = np.arange(n) % groups
    es = set()
    for s in range(n):
        for _ in range(deg):
            same = rng.random() < 0.8
            pool = np.flatnonzero(grp == grp[s]) if same else np.arange(n)
            t = int(rng.choice(pool))
            if t != s:
                es.add((s, t))
    return np.array(sorted(es), dtype=np.int64)


def benchmark_hypervector_vs_csr(
    n: int = 400, groups: int = 20, deg: int = 12, queries: int = 20, k: int = 10, seed: int = 0
) -> dict[str, Any]:
    edges = synthetic_workstream_graph(n, groups, deg, seed)
    t0 = time.perf_counter()
    idx = DirectedGraphHypervectorIndex(n, edges, seed=seed)
    build_s = time.perf_counter() - t0
    qs = list(range(0, n, max(1, n // queries)))[:queries]
    t0 = time.perf_counter()
    exact = {q: csr_jaccard(n, edges, q) for q in qs}
    csr_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    approx = {q: idx.similarity(q) for q in qs}
    hv_s = time.perf_counter() - t0
    rhos, overl = [], []
    for q in qs:
        m = np.arange(n) != q
        a, b = _rank(exact[q][m]), _rank(approx[q][m])
        rhos.append(float(np.corrcoef(a, b)[0, 1]))
        te = set(np.argsort(-np.where(m, exact[q], -1), kind="stable")[:k].tolist())
        overl.append(len(te & set(idx.topk(q, k).tolist())) / k)
    return {"n_nodes": n, "n_edges": int(len(edges)), "dim": idx.dim,
            "spearman_mean": float(np.mean(rhos)), "topk_overlap_mean": float(np.mean(overl)),
            "hv_build_s": build_s, "hv_query_s": hv_s, "csr_query_s": csr_s}


def _digest(s: str) -> str:  # kept for stable ids in callers/tests
    return hashlib.sha256(s.encode()).hexdigest()[:12]
