#!/usr/bin/env python3
"""Real empirical UCE-Gemma CPU head evaluation -> GO/DROP receipt (MEM-UCE-GEMMA-CPU-CONTRACT-AND-INDEX-1).

CPU only (HIP_VISIBLE_DEVICES=-1). Read-only SQLite (mode=ro&immutable=1) over the SkillBank and a
bounded 2-split episodic sample; sequential polite requests to the live :8090 embedder.

    nice -n 19 taskset -c 24-27 .venv/bin/python scripts/analysis/uce_gemma_cpu_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["UCE_GEMMA_CPU_ENABLED"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from orchestration.repl_memory import uce_gemma_cpu_adapter as uce  # noqa: E402

SESS = "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions"
REGISTRY = "/mnt/raid0/llm/epyc-orchestrator/orchestration/model_registry.yaml"


def ro(db: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{SESS}/{db}?mode=ro&immutable=1", uri=True)


def embed(url: str, text: str) -> np.ndarray:
    import httpx
    r = httpx.post(f"{url}/embedding", json={"content": text}, timeout=60.0)
    r.raise_for_status()
    d = r.json()
    d = d[0] if isinstance(d, list) else d
    e = d["embedding"]
    return np.asarray(e[0] if isinstance(e[0], list) else e, np.float32)


def embed_all(url: str, texts, pause: float = 0.02) -> np.ndarray:
    out = []
    for t in texts:
        out.append(embed(url, uce.format_document(t)))
        time.sleep(pause)
    return np.stack(out)


def served_pooling() -> str | None:
    try:
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
        for ln in ps.splitlines():
            if "llama-server" in ln and "--port 8090" in ln:
                m = re.search(r"--pooling (\w+)", ln)
                return m.group(1) if m else None
    except OSError:
        pass
    return None


def registry_pooling() -> str | None:
    m = re.search(r"^\s*pooling:\s*(\w+)", Path(REGISTRY).read_text(), re.M)
    return m.group(1) if m else None


def skill_rows():
    c = ro("skills.db")
    rows = c.execute("SELECT id,title,skill_type,principle,when_to_apply FROM skills "
                     "WHERE deprecated=0 OR deprecated IS NULL ORDER BY id").fetchall()
    return ([f"{t}. {p} {w or ''}"[:1500] for _, t, _, p, w in rows], [r[2] for r in rows])


def episodic_splits(n_each: int, seed: int):
    c = ro("episodic.db")
    ids = [r[0] for r in c.execute("SELECT rowid FROM memories WHERE action_type='routing' "
                                   "AND length(context) > 80")]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    seen, splits, cur = set(), [[], []], 0
    for rid in ids[:20 * n_each]:
        ctx = c.execute("SELECT context FROM memories WHERE rowid=?", (rid,)).fetchone()[0]
        try:
            txt = json.loads(ctx).get("objective") or ""
        except (ValueError, AttributeError):
            continue
        txt = txt[:1200].strip()
        if len(txt) < 20 or txt in seen:
            continue
        seen.add(txt)
        splits[cur].append(txt)
        cur = 1 - cur
        if all(len(s) >= n_each for s in splits):
            break
    return splits


def centroids(X: np.ndarray, hits, min_docs: int = 2, cap: int = 400):
    by: dict[int, list[int]] = {}
    for r, hs in enumerate(hits):
        for h in hs:
            by.setdefault(h.index, []).append(r)
    keep = sorted((c for c, v in by.items() if len(v) >= min_docs), key=lambda c: -len(by[c]))[:cap]
    return keep, np.stack([X[by[c]].mean(0) for c in keep]) if keep else np.zeros((0, 768))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-dir", default="/mnt/raid0/llm/tmp/uce-gemma-head")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--n-each", type=int, default=100)
    ap.add_argument("--warm-calls", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/runtime/uce_gemma_cpu_receipt.json")
    a = ap.parse_args(argv)
    uce.assert_cpu_only()
    rss0 = uce.current_rss_mib()

    t0 = time.perf_counter()
    h = uce.load_safetensors_head(f"{a.head_dir}/encoder.safetensors", f"{a.head_dir}/config.json")
    meta = h["meta"]
    head = uce.ConceptHead(h["weight"], h["bias"], top_k=meta["top_k"], threshold=meta["threshold"])
    load_s = time.perf_counter() - t0

    s_txt, s_lab = skill_rows()
    e_a, e_b = episodic_splits(a.n_each, a.seed)
    S = embed_all(a.url, s_txt)
    A = embed_all(a.url, e_a)
    B = embed_all(a.url, e_b)
    contract = uce.verify_embedding_contract(S[0], uce.format_document(s_txt[0]),
                                             served_pooling(), registry_pooling())
    # title:none|text: vs raw prompt drift on 10 texts
    drift = []
    for t in (e_a[:5] + s_txt[:5]):
        v1, v0 = embed(a.url, uce.format_document(t)), embed(a.url, t)
        drift.append(uce.pooling_drift(v1, v0)["cosine"])

    # cold then warm single-doc latency (separate head latency list)
    head._latencies.clear()
    pool = np.concatenate([A, B])
    uce.encode_batch(head, pool[:1])
    for i in range(a.warm_calls):
        uce.encode_batch(head, pool[(i + 1) % len(pool)][None])
    lat = head.latency_report()
    head._latencies.clear()

    hs, ha, hb = (uce.encode_batch(head, X) for X in (S, A, B))
    all_hits = ha + hb
    n_act = [len(x) for x in all_hits]
    ever = {c.index for x in all_hits for c in x}

    ia, ca = centroids(uce._unit(A), ha)
    ib, cb = centroids(uce._unit(B), hb)
    pers = uce.persistence(ca, cb, min_cos=0.7) if len(ca) and len(cb) else {"persistence": 0.0, "matched": 0}
    shared = len(set(ia) & set(ib))
    W = head.weight
    rng = np.random.default_rng(a.seed)
    groups = [[x.index for x in hits[:6]] for hits in ha if len(hits) > 1]
    rand = [list(rng.choice(W.shape[0], len(g), replace=False)) for g in groups]
    sib = {"co_active": uce.sibling_cosine(W, groups), "random_baseline": uce.sibling_cosine(W, rand),
           "n_groups": len(groups)}

    comp = uce.compare_sparse_dense_lexical(S, hs, s_txt, s_lab, W.shape[0], k=3, seed=a.seed)
    rss = uce.current_rss_mib()
    verdict = uce.go_drop_verdict(comp, pers["persistence"], float(np.mean([n > 0 for n in n_act])),
                                  lat["warm_p95_ms"], rss, uce.vram_used_mib())
    receipt = {
        "box": "MEM-UCE-GEMMA-CPU-CONTRACT-AND-INDEX-1",
        "head": {"file": "encoder.safetensors", "tensors": {"weight": [meta["n_concepts"], 768],
                 "bias": [meta["n_concepts"]]}, "dtype": meta["dtype"], "top_k": meta["top_k"],
                 "threshold": meta["threshold"], "activation": "sigmoid", "load_s": round(load_s, 2)},
        "cpu": {"HIP_VISIBLE_DEVICES": os.environ["HIP_VISIBLE_DEVICES"], "vram_mib": uce.vram_used_mib()},
        "contract": contract,
        "prompt_drift_cosine": {"n": len(drift), "min": min(drift), "mean": float(np.mean(drift))},
        "latency_ms": {"cold": lat["cold_ms"], "warm_p95": lat["warm_p95_ms"], "warm_calls": a.warm_calls},
        "rss_mib": {"before_load": round(rss0, 1), "after": round(rss, 1), "peak": round(uce.peak_rss_mib(), 1)},
        "corpus": {"skills": len(s_txt), "episodic_split_a": len(e_a), "episodic_split_b": len(e_b),
                   "read_only": "mode=ro&immutable=1"},
        "active": {"doc_rate": float(np.mean([n > 0 for n in n_act])),
                   "mean_active_per_doc": float(np.mean(n_act)), "distinct_concepts_active": len(ever),
                   "skill_doc_rate": float(np.mean([len(x) > 0 for x in hs]))},
        "persistence": {**pers, "concepts_a": len(ia), "concepts_b": len(ib), "same_index_shared": shared},
        "sibling_cosine": sib,
        "skillbank_comparison": comp,
        **verdict,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": verdict["verdict"], "failed": verdict["failed"], "bytes": out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
