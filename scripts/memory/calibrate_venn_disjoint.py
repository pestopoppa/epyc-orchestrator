#!/usr/bin/env python3
"""Strictly-disjoint unseen-ID Venn calibration (offline; never touches live episodic.db).

  plan  dry-run: excluded eval-ID count, disjoint pool size, stratified breakdown
  run   query live /chat (anti-memorization), score, embed, append to offline JSONL (resumable)
  fit   existing read-only v13.1-graded vectors + calibration JSONL -> grouped-CV -> checkpoint
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DEFAULT_POOL = "/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/question_pool.jsonl"
DEFAULT_EVAL_GLOBS = (
    "/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/core_*.jsonl",
    "/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/t3_*.jsonl",
)
DEFAULT_JOURNAL = "/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal.jsonl"
DEFAULT_OUT = "/mnt/raid0/llm/tmp/venn_calibration_disjoint"
GATE_MIN_ITEMS, GATE_ECE_UB = 500, 0.05
CAL_FILE = "calibration.jsonl"


def stable_qid(suite: str, prompt: str) -> str:
    return hashlib.sha1(f"{suite}\x00{prompt}".encode("utf-8")).hexdigest()[:16]


def identities(q: Dict[str, Any]) -> Set[str]:
    out = {str(q[k]).strip() for k in ("qid", "stable_qid", "id", "question_id") if q.get(k)}
    if q.get("suite") and isinstance(q.get("prompt"), str):
        out.add(stable_qid(q["suite"], q["prompt"]))
    return {i for i in out if i}


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict) and not o.get("__pool_metadata__"):
                yield o


def collect_reserved_eval_ids(pool_path: Any, eval_files: Sequence[Any] = (),
                              journal_path: Any = None) -> Set[str]:
    """All ids (id/qid/stable hash) in designed cores, T3 suites and graded journal rows.

    pool_path is accepted so pool-id <-> hash namespaces can be bridged: any pool row whose
    identity matches a reserved id contributes all of its identities.
    """
    import glob

    reserved: Set[str] = set()
    files: List[Path] = []
    for f in eval_files:
        hits = sorted(glob.glob(str(f))) if any(c in str(f) for c in "*?[") else [str(f)]
        files += [Path(h) for h in hits]
    for p in files:
        if p.exists():
            for o in _iter_jsonl(p):
                reserved |= identities(o)
    if journal_path:
        jp = str(journal_path)
        j_hits = sorted(glob.glob(jp)) if any(c in jp for c in "*?[") else [jp]
        # Also include numbered rotation shards (e.g. autopilot_journal_1.jsonl) alongside autopilot_journal.jsonl
        if len(j_hits) == 1 and jp.endswith(".jsonl"):
            shard_glob = jp[:-6] + "_*.jsonl"
            for sh in sorted(glob.glob(shard_glob)):
                if sh not in j_hits:
                    j_hits.append(sh)
        for jh in j_hits:
            if Path(jh).exists():
                for o in _iter_jsonl(Path(jh)):
                    ed = o.get("eval_details")
                    for qr in (ed.get("question_results") if isinstance(ed, dict) else None) or []:
                        if isinstance(qr, dict):
                            for k in ("question_id", "qid", "stable_qid"):
                                if qr.get(k):
                                    reserved.add(str(qr[k]).strip())
    if pool_path and Path(pool_path).exists():
        for o in _iter_jsonl(Path(pool_path)):
            ids = identities(o)
            if ids & reserved:
                reserved |= ids
    return reserved


def _scoreable(q: Dict[str, Any]) -> bool:
    return bool(q.get("prompt") and q.get("suite") and q.get("expected") not in (None, "")
                and q.get("scoring_method"))


def parse_suites(v: Any) -> Set[str]:
    if not v:
        return set()
    items = v.split(",") if isinstance(v, str) else list(v)
    return {str(i).strip() for i in items if str(i).strip()}


def disjoint_candidates(pool_path: Any, exclude_ids: Set[str],
                        exclude_suites: Any = None) -> Dict[str, List[Dict[str, Any]]]:
    by_suite: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skip = parse_suites(exclude_suites)
    for o in _iter_jsonl(Path(pool_path)):
        if o.get("suite") in skip:
            continue
        if _scoreable(o) and not (identities(o) & exclude_ids):
            by_suite[o["suite"]].append(o)
    return by_suite


def sample_disjoint_pool(pool_path: Any, exclude_ids: Set[str], n: int = 500,
                         seed: int = 20261215, exclude_suites: Any = None) -> List[Dict[str, Any]]:
    by_suite = disjoint_candidates(pool_path, exclude_ids, exclude_suites)
    rng = random.Random(seed)
    suites = sorted(by_suite)
    for s in suites:
        by_suite[s].sort(key=lambda q: str(q.get("id") or stable_qid(s, q["prompt"])))
        rng.shuffle(by_suite[s])
    drawn: List[Dict[str, Any]] = []
    idx = {s: 0 for s in suites}
    while len(drawn) < n:  # round-robin => equal per-suite quota, spill when exhausted
        progressed = False
        for s in suites:
            if len(drawn) >= n:
                break
            if idx[s] < len(by_suite[s]):
                drawn.append(by_suite[s][idx[s]])
                idx[s] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(drawn)  # de-front-load: avoid slow alphabetical suites (e.g. 'aime') at index 0
    drawn_ids: Set[str] = set()
    for q in drawn:
        drawn_ids |= identities(q)
    assert len(drawn_ids & exclude_ids) == 0, "disjointness violated"
    return drawn


def qid_of(q: Dict[str, Any]) -> str:
    return str(q.get("id") or stable_qid(q["suite"], q["prompt"]))


def load_done(out_dir: Path) -> Set[str]:
    p = Path(out_dir) / CAL_FILE
    return {str(o["question_id"]) for o in _iter_jsonl(p)} if p.exists() else set()


def append_row(out_dir: Path, row: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / CAL_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _reserved(a: argparse.Namespace) -> Set[str]:
    return collect_reserved_eval_ids(a.pool, list(a.eval_file) or list(DEFAULT_EVAL_GLOBS), a.journal)


def cmd_plan(a: argparse.Namespace) -> int:
    ex = _reserved(a)
    cands = disjoint_candidates(a.pool, ex, a.exclude_suites)
    drawn = sample_disjoint_pool(a.pool, ex, a.n, a.seed, a.exclude_suites)
    br: Dict[str, int] = defaultdict(int)
    for q in drawn:
        br[q["suite"]] += 1
    print(json.dumps({"excluded_eval_ids": len(ex),
                      "available_disjoint": sum(len(v) for v in cands.values()),
                      "available_by_suite": {k: len(v) for k, v in sorted(cands.items())},
                      "drawn": len(drawn), "draw_by_suite": dict(sorted(br.items())),
                      "disjoint": True}, indent=2))
    return 0


def _process(q: Dict[str, Any], chat_url: str, embed_url: str, dim: int,
             timeout: float = 180.0) -> Optional[Dict[str, Any]]:
    import requests

    from orchestration.repl_memory.embedder import EmbeddingConfig, TaskEmbedder
    from orchestration.repl_memory.memory_record import canonical_embedding_text
    from scripts.benchmark.debug_scorer import score_answer

    qid = qid_of(q)
    r = requests.post(f"{chat_url}/chat", json={"prompt": q["prompt"], "real_mode": True},
                      headers={"X-Eval-Anti-Memorization": "1", "X-Eval-Question-Id": qid},
                      timeout=timeout)
    r.raise_for_status()
    resp = r.json()
    route = str(resp.get("routed_to") or resp.get("model") or "").strip()
    if resp.get("error") or not route:
        return None
    cfg = q.get("scoring_config")
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except ValueError:
            cfg = None
    ok = bool(score_answer(resp.get("answer", ""), q["expected"], q["scoring_method"], cfg))
    emb = TaskEmbedder(EmbeddingConfig(server_url=embed_url, truncate_dim=dim)).embed_text(
        canonical_embedding_text(q["prompt"], q["suite"]), side="query")
    return {"question_id": qid, "suite": q["suite"], "route": route, "correct": ok,
            "q": 1.0 if ok else 0.0, "embedding": np.asarray(emb, dtype=np.float32).reshape(-1)[:dim].tolist()}


def cmd_run(a: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ex = _reserved(a)
    drawn = sample_disjoint_pool(a.pool, ex, a.n, a.seed, a.exclude_suites)
    out = Path(a.out_dir)
    done = load_done(out)
    todo = [q for q in drawn if qid_of(q) not in done]
    print(f"resume: {len(done)} done, {len(todo)} todo")
    ok = 0
    finished = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futures = [pool.submit(_safe, q, a) for q in todo]
        # Stream rows as they complete (no head-of-line blocking on slow questions).
        for fut in as_completed(futures):
            finished += 1
            row = fut.result()
            if row:
                append_row(out, row)  # single-threaded writer (this loop) => no interleave
                ok += 1
            if finished == 1 or finished % 25 == 0:
                print(f"progress: {finished}/{len(todo)} completed, {ok} rows written",
                      flush=True)
    print(json.dumps({"new_rows": ok, "total": len(done) + ok}))
    return 0


def _safe(q: Dict[str, Any], a: argparse.Namespace) -> Optional[Dict[str, Any]]:
    try:
        return _process(q, a.chat_url, a.embed_url, a.dim, timeout=a.timeout)
    except Exception as e:  # noqa: BLE001 - one bad question must not kill the run
        print(f"skip {qid_of(q)}: {e}", file=sys.stderr)
        return None


def load_calibration(out_dir: Path) -> Dict[str, Any]:
    rows = list(_iter_jsonl(Path(out_dir) / CAL_FILE))
    return {"x": [np.asarray(r["embedding"], dtype=np.float32) for r in rows],
            "routes": [r["route"] for r in rows], "q": [float(r["q"]) for r in rows],
            "groups": [str(r["question_id"]) for r in rows]}


def load_existing(store_dir: Any, model_id: Optional[str], dim: int, exclude_ids: Set[str]) -> Dict[str, Any]:
    """Read-only pull of graded vectors; drops reserved eval ids.

    model_id is optional (only filters when set and the entry carries one); vectors whose
    length != dim are always dropped so the head state_dim matches the live embedder.
    """
    from orchestration.repl_memory.episodic_store import EpisodicStore

    store = EpisodicStore(db_path=Path(store_dir), embedding_dim=dim)
    out: Dict[str, Any] = {"x": [], "routes": [], "q": [], "groups": []}
    for m in store.get_all_memories(include_embeddings=True):
        if m.embedding is None:
            continue
        mid = getattr(m, "model_id", None)
        if model_id and mid is not None and mid != model_id:
            continue
        if np.asarray(m.embedding).reshape(-1).shape[0] != dim:
            continue
        qid = str((m.context or {}).get("question_id", m.id))
        if qid in exclude_ids:
            continue
        out["x"].append(np.asarray(m.embedding, dtype=np.float32).reshape(-1))
        out["routes"].append(m.action)
        out["q"].append(float(m.q_value))
        out["groups"].append(qid)
    return out


def fit_checkpoint(parts: Sequence[Dict[str, Any]], out_checkpoint: Any, seed: int = 0,
                   min_route_samples: int = 0) -> Dict[str, Any]:
    from orchestration.repl_memory import venn_bilinear_head as vb

    x = [v for p in parts for v in p["x"]]
    routes = [v for p in parts for v in p["routes"]]
    q = [v for p in parts for v in p["q"]]
    groups = [v for p in parts for v in p["groups"]]
    if not x:
        raise ValueError("no rows to fit")
    # Route label == what HybridRouter._parse_routing_action accepts ("role[:mode]").
    routes = [str(r).split(",")[0].strip() for r in routes]
    dropped_rare_routes = {}
    if min_route_samples > 0:
        counts = Counter(routes)
        dropped_rare_routes = {r: count for r, count in counts.items() if count < min_route_samples}
        keep = [i for i, route in enumerate(routes) if route not in dropped_rare_routes]
        x, routes, q, groups = ([values[i] for i in keep] for values in (x, routes, q, groups))
        if len(set(routes)) < 2:
            raise ValueError("fewer than 2 routes remain after filtering")
    dims = {int(np.asarray(v).reshape(-1).shape[0]) for v in x}
    if len(dims) != 1:
        raise ValueError(f"inconsistent embedding dims: {sorted(dims)}")
    options = sorted(set(routes))
    recs = vb.export_episodic_records(
        [{"state": x[i], "action": routes[i], "outcome": q[i], "group": groups[i]}
         for i in range(len(routes))], options, seed=seed)
    opt_vecs = np.eye(len(options), dtype=np.float32)
    c = vb.compile_venn_bilinear_head(recs, options, opt_vecs, seed=seed, groups=recs["group"],
                                      bootstrap_repeats=200)
    n_items, ub = int(c.cv_gate.n_items), float(c.cv_gate.ci95[1])
    gate = bool(n_items >= GATE_MIN_ITEMS and ub <= GATE_ECE_UB)
    manifest = {"n_items": n_items, "grouped_cv_ece": float(c.cv_gate.ece),
                "ece_upper_bound": ub, "awr_vs_knn": float(c.report["accuracy_delta_vs_knn"]),
                "gate_pass": gate, "options": options, "n_groups": len(set(groups)),
                "checkpoint": str(out_checkpoint), "input_dim": c.head.state_dim,
                "option_dim": c.head.option_dim, "dropped_rare_routes": dropped_rare_routes}
    c.head.save(out_checkpoint, report=manifest)
    manifest["enable_hint"] = ("Checkpoint saved; BilinearHead.load(path) then score via "
                               "venn_bilinear_head.score_with_venn_flag (advisory only). "
                               "Enable only if gate_pass is true.")
    Path(str(out_checkpoint) + ".manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def cmd_fit(a: argparse.Namespace) -> int:
    ex = _reserved(a) if a.exclude_reserved else set()
    parts = [load_calibration(Path(a.calibration_dir))]
    if a.existing_store:
        parts.append(load_existing(a.existing_store, a.model_id, a.dim, ex))
    m = fit_checkpoint(parts, a.out_checkpoint, min_route_samples=a.min_route_samples)
    print(json.dumps(m, indent=2))
    return 0 if m["gate_pass"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--pool", default=DEFAULT_POOL)
        p.add_argument("--eval-file", action="append", default=[])
        p.add_argument("--journal", default=DEFAULT_JOURNAL)
        p.add_argument("--n", type=int, default=500)
        p.add_argument("--seed", type=int, default=20261215)
        p.add_argument("--exclude-suites", default="",
                       help="comma-separated suites to drop from the pool (e.g. 'vl')")

    p = sub.add_parser("plan")
    common(p)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run")
    common(p)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--chat-url", default="http://localhost:8000")
    p.add_argument("--embed-url", default="http://127.0.0.1:8090")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--timeout", type=float, default=180.0,
                   help="per-question /chat HTTP timeout in seconds")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("fit")
    common(p)
    p.add_argument("--calibration-dir", default=DEFAULT_OUT)
    p.add_argument("--existing-store")
    p.add_argument("--model-id", default=None, help="optional episodic model_id filter")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--out-checkpoint", default=f"{DEFAULT_OUT}/venn_head.npz")
    p.add_argument("--min-route-samples", type=int, default=0)
    p.add_argument("--no-exclude-reserved", dest="exclude_reserved", action="store_false")
    p.set_defaults(fn=cmd_fit, exclude_reserved=True)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
