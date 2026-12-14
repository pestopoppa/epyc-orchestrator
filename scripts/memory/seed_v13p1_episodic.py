#!/usr/bin/env python3
"""Wave B: EG2@256 similarity calibration + v13.1 episodic seeding.

  calibrate  Read-only: embed recent progress-log prompts, search the 256d
             index, print cosine percentiles and a recommended min_similarity.
  seed       Replay a progress log into EpisodicStore (dry-run by default;
             pass --apply to write).

Progress log: ProgressLogger JSONL (event_type/task_id/data). Initial Q: 0.85 success, 0.25 failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PERCENTILES = (10, 25, 50, 75, 90, 95, 99)


EVENTS = ("task_started", "routing_decision", "task_completed", "task_failed", "exploration_completed")
Q_SUCCESS, Q_FAILURE = 0.85, 0.25


def prompt_of(row: Dict[str, Any]) -> str:
    """Objective from task_started data, falling back to top-level keys."""
    data = row.get("data") if isinstance(row.get("data"), dict) else {}
    for src, keys in ((data, ("objective",)), (row, ("prompt", "objective", "query"))):
        for k in keys:
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def read_events(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("event_type") in EVENTS:
                yield obj


def join_tasks(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Join task_started + routing_decision + task_completed/failed by task_id."""
    tasks: Dict[str, Dict[str, Any]] = {}
    for ev in read_events(path):
        tid, et = ev.get("task_id"), ev["event_type"]
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        if not tid:
            continue
        t = tasks.setdefault(tid, {"task_id": tid})
        if et == "task_started":
            t["objective"] = prompt_of(ev)
            t["task_type"] = data.get("task_type")
            t["timestamp"] = ev.get("timestamp")
        elif et == "routing_decision" and data.get("routing"):
            t["routing"] = data["routing"]
        elif et in ("task_completed", "task_failed"):
            ok = et == "task_completed" and ev.get("outcome") == "success"
            t["outcome"] = "success" if ok else "failure"
            t["producer_role"] = data.get("producer_role")
    rows = [t for t in tasks.values() if t.get("objective") and "outcome" in t]
    return rows[-limit:] if limit else rows


def iter_log(path: Path, limit: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """Objectives for calibration (task_started, else top-level fallbacks)."""
    rows = [{"objective": prompt_of(e)} for e in read_events(path)
            if e["event_type"] == "task_started" and prompt_of(e)]
    if not rows:  # legacy flat logs
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(o, dict) and prompt_of(o):
                    rows.append({"objective": prompt_of(o)})
    yield from (rows[-limit:] if limit else rows)


def initial_q(task: Dict[str, Any]) -> float:
    return Q_SUCCESS if task.get("outcome") == "success" else Q_FAILURE


def percentile_report(sims: List[float]) -> Dict[str, float]:
    arr = np.asarray(sims, dtype=float)
    return {f"p{p}": float(np.percentile(arr, p)) for p in PERCENTILES}


def recommend_threshold(report: Dict[str, float], key: str = "p25") -> float:
    """Default: p25 of top-1 cosines (keeps ~75% of in-distribution hits)."""
    return round(report[key], 3)


def cmd_calibrate(a: argparse.Namespace) -> int:
    db = Path(a.db)
    if not db.exists():
        print(f"episodic store not found: {db}", file=sys.stderr)
        return 2
    from orchestration.repl_memory.embedder import TaskEmbedder
    from orchestration.repl_memory.episodic_store import EpisodicStore

    store = EpisodicStore(db_path=db, embedding_dim=a.dim)  # search only; no store()
    embedder = TaskEmbedder()
    sims: List[float] = []
    for row in iter_log(Path(a.log), a.limit):
        emb = np.asarray(embedder.embed_text(prompt_of(row), side="query"), dtype=np.float32)
        if emb.shape[-1] != a.dim:
            emb = emb[: a.dim]
        qn = emb / (np.linalg.norm(emb) + 1e-8)
        for m in store.retrieve_by_similarity(emb, k=a.k)[:1]:
            if m.embedding is not None:
                mv = m.embedding / (np.linalg.norm(m.embedding) + 1e-8)
                sims.append(float(np.dot(qn, mv)))
            else:
                sims.append(float(m.similarity_score))
    if not sims:
        print("no similarities computed", file=sys.stderr)
        return 1
    rep = percentile_report(sims)
    rec = recommend_threshold(rep, a.target)
    print(json.dumps({"n": len(sims), "percentiles": rep, "recommended_min_similarity": rec}, indent=2))
    print(f"export EPYC_EG2_MIN_SIMILARITY={rec}")
    return 0


def cmd_seed(a: argparse.Namespace) -> int:
    tasks = join_tasks(Path(a.log), a.limit)
    print(f"{len(tasks)} replayable tasks from {a.log}")
    if not a.apply:
        for t in tasks[:5]:
            print(f"  {t['task_id']} q={initial_q(t)} role={(t.get('routing') or ['?'])[0]}")
        print("dry-run (pass --apply to write)")
        return 0
    from orchestration.repl_memory.embedder import TaskEmbedder
    from orchestration.repl_memory.memory_record import canonical_embedding_text
    from orchestration.repl_memory.episodic_store import EpisodicStore

    store = EpisodicStore(db_path=Path(a.db), embedding_dim=a.dim)
    embedder = TaskEmbedder()
    for t in tasks:
        text = canonical_embedding_text(t["objective"], t.get("task_type"))
        try:
            raw = embedder.embed_text(text, side="document")
        except TypeError:  # mock/legacy embedders without the side kwarg
            raw = embedder.embed_text(text)
        emb = np.asarray(raw, dtype=np.float32)
        store.store(
            embedding=emb,
            action=str((t.get("routing") or [t.get("producer_role") or "frontdoor"])[0]),
            action_type="routing",
            context={"objective": t["objective"], "task_type": t.get("task_type"), "seed": "v13.1"},
            outcome=t["outcome"],
            initial_q=initial_q(t),
            model_id=a.model_id or t.get("producer_role") or "v13.1",
        )
    print(f"seeded {len(tasks)} rows")
    return 0


DEFAULT_JOURNAL = "orchestration/autopilot_journal_1.jsonl"
DEFAULT_POOL = "/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/question_pool.jsonl"
GRADED_MODEL_ID = "v13.1-graded"
Q_WRONG, Q_RIGHT_BASE, Q_SPEED_BONUS, LAT_CAP_MS = 0.15, 0.85, 0.10, 60000.0
GATE_MIN_ITEMS, GATE_ECE_UB = 500, 0.05


def graded_q(correct: bool, latency_ms: Any) -> float:
    """Speed-aware Q: wrong -> 0.15; right -> 0.85 + 0.10 * (1 - min(lat, 60s)/60s)."""
    if not correct:
        return Q_WRONG
    try:
        lat = float(latency_ms)
    except (TypeError, ValueError):
        lat = LAT_CAP_MS
    if not np.isfinite(lat) or lat < 0:
        lat = LAT_CAP_MS
    return Q_RIGHT_BASE + Q_SPEED_BONUS * max(0.0, 1.0 - min(lat, LAT_CAP_MS) / LAT_CAP_MS)


def load_prompt_pool(path: Optional[str]) -> Dict[str, str]:
    """Index question_pool.jsonl by id and by qid=sha1(suite\\0prompt)[:16]. Missing -> {}."""
    import hashlib

    out: Dict[str, str] = {}
    if not path or not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict) or o.get("__pool_metadata__"):
                continue
            prompt = o.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            if o.get("id"):
                out[str(o["id"])] = prompt
            if o.get("suite"):
                h = hashlib.sha1(f"{o['suite']}\x00{prompt}".encode("utf-8")).hexdigest()[:16]
                out.setdefault(h, prompt)
    return out


def load_graded(journal: Path, min_trial: int, pool: Dict[str, str]) -> Dict[str, Any]:
    """Aggregate graded question_results by (question_id, route); Q = mean speed-aware Q."""
    agg: Dict[tuple, Dict[str, Any]] = {}
    total = skipped = 0
    with open(journal, encoding="utf-8") as fh:
        for line in fh:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue
            try:
                if int(o.get("trial_id", -1)) < min_trial:
                    continue
            except (TypeError, ValueError):
                continue
            ed = o.get("eval_details")
            qrs = ed.get("question_results") if isinstance(ed, dict) else None
            for qr in qrs or []:
                if not isinstance(qr, dict):
                    continue
                route = qr.get("route")
                qid = qr.get("question_id") or qr.get("qid")
                if (not isinstance(route, str) or not route.strip() or not qid
                        or not isinstance(qr.get("correct"), bool)
                        or qr.get("infra_failed") or qr.get("infra_reason")):
                    skipped += 1
                    continue
                total += 1
                e = agg.setdefault((str(qid), route.strip()), {
                    "suite": qr.get("suite") or "unknown", "qs": [], "wins": []})
                e["qs"].append(graded_q(qr["correct"], qr.get("latency_ms")))
                e["wins"].append(1.0 if qr["correct"] else 0.0)
    rows = []
    for (qid, route), e in agg.items():
        prompt = pool.get(qid)
        rows.append({"question_id": qid, "route": route, "suite": e["suite"],
                     "q": float(np.mean(e["qs"])), "win_rate": float(np.mean(e["wins"])),
                     "n_obs": len(e["qs"]), "prompt": prompt or f"{e['suite']}: {qid}",
                     "resolved": prompt is not None})
    return {"rows": rows, "total": total, "skipped": skipped}


def graded_summary(g: Dict[str, Any]) -> Dict[str, Any]:
    rows = g["rows"]
    per: Dict[str, Dict[str, float]] = {}
    for r in rows:
        d = per.setdefault(r["route"], {"n": 0, "acc": 0.0, "q": 0.0})
        d["n"] += 1
        d["acc"] += r["win_rate"]
        d["q"] += r["q"]
    return {
        "total_graded_rows": g["total"], "skipped_rows": g["skipped"],
        "unique_question_route_pairs": len(rows),
        "resolved_prompt_pct": round(100.0 * sum(r["resolved"] for r in rows) / len(rows), 2) if rows else 0.0,
        "q_ge_0.7": sum(r["q"] >= 0.7 for r in rows), "q_le_0.3": sum(r["q"] <= 0.3 for r in rows),
        "per_route": {k: {"n": v["n"], "accuracy": round(v["acc"] / v["n"], 4),
                          "mean_q": round(v["q"] / v["n"], 4)} for k, v in sorted(per.items())},
    }


def neutralize_transport_seeded(store_dir: Path, transport_model_id: str = "v13.1") -> int:
    """Reset flat transport-seeded rows to q=0.50 in sqlite (no deletes)."""
    import sqlite3

    db = Path(store_dir) / "episodic.db"
    con = sqlite3.connect(str(db))
    try:
        cur = con.execute("UPDATE memories SET q_value = 0.5 WHERE model_id = ?", (transport_model_id,))
        con.commit()
        return cur.rowcount
    finally:
        con.close()


def load_exclude_question_ids(path: Any) -> set:
    """Read qids: one per line, a JSON list, or JSONL of str / {id|question_id}."""
    text = Path(path).read_text()
    out: set = set()

    def _add(item: Any) -> None:
        if isinstance(item, dict):
            item = item.get("question_id", item.get("id"))
        if item is not None and str(item).strip():
            out.add(str(item).strip())

    stripped = text.strip()
    if stripped.startswith("["):
        try:
            for item in json.loads(stripped):
                _add(item)
            return out
        except ValueError:
            pass
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[0] in "{[\"":
            try:
                _add(json.loads(line))
                continue
            except ValueError:
                pass
        out.add(line)
    return out


def cmd_seed_graded(a: argparse.Namespace) -> int:
    jp = Path(a.journal)
    if not jp.exists():
        print(f"journal not found: {jp}", file=sys.stderr)
        return 2
    g = load_graded(jp, a.min_trial, load_prompt_pool(a.pool))
    excluded_eval_ids = 0
    exclude_file = getattr(a, "exclude_question_ids_file", None)
    if exclude_file:
        ex = load_exclude_question_ids(exclude_file)
        kept = [r for r in g["rows"] if str(r["question_id"]) not in ex]
        excluded_eval_ids = len({str(r["question_id"]) for r in g["rows"]} - {str(r["question_id"]) for r in kept})
        g = {**g, "rows": kept}
    print(json.dumps(graded_summary(g), indent=2))
    if exclude_file:
        print(json.dumps({"excluded_eval_ids": excluded_eval_ids}))
    if not a.apply:
        print("dry-run (pass --apply to write)")
        return 0
    from orchestration.repl_memory.embedder import TaskEmbedder
    from orchestration.repl_memory.episodic_store import EpisodicStore
    from orchestration.repl_memory.memory_record import canonical_embedding_text

    store = EpisodicStore(db_path=Path(a.store_dir), embedding_dim=a.dim)
    if a.embed_url:
        from orchestration.repl_memory.embedder import EmbeddingConfig
        embedder = TaskEmbedder(EmbeddingConfig(server_url=a.embed_url))
    else:
        embedder = TaskEmbedder()
    import sqlite3
    from datetime import datetime, timezone

    db = Path(a.store_dir) / "episodic.db"
    existing: Dict[Any, str] = {}
    if db.exists():
        con = sqlite3.connect(str(db))
        try:
            for mid, act, ctxj in con.execute(
                    "SELECT id, action, context FROM memories WHERE model_id = ?", (a.model_id,)):
                try:
                    qid = (json.loads(ctxj) if ctxj else {}).get("question_id")
                except (TypeError, ValueError):
                    continue
                existing[(qid, act)] = mid
        finally:
            con.close()
    n = 0
    updates: List[Any] = []
    for r in g["rows"]:
        hit = existing.get((r["question_id"], r["route"]))
        if hit is not None:
            updates.append((r["q"], datetime.now(timezone.utc).isoformat(), hit))
            continue
        text = canonical_embedding_text(r["prompt"], r["suite"])
        try:
            raw = embedder.embed_text(text, side="document")
        except TypeError:
            raw = embedder.embed_text(text)
        emb = np.asarray(raw, dtype=np.float32).reshape(-1)[: a.dim]
        store.store(embedding=emb, action=r["route"], action_type="routing",
                    context={"objective": r["prompt"], "task_type": r["suite"],
                             "question_id": r["question_id"], "seed": "v13.1-graded",
                             "n_obs": r["n_obs"]},
                    outcome="success" if r["q"] > 0.5 else "failure",
                    initial_q=r["q"], model_id=a.model_id)
        n += 1
    store.flush()
    if updates:
        con = sqlite3.connect(str(db))
        try:
            con.executemany(
                "UPDATE memories SET q_value = ?, updated_at = ?, "
                "update_count = COALESCE(update_count, 0) + 1 WHERE id = ?", updates)
            con.commit()
        finally:
            con.close()
    print(json.dumps({"inserted": n, "updated": len(updates),
                      "excluded_eval_ids": excluded_eval_ids}))
    print(f"seeded {n} graded rows")
    if a.neutralize_transport_seeded:
        print(f"neutralized {neutralize_transport_seeded(Path(a.store_dir))} transport-seeded rows to q=0.50")
    return 0


def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.empty(len(allv))
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.arange(1, len(allv) + 1, dtype=float)
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks[order] = r
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def venn_benchmark(x: np.ndarray, routes: List[str], q: np.ndarray, groups: np.ndarray,
                   seed: int = 0, bootstrap_repeats: int = 200) -> Dict[str, Any]:
    """Grouped-CV VennBilinearHead eval. Read-only; routes are one-hot options."""
    from orchestration.repl_memory import venn_bilinear_head as vb

    options = sorted(set(routes))
    recs = vb.export_episodic_records(
        [{"state": x[i], "action": routes[i], "outcome": float(q[i]), "group": groups[i]}
         for i in range(len(routes))], options, seed=seed)
    opt_vecs = np.eye(len(options), dtype=np.float32)
    c = vb.compile_venn_bilinear_head(recs, options, opt_vecs, seed=seed, groups=recs["group"],
                                      bootstrap_repeats=bootstrap_repeats)
    rep = c.report
    split = recs["split"]
    m = split == 2
    probs = vb.softmax_temperature(c.head.forward_logits(recs["x"][m], opt_vecs), c.head.temperature)
    taken = probs[np.arange(int(m.sum())), recs["action"][m]]
    auroc = _auroc(taken, (recs["outcome"][m] >= 0.5).astype(int))
    n_items = int(c.cv_gate.n_items)
    ub = float(c.cv_gate.ci95[1])
    return {"n_items": n_items, "grouped_cv_ece": float(c.cv_gate.ece), "ece_upper_bound": ub,
            "auroc": auroc, "awr_vs_knn": float(rep["accuracy_delta_vs_knn"]),
            "gate_pass": bool(n_items >= GATE_MIN_ITEMS and ub <= GATE_ECE_UB)}


def cmd_benchmark_venn(a: argparse.Namespace) -> int:
    """Read-only: load model_id rows+vectors from episodic.db, grouped-CV the head."""
    from orchestration.repl_memory.episodic_store import EpisodicStore

    store = EpisodicStore(db_path=Path(a.store_dir), embedding_dim=a.dim)
    mems = [m for m in store.get_all_memories(include_embeddings=True)
            if m.model_id == a.model_id and m.embedding is not None]
    jq = None
    if a.journal and Path(a.journal).exists():
        jq = {(r["question_id"], r["route"]) for r in
              load_graded(Path(a.journal), a.min_trial, {})["rows"]}
    raw_rows = len(mems)
    latest: Dict[Any, Any] = {}
    for m in mems:
        k = ((m.context or {}).get("question_id", m.id), m.action)
        key = (str(getattr(m, "updated_at", "") or ""), str(getattr(m, "created_at", "") or ""),
               str(m.id))
        if k not in latest or key >= latest[k][0]:
            latest[k] = (key, m)
    mems = [v[1] for v in latest.values()]
    xs, routes, qs, gs = [], [], [], []
    for m in mems:
        ctx = m.context or {}
        qid = ctx.get("question_id", m.id)
        if jq is not None and (qid, m.action) not in jq:
            continue
        xs.append(np.asarray(m.embedding, dtype=np.float32).reshape(-1))
        routes.append(m.action)
        qs.append(m.q_value)
        gs.append(ctx.get("task_type") if a.group_by == "suite" else qid)
    if not xs:
        print(f"no rows for model_id={a.model_id}", file=sys.stderr)
        return 1
    try:
        res = venn_benchmark(np.stack(xs), routes, np.asarray(qs), np.asarray(gs, dtype=object))
    except ValueError as e:
        print(f"benchmark failed: {e}", file=sys.stderr)
        return 1
    res["raw_rows"] = raw_rows
    res["dedup_rows"] = len(mems)
    print(json.dumps(res, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "seed"):
        sp = sub.add_parser(name)
        sp.add_argument("--db", default="orchestration/repl_memory/sessions")
        sp.add_argument("--log", required=True)
        sp.add_argument("--dim", type=int, default=256)
        sp.add_argument("--limit", type=int, default=None)
    c = sub.choices["calibrate"]
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--target", default="p25", choices=[f"p{p}" for p in PERCENTILES])
    s = sub.choices["seed"]
    s.add_argument("--apply", action="store_true")
    s.add_argument("--model-id", default="v13.1", help="empty -> producer_role")
    g = sub.add_parser("seed-graded")
    v = sub.add_parser("benchmark-venn")
    for sp in (g, v):
        sp.add_argument("--journal", default=DEFAULT_JOURNAL)
        sp.add_argument("--min-trial", type=int, default=1516)
        sp.add_argument("--store-dir", default="orchestration/repl_memory/sessions")
        sp.add_argument("--model-id", default=GRADED_MODEL_ID)
        sp.add_argument("--dim", type=int, default=256)
    g.add_argument("--embed-url", default=None)
    g.add_argument("--pool", default=DEFAULT_POOL)
    g.add_argument("--apply", action="store_true")
    g.add_argument("--exclude-question-ids-file", default=None,
                   help="qids (lines / JSON list / JSONL id|question_id) to skip when seeding")
    g.add_argument("--neutralize-transport-seeded", action="store_true")
    v.add_argument("--group-by", choices=("question_id", "suite"), default="question_id")
    a = ap.parse_args(argv)
    if a.cmd == "seed-graded":
        return cmd_seed_graded(a)
    if a.cmd == "benchmark-venn":
        return cmd_benchmark_venn(a)
    return cmd_calibrate(a) if a.cmd == "calibrate" else cmd_seed(a)


if __name__ == "__main__":
    sys.exit(main())
