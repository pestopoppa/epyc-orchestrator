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
    a = ap.parse_args(argv)
    return cmd_calibrate(a) if a.cmd == "calibrate" else cmd_seed(a)


if __name__ == "__main__":
    sys.exit(main())
