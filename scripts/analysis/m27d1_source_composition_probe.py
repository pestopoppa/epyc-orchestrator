#!/usr/bin/env python3
"""M-27d.1 read-only episodic source composition audit and 8-query probe.

Reads ``episodic.db`` (``mode=ro``) and optionally ``embeddings.faiss`` +
``id_map.npy`` in read-only mode (zero writes, zero live embedder/GPU calls).
Reports:
1. Full-store ``context.source`` and ``extra.request_source`` distributions.
2. Full-store EPD-3 embedding-text convention census (legacy vs canonical).
3. Fixed 8-query composition summary (unfiltered vs ``episodic_source_filter``
   excluding ``external`` / ``eval_or_external`` rows).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orchestration.repl_memory.distillation.memory_probes import (  # noqa: E402
    FIXED_RECALL_QUERIES,
    classify_source,
    recall_composition,
    source_composition,
)
from orchestration.repl_memory.memory_record import (  # noqa: E402
    canonical_embedding_text,
    record_from_legacy_context,
    verify_single_convention,
)
from orchestration.repl_memory.source_filter import context_matches_source_filter  # noqa: E402

DEFAULT_SESSIONS_DIR = REPO_ROOT / "orchestration" / "repl_memory" / "sessions"
DEFAULT_DB_PATH = DEFAULT_SESSIONS_DIR / "episodic.db"
DEFAULT_FAISS_PATH = DEFAULT_SESSIONS_DIR / "embeddings.faiss"
DEFAULT_ID_MAP_PATH = DEFAULT_SESSIONS_DIR / "id_map.npy"

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _extract_request_source(ctx: dict[str, Any]) -> str:
    extra = ctx.get("extra")
    if isinstance(extra, dict) and "request_source" in extra:
        val = extra.get("request_source")
        return str(val) if val is not None else "<null>"
    return "<absent>"


def audit_episodic_db(db_path: Path) -> dict[str, Any]:
    """Read-only census of source composition, request_source, and text conventions."""
    by_action_type: Counter[str] = Counter()
    record_versions: Counter[str] = Counter()
    context_sources: Counter[str] = Counter()
    routing_context_sources: Counter[str] = Counter()
    extra_request_sources: Counter[str] = Counter()
    routing_request_sources: Counter[str] = Counter()
    legacy_conventions: Counter[str] = Counter()
    all_source_labels: list[str | None] = []
    routing_source_labels: list[str | None] = []
    canonical_texts: list[str] = []

    with _ro_connect(db_path) as con:
        for action_type, ctx_json in con.execute(
            "SELECT action_type, context FROM memories"
        ):
            at_key = str(action_type) if action_type is not None else "<null>"
            by_action_type[at_key] += 1
            try:
                ctx = json.loads(ctx_json) if ctx_json else {}
            except (TypeError, ValueError):
                legacy_conventions["invalid_json"] += 1
                continue
            if not isinstance(ctx, dict):
                legacy_conventions["non_dict_context"] += 1
                continue

            rv = ctx.get("record_version")
            record_versions[str(rv) if rv is not None else "<absent>"] += 1

            raw_src = ctx.get("source")
            src_key = str(raw_src) if raw_src is not None else "<absent>"
            context_sources[src_key] += 1
            all_source_labels.append(raw_src if isinstance(raw_src, str) else None)

            req_src = _extract_request_source(ctx)
            extra_request_sources[req_src] += 1

            if action_type == "routing":
                routing_context_sources[src_key] += 1
                routing_source_labels.append(raw_src if isinstance(raw_src, str) else None)
                routing_request_sources[req_src] += 1

            rec = record_from_legacy_context(ctx)
            if not rec.is_task_memory():
                legacy_conventions["non_task_memory"] += 1
                continue

            key_origin = (
                "objective"
                if (ctx.get("objective") or "").strip()
                else "task_description"
            )
            has_type = bool((rec.task_type or "").strip())
            has_prio = bool(rec.priority)
            conv_key = (
                f"key={key_origin}|type={'present' if has_type else 'absent'}"
                f"|priority={'present' if has_prio else 'absent'}"
                f"|source={src_key}"
            )
            legacy_conventions[conv_key] += 1
            canonical_texts.append(
                canonical_embedding_text(
                    objective=rec.objective,
                    task_type=rec.task_type,
                )
            )

    canonical_verify = verify_single_convention(canonical_texts)
    labelled_rows = sum(
        v for k, v in extra_request_sources.items() if k not in {"<absent>", "<null>"}
    )
    total_rows = sum(by_action_type.values())
    all_comp = source_composition(all_source_labels)
    routing_comp = source_composition(routing_source_labels)
    interactive_present = labelled_rows > 0

    return {
        "db_path": str(db_path),
        "total_rows": total_rows,
        "by_action_type": dict(sorted(by_action_type.items())),
        "record_version_counts": dict(sorted(record_versions.items())),
        "context_source_counts": dict(sorted(context_sources.items())),
        "routing_context_source_counts": dict(sorted(routing_context_sources.items())),
        "source_class_composition_all": {
            **all_comp,
            "interactive_label_available": interactive_present,
        },
        "source_class_composition_routing": {
            **routing_comp,
            "interactive_label_available": interactive_present,
        },
        "extra_request_source_counts": dict(sorted(extra_request_sources.items())),
        "routing_extra_request_source_counts": dict(sorted(routing_request_sources.items())),
        "labelled_request_source_rows": labelled_rows,
        "labelled_request_source_share": round(labelled_rows / total_rows, 6)
        if total_rows
        else 0.0,
        "legacy_convention_census": dict(sorted(legacy_conventions.items())),
        "legacy_priority_bearing_rows": sum(
            v for k, v in legacy_conventions.items() if "|priority=present|" in k
        ),
        "legacy_priority_free_rows": sum(
            v for k, v in legacy_conventions.items() if "|priority=absent|" in k
        ),
        "canonical_epd3_projection": canonical_verify,
    }


def summarize_8_query_composition(
    candidates_by_query: dict[str, list[dict[str, Any]]],
    *,
    k: int = 10,
    excluded_sources: Iterable[str] = ("external",),
) -> dict[str, Any]:
    """Compute unfiltered vs source-filtered 8-query composition summary math."""
    queries = list(candidates_by_query.keys())

    def _retrieve_unfiltered(query: str, kk: int) -> list[str | None]:
        return [
            (item.get("context") or {}).get("source")
            for item in candidates_by_query[query][:kk]
        ]

    def _retrieve_filtered(query: str, kk: int) -> list[str | None]:
        kept = [
            item
            for item in candidates_by_query[query]
            if context_matches_source_filter(
                item.get("context"),
                excluded_sources=excluded_sources,
            )
        ]
        return [(item.get("context") or {}).get("source") for item in kept[:kk]]

    unfiltered = recall_composition(_retrieve_unfiltered, queries=queries, k=k)
    filtered = recall_composition(_retrieve_filtered, queries=queries, k=k)

    def _metrics(summary: dict[str, Any]) -> dict[str, Any]:
        pooled = summary["pooled"]
        total_hits = sum(pooled.values())
        eval_hits = pooled.get("external", 0) + pooled.get("eval_or_external", 0)
        queries_with_eval = sum(
            1
            for counts in summary["per_query"].values()
            if counts.get("eval_or_external", 0) > 0
        )
        per_query_totals = [sum(counts.values()) for counts in summary["per_query"].values()]
        shares = {
            cls: round(cnt / total_hits, 6) if total_hits else 0.0
            for cls, cnt in sorted(pooled.items())
        }
        return {
            "total_hits": total_hits,
            "eval_or_external_hits": eval_hits,
            "eval_or_external_share": round(eval_hits / total_hits, 6)
            if total_hits
            else 0.0,
            "queries_with_eval_or_external": queries_with_eval,
            "min_hits_per_query": min(per_query_totals) if per_query_totals else 0,
            "mean_hits_per_query": round(
                sum(per_query_totals) / len(per_query_totals), 3
            )
            if per_query_totals
            else 0.0,
            "class_shares": shares,
        }

    u_metrics = _metrics(unfiltered)
    f_metrics = _metrics(filtered)

    return {
        "k": k,
        "query_count": len(queries),
        "excluded_sources": sorted(set(excluded_sources)),
        "unfiltered": {**unfiltered, "summary": u_metrics},
        "filtered": {**filtered, "summary": f_metrics},
        "delta": {
            "eval_or_external_hits": f_metrics["eval_or_external_hits"]
            - u_metrics["eval_or_external_hits"],
            "eval_or_external_share": round(
                f_metrics["eval_or_external_share"]
                - u_metrics["eval_or_external_share"],
                6,
            ),
            "queries_with_eval_or_external": f_metrics["queries_with_eval_or_external"]
            - u_metrics["queries_with_eval_or_external"],
            "total_hits": f_metrics["total_hits"] - u_metrics["total_hits"],
        },
    }


def _load_memory_rows(db_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with _ro_connect(db_path) as con:
        for mid, action_type, ctx_json, q_value in con.execute(
            "SELECT id, action_type, context, q_value FROM memories"
        ):
            try:
                ctx = json.loads(ctx_json) if ctx_json else {}
            except (TypeError, ValueError):
                continue
            if not isinstance(ctx, dict):
                continue
            obj = str(ctx.get("objective") or ctx.get("task_description") or "").strip()
            if not obj:
                continue
            rows.append(
                {
                    "id": str(mid),
                    "action_type": str(action_type or ""),
                    "context": ctx,
                    "q_value": float(q_value or 0.0),
                    "tokens": _tokenize(obj),
                }
            )
    return rows


def build_readonly_candidates(
    db_path: Path,
    *,
    queries: Iterable[str] = FIXED_RECALL_QUERIES,
    faiss_path: Path | None = None,
    id_map_path: Path | None = None,
    pool_k: int = 40,
) -> tuple[str, dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Gather top-``pool_k`` candidates per query strictly read-only without inference."""
    rows = _load_memory_rows(db_path)
    by_id = {row["id"]: row for row in rows}
    query_list = list(queries)
    anchors: dict[str, str] = {}

    use_faiss = False
    index = None
    id_map: list[str] = []
    pos_by_id: dict[str, int] = {}
    if faiss_path is not None and id_map_path is not None and faiss_path.exists() and id_map_path.exists():
        try:
            import faiss
            import numpy as np

            index = faiss.read_index(str(faiss_path))
            id_map = [str(item) for item in np.load(id_map_path, allow_pickle=True).tolist()]
            if index.ntotal == len(id_map) and index.ntotal > 0:
                pos_by_id = {mid: i for i, mid in enumerate(id_map)}
                use_faiss = True
        except Exception:
            use_faiss = False

    candidates_by_query: dict[str, list[dict[str, Any]]] = {}

    for query in query_list:
        q_tokens = _tokenize(query)
        scored_lexical: list[tuple[float, float, dict[str, Any]]] = []
        for row in rows:
            if use_faiss and row["id"] not in pos_by_id:
                continue
            r_tokens = row["tokens"]
            overlap = len(q_tokens & r_tokens)
            if overlap == 0:
                continue
            union = len(q_tokens | r_tokens)
            jaccard = overlap / max(union, 1)
            scored_lexical.append((overlap, jaccard, row))
        scored_lexical.sort(key=lambda item: (item[0], item[1], item[2]["q_value"]), reverse=True)

        if use_faiss and index is not None and scored_lexical:
            anchor = scored_lexical[0][2]
            anchors[query] = anchor["id"]
            vec = index.reconstruct(pos_by_id[anchor["id"]]).reshape(1, -1)
            scores, labels = index.search(vec, min(pool_k, index.ntotal))
            hits: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], labels[0]):
                pos = int(idx)
                if pos < 0 or pos >= len(id_map):
                    continue
                mid = id_map[pos]
                row = by_id.get(mid)
                if row is None:
                    continue
                hits.append(
                    {
                        "id": mid,
                        "context": row["context"],
                        "source_class": classify_source(row["context"].get("source")),
                        "score": float(score),
                    }
                )
            candidates_by_query[query] = hits
        else:
            if scored_lexical:
                anchors[query] = scored_lexical[0][2]["id"]
            candidates_by_query[query] = [
                {
                    "id": item[2]["id"],
                    "context": item[2]["context"],
                    "source_class": classify_source(item[2]["context"].get("source")),
                    "score": float(item[1]),
                }
                for item in scored_lexical[:pool_k]
            ]

    mode = "readonly_faiss_lexical_anchor" if use_faiss else "readonly_lexical_top_k"
    return mode, candidates_by_query, anchors


def run_probe(
    db_path: Path,
    *,
    faiss_path: Path | None = None,
    id_map_path: Path | None = None,
    k: int = 10,
    pool_k: int = 40,
    queries: Iterable[str] = FIXED_RECALL_QUERIES,
) -> dict[str, Any]:
    """Run read-only episodic source audit + 8-query composition probe."""
    census = audit_episodic_db(db_path)
    mode, candidates_by_query, anchors = build_readonly_candidates(
        db_path,
        queries=queries,
        faiss_path=faiss_path,
        id_map_path=id_map_path,
        pool_k=pool_k,
    )
    composition = summarize_8_query_composition(candidates_by_query, k=k)
    return {
        "advisory_only": True,
        "read_only": True,
        "retrieval_mode": mode,
        "anchor_row_ids": anchors,
        "census": census,
        "probe_8_query": composition,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--faiss", type=Path, default=DEFAULT_FAISS_PATH)
    parser.add_argument("--id-map", type=Path, default=DEFAULT_ID_MAP_PATH)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--pool-k", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON on stdout")
    args = parser.parse_args(argv)

    if not args.db.exists():
        raise SystemExit(f"episodic db not found: {args.db}")

    report = run_probe(
        args.db,
        faiss_path=args.faiss,
        id_map_path=args.id_map,
        k=args.k,
        pool_k=args.pool_k,
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    if args.json or args.out is None:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
