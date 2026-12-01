#!/usr/bin/env python3
"""Read-only offline evaluation for DAR-4 BilinearDescriptorPredictor on episodic.db.

Evaluates:
1. Empirical non-constant routing reward counts in ``episodic.db`` (both all
   routing rows and post-2026-07-22 fixed-reward rows).
2. Grouped holdout (objective-disjoint 80/20 split) AUROC, log-loss, and
   multi-role decisive top-1 accuracy vs constant-outcome null with paired
   bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from orchestration.repl_memory.bilinear_predictor import (  # noqa: E402
    BilinearDescriptorPredictor,
    build_prompt_vector,
    compute_binary_auroc,
    compute_log_loss,
    load_compiled_model_descriptors,
    paired_bootstrap_ci,
)

DEFAULT_EPISODIC_DB = Path(
    "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions/episodic.db"
)
DEFAULT_FAISS_INDEX = Path(
    "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions/embeddings.faiss"
)


def _canonical_action_role(action: str) -> str:
    role = action.split(",")[0].split(":")[0].strip()
    if role == "worker_explore":
        return "worker_general"
    return role


def evaluate_episodic_db(
    *,
    db_path: Path = DEFAULT_EPISODIC_DB,
    faiss_path: Path = DEFAULT_FAISS_INDEX,
    min_updated_at: str | None = None,
    l2_reg: float = 1e-3,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Run read-only grouped-split evaluation on retained episodic routing rows."""
    import faiss

    descriptors = load_compiled_model_descriptors(key_by="role")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        query = (
            "SELECT embedding_idx, action, outcome, q_value, context, updated_at "
            "FROM memories WHERE action_type='routing'"
        )
        params: tuple[Any, ...] = ()
        if min_updated_at is not None:
            query += " AND updated_at >= ?"
            params = (min_updated_at,)
        query += " ORDER BY updated_at ASC"
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    index = faiss.read_index(str(faiss_path))

    prompt_vecs: list[np.ndarray] = []
    model_vecs: list[np.ndarray] = []
    roles_list: list[str] = []
    outcomes: list[float] = []
    q_values: list[float] = []
    groups: list[str] = []

    for eidx, action, outcome, qval, ctx_raw, _updated_at in rows:
        role = _canonical_action_role(str(action or ""))
        if role not in descriptors:
            continue
        if eidx is None or eidx < 0 or eidx >= index.ntotal:
            continue
        emb = np.asarray(index.reconstruct(int(eidx)), dtype=np.float64)
        if float(np.linalg.norm(emb)) <= 1e-8 or not np.isfinite(emb).all():
            continue
        try:
            ctx = json.loads(ctx_raw) if ctx_raw else {}
        except Exception:
            ctx = {}
        obj = str(ctx.get("objective") or "").strip() or f"row:{eidx}"
        prompt_vecs.append(build_prompt_vector(ctx, embedding=emb, include_heuristics=True))
        model_vecs.append(descriptors[role].to_vector())
        roles_list.append(role)
        outcomes.append(1.0 if outcome == "success" else 0.0)
        q_values.append(float(qval))
        groups.append(obj)

    Vp = np.asarray(prompt_vecs, dtype=np.float64)
    Vm = np.asarray(model_vecs, dtype=np.float64)
    y_out = np.asarray(outcomes, dtype=np.float64)
    y_q = np.asarray(q_values, dtype=np.float64)
    roles_arr = np.asarray(roles_list)
    groups_arr = np.asarray(groups)

    unique_groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    n_test_groups = max(1, len(unique_groups) // 5)
    test_group_set = set(unique_groups[:n_test_groups])
    mask_te = np.array([g in test_group_set for g in groups], dtype=bool)
    mask_tr = ~mask_te

    predictor = BilinearDescriptorPredictor(
        descriptors,
        prompt_dim=Vp.shape[1],
        l2_reg=l2_reg,
    )
    fit_summary = predictor.fit(Vp[mask_tr], Vm[mask_tr], y_q[mask_tr], max_iter=80)

    p_te = predictor.predict_q_batch(Vp[mask_te], Vm[mask_te])
    p_null_q = np.full(int(mask_te.sum()), float(np.mean(y_q[mask_tr])), dtype=np.float64)
    p_null_out = np.full(int(mask_te.sum()), float(np.mean(y_out[mask_tr])), dtype=np.float64)
    y_bin_te = (y_out[mask_te] > 0.5).astype(np.float64)

    auroc_ci = paired_bootstrap_ci(
        y_bin_te,
        p_te,
        p_null_out,
        compute_binary_auroc,
        n_boot=n_boot,
        seed=seed,
        higher_is_better=True,
    )
    logloss_q_ci = paired_bootstrap_ci(
        y_q[mask_te],
        p_te,
        p_null_q,
        compute_log_loss,
        n_boot=n_boot,
        seed=seed,
        higher_is_better=False,
    )
    logloss_out_ci = paired_bootstrap_ci(
        y_bin_te,
        p_te,
        p_null_out,
        compute_log_loss,
        n_boot=n_boot,
        seed=seed,
        higher_is_better=False,
    )

    # Multi-role decisive holdout objectives: compare rank_models top-1 vs constant null
    te_by_obj: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    te_prompt_by_obj: dict[str, np.ndarray] = {}
    for idx_i in np.flatnonzero(mask_te):
        g = str(groups_arr[idx_i])
        te_by_obj[g][str(roles_arr[idx_i])].append(float(y_q[idx_i]))
        te_prompt_by_obj.setdefault(g, Vp[idx_i])

    bi_hits: list[float] = []
    null_hits: list[float] = []
    for g, rdict in te_by_obj.items():
        if len(rdict) < 2:
            continue
        role_means = {r: float(np.mean(vals)) for r, vals in rdict.items()}
        best_q = max(role_means.values())
        worst_q = min(role_means.values())
        if best_q - worst_q <= 0.05:
            continue
        ranked = predictor.rank_models(te_prompt_by_obj[g], sorted(rdict.keys()))
        top_role = ranked[0][0]
        bi_hits.append(1.0 if role_means[top_role] >= best_q - 1e-9 else 0.0)
        n_best = sum(1 for val in role_means.values() if val >= best_q - 1e-9)
        null_hits.append(n_best / len(rdict))

    bi_hits_arr = np.asarray(bi_hits, dtype=np.float64)
    null_hits_arr = np.asarray(null_hits, dtype=np.float64)
    top1_ci: dict[str, float] | None = None
    if len(bi_hits_arr) > 0:
        top1_ci = paired_bootstrap_ci(
            np.ones_like(bi_hits_arr),
            bi_hits_arr,
            null_hits_arr,
            lambda _y, p: float(np.mean(p)),
            n_boot=n_boot,
            seed=seed,
            higher_is_better=True,
        )

    return {
        "db_path": str(db_path),
        "min_updated_at": min_updated_at,
        "total_routing_rows_matched": int(len(y_q)),
        "distinct_objectives": int(len(unique_groups)),
        "n_non_neutral_q_rows": int(np.sum(np.abs(y_q - 0.5) > 1e-6)),
        "n_distinct_rounded_q": int(len(set(np.round(y_q, 4).tolist()))),
        "n_success_outcomes": int(np.sum(y_out > 0.5)),
        "n_failure_outcomes": int(np.sum(y_out <= 0.5)),
        "q_value_mean": float(np.mean(y_q)),
        "q_value_std": float(np.std(y_q)),
        "train_rows": int(mask_tr.sum()),
        "holdout_rows": int(mask_te.sum()),
        "fit_summary": fit_summary,
        "auroc_vs_constant_null": auroc_ci,
        "logloss_q_vs_constant_null": logloss_q_ci,
        "logloss_outcome_vs_constant_null": logloss_out_ci,
        "decisive_multi_role_objectives": int(len(bi_hits_arr)),
        "top1_accuracy_vs_constant_null": top1_ci,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DAR-4 bilinear predictor on episodic.db")
    parser.add_argument("--db", type=Path, default=DEFAULT_EPISODIC_DB)
    parser.add_argument("--faiss", type=Path, default=DEFAULT_FAISS_INDEX)
    parser.add_argument("--min-updated-at", type=str, default=None)
    parser.add_argument("--l2-reg", type=float, default=1e-3)
    parser.add_argument("--n-boot", type=int, default=500)
    args = parser.parse_args(argv)

    result = evaluate_episodic_db(
        db_path=args.db,
        faiss_path=args.faiss,
        min_updated_at=args.min_updated_at,
        l2_reg=args.l2_reg,
        n_boot=args.n_boot,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
