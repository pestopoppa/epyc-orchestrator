#!/usr/bin/env python3
"""EVL14 — MemDelta + LongMemEval controlled memory-eval matrix validator.

Strict fail-closed validator for receipts of schema
``epyc.memdelta.controlled_matrix.v1``. Pure, inference-free.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "epyc.memdelta.controlled_matrix.v1"
MANDATORY_ARMS = ("no_memory", "full_context", "verbatim_rag")
CATEGORIES = (
    "information_extraction",
    "multi_session_reasoning",
    "knowledge_update",
    "temporal_reasoning",
    "abstention",
)
KINDS = {"baseline", "candidate", "single_component_swap"}
COUNT_FIELDS = (
    "total_items", "scored_items", "abstention_count",
    "refusal_count", "timeout_count", "error_count",
)
JUDGE_FIELDS = ("judge_model", "judge_prompt_sha256", "judge_version")
EMBED_FIELDS = ("embedder_id", "embedder_dim", "chunking_config")


def _v(out: list[dict], code: str, arm: str | None, msg: str) -> None:
    out.append({"code": code, "arm": arm, "message": msg})


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _factors(arm: dict) -> dict:
    f = arm.get("factors")
    return f if isinstance(f, dict) else {}


def _validate_memory_control(arms: dict[str, dict], out: list[dict]) -> None:
    from scripts.benchmark.utm_m9_no_memory_control import (
        MissingNoMemoryControlError,
        evaluate_memory_ab,
        require_no_memory_control,
    )

    scores = {}
    for aid, arm in arms.items():
        buckets = arm.get("context_scores")
        if isinstance(buckets, dict):
            scores[aid] = {
                bucket: values if isinstance(values, list) and all(map(_num, values)) else []
                for bucket, values in buckets.items()
            }

    try:
        require_no_memory_control(scores)
    except MissingNoMemoryControlError as exc:
        _v(out, "missing_no_memory_control", "no_memory", str(exc))
        return

    for aid, arm in arms.items():
        if aid == "no_memory" or (
            aid in MANDATORY_ARMS and arm.get("kind") not in ("candidate", "single_component_swap")
        ):
            continue
        try:
            verdict = evaluate_memory_ab(scores, aid)
        except ValueError as exc:
            _v(out, "invalid_memory_ab_scores", aid, str(exc))
            continue
        if verdict.verdict == "REJECT_LOSES_TO_NO_MEMORY":
            failed = [bucket for bucket, result in verdict.buckets.items() if result.ci95[0] < 0]
            _v(out, "loses_to_no_memory", aid, f"promotion blocked in buckets {failed}")


def validate_receipt(receipt: Any) -> list[dict]:
    """Return violations (empty == valid).

    Supply paired item scores as arm-level context_scores maps keyed by context
    bucket. Candidate and control scores use the same item order per bucket.
    """
    out: list[dict] = []
    if not isinstance(receipt, dict):
        return [{"code": "not_object", "arm": None, "message": "receipt must be an object"}]
    if receipt.get("schema") != SCHEMA:
        _v(out, "bad_schema", None, f"schema must be {SCHEMA!r}")
    arms_raw = receipt.get("arms")
    if not isinstance(arms_raw, list) or not arms_raw:
        _v(out, "missing_arms", None, "arms must be a non-empty list")
        return out
    arms: dict[str, dict] = {}
    for a in arms_raw:
        if not isinstance(a, dict) or not isinstance(a.get("arm_id"), str) or not a["arm_id"]:
            _v(out, "bad_arm", None, "each arm must be an object with string arm_id")
            continue
        if a["arm_id"] in arms:
            _v(out, "duplicate_arm", a["arm_id"], "duplicate arm_id")
        arms[a["arm_id"]] = a
    for m in MANDATORY_ARMS:
        if m not in arms:
            _v(out, f"missing_{m}_arm", m, f"mandatory baseline arm {m!r} omitted")

    _validate_memory_control(arms, out)

    # judge pinning
    judges = {}
    for aid, a in arms.items():
        j = a.get("judge")
        if not isinstance(j, dict):
            _v(out, "missing_judge", aid, "arm must declare judge object")
            continue
        miss = [k for k in JUDGE_FIELDS if not (isinstance(j.get(k), str) and j[k])]
        if miss:
            _v(out, "missing_judge_field", aid, f"missing judge fields {miss}")
            continue
        judges[aid] = tuple(j[k] for k in JUDGE_FIELDS)
    if len(set(judges.values())) > 1:
        _v(out, "cross_judge_pooling", None, "judge protocol differs across arms; pooling forbidden")
    if receipt.get("pooled_across_judges") is True:
        _v(out, "cross_judge_pooling", None, "pooled_across_judges=true is forbidden")

    # counts + CIs
    totals = set()
    for aid, a in arms.items():
        c = a.get("counts")
        if not isinstance(c, dict) or any(not _is_int(c.get(k)) for k in COUNT_FIELDS):
            _v(out, "missing_denominator", aid, f"counts must provide non-negative ints {COUNT_FIELDS}")
        else:
            totals.add(c["total_items"])
            if c["scored_items"] + c["error_count"] + c["timeout_count"] != c["total_items"]:
                _v(out, "denominator_mismatch", aid,
                   "scored_items + error_count + timeout_count != total_items")
            if c["abstention_count"] + c["refusal_count"] > c["scored_items"]:
                _v(out, "denominator_mismatch", aid,
                   "abstention_count + refusal_count exceeds scored_items")
        cats = a.get("category_cis")
        if not isinstance(cats, dict):
            _v(out, "missing_category_cis", aid, "category_cis required")
            continue
        for cat in CATEGORIES:
            ci = cats.get(cat)
            ok = (isinstance(ci, dict) and _num(ci.get("ci_low")) and _num(ci.get("ci_high"))
                  and _is_int(ci.get("n")) and ci["n"] > 0 and ci["ci_low"] <= ci["ci_high"])
            if not ok:
                _v(out, "missing_category_ci", aid, f"valid ci_low/ci_high/n required for {cat}")
    if len(totals) > 1:
        _v(out, "total_items_mismatch", None, "total_items differs across arms")

    # embedder invariant
    base = arms.get("verbatim_rag")
    for aid, a in arms.items():
        if not a.get("uses_retrieval") and aid != "verbatim_rag":
            continue
        miss = [k for k in EMBED_FIELDS if a.get(k) in (None, "")]
        if miss:
            _v(out, "missing_embedder_decl", aid, f"retrieval arm missing {miss}")
            continue
        if base is None or aid == "verbatim_rag":
            continue
        diff = [k for k in EMBED_FIELDS if a.get(k) != base.get(k)]
        if diff and not (a.get("kind") == "single_component_swap"
                         and a.get("swapped_component") == "embedder_swap"):
            _v(out, "unmatched_embedder", aid, f"differs from verbatim_rag on {diff} without embedder_swap")

    # single-component swaps
    for aid, a in arms.items():
        k = a.get("kind")
        if k is not None and k not in KINDS:
            _v(out, "bad_kind", aid, f"unknown kind {k!r}")
        if k != "single_component_swap":
            continue
        sc, ba = a.get("swapped_component"), a.get("base_arm")
        if not isinstance(sc, str) or not sc:
            _v(out, "missing_swapped_component", aid, "swapped_component required")
        if ba not in arms:
            _v(out, "bad_base_arm", aid, "base_arm must name a declared arm")
            continue
        fa, fb = _factors(a), _factors(arms[ba])
        diff = {x for x in set(fa) | set(fb) if fa.get(x) != fb.get(x)}
        if not fa or len(diff) != 1:
            _v(out, "multi_factor_confound", aid,
               f"must differ from base_arm on exactly 1 factor; differs on {sorted(diff)}")
        elif isinstance(sc, str) and sc not in diff:
            _v(out, "swap_component_mismatch", aid, "swapped_component is not the differing factor")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        receipt = json.loads(args.input.read_text())
    except (OSError, ValueError) as e:
        violations = [{"code": "unreadable_receipt", "arm": None, "message": str(e)}]
    else:
        violations = validate_receipt(receipt)
    ok = not violations
    if args.json:
        print(json.dumps({"schema": SCHEMA, "valid": ok, "violations": violations}, indent=2))
    else:
        print("OK" if ok else "\n".join(f"{v['code']}: {v['message']}" for v in violations))
    return 0 if ok else 1


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
