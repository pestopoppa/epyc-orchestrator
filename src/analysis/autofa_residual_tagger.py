#!/usr/bin/env python3
"""AutoFA-pattern residual tagger (offline, zero inference, no code execution).

Extends the fixed-taxonomy tagger (scripts/benchmark/harness_failure_code_tagger.py)
with (1) a cited-event primary model-vs-harness label, secondary codes retained,
(2) bottom-up residual discovery emitting *declarative* candidate detector rules
(data only; never exec/eval'd), (3) paired fixed vs discovery-assisted coverage
on a discovery / held-out split with adjudication table.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

SCHEMA = "epyc.autofa_residual_tagger.v1"
ROOT = Path(__file__).resolve().parents[2]
JOURNAL = "/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal_1.jsonl"
OPS = ("eq", "regex", "ge", "le")
FEATURES = ("disposition", "infra_reason", "err_sig", "suite", "route", "tools_bucket",
            "latency_bucket", "token_bucket", "scoring_method", "has_error")


def _load_fixed():
    p = ROOT / "scripts" / "benchmark" / "harness_failure_code_tagger.py"
    spec = importlib.util.spec_from_file_location("_fixed_tagger", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_fixed_tagger", mod)
    spec.loader.exec_module(mod)  # trusted in-repo module
    return mod


def err_signature(detail: Any) -> str:
    """Stable error signature: leading text up to first ':'/digits, normalised."""
    if not isinstance(detail, str) or not detail:
        return ""
    s = re.sub(r"\d+", "#", detail.strip().lower())
    s = re.sub(r"\s+", " ", s)
    m = re.match(r"\[failed: ([^:\]]{1,60})", s)
    return (m.group(1) if m else s[:40]).strip()


def _bucket(v: Any, edges: tuple[float, ...], names: tuple[str, ...]) -> str:
    if not isinstance(v, (int, float)):
        return "na"
    for e, n in zip(edges, names):
        if v < e:
            return n
    return names[-1]


def featurize(q: dict[str, Any]) -> dict[str, str]:
    tools = q.get("tools_used")
    tb = "na" if not isinstance(tools, (int, float)) else ("0" if tools == 0 else "1-2" if tools <= 2 else "3+")
    return {
        "disposition": str(q.get("disposition") or "none"),
        "infra_reason": str(q.get("infra_reason") or "none"),
        "err_sig": err_signature(q.get("error_detail")) or "none",
        "suite": str(q.get("suite") or "na"),
        "route": str(q.get("route") or "na"),
        "tools_bucket": tb,
        "latency_bucket": _bucket(q.get("latency_ms"), (20000, 60000, 180000), ("lt20s", "20-60s", "60-180s", "ge180s")),
        "token_bucket": _bucket(q.get("tokens_generated"), (300, 1000, 3000), ("lt300", "300-1k", "1k-3k", "ge3k")),
        "scoring_method": str(q.get("scoring_method") or "na"),
        "has_error": str(bool(q.get("error"))).lower(),
    }


def is_failure(q: dict[str, Any]) -> bool:
    return q.get("correct") is False or bool(q.get("error"))


def fixed_tags(q: dict[str, Any]) -> list[str]:
    f = _load_fixed()
    return f.tag_item(f.normalize_question_result(q)) if is_failure(q) else []


# ---- primary label with cited event ----
def primary_label(q: dict[str, Any], event_index: int, trial_id: str) -> dict[str, Any]:
    if not is_failure(q):
        return {"label": "not_failure"}
    disp, detail = q.get("disposition"), q.get("error_detail")
    cite = {"trial_id": trial_id, "event_index": event_index, "qid": q.get("qid")}
    if disp in ("infra_failed", "scoring_failed") or q.get("error"):
        field = "error_detail" if detail else "disposition"
        sig = err_signature(detail) if detail else str(disp)
        return {"label": "harness", "cited_event": {**cite, "span": field, "error_signature": sig or str(disp)}}
    if q.get("correct") is False:
        return {"label": "model", "cited_event": {**cite, "span": "answer_hash/scoring_method",
                "error_signature": f"wrong_answer:{q.get('scoring_method')}:{q.get('answer_hash')}"}}
    return {"label": "unknown", "cited_event": None}


def tag_event(q: dict[str, Any], event_index: int, trial_id: str) -> dict[str, Any]:
    secondary = fixed_tags(q)  # all multi-label codes retained
    return {"trial_id": trial_id, "event_index": event_index, "qid": q.get("qid"), "failure": is_failure(q),
            "primary": primary_label(q, event_index, trial_id), "secondary_codes": secondary}


# ---- declarative detector rules (data only) ----
def rule_matches(rule: dict[str, Any], feats: dict[str, str]) -> bool:
    for c in rule["conditions"]:
        v = feats.get(c["field"])
        if c["op"] == "eq":
            ok = v == c["value"]
        elif c["op"] == "regex":
            ok = v is not None and re.search(str(c["value"]), v) is not None
        else:
            ok = False
        if not ok:
            return False
    return True


def discover_rules(discovery: list[dict[str, Any]], *, min_support: int = 5, min_precision: float = 0.75,
                   max_conj: int = 2) -> list[dict[str, Any]]:
    """discovery items: {'feats','failure','fixed_codes'}. Mines residual failures."""
    resid = [d for d in discovery if d["failure"] and not d["fixed_codes"]]
    cands: Counter = Counter()
    for d in resid:
        items = [(f, d["feats"][f]) for f in FEATURES if d["feats"][f] not in ("none", "na")]
        for k in range(1, max_conj + 1):
            for combo in combinations(items, k):
                cands[combo] += 1
    rules = []
    for combo, sup in cands.items():
        if sup < min_support:
            continue
        rule = {"conditions": [{"field": f, "op": "eq", "value": v} for f, v in combo]}
        hits = [d for d in discovery if rule_matches(rule, d["feats"])]
        fails = sum(1 for d in hits if d["failure"])
        prec = fails / len(hits) if hits else 0.0
        if prec < min_precision:
            continue
        rules.append({"conditions": rule["conditions"], "residual_support": sup, "discovery_hits": len(hits),
                      "discovery_precision": round(prec, 4)})
    rules.sort(key=lambda r: (-r["residual_support"], -r["discovery_precision"], len(r["conditions"]),
                              json.dumps(r["conditions"], sort_keys=True)))
    out, covered = [], set()  # greedy set cover over residuals
    for i, r in enumerate(rules):
        ids = {j for j, d in enumerate(resid) if rule_matches(r, d["feats"])}
        if not ids - covered:
            continue
        covered |= ids
        r = dict(r, rule_id=f"CAND_{len(out) + 1:02d}", new_residual_covered=0)
        out.append(r)
    return out


def _mk(trials: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    items = []
    for tid in sorted(trials):
        for i, q in enumerate(trials[tid]):
            items.append({"trial_id": tid, "event_index": i, "q": q, "feats": featurize(q),
                          "failure": is_failure(q), "fixed_codes": fixed_tags(q)})
    return items


def _coverage(items: list[dict[str, Any]], rules: list[dict[str, Any]]) -> dict[str, Any]:
    fails = [d for d in items if d["failure"]]
    fx = [d for d in fails if d["fixed_codes"]]
    cand_hit = [d for d in fails if any(rule_matches(r, d["feats"]) for r in rules)]
    da = [d for d in fails if d["fixed_codes"] or d in cand_hit]
    fp = [d for d in items if not d["failure"] and any(rule_matches(r, d["feats"]) for r in rules)]
    succ = sum(1 for d in items if not d["failure"])
    n = len(fails) or 1
    return {"n_items": len(items), "n_failures": len(fails), "n_successes": succ,
            "fixed_only_covered": len(fx), "fixed_only_coverage": round(len(fx) / n, 4),
            "discovery_assisted_covered": len(da), "discovery_assisted_coverage": round(len(da) / n, 4),
            "added_by_candidates": len(da) - len(fx),
            "unknown_after_fixed": len(fails) - len(fx), "unknown_after_discovery": len(fails) - len(da),
            "candidate_false_positives_on_successes": len(fp),
            "candidate_fp_rate_on_successes": round(len(fp) / succ, 4) if succ else None}


def compare(trials: dict[str, list[dict[str, Any]]], discovery_ids: list[str], heldout_ids: list[str],
            *, adjudication_n: int = 20, **kw: Any) -> dict[str, Any]:
    if set(discovery_ids) & set(heldout_ids):
        raise ValueError("discovery and held-out splits overlap")
    disc = _mk({t: trials[t] for t in discovery_ids})
    held = _mk({t: trials[t] for t in heldout_ids})
    rules = discover_rules(disc, **kw)
    for r in rules:
        r["new_residual_covered"] = sum(1 for d in disc if d["failure"] and not d["fixed_codes"] and rule_matches(r, d["feats"]))
    # held-out: retain every failure incl. unknowns/non-hits
    rows, adj = [], []
    for d in held:
        if not d["failure"]:
            continue
        hit = [r["rule_id"] for r in rules if rule_matches(r, d["feats"])]
        t = tag_event(d["q"], d["event_index"], d["trial_id"])
        row = {**{k: t[k] for k in ("trial_id", "event_index", "qid")}, "primary": t["primary"],
               "secondary_codes": t["secondary_codes"], "candidate_rules_hit": hit,
               "status": "fixed" if t["secondary_codes"] else ("candidate_only" if hit else "unknown_nonhit")}
        rows.append(row)
    for row in sorted((r for r in rows if r["status"] == "candidate_only"),
                      key=lambda r: hashlib.sha256(f"{r['trial_id']}:{r['event_index']}".encode()).hexdigest())[:adjudication_n]:
        adj.append({"trial_id": row["trial_id"], "event_index": row["event_index"], "qid": row["qid"],
                    "candidate_rules_hit": row["candidate_rules_hit"], "auto_primary": row["primary"]["label"],
                    "human_primary": None, "human_agrees_candidate": None, "adjudicator": None, "notes": None})
    return {"schema": SCHEMA, "discovery_trials": discovery_ids, "heldout_trials": heldout_ids,
            "candidate_rules": rules,
            "discovery_coverage": _coverage(disc, rules), "heldout_coverage": _coverage(held, rules),
            "heldout_failure_rows": rows,
            "primary_label_counts_heldout": dict(Counter(r["primary"]["label"] for r in rows)),
            "heldout_status_counts": dict(Counter(r["status"] for r in rows)),
            "adjudication_table": adj,
            "adjudication_status": "PENDING_HUMAN: human_* fields intentionally null; no agreement claimed.",
            "safety": "candidate rules are declarative eq-conditions; never executed as code"}


def load_trials(path: str, ids: list[str]) -> tuple[dict[str, list[dict[str, Any]]], str]:
    trials: dict[str, list[dict[str, Any]]] = {}
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            tid = str(d.get("trial_id"))
            if tid in ids and tid not in trials:
                qr = (d.get("eval_details") or {}).get("question_results") or []
                trials[tid] = qr
                h.update(tid.encode() + json.dumps(qr, sort_keys=True).encode())
    missing = [t for t in ids if t not in trials]
    if missing:
        raise SystemExit(f"missing trials: {missing}")
    return trials, h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", default=JOURNAL)
    ap.add_argument("--discovery", nargs="+", default=["1662", "1665"])
    ap.add_argument("--heldout", nargs="+", default=["1681"])
    ap.add_argument("--out", default=str(ROOT / "docs/reports/autofa-residual-tagger-20261218.json"))
    a = ap.parse_args(argv)
    trials, digest = load_trials(a.journal, a.discovery + a.heldout)
    rep = compare(trials, a.discovery, a.heldout)
    rep.update({"source_journal": a.journal, "frozen_trace_sha256": digest, "date": "2026-12-18",
                "inference": "none (offline, read-only)"})
    Path(a.out).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
