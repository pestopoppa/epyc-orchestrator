#!/usr/bin/env python3
"""Wave DK paired routing-effort counterfactual analyzer (offline, read-only).

Inputs are AutoPilot telemetry only: journal entries (``eval_details.question_results``)
or checkpoint JSONL files of ``question_result`` rows.  No prompts/answers are read
or emitted; only ids, pass flags, latencies, routes and suite/tier labels.

Source spec for each tier flag: ``<trial_id>`` | ``<journal.jsonl>:<trial_id>`` | ``<rows.jsonl>``.
Several comma-separated specs are concatenated.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_JOURNAL = Path("/mnt/raid0/llm/epyc-orchestrator/orchestration/autopilot_journal_1.jsonl")
# cheapest -> most expensive
ROLE_COST_ORDER = ["worker_fast", "frontdoor", "coder_escalation", "architect_general", "architect_critic"]
_ALIASES = {"architect": "architect_general", "worker": "worker_fast", "worker_general": "worker_fast",
            "coder": "coder_escalation"}
UNKNOWN_RANK = 50
TIER_FLAGS = ["quality", "balanced", "fast", "solo_frontdoor", "solo_fast"]
_SAFE_KEYS = ("question_id", "qid")


def canon_role(route: Any) -> str:
    r = str(route or "unknown").strip().lower()
    return _ALIASES.get(r, r)


def role_rank(role: str) -> int:
    return ROLE_COST_ORDER.index(role) if role in ROLE_COST_ORDER else UNKNOWN_RANK


def is_architect(role: str) -> bool:
    return role.startswith("architect")


TAUS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.65, 0.80]
P_ARCH_KEYS = ("p_architect_consult", "p_architect", "p_arch", "dm_p_architect", "architect_prob")
PROB_DICT_KEYS = ("dm_probs", "dm_prob", "route_probs", "routing_probs")


def extract_p_arch(r: dict, field: str | None = None) -> float | None:
    """Architect-consult probability from a record (top level or details); None if absent."""
    for src in (r, r.get("details") or {}):
        if field and isinstance(src.get(field), (int, float)):
            return float(src[field])
        for k in P_ARCH_KEYS:
            if isinstance(src.get(k), (int, float)):
                return float(src[k])
        for k in PROB_DICT_KEYS:
            d = src.get(k)
            if isinstance(d, dict):
                v = [float(x) for n, x in d.items() if str(n).startswith("architect") and isinstance(x, (int, float))]
                if v:
                    return sum(v)
    return None


def _norm_record(r: dict) -> dict | None:
    qid = r.get("question_id") or r.get("qid")
    if not qid:
        return None
    if "latency_ms" in r and r["latency_ms"] is not None:
        el = float(r["latency_ms"]) / 1000.0
    else:
        el = float(r.get("elapsed_s") or 0.0)
    err = bool(r.get("error") or r.get("infra_error") or r.get("infra_failure")
               or str(r.get("status", "")).lower() in ("error", "infra_error", "timeout"))
    passed = r.get("correct", r.get("passed"))
    return {"question_id": str(qid), "suite": r.get("suite") or r.get("tier") or "unknown",
            "passed": bool(passed) and not err, "error": err, "elapsed_s": el,
            "role": canon_role(r.get("route") or r.get("role")),
            "tokens": float(r.get("tokens_generated") or 0),
            "p_arch": extract_p_arch(r)}


def _load_trial(journal: Path, tid: int) -> tuple[list[dict], dict]:
    with journal.open() as fh:
        for line in fh:
            if f'"trial_id": {tid}' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("trial_id") == tid:
                e = d.get("eval_details") or {}
                meta = {"trial_id": tid, "eval_wall_s": e.get("eval_wall_s"),
                        "concurrency": e.get("eval_concurrency")}
                return list(e.get("question_results") or []), meta
    return [], {"trial_id": tid, "missing": True}


def load_source(spec: str, journal: Path = DEFAULT_JOURNAL) -> tuple[list[dict], dict]:
    """Return (normalized records, meta). Missing sources yield ([], {missing})."""
    recs: list[dict] = []
    metas: list[dict] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        raw: list[dict] = []
        try:
            if part.isdigit():
                raw, m = _load_trial(journal, int(part))
            elif ":" in part and part.rsplit(":", 1)[1].isdigit():
                p, t = part.rsplit(":", 1)
                raw, m = _load_trial(Path(p), int(t))
            else:
                m = {"path": part}
                with Path(part).open() as fh:
                    for line in fh:
                        try:
                            d = json.loads(line)
                        except ValueError:
                            continue
                        if d.get("row_type", "question_result") == "question_result":
                            raw.append({**d, **(d.get("result") or {})} if "result" in d else d)
        except OSError:
            m = {"path": part, "missing": True}
        metas.append(m)
        recs.extend(n for n in (_norm_record(r) for r in raw) if n)
    meta = {"parts": metas, "missing": not recs}
    wall = [m.get("eval_wall_s") for m in metas if m.get("eval_wall_s")]
    meta["eval_wall_s"] = sum(wall) if wall else None
    return recs, meta


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p (binomial, p=0.5) over discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def tier_metrics(recs: list[dict], wall_s: float | None = None) -> dict:
    n = len(recs)
    solved = sum(r["passed"] for r in recs)
    errs = sum(r["error"] for r in recs)
    ne = n - errs
    sum_s = sum(r["elapsed_s"] for r in recs)
    wall = wall_s if wall_s else sum_s
    toks = sum(r["tokens"] for r in recs)
    return {"n": n, "solved": solved, "errors": errs,
            "accuracy": solved / n if n else 0.0,
            "non_error_accuracy": solved / ne if ne else 0.0,
            "reliability": ne / n if n else 0.0,
            "wall_s": wall, "sum_elapsed_s": sum_s,
            "task_rate_qph": n / wall * 3600 if wall else 0.0,
            "goodput_qph": solved / wall * 3600 if wall else 0.0,
            "tok_per_s": toks / sum_s if toks and sum_s else None}


def route_breakdown(recs: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in recs:
        o = out.setdefault(r["role"], {"calls": 0, "passes": 0, "total_s": 0.0})
        o["calls"] += 1
        o["passes"] += r["passed"]
        o["total_s"] += r["elapsed_s"]
    for o in out.values():
        o["accuracy"] = o["passes"] / o["calls"] if o["calls"] else 0.0
    tot = sum(o["total_s"] for o in out.values())
    arch = [o for k, o in out.items() if is_architect(k)]
    calls = sum(o["calls"] for o in arch)
    passes = sum(o["passes"] for o in arch)
    s = sum(o["total_s"] for o in arch)
    esc = {"calls": calls, "passes": passes, "precision": passes / calls if calls else None,
           "latency_share": s / tot if tot else 0.0}
    return {"by_role": out, "architect_escalation": esc}


def pairwise(a: dict[str, dict], b: dict[str, dict]) -> dict:
    ids = sorted(set(a) & set(b))
    gains = sum(1 for i in ids if b[i]["passed"] and not a[i]["passed"])
    losses = sum(1 for i in ids if a[i]["passed"] and not b[i]["passed"])
    ties = len(ids) - gains - losses
    return {"n_paired": len(ids), "gains": gains, "losses": losses, "ties": ties,
            "mcnemar_p": mcnemar_exact(gains, losses)}


def _by_id(recs: list[dict]) -> dict[str, dict]:
    d: dict[str, dict] = {}
    for r in recs:
        d.setdefault(r["question_id"], r)
    return d


def build_labels(tiers: dict[str, dict[str, dict]], ids: list[str]) -> list[dict]:
    labels = []
    for qid in ids:
        recs = {t: m[qid] for t, m in tiers.items() if qid in m}
        passing = {t: r for t, r in recs.items() if r["passed"]}
        roles = sorted({r["role"] for r in passing.values()}, key=role_rank)
        min_role = roles[0] if roles else None
        lat: dict[str, float] = {}
        for r in recs.values():
            lat[r["role"]] = min(lat.get(r["role"], r["elapsed_s"]), r["elapsed_s"])
        labels.append({"question_id": qid, "tier": next(iter(recs.values()))["suite"],
                       "min_cost_role": min_role, "passing_roles": roles,
                       "effort_outcomes": {t: {"passed": r["passed"], "role": r["role"]} for t, r in recs.items()},
                       "latency_by_role": lat})
    return labels


def oracle_summary(labels: list[dict], tiers: dict[str, dict[str, dict]], ref: str | None) -> dict:
    dist: dict[str, int] = {}
    for lb in labels:
        k = lb["min_cost_role"] or "unsolved"
        dist[k] = dist.get(k, 0) + 1
    solved = sum(v for k, v in dist.items() if k != "unsolved")
    ref_map = tiers.get(ref or "", {})
    ref_s = oracle_s = 0.0
    for lb in labels:
        q = lb["question_id"]
        cand = [m[q] for m in tiers.values() if q in m]
        if q in ref_map:
            ref_s += ref_map[q]["elapsed_s"]
        else:
            continue
        ok = [r for r in cand if r["passed"] and (r["role"] == lb["min_cost_role"])]
        oracle_s += min((r["elapsed_s"] for r in ok), default=ref_map[q]["elapsed_s"])
    return {"n": len(labels), "oracle_solved": solved, "distribution": dist, "reference_tier": ref,
            "reference_sum_s": ref_s, "oracle_sum_s": oracle_s,
            "speedup_ceiling": ref_s / oracle_s if oracle_s else None,
            "oracle_goodput_ceiling_qph": solved / oracle_s * 3600 if oracle_s else None}


def analyze(specs: dict[str, str], journal: Path = DEFAULT_JOURNAL) -> tuple[dict, list[dict]]:
    loaded = {t: load_source(s, journal) for t, s in specs.items()}
    tiers = {t: _by_id(r) for t, (r, _m) in loaded.items() if r}
    missing = sorted(t for t, (r, _m) in loaded.items() if not r)
    shared = sorted(set.intersection(*(set(m) for m in tiers.values()))) if tiers else []
    res: dict[str, Any] = {"missing_tiers": missing, "n_overlap": len(shared), "tiers": {}, "pairwise": {}}
    for t, (recs, meta) in loaded.items():
        if not recs:
            continue
        sub = [tiers[t][i] for i in shared]
        res["tiers"][t] = {"full": tier_metrics(recs, meta.get("eval_wall_s")),
                           "paired": tier_metrics(sub), "routes": route_breakdown(recs)}
    names = list(tiers)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res["pairwise"][f"{a}->{b}"] = pairwise(tiers[a], tiers[b])
    labels = build_labels(tiers, shared)
    ref = "quality" if "quality" in tiers else (names[0] if names else None)
    res["oracle"] = oracle_summary(labels, tiers, ref)
    return res, labels


def tau_sweep(hi: dict[str, dict], lo: dict[str, dict], taus: list[float] | None = None,
              hi_wall: float | None = None, lo_wall: float | None = None) -> dict:
    """Counterfactual: p_arch >= tau -> hi (quality) arm record, else lo (balanced/fast) arm record."""
    ids = sorted(set(hi) & set(lo))
    score = {}
    for i in ids:
        v = hi[i].get("p_arch")
        score[i] = v if v is not None else lo[i].get("p_arch")
    scored = [i for i in ids if score[i] is not None]
    out: dict[str, Any] = {"n_paired": len(ids), "n_scored": len(scored), "rows": [], "best": None}
    if not scored:
        return out
    # concurrency factor = sum(latencies)/actual wall, pooled over both arms
    walls = (hi_wall or 0) + (lo_wall or 0)
    full_sum = sum(r["elapsed_s"] for r in hi.values()) + sum(r["elapsed_s"] for r in lo.values())
    conc = full_sum / walls if walls else 1.0
    n = len(scored)

    def arm(recs: list[dict]) -> dict:
        solved = sum(r["passed"] for r in recs)
        t = sum(r["elapsed_s"] for r in recs)
        wall = t / conc
        arch = [r for r in recs if is_architect(r["role"])]
        return {"solved": solved, "q_score": solved / n, "sum_s": t, "est_wall_s": wall,
                "arch_calls": len(arch), "arch_time_s": sum(r["elapsed_s"] for r in arch),
                "task_rate_qph": n / wall * 3600 if wall else 0.0,
                "goodput_qph": solved / wall * 3600 if wall else 0.0}
    ref_h, ref_l = arm([hi[i] for i in scored]), arm([lo[i] for i in scored])
    out.update(concurrency=conc, quality=ref_h, low=ref_l)
    for tau in (taus or TAUS):
        m = arm([hi[i] if score[i] >= tau else lo[i] for i in scored])
        m.update(tau=tau, n_hi=sum(score[i] >= tau for i in scored),
                 d_solved_vs_quality=m["solved"] - ref_h["solved"], d_solved_vs_low=m["solved"] - ref_l["solved"],
                 d_wall_vs_quality=m["est_wall_s"] - ref_h["est_wall_s"], d_wall_vs_low=m["est_wall_s"] - ref_l["est_wall_s"],
                 d_goodput_vs_quality=m["goodput_qph"] - ref_h["goodput_qph"],
                 d_goodput_vs_low=m["goodput_qph"] - ref_l["goodput_qph"])
        out["rows"].append(m)
    out["best"] = max(out["rows"], key=lambda m: (m["goodput_qph"], m["solved"], -m["tau"]))["tau"]
    return out


def transitions(hi: dict[str, dict], lo: dict[str, dict]) -> dict:
    """Exact route-transition counterfactuals (hi-arm role -> lo-arm role), grouped dynamically by suite."""
    agg: dict[str, dict] = {}
    for i in set(hi) & set(lo):
        h, w = hi[i], lo[i]
        k = f"{h['role']}->{w['role']}"
        for key in (k, f"{k}|{h['suite']}"):
            a = agg.setdefault(key, {"n": 0, "gains": 0, "losses": 0, "lat_saved_s": 0.0})
            a["n"] += 1
            a["gains"] += int(w["passed"] and not h["passed"])
            a["losses"] += int(h["passed"] and not w["passed"])
            a["lat_saved_s"] += h["elapsed_s"] - w["elapsed_s"]
    return agg


def sweep_markdown(name: str, sw: dict, trans: dict, by_group: bool = False) -> str:
    if not sw["n_scored"]:
        L = [f"### {name}: no per-question p_arch in records (n_paired={sw['n_paired']}); route transitions:",
             "| transition | n | gains(lo) | losses(lo) | latency saved s |", "|---|---|---|---|---|"]
        for k, a in sorted(trans.items(), key=lambda kv: -kv[1]["n"]):
            if by_group or "|" not in k:
                L.append(f"| {k} | {a['n']} | {a['gains']} | {a['losses']} | {a['lat_saved_s']:.0f} |")
        return "\n".join(L)
    L = [f"### {name}: n={sw['n_scored']} conc={sw['concurrency']:.2f} best tau={sw['best']}",
         "| tau | n_hi | solved | q | arch calls | arch s | wall_s | q/h | goodput | dSolved vs Q/low | dGoodput vs Q/low |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sw["rows"]:
        L.append(f"| {m['tau']:.2f} | {m['n_hi']} | {m['solved']} | {m['q_score']:.3f} | {m['arch_calls']} | "
                 f"{m['arch_time_s']:.0f} | {m['est_wall_s']:.0f} | {m['task_rate_qph']:.1f} | {m['goodput_qph']:.1f} | "
                 f"{m['d_solved_vs_quality']:+d}/{m['d_solved_vs_low']:+d} | "
                 f"{m['d_goodput_vs_quality']:+.1f}/{m['d_goodput_vs_low']:+.1f} |")
    return "\n".join(L)


def to_markdown(res: dict) -> str:
    L = ["| tier | n | solved | acc | non-err acc | reliab | wall_s | q/h | goodput | tok/s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, d in res["tiers"].items():
        m = d["full"]
        tps = f"{m['tok_per_s']:.1f}" if m["tok_per_s"] else "-"
        L.append(f"| {t} | {m['n']} | {m['solved']} | {m['accuracy']:.3f} | {m['non_error_accuracy']:.3f} | "
                 f"{m['reliability']:.3f} | {m['wall_s']:.0f} | {m['task_rate_qph']:.1f} | {m['goodput_qph']:.1f} | {tps} |")
    L += ["", "| pair | n | +gains | -losses | ties | McNemar p |", "|---|---|---|---|---|---|"]
    for k, p in res["pairwise"].items():
        L.append(f"| {k} | {p['n_paired']} | {p['gains']} | {p['losses']} | {p['ties']} | {p['mcnemar_p']:.4f} |")
    L += ["", "| tier | escalation calls | precision | latency share |", "|---|---|---|---|"]
    for t, d in res["tiers"].items():
        e = d["routes"]["architect_escalation"]
        pr = "-" if e["precision"] is None else f"{e['precision']:.3f}"
        L.append(f"| {t} | {e['calls']} | {pr} | {e['latency_share']:.3f} |")
    o = res["oracle"]
    sp = o["speedup_ceiling"]
    L += ["", f"Overlap n={res['n_overlap']}; oracle min-cost distribution: {o['distribution']}; "
              f"oracle solved {o['oracle_solved']}; speedup ceiling vs {o['reference_tier']}: "
              f"{'-' if sp is None else f'{sp:.2f}x'}"]
    if res["missing_tiers"]:
        L.append(f"Missing tiers (skipped): {res['missing_tiers']}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for t in TIER_FLAGS:
        ap.add_argument(f"--{t.replace('_', '-')}")
    ap.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    ap.add_argument("--emit-dm-v3-labels", type=Path)
    ap.add_argument("--tau-sweep", action="store_true", help="p_arch threshold sweep: quality vs balanced/fast")
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)
    specs = {t: getattr(a, t) for t in TIER_FLAGS if getattr(a, t)}
    if not specs:
        ap.error("at least one tier source required")
    res, labels = analyze(specs, a.journal)
    print(to_markdown(res))
    if a.tau_sweep:
        if "quality" not in specs:
            ap.error("--tau-sweep needs --quality")
        hi_r, hi_m = load_source(specs["quality"], a.journal)
        for lo_t in ("balanced", "fast"):
            if lo_t not in specs:
                continue
            lo_r, lo_m = load_source(specs[lo_t], a.journal)
            hi_d, lo_d = _by_id(hi_r), _by_id(lo_r)
            sw = tau_sweep(hi_d, lo_d, None, hi_m.get("eval_wall_s"), lo_m.get("eval_wall_s"))
            tr = transitions(hi_d, lo_d)
            print("\n" + sweep_markdown(f"quality vs {lo_t}", sw, tr, by_group=True))
            res.setdefault("tau_sweep", {})[lo_t] = {"sweep": sw, "transitions": tr}
    if a.out_json:
        a.out_json.write_text(json.dumps(res, indent=2, default=str))
    if a.emit_dm_v3_labels:
        with a.emit_dm_v3_labels.open("w") as fh:
            for lb in labels:
                fh.write(json.dumps(lb) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
