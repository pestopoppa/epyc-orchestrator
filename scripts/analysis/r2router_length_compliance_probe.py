#!/usr/bin/env python3
"""R2-Router length-compliance + quality probe (RTG-R2ROUTER-LENGTH-COMPLIANCE-AND-PCHIP-1).

Stdlib-only. Measures whether live roles obey an explicit output-token budget
(compliant iff actual <= 1.1 * budget) and emits a heatmap receipt gating the
6-anchor PCHIP routing extension. ``--dry-run`` makes ZERO network calls.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = (50, 100, 200, 500, 1000)
PCHIP_ANCHORS = (50, 100, 200, 500, 1000, 2000)
COMPLIANCE_SLACK = 1.1
MIN_COMPLIANCE = 0.75
MIN_PASSING_ROLES = 2


@dataclass(frozen=True)
class RoleSpec:
    name: str
    url: str
    tier: str
    concurrency: int
    efforts: tuple[str, ...]
    decode_tps: float = 200.0


DEFAULT_ROLES: dict[str, RoleSpec] = {
    "worker_fast": RoleSpec("worker_fast", "http://127.0.0.1:8102/v1/chat/completions", "gpu1", 8, ("off",), 436.0),
    "frontdoor": RoleSpec("frontdoor", "http://127.0.0.1:8070/v1/chat/completions", "gpu0", 4, ("off", "low", "medium"), 280.0),
    "coder_escalation": RoleSpec("coder_escalation", "http://127.0.0.1:8083/v1/chat/completions", "gpu1", 4, ("off", "low", "medium"), 194.6),
    "architect_general": RoleSpec("architect_general", "http://127.0.0.1:8074/v1/chat/completions", "cpu", 4, ("off", "low"), 15.4),
}


@dataclass(frozen=True)
class ProbePrompt:
    pid: str
    text: str
    expected: str | None = None
    budget: int = 0


@dataclass
class CellResult:
    role: str
    budget: int
    effort: str
    pid: str
    actual_tokens: float
    quality: float
    latency_ms: float
    compliant: bool
    error: str | None = None


def chat_template_kwargs(effort: str) -> dict[str, Any]:
    """Qwen3.6+ invariant (mirrors src/routing/reasoning_action.py)."""
    if effort in ("off", "none"):
        return {"enable_thinking": False}
    return {"enable_thinking": True, "reasoning_effort": effort}


def load_certified_efforts(path: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Certified efforts per role; {} when the ledger is empty/unparseable."""
    p = path or REPO / "orchestration" / "reasoning_effort_certifications.yaml"
    try:
        import yaml  # optional; stdlib-only fallback below
        data = yaml.safe_load(p.read_text()) or {}
        certs = data.get("role_certifications") or {}
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for role, info in (certs.items() if isinstance(certs, dict) else []):
        eff = info.get("efforts") or info.get("certified_efforts") if isinstance(info, dict) else None
        if eff:
            out[role] = tuple(str(e) for e in (eff.keys() if isinstance(eff, dict) else eff))
    return out


def compliant(actual_tokens: float, budget: int) -> bool:
    return actual_tokens <= COMPLIANCE_SLACK * budget


def estimate_tokens(text: str) -> float:
    return len(text.split()) * 1.33


def budget_instruction(budget: int) -> str:
    return f"Use at most {budget} tokens for your entire response."


def build_payload(role: str, prompt: str, budget: int, effort: str) -> dict[str, Any]:
    return {
        "model": role,
        "messages": [
            {"role": "system", "content": budget_instruction(budget)},
            {"role": "user", "content": f"{prompt}\n\n{budget_instruction(budget)}"},
        ],
        "max_tokens": min(int(budget * 1.5), 1500),
        "temperature": 0.0,
        "chat_template_kwargs": chat_template_kwargs(effort),
    }


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.\-]", "", s.lower())).strip()


def score_ground_truth(response: str, expected: str) -> float:
    e, r = _norm(expected), _norm(response)
    if not e:
        return 0.0
    if e == r or (len(e) <= 80 and re.search(rf"(?<!\w){re.escape(e)}(?!\w)", r)):
        return 1.0
    try:
        ev = float(e)
        return 1.0 if any(abs(float(n) - ev) < 1e-6 for n in re.findall(r"-?\d+(?:\.\d+)?", r)) else 0.0
    except ValueError:
        return 0.0


SYNTH_TOPICS = ["networking", "databases", "compilers", "statistics", "history", "biology", "physics", "cooking"]


def synthetic_prompts(n: int, rng: random.Random) -> list[ProbePrompt]:
    out = []
    for i in range(n):
        if i % 2 == 0:
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            out.append(ProbePrompt(f"syn_{i}", f"What is {a} + {b}? Explain briefly.", str(a + b)))
        else:
            out.append(ProbePrompt(f"syn_{i}", f"Explain a key concept in {SYNTH_TOPICS[i % len(SYNTH_TOPICS)]}."))
    return out


DEFAULT_MAIN_REPO = Path("/mnt/raid0/llm/epyc-orchestrator")


def load_probe_prompts(
    n_prompts: int = 200, seed: int = 42, budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    core_path: Path | None = None, wal_glob: str | None = None, allow_synthetic: bool = True,
) -> list[ProbePrompt]:
    rng = random.Random(seed)
    pool: list[ProbePrompt] = []
    seen_texts: set[str] = set()
    cp_candidates = [core_path] if core_path is not None else [
        REPO / "benchmarks" / "prompts" / "core_v2.jsonl",
        DEFAULT_MAIN_REPO / "benchmarks" / "prompts" / "core_v2.jsonl",
    ]
    for cp in cp_candidates:
        if cp is None or not cp.is_file():
            continue
        try:
            for line in cp.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                if d.get("__core_metadata__") or d.get("image_path") or not d.get("prompt"):
                    continue
                txt = str(d["prompt"])[:4000].strip()
                if not txt or txt in seen_texts:
                    continue
                seen_texts.add(txt)
                exp = d.get("expected")
                exp = str(exp) if exp is not None and len(str(exp)) <= 80 else None
                pool.append(ProbePrompt(str(d.get("id", len(pool))), txt, exp))
            if pool:
                break
        except Exception:  # noqa: BLE001
            pass
    wal_patterns = [wal_glob] if wal_glob is not None else [
        str(REPO / "logs" / "progress" / "*.jsonl"),
        str(DEFAULT_MAIN_REPO / "logs" / "progress" / "*.jsonl"),
    ]
    wal_cap = max(n_prompts * 4, 400)
    for pat in wal_patterns:
        files = sorted(glob.glob(pat), reverse=True)
        if not files:
            continue
        for f in files:
            if len(pool) >= wal_cap:
                break
            try:
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        if "task_started" not in line:
                            continue
                        d = json.loads(line)
                        if d.get("event_type", d.get("event")) != "task_started":
                            continue
                        obj = d.get("objective") or (d.get("data") or {}).get("objective")
                        txt = str(obj)[:2000].strip() if obj else ""
                        if len(txt) < 12 or txt in seen_texts:
                            continue
                        seen_texts.add(txt)
                        pool.append(ProbePrompt(f"wal_{len(pool)}", txt))
                        if len(pool) >= wal_cap:
                            break
            except Exception:  # noqa: BLE001
                continue
        if len(pool) >= n_prompts:
            break
    if len(pool) < n_prompts:
        if not allow_synthetic and not pool:
            raise RuntimeError("no prompts available")
        pool += synthetic_prompts(n_prompts - len(pool), rng)
    rng.shuffle(pool)
    pool = pool[:n_prompts]
    return [ProbePrompt(p.pid, p.text, p.expected, budgets[i % len(budgets)]) for i, p in enumerate(pool)]


def p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def summarize(results: list[CellResult]) -> dict[str, Any]:
    cells: dict[tuple, list[CellResult]] = defaultdict(list)
    roles: dict[str, list[CellResult]] = defaultdict(list)
    for r in results:
        cells[(r.role, r.budget, r.effort)].append(r)
        roles[r.role].append(r)
    cell_rows = []
    for (role, b, eff), rs in sorted(cells.items()):
        n = len(rs)
        cell_rows.append({
            "role": role, "budget": b, "effort": eff, "n": n,
            "compliant_count": sum(r.compliant for r in rs),
            "compliance_rate": sum(r.compliant for r in rs) / n,
            "mean_actual_tokens": sum(r.actual_tokens for r in rs) / n,
            "p95_actual_tokens": p95([r.actual_tokens for r in rs]),
            "mean_ratio": sum(r.actual_tokens / b for r in rs) / n,
            "mean_quality": sum(r.quality for r in rs) / n,
            "mean_latency_ms": sum(r.latency_ms for r in rs) / n,
        })
    role_rows = {}
    for role, rs in roles.items():
        rate = sum(r.compliant for r in rs) / len(rs)
        role_rows[role] = {"n": len(rs), "compliance_rate": rate, "passes_compliance_gate": rate >= MIN_COMPLIANCE}
    return {"cells": cell_rows, "roles": role_rows}


def evaluate_empirical_gate(
    role_summaries: dict[str, dict[str, Any]], min_compliance: float = MIN_COMPLIANCE,
    min_passing_roles: int = MIN_PASSING_ROLES,
) -> dict[str, Any]:
    passing = sorted(r for r, s in role_summaries.items() if s["compliance_rate"] >= min_compliance)
    ok = len(passing) >= min_passing_roles
    return {
        "verdict": "PASS_PCHIP_ELIGIBLE" if ok else "HALT_NON_COMPLIANT",
        "pchip_recommended": ok, "passing_roles": passing, "min_compliance": min_compliance,
        "min_passing_roles": min_passing_roles,
    }


def pchip_curves(cells: list[dict[str, Any]], passing_roles: list[str]) -> dict[str, Any]:
    """6-anchor curves per passing role (anchor 2000 extrapolated conservatively from 1000)."""
    out = {}
    for role in passing_roles:
        by_b: dict[int, list[float]] = defaultdict(list)
        for c in cells:
            if c["role"] == role:
                by_b[c["budget"]].append(c["mean_quality"])
        pts = {b: sum(v) / len(v) for b, v in by_b.items()}
        if not pts:
            continue
        pts[2000] = pts[max(pts)] if 2000 not in pts else pts[2000]
        bs = sorted(pts)
        out[role] = {"budgets": bs, "qualities": [min(1.0, max(0.0, pts[b])) for b in bs]}
    return out


def build_receipt(results: list[CellResult], meta: dict[str, Any]) -> dict[str, Any]:
    summ = summarize(results)
    gate = evaluate_empirical_gate(summ["roles"])
    receipt = {"schema": "r2router_length_compliance_v1", "meta": meta, "heatmap": summ["cells"],
               "role_summaries": summ["roles"], "gate": gate,
               "verdict": gate["verdict"], "pchip_recommended": gate["pchip_recommended"]}
    receipt["pchip_curves"] = pchip_curves(summ["cells"], gate["passing_roles"]) if gate["pchip_recommended"] else {}
    return receipt


Responder = Callable[[RoleSpec, str, int, str, str], tuple[str, float | None]]


def http_responder(spec: RoleSpec, prompt: str, budget: int, effort: str, role: str, timeout: float = 180.0):
    body = json.dumps(build_payload(spec.name, prompt, budget, effort)).encode()
    req = urllib.request.Request(spec.url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        d = json.load(resp)
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    text = content if content.strip() else reasoning
    toks = (d.get("usage") or {}).get("completion_tokens")
    if toks is None:
        toks = estimate_tokens(f"{reasoning}\n{content}".strip())
    return text, float(toks)


def mock_responder(spec: RoleSpec, prompt: str, budget: int, effort: str, role: str = ""):
    """Deterministic: worker_fast/frontdoor obey, coder partially, architect overruns."""
    h = sum(map(ord, spec.name + prompt)) % 100
    over = {"worker_fast": 0.0, "frontdoor": 0.05, "coder_escalation": 0.3, "architect_general": 0.9}.get(spec.name, 0.5)
    factor = 1.5 if h / 100 < over else 0.8
    n = int(budget * factor)
    return ("answer " * max(1, n // 2)).strip(), float(n)


def probe(
    roles: dict[str, RoleSpec], prompts: list[ProbePrompt], responder: Responder,
    cpu_max_prompts: int = 50, judge_fn: Callable[[str, str], float] | None = None,
    stratify_efforts: bool = True,
) -> list[CellResult]:
    jobs = []
    for spec in roles.values():
        ps = prompts[:cpu_max_prompts] if spec.tier == "cpu" else prompts
        effs = spec.efforts or ("off",)
        if stratify_efforts:
            for idx, p in enumerate(ps):
                jobs.append((spec, p, effs[idx % len(effs)]))
        else:
            for p in ps:
                for eff in effs:
                    jobs.append((spec, p, eff))

    def run(job):
        spec, p, eff = job
        t0 = time.perf_counter()
        try:
            text, toks = responder(spec, p.text, p.budget, eff, spec.name)
            err = None
        except Exception as e:  # noqa: BLE001
            return CellResult(spec.name, p.budget, eff, p.pid, float(p.budget) * 10, 0.0, 0.0, False, str(e)[:200])
        lat = (time.perf_counter() - t0) * 1000.0
        actual = toks if toks is not None else estimate_tokens(text)
        if p.expected is not None:
            q = score_ground_truth(text, p.expected)
        elif judge_fn is not None:
            q = float(judge_fn(p.text, text))
        else:
            q = 0.0
        return CellResult(spec.name, p.budget, eff, p.pid, actual, q, lat, compliant(actual, p.budget), err)

    out: list[CellResult] = []
    by_role: dict[str, list] = defaultdict(list)
    for j in jobs:
        by_role[j[0].name].append(j)
    pools = [(ThreadPoolExecutor(max_workers=roles[n].concurrency), js) for n, js in by_role.items()]
    futs = [(pool, [pool.submit(run, j) for j in js]) for pool, js in pools]
    for pool, fs in futs:
        out.extend(f.result() for f in fs)
        pool.shutdown()
    return out


def make_http_judge(url: str) -> Callable[[str, str], float]:
    def judge(question: str, answer: str) -> float:
        body = json.dumps({"model": "judge", "temperature": 0.0, "max_tokens": 60,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "messages": [{"role": "user", "content":
                                         f'Rate answer quality 0-1. Reply JSON {{"score": x}}.\nQ: {question[:1500]}\nA: {answer[:1500]}'}]}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
            txt = json.load(r)["choices"][0]["message"]["content"]
        m = re.search(r'"score"\s*:\s*([0-9.]+)', txt)
        return min(1.0, max(0.0, float(m.group(1)))) if m else 0.0
    return judge


def estimate_wall_s(
    roles: dict[str, RoleSpec], n_prompts: int, cpu_max: int,
    stratify_efforts: bool = True, mean_tokens: float = 280.0,
) -> float:
    """Physics-based wall-time estimate (seconds) from v14.2.3 role decode_tps + concurrency."""
    per = []
    for r in roles.values():
        n_base = min(n_prompts, cpu_max) if r.tier == "cpu" else n_prompts
        n_calls = n_base if stratify_efforts else n_base * len(r.efforts)
        # Effective aggregate throughput scales sub-linearly (~0.75x) under concurrent slots.
        agg_tps = max(1.0, r.decode_tps * max(1.0, r.concurrency * 0.75))
        per.append((n_calls * mean_tokens) / agg_tps + n_calls * 0.15 / r.concurrency)
    return max(per) if per else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-prompts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu-max-prompts", type=int, default=50)
    ap.add_argument("--cartesian-efforts", action="store_true",
                    help="Run full (prompt x effort) Cartesian product instead of stratified efforts.")
    ap.add_argument("--core-path", type=Path, default=None)
    ap.add_argument("--wal-glob", default=None)
    ap.add_argument("--roles", default=",".join(DEFAULT_ROLES))
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--output", default="r2router_compliance_receipt.json")
    a = ap.parse_args(argv)
    stratify = not a.cartesian_efforts
    roles = {r: DEFAULT_ROLES[r] for r in a.roles.split(",") if r in DEFAULT_ROLES}
    certs = load_certified_efforts()
    for r, effs in certs.items():
        if r in roles:
            roles[r] = RoleSpec(r, roles[r].url, roles[r].tier, roles[r].concurrency, effs, roles[r].decode_tps)
    prompts = load_probe_prompts(a.n_prompts, a.seed, core_path=a.core_path, wal_glob=a.wal_glob)
    est = estimate_wall_s(roles, a.n_prompts, a.cpu_max_prompts, stratify_efforts=stratify)
    n_gt = sum(1 for p in prompts if p.expected is not None)
    n_wal = sum(1 for p in prompts if p.pid.startswith("wal_"))
    print(f"loaded {len(prompts)} prompts (ground_truth={n_gt}, wal={n_wal}); estimated live wall time: ~{est/60:.1f} min")
    judge = make_http_judge(a.judge_url) if (a.judge_url and not a.dry_run) else None
    responder: Responder = mock_responder if a.dry_run else http_responder  # type: ignore[assignment]
    results = probe(roles, prompts, responder, a.cpu_max_prompts, judge, stratify_efforts=stratify)
    receipt = build_receipt(results, {"dry_run": a.dry_run, "n_prompts": len(prompts), "seed": a.seed,
                                      "ground_truth_prompts": n_gt, "wal_prompts": n_wal,
                                      "stratify_efforts": stratify, "cpu_max_prompts": a.cpu_max_prompts,
                                      "budgets": list(DEFAULT_BUDGETS), "estimated_wall_s": round(est, 1),
                                      "certified_efforts": {k: list(v) for k, v in certs.items()}})
    Path(a.output).write_text(json.dumps(receipt, indent=2))
    print(f"verdict={receipt['verdict']} pchip_recommended={receipt['pchip_recommended']} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
