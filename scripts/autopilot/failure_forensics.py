"""Failure Forensics Radar (Wave Q.3): deterministic, stdlib-only, zero LLM calls.

Digests ``eval_details.question_results`` (+ ``eval_details.details`` telemetry)
of the most recent journal rows into per-role accuracy, harness-pathology
counts, weakest suites and ranked actionable hints for the planner prompt.

CLI: python scripts/autopilot/failure_forensics.py --journal PATH --window 10
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

DEFAULT_TOKEN_CAP = 8192
LONG_CONTEXT_SUITES = frozenset(
    {"long_context", "leval", "zeroscrolls", "needle_parameterized", "tulving_episodic"}
)
DELEGATION_ROLE = "proactive_delegation"


def _as_dict(row: Any) -> dict:
    if isinstance(row, dict):
        return row
    for attr in ("to_dict", "_asdict"):
        fn = getattr(row, attr, None)
        if callable(fn):
            try:
                out = fn()
                return out if isinstance(out, dict) else {}
            except Exception:
                return {}
    d = getattr(row, "__dict__", None)
    return dict(d) if isinstance(d, dict) else {}


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _pct(a: float, b: float) -> float:
    return round(100.0 * a / b, 1) if b else 0.0


def analyze_recent_trials(
    journal_rows: Iterable[Any], window: int = 10, token_cap: int = DEFAULT_TOKEN_CAP
) -> dict:
    """Aggregate per-question forensics over the last ``window`` rows."""
    rows = [_as_dict(r) for r in journal_rows]
    rows = [r for r in rows if isinstance(r.get("eval_details"), dict)]
    rows = rows[-max(1, int(window)):]
    roles: dict[str, dict] = defaultdict(lambda: {"n": 0, "ok": 0, "tok": 0.0, "lat": 0.0})
    suites: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    p = dict.fromkeys(
        ("orphan_think_leaks", "length_truncations", "timeouts", "empty_answers",
         "long_context_delegation_fails", "tool_errors"), 0)
    total = 0
    for row in rows:
        ed = row["eval_details"]
        det = ed.get("details") if isinstance(ed.get("details"), dict) else {}
        tl = det.get("think_leak_telemetry") if isinstance(det.get("think_leak_telemetry"), dict) else {}
        p["orphan_think_leaks"] += int(_num(tl.get("n_stray_think_close")))
        p["length_truncations"] += int(_num(tl.get("n_unclosed_think")))  # <think> never closed
        p["timeouts"] += int(_num(det.get("eval_client_transport_timeout_count")))
        for q in ed.get("question_results") or []:
            if not isinstance(q, dict):
                continue
            total += 1
            role = str(q.get("route") or "unknown")
            suite = str(q.get("suite") or "unknown")
            ok = bool(q.get("correct"))
            toks = _num(q.get("tokens_generated"))
            r = roles[role]
            r["n"] += 1
            r["ok"] += ok
            r["tok"] += toks
            r["lat"] += _num(q.get("latency_ms")) / 1000.0
            suites[suite][0] += 1
            suites[suite][1] += ok
            err = f"{q.get('error_detail') or ''} {q.get('disposition') or ''}".lower()
            qd = q.get("details") if isinstance(q.get("details"), dict) else {}
            fin = str(q.get("finish_reason") or qd.get("finish_reason") or "").lower()
            if fin == "length" or (token_cap and toks >= token_cap):
                p["length_truncations"] += 1
            if "timeout" in err or "timed out" in err:
                p["timeouts"] += 1
            if toks <= 0 and not ok:
                p["empty_answers"] += 1
            if "tool" in err and q.get("error"):
                p["tool_errors"] += 1
            if not ok and role == DELEGATION_ROLE and suite in LONG_CONTEXT_SUITES:
                p["long_context_delegation_fails"] += 1
    per_role = {
        k: {
            "n": v["n"],
            "share_pct": _pct(v["n"], total),
            "accuracy_pct": _pct(v["ok"], v["n"]),
            "mean_tokens": round(v["tok"] / v["n"], 1),
            "mean_latency_s": round(v["lat"] / v["n"], 1),
        }
        for k, v in sorted(roles.items())
    }
    weakest = sorted(
        ({"suite": s, "accuracy_pct": _pct(c, n), "n": n} for s, (n, c) in suites.items()),
        key=lambda d: (d["accuracy_pct"], -d["n"], d["suite"]),
    )[:3]
    report = {
        "window": len(rows), "n_questions": total, "per_role": per_role,
        "pathologies": p, "weakest_suites": weakest, "actionable_hints": [],
    }
    report["actionable_hints"] = _hints(report)
    return report


def _hints(rep: dict) -> list[str]:
    out: list[tuple[int, str]] = []
    n = rep["n_questions"]
    pa = rep["pathologies"]
    arch = rep["per_role"].get("architect_general")
    if arch and arch["n"] >= 5 and arch["accuracy_pct"] < 35:
        out.append((0, f"architect_general acc {arch['accuracy_pct']}% (n={arch['n']}): inspect "
                       "architect_investigate.md / architect_synthesis.md or thinking budget"))
    if n and pa["length_truncations"] / n > 0.10:
        out.append((1, f"length_truncations {pa['length_truncations']}/{n} >10%: raise token cap / thinking headroom"))
    if pa["orphan_think_leaks"]:
        out.append((2, f"{pa['orphan_think_leaks']} orphan </think> leaks: fix think-splitting in harness"))
    if pa["long_context_delegation_fails"]:
        out.append((3, f"{pa['long_context_delegation_fails']} long-context fails via {DELEGATION_ROLE}: "
                       "route long prompts to ingest_long_context"))
    if pa["timeouts"]:
        out.append((4, f"{pa['timeouts']} timeouts: check deadlines / backend drain"))
    for s in rep["weakest_suites"]:
        if s["accuracy_pct"] < 30 and s["n"] >= 2:
            out.append((5, f"suite {s['suite']} acc {s['accuracy_pct']}% (n={s['n']}): prompt_mutation targeting it"))
    return [h for _, h in sorted(out, key=lambda t: t[0])][:5]


def format_forensics_radar(report: dict) -> str:
    """Render <=15 lines of markdown; '' when no per-question rows."""
    if not report or not report.get("n_questions"):
        return ""
    pa = report["pathologies"]
    lines = [
        "## Failure Forensics Radar",
        f"window={report['window']} trials, {report['n_questions']} questions",
        "role n share% acc% tok lat_s:",
    ]
    top = sorted(report["per_role"].items(), key=lambda kv: (-kv[1]["n"], kv[0]))[:5]
    for k, v in top:
        lines.append(f"- {k} {v['n']} {v['share_pct']} {v['accuracy_pct']} {v['mean_tokens']} {v['mean_latency_s']}")
    lines.append("pathologies: " + " ".join(f"{k}={v}" for k, v in pa.items()))
    lines.append("weakest: " + ", ".join(f"{s['suite']} {s['accuracy_pct']}% (n={s['n']})"
                                         for s in report["weakest_suites"]))
    for h in report["actionable_hints"][:3]:
        lines.append(f"- HINT: {h}")
    return "\n".join(lines[:15])


def _tail_rows(path: Path, window: int) -> list[dict]:
    rows: list[dict] = []
    with open(path, "rb") as f:
        f.seek(0, 2)
        size, block, buf = f.tell(), 1 << 20, b""
        while size > 0 and buf.count(b"\n") <= window + 1:
            step = min(block, size)
            size -= step
            f.seek(size)
            buf = f.read(step) + buf
    for line in buf.splitlines()[-(window + 1):]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # partial first line / corrupt row
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--journal", required=True)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = analyze_recent_trials(_tail_rows(Path(a.journal), a.window), a.window)
    print(json.dumps(rep, indent=1) if a.json else format_forensics_radar(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
