"""Failure Forensics Radar (Wave Q.3): deterministic, stdlib-only, zero LLM calls.

Digests ``eval_details.question_results`` (+ ``eval_details.details`` telemetry)
of the most recent journal rows into per-role accuracy, harness-pathology
counts, weakest suites and ranked actionable hints for the planner prompt.

CLI: python scripts/autopilot/failure_forensics.py --journal PATH --window 10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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


def _outcome(q: dict) -> str:
    text = " ".join(
        str(q.get(k) or "")
        for k in ("outcome", "disposition", "error_detail", "status", "status_code")
    )
    if q.get("error") or re.search(
        r"timeout|timed out|infra_failure|\binfra\b|\berror\b|\b(?:500|504|429)\b", text, re.I
    ):
        return "infra"
    if q.get("outcome") in ("pass", "fail"):
        return q["outcome"]
    return "pass" if q.get("correct") else "fail"


def _score(qs: list[dict]) -> dict:
    outcomes = [_outcome(q) for q in qs]
    passed, failed, infra = (outcomes.count(k) for k in ("pass", "fail", "infra"))
    scored = passed + failed
    return {
        "n": len(qs),
        "pass": passed,
        "fail": failed,
        "scored": scored,
        "infra": infra,
        "accuracy_pct": _pct(passed, scored),
        "scored_accuracy": passed / scored if scored else None,
        "infra_rate": infra / len(qs) if qs else 0.0,
    }


def compare_question_flips(before: Iterable[Any], after: Iterable[Any]) -> dict:
    """Last occurrence wins within each cohort; infra pairs are excluded."""

    def index(rows):
        found = {}
        for row in rows:
            ed = _as_dict(row).get("eval_details") or {}
            for q in ed.get("question_results", []) or []:
                if isinstance(q, dict) and q.get("question_id") is not None:
                    found[str(q["question_id"])] = _outcome(q)
        return found

    left, right = index(before), index(after)
    ids = {k: [] for k in ("fixed", "regressed", "both_pass", "both_fail", "infra_excluded")}
    categories = {
        ("fail", "pass"): "fixed",
        ("pass", "fail"): "regressed",
        ("pass", "pass"): "both_pass",
        ("fail", "fail"): "both_fail",
    }
    for qid in sorted(left.keys() & right.keys()):
        ids[categories.get((left[qid], right[qid]), "infra_excluded")].append(qid)
    return {
        **{k: len(v) for k, v in ids.items()},
        "question_ids": ids,
        "net_flip": len(ids["fixed"]) - len(ids["regressed"]),
    }


def trajectory_health(q: dict) -> dict:
    """Missing denominators yield unknown ratios, rather than fabricated zeros."""
    data = {**(q.get("details") if isinstance(q.get("details"), dict) else {}), **q}
    turns = data.get("trajectory") or data.get("turns") or data.get("messages") or []
    if isinstance(turns, dict):
        turns = turns.get("steps") or turns.get("messages") or []
    turns = [t for t in turns if isinstance(t, dict)] if isinstance(turns, list) else []
    seen = set()
    loops = errors = 0
    for turn in turns:
        errors += bool(turn.get("error") or turn.get("status") == "error")
        action = {k: turn[k] for k in ("tool_calls", "tool_call", "action", "prompt") if k in turn}
        if action:
            key = json.dumps(action, sort_keys=True, default=str)
            loops += key in seen
            seen.add(key)
    cached = _num(data.get("tok_cached"))
    input_tokens = _num(data.get("tok_input", data.get("input_tokens")))
    total = _num(data.get("total_tokens", data.get("tokens_generated")))
    reasoning = data.get("think_tokens", data.get("reasoning_tokens"))
    if reasoning is None:
        reasoning, total = data.get("reasoning_chars"), _num(data.get("total_chars"))
    return {
        "tok_cached": cached,
        "cache_hit_ratio": cached / input_tokens if "tok_cached" in data and input_tokens else None,
        "error_turn_count": int(_num(data.get("error_turn_count", errors))),
        "loop_count": int(_num(data.get("loop_count", loops))),
        "reasoning_ratio": _num(reasoning) / total if reasoning is not None and total else None,
    }


def review_candidates(q: dict) -> dict:
    """Offline scanner findings are review candidates, never verdicts."""
    try:
        from src.security.atif_safe_scanner import scan_channel_content
    except ImportError:
        return {"available": False, "review_candidate": False, "flags": []}
    assessment = scan_channel_content(
        "tool_output",
        json.dumps(q, ensure_ascii=False, default=str),
        enable_tamper_scan=True,
        enable_selfprotect=True,
    )
    flags = sorted({(f.detector_id, f.severity.value) for f in assessment.findings})
    # The shared scanner covers injection/tamper, but has no credential detector.
    # Emit only a category, never the secret or its surrounding text.
    if re.search(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bAKIA[A-Z0-9]{16}\b|\bsk-[A-Za-z0-9]{32,}\b",
        json.dumps(q, default=str),
    ):
        flags.append(("secret.credential", "high"))
    return {"available": True, "review_candidate": bool(flags), "flags": flags}


def query_journal(
    path: Path,
    *,
    sql: str | None = None,
    grep: str = "",
    outcome: str | None = None,
    limit: int = 100,
) -> dict:
    """Literal grep/filter fallback; optional SQL over JSON record columns."""
    records = []
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            for q in (_as_dict(row).get("eval_details") or {}).get("question_results", []) or []:
                if isinstance(q, dict):
                    records.append({**q, "outcome": _outcome(q)})
    records = [
        q
        for q in records
        if (not outcome or q["outcome"] == outcome) and grep in json.dumps(q, ensure_ascii=False)
    ]
    backend = "python"
    if sql:
        try:
            import duckdb
        except ImportError:
            return {
                "backend": backend,
                "sql_applied": False,
                "warning": "DuckDB unavailable; returning filter+grep results",
                "rows": records[: max(0, limit)],
            }
        if not sql.lstrip().lower().startswith("select ") or ";" in sql:
            raise ValueError("SQL must be one SELECT statement")
        with duckdb.connect(config={"enable_external_access": "false", "threads": "4"}) as db:
            db.execute(
                "CREATE TABLE attempts AS SELECT unnest(?::JSON[]) AS record", [json.dumps(records)]
            )
            db.execute(
                "CREATE VIEW scored AS SELECT * FROM attempts WHERE "
                "record->>'outcome' IN ('pass', 'fail')"
            )
            result = db.execute(sql)
            names = [c[0] for c in result.description]
            records = [dict(zip(names, row)) for row in result.fetchmany(max(0, limit))]
        backend = "duckdb"
    return {"backend": backend, "sql_applied": bool(sql), "rows": records[: max(0, limit)]}


def analyze_recent_trials(
    journal_rows: Iterable[Any], window: int = 10, token_cap: int = DEFAULT_TOKEN_CAP
) -> dict:
    """Aggregate per-question forensics over the last ``window`` rows."""
    rows = [_as_dict(r) for r in journal_rows]
    rows = [r for r in rows if isinstance(r.get("eval_details"), dict)]
    rows = rows[-max(1, int(window)) :]
    roles: dict[str, dict] = defaultdict(lambda: {"n": 0, "ok": 0, "tok": 0.0, "lat": 0.0})
    suites: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    p = dict.fromkeys(
        (
            "orphan_think_leaks",
            "length_truncations",
            "timeouts",
            "empty_answers",
            "long_context_delegation_fails",
            "tool_errors",
        ),
        0,
    )
    total = 0
    questions = []
    diagnostics = []
    for row in rows:
        ed = row["eval_details"]
        det = ed.get("details") if isinstance(ed.get("details"), dict) else {}
        tl = (
            det.get("think_leak_telemetry")
            if isinstance(det.get("think_leak_telemetry"), dict)
            else {}
        )
        p["orphan_think_leaks"] += int(_num(tl.get("n_stray_think_close")))
        p["length_truncations"] += int(_num(tl.get("n_unclosed_think")))  # <think> never closed
        p["timeouts"] += int(_num(det.get("eval_client_transport_timeout_count")))
        for q in ed.get("question_results") or []:
            if not isinstance(q, dict):
                continue
            questions.append(q)
            diagnostics.append(
                {
                    "question_id": q.get("question_id"),
                    **trajectory_health(q),
                    **review_candidates(q),
                }
            )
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
            if _outcome(q) == "fail" and role == DELEGATION_ROLE and suite in LONG_CONTEXT_SUITES:
                p["long_context_delegation_fails"] += 1
    per_role = {
        k: {
            "n": v["n"],
            "share_pct": _pct(v["n"], total),
            **_score([q for q in questions if str(q.get("route") or "unknown") == k]),
            "mean_tokens": round(v["tok"] / v["n"], 1),
            "mean_latency_s": round(v["lat"] / v["n"], 1),
        }
        for k, v in sorted(roles.items())
    }
    per_suite = {
        s: _score([q for q in questions if str(q.get("suite") or "unknown") == s])
        for s in sorted(suites)
    }
    weakest = sorted(
        ({"suite": s, **metrics} for s, metrics in per_suite.items() if metrics["scored"]),
        key=lambda d: (d["accuracy_pct"], -d["n"], d["suite"]),
    )[:3]
    report = {
        "window": len(rows),
        "n_questions": total,
        "per_role": per_role,
        "overall": _score(questions),
        "per_suite": per_suite,
        "per_route": per_role,
        "trajectory_health": diagnostics,
        "paired_flips": compare_question_flips(rows[-2:-1], rows[-1:]),
        "pathologies": p,
        "weakest_suites": weakest,
        "actionable_hints": [],
    }
    report["actionable_hints"] = _hints(report)
    return report


def _hints(rep: dict) -> list[str]:
    out: list[tuple[int, str]] = []
    n = rep["n_questions"]
    pa = rep["pathologies"]
    arch = rep["per_role"].get("architect_general")
    if arch and arch.get("scored", arch["n"]) >= 5 and arch["accuracy_pct"] < 35:
        out.append(
            (
                0,
                f"architect_general acc {arch['accuracy_pct']}% (n={arch['n']}): inspect "
                "architect_investigate.md / architect_synthesis.md or thinking budget",
            )
        )
    if n and pa["length_truncations"] / n > 0.10:
        out.append(
            (
                1,
                f"length_truncations {pa['length_truncations']}/{n} >10%: raise token cap / thinking headroom",
            )
        )
    if pa["orphan_think_leaks"]:
        out.append(
            (2, f"{pa['orphan_think_leaks']} orphan </think> leaks: fix think-splitting in harness")
        )
    if pa["long_context_delegation_fails"]:
        out.append(
            (
                3,
                f"{pa['long_context_delegation_fails']} long-context fails via {DELEGATION_ROLE}: "
                "route long prompts to ingest_long_context",
            )
        )
    if pa["timeouts"]:
        out.append((4, f"{pa['timeouts']} timeouts: check deadlines / backend drain"))
    for s in rep["weakest_suites"]:
        if s["accuracy_pct"] < 30 and s.get("scored", s["n"]) >= 2:
            out.append(
                (
                    5,
                    f"suite {s['suite']} acc {s['accuracy_pct']}% (n={s['n']}): prompt_mutation targeting it",
                )
            )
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
        lines.append(
            f"- {k} {v['n']} {v['share_pct']} {v['accuracy_pct']} {v['mean_tokens']} {v['mean_latency_s']}"
        )
    lines.append("pathologies: " + " ".join(f"{k}={v}" for k, v in pa.items()))
    lines.append(
        "weakest: "
        + ", ".join(
            f"{s['suite']} {s['accuracy_pct']}% (n={s['n']})" for s in report["weakest_suites"]
        )
    )
    if "overall" in report:
        overall = report["overall"]
        flips = report["paired_flips"]
        lines.append(
            f"scored={overall['scored']} acc={overall['accuracy_pct']}% "
            f"infra={overall['infra']} ({100 * overall['infra_rate']:.1f}%)"
        )
        lines.append(
            f"paired: fixed={flips['fixed']} regressed={flips['regressed']} "
            f"net_flip={flips['net_flip']}"
        )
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
    for line in buf.splitlines()[-(window + 1) :]:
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
    ap.add_argument("--sql", help="SELECT over attempts/scored (JSON record column)")
    ap.add_argument("--grep", default=None, help="Literal substring filter")
    ap.add_argument("--outcome", choices=("pass", "fail", "infra"))
    ap.add_argument("--limit", type=int, default=100)
    a = ap.parse_args(argv)
    if a.sql or a.grep is not None or a.outcome:
        print(
            json.dumps(
                query_journal(
                    Path(a.journal), sql=a.sql, grep=a.grep or "", outcome=a.outcome, limit=a.limit
                ),
                default=str,
            )
        )
        return 0
    rep = analyze_recent_trials(_tail_rows(Path(a.journal), a.window), a.window)
    print(json.dumps(rep, indent=1) if a.json else format_forensics_radar(rep))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
