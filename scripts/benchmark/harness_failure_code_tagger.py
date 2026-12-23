#!/usr/bin/env python3
"""Zero-GPU offline harness failure-code tagger (TraceGym-inspired taxonomy).

Ingests AutoPilot journal JSONL (eval_details.question_results) and turn-based
agent/UFH trajectory JSONL (turns/events), tags failures, and ranks
prescriptive-scaffold fixes. Emits aggregate counts only (no raw text).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "epyc.harness_failure_code_tagger.v1"
LATENCY_STALL_MS = 90_000
CONF_HIGH = 0.85
BLOCKER_NOTE = (
    "Qwen4 own-harness RL remains BLOCKED behind HARNESS-ADAPTER-LOCAL-PILOT-1 "
    "NO_GO (-8.00 pp) at 0 Colab G4-h."
)

FAILURE_CODES: dict[str, dict[str, str]] = {
    "PREMATURE_SUCCESS_NO_CHECK": {
        "description": "Declares an answer without independent verification, or wrong with high confidence.",
        "fix": "Add a mandatory verify/execute step before final answer; gate confident answers on a tool check.",
        "target_module": "src/graph/helpers.py (final-answer gate)",
    },
    "STALE_OR_UNVERIFIED_EDIT": {
        "description": "Edit/write action not followed by a test/verify re-run.",
        "fix": "Force a post-edit test/verify call (edit->verify contract) before completion is accepted.",
        "target_module": "src/api/routes/chat_pipeline/repl_executor.py (post-edit verify hook)",
    },
    "LOOP_OR_BUDGET_STALL": {
        "description": "Repeated identical calls/errors, >=90s latency, timeout/abandon, or budget exhaustion.",
        "fix": "Add repeat-call detector with forced strategy change plus per-turn token/latency budget and early escalation.",
        "target_module": "src/graph/nodes.py (loop/budget escalation guard)",
    },
    "FORMAT_OR_CONTRACT_MISMATCH": {
        "description": "Answer parse failure, missing output marker, or wrapper prose breaking exact match.",
        "fix": "Enforce structured output contract with strict extractor and one-shot reformat retry.",
        "target_module": "src/api/routes/chat_pipeline/direct_stage.py (concise output contract)",
    },
    "WRONG_TIER_OR_TOOL_UNDERUSE": {
        "description": "Hard task kept on frontdoor/worker_general with zero tool use or no specialist escalation.",
        "fix": "Route hard/tool suites to coder_escalation/architect_general and require tool use on first turn.",
        "target_module": "src/typed_decisions/predispatch_classifier.py (decision_model_routing_v2 tier policy)",
    },
    "CONTEXT_OVERFLOW_OR_TRUNCATION": {
        "description": "Long compacted/truncated context failing after retrieval compaction.",
        "fix": "Raise compaction fidelity floor, chunk-and-verify long context, and re-retrieve on truncation.",
        "target_module": "src/repl_environment/context_bundle.py (compaction/bounded-read policy)",
    },
}

VERIFY_SUITES = {
    "tool_use", "agentic", "coder", "debugbench", "livecodebench", "bigcodebench",
    "cruxeval", "usaco", "math", "aime", "aime25", "mode_advantage_hard",
    "web_research", "real_suite_v1",
}
HARD_SUITES = {
    "mode_advantage_hard", "agentic", "tool_use", "coder", "debugbench",
    "livecodebench", "bigcodebench", "usaco", "aime", "aime25", "web_research",
}
WEAK_TIERS = {"frontdoor", "worker_general"}
EDIT_RE = re.compile(r"(edit|write|patch|apply|replace|create_file|str_replace)", re.I)
VERIFY_RE = re.compile(r"(test|pytest|verify|check|run|exec|lint|build|repl|python)", re.I)
STALL_RE = re.compile(r"(timeout|timed out|abandon|budget|exhaust|max[_ ]turns|loop)", re.I)
FORMAT_RE = re.compile(r"(parse|format|marker|contract|json|schema|extract|malformed)", re.I)
CTX_RE = re.compile(r"(context (length|window|overflow)|truncat|overflow|too long|max.?length)", re.I)


def _s(x: Any) -> str:
    return x if isinstance(x, str) else ""


def tag_ras_conditions(trace: dict[str, Any]) -> dict[str, Any]:
    """Report observed routing, adherence, and scope support without guessing."""
    routing = trace.get("skill_routed")
    if not isinstance(routing, bool):
        expected = trace.get("expected_skill")
        offered = trace.get("skills_offered")
        route = trace.get("route")
        if expected is not None and isinstance(offered, (list, tuple, set)):
            routing = expected in offered
        elif expected is not None and route is not None:
            routing = expected == route
        elif isinstance(offered, (list, tuple, set)):
            routing = bool(offered)
        else:
            routing = None
    adherence = trace.get("skill_followed")
    if not isinstance(adherence, bool):
        adherence = trace.get("tool_adherence")
    if not isinstance(adherence, bool):
        used = trace.get("tools_used")
        adherence = used > 0 if trace.get("tool_required") is True and isinstance(used, (int, float)) else None
    scope = trace.get("scope_ok")
    if not isinstance(scope, bool):
        touched, allowed = trace.get("touched_paths"), trace.get("allowed_paths")
        if isinstance(touched, (list, tuple, set)) and isinstance(allowed, (list, tuple, set)):
            scope = set(touched) <= set(allowed)
        else:
            scope = None
    values = (routing, adherence, scope)
    overall = False if False in values else True if all(v is True for v in values) else None
    return {
        "routing_supported": routing,
        "adherence_supported": adherence,
        "scope_supported": scope,
        "all_ras_supported": overall,
        "ras_tags": [tag for value, tag in zip(values, ("RAS_ROUTING_MISS", "RAS_ADHERENCE_MISS", "RAS_SCOPE_DRIFT")) if value is False],
    }


def summarize_ras_regression(traces: Iterable[dict[str, Any]], *, support_threshold: float = 0.30) -> dict[str, Any]:
    """Summarize observable support; the 30% threshold is exploratory and correlational (2612.26833)."""
    tagged = [tag_ras_conditions(trace) for trace in traces]
    rates = {}
    for condition in ("routing_supported", "adherence_supported", "scope_supported"):
        observed = [row[condition] for row in tagged if row[condition] is not None]
        rates[condition] = sum(observed) / len(observed) if observed else None
    return {
        "total_traces": len(tagged),
        "support_rates": rates,
        "all_ras_supported_count": sum(row["all_ras_supported"] is True for row in tagged),
        "support_threshold": support_threshold,
        "meets_threshold": all(rate >= support_threshold for rate in rates.values()) if all(rate is not None for rate in rates.values()) else None,
    }


def summarize_raw_attempt_ci(trials: Iterable[dict[str, Any]], *, n_bootstrap: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict[str, Any]:
    """Summarize all raw attempts and bootstrap whole tasks, including errors."""
    if n_bootstrap < 1 or not 0 < alpha < 1:
        raise ValueError("n_bootstrap must be positive and alpha must be between 0 and 1")
    rows = list(trials)
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["task_id"]].append(row)
    passed = sum(row.get("passed") is True for row in rows)
    rate = passed / len(rows) if rows else None
    first = [row for row in rows if row.get("attempt_index", 1) == 1 and not row.get("stitched", False)]
    first_passed = sum(row.get("passed") is True for row in first)
    ci_low = ci_high = rate
    if len(groups) > 1:
        rng = random.Random(seed)
        clusters = list(groups.values())
        estimates = []
        for _ in range(n_bootstrap):
            sample = [rng.choice(clusters) for _ in clusters]
            estimates.append(sum(row.get("passed") is True for cluster in sample for row in cluster) / sum(map(len, sample)))
        estimates.sort()
        ci_low = min(rate, estimates[int((alpha / 2) * (n_bootstrap - 1))])
        ci_high = max(rate, estimates[int((1 - alpha / 2) * (n_bootstrap - 1))])
    return {
        "total_trials": len(rows), "passed_trials": passed,
        "error_trials": sum(bool(row.get("error")) for row in rows), "raw_pass_rate": rate,
        "first_attempt_total": len(first), "first_attempt_passed": first_passed,
        "first_attempt_pass_rate": first_passed / len(first) if first else None,
        "stitched_trials": sum(bool(row.get("stitched")) for row in rows),
        "unique_tasks": len(groups), "ci_low": ci_low, "ci_high": ci_high,
    }


def audit_harness_hygiene(trace: dict[str, Any]) -> list[str]:
    """Flag timeouts, context exhaustion, and edits lacking a later check."""
    steps = trace.get("steps", trace.get("events", trace.get("turns", []))) or []
    steps = [step for step in steps if isinstance(step, (dict, str))]
    records = [trace, *(step for step in steps if isinstance(step, dict))]
    text = json.dumps(trace, default=str).lower()
    timeout_text = " ".join(str(row.get(key, "")) for row in records for key in ("command", "error", "error_detail", "step"))
    timeout = bool(re.search(r"timeout|timed[ _-]+out", timeout_text, re.I)) or any(
        row.get("returncode") == 124 or (
            isinstance(row.get("timeout_s"), (int, float))
            and isinstance(row.get("duration_s", row.get("elapsed_s")), (int, float))
            and row.get("duration_s", row.get("elapsed_s")) > row["timeout_s"]
        ) for row in records
    )
    context = bool(re.search(r"context[_ ]length[_ ]exceeded|context[_ ]overflow|context_budget_exhausted", text)) or any(
        isinstance(row.get("prompt_tokens"), (int, float)) and isinstance(row.get("n_ctx"), (int, float))
        and row["prompt_tokens"] > row["n_ctx"] for row in records
    )
    names = [step if isinstance(step, str) else " ".join(_s(step.get(k)) for k in ("name", "tool", "type", "action", "command")) for step in steps]
    edits = [i for i, name in enumerate(names) if EDIT_RE.search(name)]
    last_edit = edits[-1] if edits else -1
    wrote = bool(edits or trace.get("touched_paths"))
    checked = any(re.search(r"read|view|verify|test", name, re.I) for name in names[last_edit + 1:]) if edits else False
    return [tag for flag, tag in ((timeout, "AUDIT_COMMAND_TIMEOUT"), (context, "AUDIT_CONTEXT_OVERFLOW"), (wrote and not checked, "AUDIT_NO_REREAD_BEFORE_DONE")) if flag]


def tag_item(it: dict[str, Any]) -> list[str]:
    """Tag a normalized item; returns failure codes (empty if not a failure)."""
    codes: list[str] = []
    failed = it.get("correct") is False or bool(it.get("error")) or it.get("success") is False
    err = _s(it.get("error_detail")) + " " + _s(it.get("error") if isinstance(it.get("error"), str) else "")
    tools = it.get("tools_used")
    tools = int(tools) if isinstance(tools, (int, float)) else None
    suite, route = it.get("suite"), it.get("route")
    conf = it.get("confidence")
    if failed:
        if (it.get("correct") is False and isinstance(conf, (int, float)) and conf >= CONF_HIGH) or (
            tools == 0 and suite in VERIFY_SUITES
        ):
            codes.append("PREMATURE_SUCCESS_NO_CHECK")
        lat = it.get("latency_ms")
        if (isinstance(lat, (int, float)) and lat >= LATENCY_STALL_MS) or STALL_RE.search(err) or it.get("repeat_calls"):
            codes.append("LOOP_OR_BUDGET_STALL")
        if FORMAT_RE.search(err) or it.get("format_error"):
            codes.append("FORMAT_OR_CONTRACT_MISMATCH")
        if tools == 0 and route in WEAK_TIERS and suite in HARD_SUITES:
            codes.append("WRONG_TIER_OR_TOOL_UNDERUSE")
        if it.get("compacted") or CTX_RE.search(err):
            codes.append("CONTEXT_OVERFLOW_OR_TRUNCATION")
    if it.get("unverified_edit"):
        codes.append("STALE_OR_UNVERIFIED_EDIT")
    elif failed and it.get("edit_seen") and not it.get("verify_after_edit"):
        codes.append("STALE_OR_UNVERIFIED_EDIT")
    return list(dict.fromkeys(codes))


def _tool_names(v: Any) -> list[str]:
    out = []
    for t in v if isinstance(v, list) else []:
        if isinstance(t, str):
            out.append(t)
        elif isinstance(t, dict):
            out.append(_s(t.get("name") or t.get("tool") or t.get("function")))
    return out


def _edit_state(names: list[str]) -> tuple[bool, bool]:
    last_edit = -1
    for i, n in enumerate(names):
        if EDIT_RE.search(n):
            last_edit = i
    if last_edit < 0:
        return False, False
    return True, any(VERIFY_RE.search(n) and not EDIT_RE.search(n) for n in names[last_edit + 1:])


def normalize_question_result(q: dict[str, Any]) -> dict[str, Any]:
    it = dict(q)
    rc = q.get("retrieval_compaction")
    it["compacted"] = bool(rc)
    names = _tool_names(q.get("tools_called"))
    it["edit_seen"], it["verify_after_edit"] = _edit_state(names)
    return it


def _norm_actions(t: dict[str, Any]) -> list[dict[str, Any]]:
    acts = []
    for k in ("tool_calls", "tools", "actions"):
        for c in t.get(k) or []:
            if isinstance(c, dict):
                acts.append({"name": _s(c.get("name") or c.get("tool")), "args": json.dumps(c.get("args", c.get("arguments", "")), sort_keys=True, default=str),
                             "error": bool(c.get("error") or c.get("is_error"))})
            elif isinstance(c, str):
                acts.append({"name": c, "args": "", "error": False})
    return acts


def normalize_trajectory(tr: dict[str, Any]) -> dict[str, Any]:
    steps = tr.get("turns") if isinstance(tr.get("turns"), list) else tr.get("events")
    steps = [s for s in (steps or []) if isinstance(s, dict)]
    acts: list[dict[str, Any]] = []
    for s in steps:
        if s.get("type") in ("tool_call", "tool_use") or ("name" in s and "role" not in s):
            acts.append({"name": _s(s.get("name") or s.get("tool")), "args": json.dumps(s.get("args", s.get("input", "")), sort_keys=True, default=str),
                         "error": bool(s.get("error") or s.get("is_error"))})
        acts.extend(_norm_actions(s))
    names = [a["name"] for a in acts]
    edit_seen, verified = _edit_state(names)
    sigs = [(a["name"], a["args"]) for a in acts]
    repeat = any(sigs[i] == sigs[i + 1] == sigs[i + 2] for i in range(len(sigs) - 2))
    errs = [_s(s.get("error")) if isinstance(s.get("error"), str) else "" for s in steps]
    err_text = " ".join(e for e in errs if e) + " " + _s(tr.get("error"))
    final = ""
    for s in reversed(steps):
        if s.get("role") == "assistant" and isinstance(s.get("text"), str):
            final = s["text"]
            break
    outcome = tr.get("success", tr.get("correct"))
    return {
        "suite": tr.get("suite") or tr.get("harness") or "trajectory",
        "route": tr.get("route"),
        "correct": outcome if isinstance(outcome, bool) else None,
        "error": bool(err_text.strip()) or any(a["error"] for a in acts[-1:]),
        "error_detail": err_text,
        "tools_used": len(acts),
        "latency_ms": tr.get("latency_ms"),
        "confidence": tr.get("confidence"),
        "repeat_calls": repeat,
        "compacted": bool(tr.get("compacted") or tr.get("truncated")),
        "edit_seen": edit_seen,
        "verify_after_edit": verified,
        "unverified_edit": edit_seen and not verified and not tr.get("success", False),
        "_final_len": len(final),
    }


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                yield d


def iter_items(paths: list[str], max_trials: int, missing: list[str]) -> Iterable[dict[str, Any]]:
    for p in paths:
        path = Path(p)
        if not path.is_file():
            missing.append(p)
            continue
        rows = list(_read_jsonl(path))
        journal = [r for r in rows if isinstance(r.get("eval_details"), dict)]
        if journal:
            recent = [r for r in journal if r["eval_details"].get("question_results")][-max_trials:] if max_trials > 0 else []
            for r in recent:
                for q in r["eval_details"]["question_results"]:
                    if isinstance(q, dict):
                        yield normalize_question_result(q)
        for r in rows:
            if "turns" in r or "events" in r:
                yield normalize_trajectory(r)


VALIDATOR_VERSION = "epyc.trial_artifact.v1"
ARTIFACT_FIELDS = {"score": "scores", "meter": "measurements", "trajectory": "events"}


def _artifact_cell(trial_id: str | int, kind: str, spec: dict, root: Path) -> dict:
    """Validate pinned JSON/JSONL envelopes with trial_id, records and complete."""
    cell = {
        "path": spec.get("path"),
        "sha256": None,
        "size_bytes": None,
        "expected_sha256": spec.get("sha256"),
        "expected_size_bytes": spec.get("size_bytes"),
        "validator_version": VALIDATOR_VERSION,
        "records": 0,
    }
    if cell["path"] is None:
        return dict(cell, status="missing")
    try:
        payload = (root / cell["path"]).read_bytes()
    except FileNotFoundError:
        return dict(cell, status="missing")
    except OSError:
        return dict(cell, status="unreadable")

    cell.update(sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))
    if spec.get("sha256") is not None and cell["sha256"] != spec["sha256"]:
        return dict(cell, status="hash_mismatch")
    if spec.get("size_bytes") is not None and len(payload) != spec["size_bytes"]:
        return dict(cell, status="size_mismatch")
    if not payload.strip():
        return dict(cell, status="empty")

    try:
        rows = [json.loads(payload)]
    except ValueError:
        rows = [line for line in payload.splitlines() if line.strip()]
    completed = False
    for index, row in enumerate(rows):
        if isinstance(row, bytes):
            try:
                row = json.loads(row)
            except ValueError:
                if index == len(rows) - 1 and not completed and not payload.endswith(b"\n"):
                    break
                return dict(cell, status="partial")
        if not isinstance(row, dict) or type(row.get("trial_id")) not in (str, int):
            return dict(cell, status="partial")
        if type(row["trial_id"]) is not type(trial_id) or row["trial_id"] != trial_id:
            return dict(cell, status="identity_mismatch")
        records = row.get(ARTIFACT_FIELDS[kind])
        if (
            completed
            or not isinstance(row.get("complete"), bool)
            or not isinstance(records, list)
            or any(not isinstance(record, dict) or not record for record in records)
        ):
            return dict(cell, status="partial")
        cell["records"] += len(records)
        completed = row["complete"]

    if not cell["records"]:
        return dict(cell, status="partial")
    if spec.get("sha256") is None or spec.get("size_bytes") is None:
        return dict(cell, status="unverified")
    return dict(cell, status="complete" if completed else "recoverable")


def artifact_completeness(trials: Iterable[dict], *, root: Path) -> list[dict]:
    """Manifest rows declare trial_id and artifacts keyed by score/meter/trajectory.

    Each artifact descriptor pins path, sha256 and size_bytes. Its envelopes
    contain trial_id, a kind-specific list of records, and a complete marker.
    A verified prefix is recoverable evidence, with completion still unknown.
    """
    matrix = []
    seen = set()
    for trial in trials:
        trial_id = trial["trial_id"]
        if type(trial_id) not in (str, int) or trial_id == "" or trial_id in seen:
            raise ValueError(f"invalid or duplicate trial_id: {trial_id!r}")
        seen.add(trial_id)
        artifacts = trial.get("artifacts", {})
        matrix.append({
            "trial_id": trial_id,
            **{
                kind: _artifact_cell(trial_id, kind, artifacts.get(kind, {}), root)
                for kind in ARTIFACT_FIELDS
            },
        })
    return matrix


def build_receipt(
    paths: list[str],
    max_trials: int = 5,
    *,
    trial_artifacts: Iterable[dict] = (),
    artifact_root: Path = Path("."),
) -> dict[str, Any]:
    missing: list[str] = []
    total = 0
    tagged = 0
    counts: Counter[str] = Counter()
    suites: dict[str, Counter[str]] = defaultdict(Counter)
    for it in iter_items(paths, max_trials, missing):
        total += 1
        codes = tag_item(it)
        if codes:
            tagged += 1
            for c in codes:
                counts[c] += 1
                suites[str(it.get("suite"))][c] += 1
    tot_tags = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {"paths": paths, "missing": missing, "max_trials": max_trials},
        "artifact_completeness": artifact_completeness(trial_artifacts, root=artifact_root),
        "total_items_scanned": total,
        "failure_items_tagged": tagged,
        "failure_code_counts": {c: {"count": n, "share_pct": round(100 * n / tot_tags, 2)} for c, n in ranked},
        "ranked_fix_recommendations": [
            {"rank": i + 1, "code": c, "count": n, "action": FAILURE_CODES[c]["fix"], "target_module": FAILURE_CODES[c]["target_module"]}
            for i, (c, n) in enumerate(ranked)
        ],
        "per_suite_top_failure_code": {
            s: {"top_code": cnt.most_common(1)[0][0], "top_count": cnt.most_common(1)[0][1], "counts": dict(cnt)}
            for s, cnt in sorted(suites.items())
        },
        "note": BLOCKER_NOTE,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", action="append", default=[], help="journal or trajectory JSONL (repeatable)")
    ap.add_argument("--max-trials", type=int, default=5)
    ap.add_argument("--artifact-manifest", type=Path, help="JSON array of expected trials")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    manifest = a.artifact_manifest
    rec = build_receipt(
        a.input, a.max_trials,
        trial_artifacts=json.loads(manifest.read_bytes()) if manifest else (),
        artifact_root=manifest.parent if manifest else Path("."),
    )
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("total_items_scanned", "failure_items_tagged")}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
