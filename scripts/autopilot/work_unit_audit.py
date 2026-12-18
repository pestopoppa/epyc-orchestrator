"""Offline, descriptive work-unit and journal boundary audit."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def trial(row, previous=None):
    ev = row.get("eval_details") or {}
    details = ev.get("details") or {}
    questions = ev.get("question_results")
    vals = [q.get("tokens_generated") for q in questions or [] if isinstance(q, dict)]
    if questions and len(vals) == len(questions) and all(number(v) for v in vals):
        work, source = sum(vals), "question_results.tokens_generated"
    elif number(row.get("tokens_per_solved_task")) and number(details.get("correct")):
        work = row["tokens_per_solved_task"] * details["correct"]
        source = "tokens_per_solved_task * details.correct (estimate)"
    else:
        work, source = None, "missing"
    manifest = row.get("run_manifest") or {}
    task = manifest.get("task") or {}
    fp = row.get("infra_fingerprint") or {}
    components = fp.get("components") or {}
    boundary = {
        "era": (row.get("baseline_pin") or {}).get("eval_quality_era"),
        "rotation": ev.get("core_rotation_index"),
        "orchestrator_sha": (components.get("orchestrator") or {}).get("commit"),
        "species": row.get("species"),
        "surface": task.get("surface"),
        "batch": sorted(
            str(q.get("question_id") or q.get("qid"))
            for q in questions or []
            if isinstance(q, dict) and (q.get("question_id") or q.get("qid"))
        )
        or None,
    }
    if boundary["batch"] is not None:
        boundary["batch"] = hashlib.sha256(
            json.dumps(boundary["batch"], separators=(",", ":")).encode()
        ).hexdigest()[:16]
    changes = []
    unknown = []
    if previous is not None:
        for key, value in boundary.items():
            old = previous.get(key)
            if old is None or value is None:
                unknown.append(key)
            elif old != value:
                changes.append(key)
    status = row.get("pareto_status")
    decision = row.get("keep_revert_decision")
    return {
        "trial_id": row.get("trial_id"),
        "generated_token_work": {"value": work, "source": source},
        "attempts": 1,
        "accepted_changes": {
            "frontier": None if status is None else int(status == "frontier"),
            "promoted": None if decision is None or decision == "" else int(decision == "keep"),
        },
        "intervention_boundary": {"values": boundary, "changed": changes, "unknown": unknown},
        "observed_execution": {
            "requested": ev.get("n_questions_requested"),
            "completed": ev.get("n_questions_completed"),
            "wall_s": ev.get("eval_wall_s"),
            "errors": details.get("errors"),
            "reliability": row.get("reliability"),
        },
        "e23": "autopilot-e23-runtime" in str(manifest.get("sources", {})),
    }


def classify(summary):
    """Heuristic indicators, not causal diagnoses; all denominators must be observed."""
    n = summary["attempts"]
    if n < 5 or any(summary[k] < n for k in ("execution_observed", "acceptance_observed")):
        return "insufficient_data"
    execution = summary["execution_failures"] / n >= 0.2
    acceptance = summary["frontier"] == 0 and summary["promoted"] == 0
    # Idea floor requires explicit evidence of repeated ideas, not absence of wins.
    idea = summary.get("repeated_ideas", 0) >= 5
    flags = [
        name
        for name, flag in (
            ("execution_floor", execution),
            ("acceptance_floor", acceptance),
            ("idea_floor", idea),
        )
        if flag
    ]
    return "mixed" if len(flags) > 1 else flags[0] if flags else "healthy"


def summarize(rows):
    n = len(rows)
    executions = [r["observed_execution"] for r in rows]
    valid = [
        e
        for e in executions
        if all(number(e.get(k)) for k in ("requested", "completed", "errors", "reliability"))
        and e["requested"] > 0
    ]
    accepted = [r["accepted_changes"] for r in rows]
    work = [r["generated_token_work"] for r in rows]
    s = {
        "attempts": n,
        "generated_token_work": sum(w["value"] for w in work if w["value"] is not None),
        "work_observed": sum(w["value"] is not None for w in work),
        "work_sources": dict(Counter(w["source"] for w in work)),
        "frontier": sum(a["frontier"] or 0 for a in accepted),
        "promoted": sum(a["promoted"] or 0 for a in accepted),
        "acceptance_observed": sum(
            a["frontier"] is not None and a["promoted"] is not None for a in accepted
        ),
        "execution_observed": len(valid),
        "execution_failures": sum(
            e["completed"] < e["requested"] or e["errors"] > 0 or e["reliability"] < 0.9
            for e in valid
        ),
        "requested": sum(e["requested"] for e in valid),
        "completed": sum(e["completed"] for e in valid),
        "wall_s_observed": sum(e["wall_s"] for e in executions if number(e["wall_s"])),
        "wall_s_count": sum(number(e["wall_s"]) for e in executions),
        "boundary_changes": dict(
            Counter(k for r in rows for k in r["intervention_boundary"]["changed"])
        ),
    }
    s["stall_classification"] = classify(s)
    return s


def corpus_audit(card_rows=13081, cited_rows=14325, runs=1521, tasks=12):
    return {
        "card_graded_rows": card_rows,
        "cited_trajectories": cited_rows,
        "difference": cited_rows - card_rows,
        "runs": runs,
        "tasks": tasks,
        "discrepancy": card_rows != cited_rows,
        "verification": "reported counts only; manifests not supplied or independently reconciled",
        "confounds": [
            "graded rows are not independent trajectories; long-run segments and superseded/error rows",
            "ungraded planner adds work beyond nine graded workers",
            "campaign, timing, duration caps and batch drift; no balanced factorial design",
            "no code-relay arm; compare total tokens, agent time and cost",
        ],
    }


def audit(raw):
    rows = []
    previous = None
    for item in raw:
        r = trial(item, previous)
        previous = r["intervention_boundary"]["values"]
        rows.append(r)
    e23 = [r for r in rows if r["e23"]]
    boundaries = [
        {"trial_id": r["trial_id"], "changed": r["intervention_boundary"]["changed"]}
        for r in e23
        if any(k in r["intervention_boundary"]["changed"] for k in ("rotation", "batch"))
    ]
    return {
        "schema": "epyc.work_unit_audit.v1",
        "full_summary": summarize(rows),
        "e23_summary": summarize(e23),
        "last_60_summary": summarize(rows[-60:]),
        "last_60_trials": rows[-60:],
        "e23_rotation_batch_boundaries": boundaries,
        "corpus_audit": corpus_audit(),
        "limitations": [
            "E23 identified by recorded runtime path; missing manifests cannot be attributed",
            "batch uses recorded question identifiers, not a pinned manifest; missing identifiers are unknown",
            "frontier and keep are journal proxies, not proof of committed deployment",
            "classifier is a descriptive heuristic, not evidence of causal idea exhaustion",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.journal, encoding="utf-8") as f:
        result = audit([json.loads(line) for line in f if line.strip()])
    Path(args.out).write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
