#!/usr/bin/env python3
"""T4.1: read-only offline replay of scaffold-eligibility gating over journal shards.

Journals are only ever opened for reading (``ExperimentJournal`` is deliberately
not used). Output is deterministic for identical input bytes. Paired evidence is
taken only from explicit ``nothink_correct`` + ``ownthink_tokens`` fields; it is
never inferred from suite scores, latency or token counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ORCH_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ORCH_ROOT))

from src.autopilot_core.journal_reconstruction import fold_supersession_events  # noqa: E402
from src.autopilot_core.journal_snapshot_replay import (  # noqa: E402
    build_snapshot_replay_diagnostic,
)
from src.autopilot_core.scaffold_nothink_composite import (  # noqa: E402
    GatingConfig,
    learn_gating_policy,
    render_eligibility_markdown,
)

SCHEMA = "scaffold_eligibility_replay.v1"
STEM = "scaffold_eligibility_replay_20261208"
LIVE_DIR = Path("/mnt/raid0/llm/epyc-orchestrator/orchestration")
DEFAULT_JOURNALS = (LIVE_DIR / "autopilot_journal.jsonl", LIVE_DIR / "autopilot_journal_1.jsonl")
VERDICTS = {
    "eligible": "ELIGIBLE",
    "ineligible": "INELIGIBLE",
    "insufficient_support": "INSUFFICIENT_PAIRED_SUPPORT",
}
# Stamps that judge the trial's verdict, not the validity of its measurements.
VERDICT_ONLY_STAMPS = {"mad_noise", "seq_refuted", "seq_accumulating"}
MIN_SCHEMA = {
    "location": "eval_details.question_results[] (or eval_details.scaffold_traces[])",
    "required": {
        "task_class": "str (falls back to the item's suite)",
        "nothink_correct": "bool, same question, enable_thinking=false",
        "ownthink_tokens": "int, decode tokens of the same question with thinking on",
    },
    "needed_for_accuracy_delta": {"ownthink_correct": "bool"},
    "needed_for_cost_gate": {
        "nothink_wall_ms": "number",
        "ownthink_wall_ms": "number",
        "composite_correct": "bool (T1.1)",
        "composite_wall_ms": "number (T1.1)",
        "gpu_generation_ms": "number (T1.1)",
    },
    "also": "qid, and status='infra_error' for infrastructure failures",
}


def load_shard(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one shard once; hash and parse the same bytes."""
    data = path.read_bytes()
    rows, bad = [], 0
    lines = data.split(b"\n")
    if lines and not lines[-1]:
        lines.pop()
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    trials = [r for r in rows if "trial_id" in r]
    ids = [r["trial_id"] for r in trials if isinstance(r["trial_id"], int)]
    eras = Counter(
        f"objective_policy={(r.get('eval_details') or {}).get('objective_policy_live') or 'unstamped'}"
        for r in trials
    )
    stamps = [str(r.get("timestamp")) for r in trials if r.get("timestamp")]
    meta = {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "line_count": len(lines),
        "unparseable_lines": bad,
        "trial_rows": len(trials),
        "ledger_events": len(rows) - len(trials),
        "trial_id_min": min(ids, default=None),
        "trial_id_max": max(ids, default=None),
        "timestamp_min": min(stamps, default=None),
        "timestamp_max": max(stamps, default=None),
        "era_breakdown": dict(sorted(eras.items())),
    }
    return meta, rows


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def replay(paths: list[Path], config: GatingConfig | None = None) -> dict[str, Any]:
    cfg = config or GatingConfig()
    shards, raw = [], []
    for path in paths:
        meta, rows = load_shard(Path(path))
        shards.append(meta)
        raw.extend(rows)
    ledger = [r for r in raw if r.get("type") and "trial_id" not in r]
    diag = build_snapshot_replay_diagnostic(raw, ledger)
    folded, _ = fold_supersession_events(raw)

    trials: dict[str, set] = defaultdict(set)
    quality: dict[str, list] = defaultdict(list)
    latency: dict[str, list] = defaultdict(list)
    tokens: dict[str, list] = defaultdict(list)
    qres: dict[str, list] = defaultdict(list)
    errors: Counter = Counter()
    excluded: Counter = Counter()
    paired: list[dict[str, Any]] = []

    for index, row in enumerate(folded):
        if "trial_id" not in row:
            continue
        stamp = row.get("bug_corrupted_by")
        if stamp and stamp not in VERDICT_ONLY_STAMPS:
            excluded[str(stamp)] += 1
            continue
        details = row.get("eval_details") or {}
        for suite, value in (details.get("per_suite_quality") or {}).items():
            trials[suite].add(index)
            if _num(value):
                quality[suite].append(value)
        items = list(details.get("question_results") or [])
        items += list(details.get("scaffold_traces") or [])
        for item in items:
            if not isinstance(item, dict):
                continue
            tc = item.get("task_class") or item.get("suite")
            if not isinstance(tc, str) or not tc:
                continue
            trials[tc].add(index)
            if item.get("error") or item.get("status") == "infra_error":
                errors[tc] += 1
                continue
            if "nothink_correct" in item or "ownthink_tokens" in item:
                paired.append({**item, "task_class": tc})
                continue
            if isinstance(item.get("correct"), bool):
                qres[tc].append(item["correct"])
            if _num(item.get("latency_ms")):
                latency[tc].append(item["latency_ms"])
            if _num(item.get("tokens_generated")):
                tokens[tc].append(item["tokens_generated"])

    table = learn_gating_policy(paired, cfg)
    learned = {c["task_class"]: c for c in table["classes"]}
    classes = []
    for tc in sorted(set(trials) | set(learned)):
        cell = learned.get(tc, {})
        # Accuracy delta only over rows that carry BOTH outcomes for the same question.
        both = [
            p
            for p in paired
            if p["task_class"] == tc
            and isinstance(p.get("nothink_correct"), bool)
            and isinstance(p.get("ownthink_correct"), bool)
            and _num(p.get("ownthink_tokens"))
        ]
        toks = tokens[tc]
        classes.append(
            {
                "task_class": tc,
                "n_trials": len(trials[tc]),
                "n_question_results": len(qres[tc]),
                "n_question_errors": errors[tc],
                "n_paired_nothink_vs_think": cell.get("support", 0),
                "unpaired_accuracy": _mean([float(c) for c in qres[tc]]),
                "mean_suite_quality": _mean(quality[tc]),
                "n_accuracy_delta_pairs": len(both),
                "accuracy_delta_ownthink_minus_nothink": _mean(
                    [float(p["ownthink_correct"]) - float(p["nothink_correct"]) for p in both]
                ),
                "median_latency_ms": statistics.median(latency[tc]) if latency[tc] else None,
                "n_token_observations": len(toks),
                "long_decode_rate_mode_unknown": _mean(
                    [float(t > cfg.overreason_tokens) for t in toks]
                ),
                "nothink_fail_rate": cell.get("nothink_fail_rate"),
                "overreason_rate": cell.get("overreason_rate"),
                "eligible_rate": cell.get("eligible_rate"),
                "verdict": VERDICTS[cell.get("decision", "insufficient_support")],
            }
        )
    return {
        "schema": SCHEMA,
        "journals": shards,
        "snapshot_replay_diagnostic": {
            "input": "raw JSONL rows, shards concatenated in argument order",
            "status": diag.status,
            "bounded_replay_readiness": diag.bounded_replay_readiness,
            "hash_status": diag.hash_status,
            "event_count": diag.event_count,
            "through_trial_id": diag.through_trial_id,
            "journal_max_trial_id": diag.journal_max_trial_id,
            "warnings": list(diag.warnings),
        },
        "excluded_trials_by_stamp": dict(sorted(excluded.items())),
        "learner_table": table,
        "total_paired_support": sum(c["n_paired_nothink_vs_think"] for c in classes),
        "unpaired_classes": [
            c["task_class"] for c in classes if not c["n_paired_nothink_vs_think"]
        ],
        "minimum_paired_trace_schema": MIN_SCHEMA,
        "classes": classes,
    }


def _fmt(v: Any) -> str:
    return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def render_markdown(report: dict[str, Any]) -> str:
    out = ["# Scaffold eligibility: offline journal replay (T4.1)", ""]
    n, unpaired = len(report["classes"]), len(report["unpaired_classes"])
    out += [
        f"**Total paired nothink-vs-ownthink support: {report['total_paired_support']}.** "
        f"{unpaired} of {n} task classes have support=0. A class without enough paired "
        "traces is INSUFFICIENT_PAIRED_SUPPORT, which is neither evidence for nor "
        "against scaffolding.",
        "",
        "## Journal shards",
        "",
    ]
    for s in report["journals"]:
        out += [
            f"- `{s['path']}`",
            f"  - sha256 `{s['sha256']}`",
            f"  - lines {s['line_count']} (unparseable {s['unparseable_lines']}), "
            f"trial rows {s['trial_rows']}, ledger events {s['ledger_events']}",
            f"  - trials {s['trial_id_min']}..{s['trial_id_max']}, "
            f"{s['timestamp_min']} .. {s['timestamp_max']}",
            "  - eras: " + ", ".join(f"{k}: {v}" for k, v in s["era_breakdown"].items()),
        ]
    out += ["", "Eras are the objective-policy stamp on each trial row.", ""]
    out += ["## Snapshot replay diagnostic", ""]
    out += [f"- {k}: {v}" for k, v in report["snapshot_replay_diagnostic"].items()]
    out += ["", "## Excluded trials (after supersession folding)", ""]
    out += [f"- {k}: {v}" for k, v in report["excluded_trials_by_stamp"].items()] or ["- none"]
    cols = [
        "task_class",
        "n_trials",
        "n_question_results",
        "n_question_errors",
        "n_paired_nothink_vs_think",
        "unpaired_accuracy",
        "mean_suite_quality",
        "accuracy_delta_ownthink_minus_nothink",
        "median_latency_ms",
        "n_token_observations",
        "long_decode_rate_mode_unknown",
        "verdict",
    ]
    out += ["", "## Eligibility table", "", "| " + " | ".join(cols) + " |"]
    out += ["|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_fmt(c[k]) for k in cols) + " |" for c in report["classes"]]
    out += [
        "",
        "`unpaired_accuracy`, `mean_suite_quality`, latency and `long_decode_rate_mode_unknown` "
        "(share of decodes above the over-reasoning token threshold) are descriptive only. They "
        "pool different configs and eras, the thinking mode is not recorded, and they do not "
        "affect the verdict.",
        "",
        "## Minimum paired trace schema (needed from T0.2/T1.1 runs)",
        "",
        "```json",
        json.dumps(report["minimum_paired_trace_schema"], indent=2),
        "```",
        "",
        f"A verdict needs at least {report['learner_table']['config']['min_support']} paired rows "
        "per class.",
        "",
        "## Learner output (`learn_gating_policy`)",
        "",
        render_eligibility_markdown(report["learner_table"]).split("\n", 2)[2],
    ]
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--journal", type=Path, action="append", help="repeatable shard path")
    parser.add_argument("--out-dir", type=Path, default=ORCH_ROOT / "orchestration" / "reports")
    parser.add_argument("--stem", default=STEM)
    args = parser.parse_args(argv)
    paths = args.journal or list(DEFAULT_JOURNALS)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"missing journal(s): {missing}", file=sys.stderr)
        return 2
    report = replay(paths)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.stem}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / f"{args.stem}.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"classes={len(report['classes'])} paired_support={report['total_paired_support']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
