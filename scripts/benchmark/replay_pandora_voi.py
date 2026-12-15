#!/usr/bin/env python3
"""Read-only persisted-data audit and separately labeled Gaussian VoI stress replay."""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.routing.pandora_voi import (  # noqa: E402
    Case,
    abstention_metrics,
    chronological_split,
    conformal_threshold,
    ece,
    evaluate,
    expected_improvement,
)

COSTS = [0.005, 0.01, 0.025, 0.05, 0.10]


def synthetic_cases(n=6000, seed=260820316, heavy_tail=False):
    """Independent two-route scores: one safe route, one uncertain route.

    Alternating easy/close decisions; no persisted rows or outcomes enter this
    generator. g is a perfect reward oracle ONLY in this artificial experiment.
    Heavy tails are a variance-matched Student-t(3), not Gaussian evidence.
    """
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        cheap = 0.49 if i % 2 else 0.1
        noise = rng.gauss(0, 0.12)
        if heavy_tail:
            chi = sum(rng.gauss(0, 1) ** 2 for _ in range(3))
            noise = 0.12 * rng.gauss(0, 1) / math.sqrt(chi)
        f = {"safe": 0.5, "scout": cheap}
        g = {"safe": 0.5, "scout": cheap + noise}
        cases.append(Case(str(i), f"{i:08d}", f, g, g))
    return cases


def log_audit(paths):
    """Audit entire JSONL files without retaining prompts/answers in receipts.

    Pair detection is deliberately schema-specific; key names alone cannot
    establish that arbitrary nested scores are paired per-request estimates.
    """
    audits = []
    for path in paths:
        entry = {
            "path": str(path),
            "records": 0,
            "malformed": 0,
            "explicit_aligned_f_g_reward_vectors": 0,
            "top_level_keys": {},
        }
        keys = Counter()
        if not path.exists():
            entry["missing"] = True
        else:
            with path.open() as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeError):
                        entry["malformed"] += 1
                        continue
                    if not isinstance(row, dict):
                        entry["malformed"] += 1
                        continue
                    entry["records"] += 1
                    keys.update(row.keys())
                    if all(isinstance(row.get(k), dict) and row[k] for k in ("f", "g", "reward")):
                        if row["f"].keys() == row["g"].keys() == row["reward"].keys():
                            entry["explicit_aligned_f_g_reward_vectors"] += 1
            entry["top_level_keys"] = dict(keys)
        audits.append(entry)
    return audits


def empirical_audit(db):
    connection = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    with connection:
        rows = connection.execute(
            "SELECT id, created_at, updated_at, action, q_value, outcome, assigned_role, "
            "sub_decision FROM memories WHERE action_type='routing' ORDER BY created_at,id"
        ).fetchall()
        total = connection.execute("SELECT count(*) FROM memories").fetchone()[0]
    connection.close()
    usable, outcomes, roles, subdecisions = [], Counter(), Counter(), Counter()
    nonempty_assigned = 0
    for identity, created, updated, action, q, outcome, assigned, sub in rows:
        outcomes[str(outcome)] += 1
        roles[str(assigned or action)] += 1
        subdecisions[str(sub)] += 1
        nonempty_assigned += bool(assigned)
        if outcome in ("success", "failure") and q is not None and math.isfinite(q) and 0 <= q <= 1:
            usable.append((identity, created, updated, action, q, int(outcome == "success")))
    # Earliest rows calibrate; equal timestamps never straddle the split.
    k = max(1, int(0.4 * len(usable)))
    while k < len(usable) and usable[k][1] == usable[k - 1][1]:
        k += 1
    cal, test = usable[:k], usable[k:]
    result = {
        "database": str(db),
        "sqlite_mode": "ro; query_only=ON",
        "all_memories_n": total,
        "routing_rows_n": len(rows),
        "usable_binary_outcomes_n": len(usable),
        "excluded_n": len(rows) - len(usable),
        "outcomes": dict(outcomes),
        "roles": dict(roles),
        "assigned_role_nonempty_n": nonempty_assigned,
        "sub_decision_counts": dict(subdecisions),
        "paired_sidecar_vectors_n": 0,
        "routing_regret": None,
        "total_routing_cost": None,
        "limitation": "Chosen-action snapshots only; no per-request f/g vectors or counterfactual "
        "route rewards. q_value is mutable and may incorporate its own outcome or later updates. "
        "Chronological row splitting cannot make these snapshots prospective predictions. "
        "ECE and abstention below are retrospective diagnostics, not causal routing evidence.",
    }
    if not cal or not test:
        result["unavailable"] = "insufficient chronological binary labeled rows"
        return result
    # IDs must be disjoint even though SQLite memories has no primary-key constraint.
    if {r[0] for r in cal} & {r[0] for r in test}:
        raise ValueError("persisted calibration/test identity overlap")
    threshold = conformal_threshold([1 - r[4] for r in cal])
    residuals = [r[5] - r[4] for r in cal]
    mu = mean(residuals)
    sigma = math.sqrt(sum((x - mu) ** 2 for x in residuals) / max(1, len(cal) - 1))
    failures = [r[5] == 0 for r in test]
    result.update(
        calibration_n=len(cal),
        test_n=len(test),
        calibration_end=cal[-1][1],
        test_start=test[0][1],
        identity_overlap_n=0,
        retrospective_q_ece=ece([r[4] for r in test], [r[5] for r in test]),
        cal_rows_updated_after_cal_end=sum(r[2] > cal[-1][1] for r in cal),
        conformal_threshold=threshold,
        residual_proxy={
            "mu": mu,
            "sigma": sigma,
            "meaning": "binary chosen-action outcome minus stored Q; NOT g-f",
        },
    )
    comparisons = []
    for cost in COSTS:
        for method in (
            "pandora_outcome_proxy",
            "always_g",
            "never_g",
            "ure_threshold",
            "ure_conformal",
        ):
            flags = []
            for r in test:
                # Hypothetical known outside route of value .5; no such route is observed.
                m = r[4] + mu
                gain = expected_improvement(m, sigma, 0.5) - max(m - 0.5, 0)
                flags.append(
                    method == "always_g"
                    or (method == "pandora_outcome_proxy" and gain > cost)
                    or (method == "ure_threshold" and r[4] < 0.6)
                    or (method == "ure_conformal" and 1 - r[4] > threshold)
                )
            comparisons.append(
                {
                    "cost": cost,
                    "method": method,
                    "hypothetical_inspection_rate": mean(flags),
                    "inspection_spend_only": cost * mean(flags),
                    "regret": None,
                    "total_cost": None,
                    **abstention_metrics(flags, failures),
                }
            )
    result["proxy_abstention_comparison"] = comparisons
    result["proxy_warning"] = (
        "Pandora proxy assumes an unobserved constant .5 alternative and outcome "
        "revelation as inspection; never interpret as empirical sidecar routing replay."
    )
    return result


def main():
    from src.config import get_config

    paths = get_config().paths
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paths.llm_root / "epyc-orchestrator")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root
    empirical = empirical_audit(root / "orchestration/repl_memory/sessions/episodic.db")
    logs = log_audit(
        sorted((root / "orchestration").glob("autopilot_journal*.jsonl"))
        + [root / "logs/seeding_diagnostics.jsonl"]
    )
    stress = {}
    for name, heavy in (("gaussian", False), ("student_t3", True)):
        cal, test = chronological_split(synthetic_cases(heavy_tail=heavy))
        stress[name] = evaluate(cal, test, COSTS)
        stress[name]["source"] = (
            "synthetic; g equals reward by construction; unclipped continuous utility"
        )
        stress[name]["ece_caveat"] = (
            "Clipped utility calibration diagnostic; utility is not binary correctness"
        )
    report = {
        "box": "ROUTE-PANDORA-VOI-REPLAY-1",
        "paper": "https://arxiv.org/abs/2608.20316v2",
        "policy": "Independent per-route Gaussian residual; descending reservation ordering; "
        "positive one-step VoI; sealed routes selectable. Myopic NI approximation, not paper Algorithm 1.",
        "cost_levels": COSTS,
        "metric_contract": "Synthetic regret uses full reward vectors. inspection_rate is boxes/request; "
        "total_cost = regret + cost * inspection_rate. Abstention means any inspection; positive label "
        "is cheap argmax suboptimal (empirical proxy: chosen action failure). Null precision/recall "
        "means zero denominator. URE comparators reproduce threshold and finite-sample quantile "
        "contracts using 1-max(f), not full URE multi-signal inference.",
        "empirical_episodic_log_audit": empirical,
        "persisted_log_audit": logs,
        "synthetic_stress": stress,
        "verdict": "CONDITIONAL",
        "verdict_reason": "Offline math and synthetic diagnostics only. "
        "No GO for deployment without timestamped pre-outcome paired f/g vectors, observed inspection "
        "costs, held-out rewards, and counterfactual route evaluation. Heavy-tail/model misspecification "
        "is reported without an unconditional lower-envelope guarantee.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "verdict": report["verdict"],
                "routing_rows": empirical["routing_rows_n"],
                "calibration_n": empirical.get("calibration_n"),
                "test_n": empirical.get("test_n"),
            }
        )
    )


if __name__ == "__main__":
    main()
