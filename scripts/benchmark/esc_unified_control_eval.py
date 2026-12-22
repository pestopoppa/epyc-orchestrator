#!/usr/bin/env python3
"""Versioned offline fleet replay planner and fail-closed receipt evaluator.

No transport or inference client is provided. Independent continuations must be
collected elsewhere with the emitted assignments and imported as JSON receipts.
Inference, warm preparation and failed work are all charged per assignment.
Statistics use independent tasks, never calls or repeated route/budget cells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

VERSION = "esc-control/v1"
ROUTES = {"R1": (8070, 8083), "R2": (8083, 8074), "R3": (8074, 8070)}
BUDGETS = (128, 384, 2048)
ARMS = ("current", "text", "verbatim_selector", "latent", "probe_shadow")
CACHE_STATES = ("COLD", "WARM")
CACHE_GATE = "LLAMA-DSV4-CACHE-CLEAR-COMPRESSED-1"
COST_FIELDS = (
    "source",
    "recipient",
    "queue",
    "tools",
    "packet",
    "selector",
    "capture",
    "probe",
    "alignment",
    "injection",
    "top_up",
    "cache_prepare",
    "restore_save",
    "aborted",
)
PROVENANCE_FIELDS = ("model", "adapter", "drafter", "template", "build", "sampling", "placement")
MAX_EPISODE_S = 600.0


def sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def is_hash(value) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def warm_cache_qualified(receipt: dict | None, build: str) -> bool:
    """Require matching isolated candidate, both slots and both state precisions."""
    if (
        not isinstance(receipt, dict)
        or not is_hash(build)
        or receipt.get("gate") != CACHE_GATE
        or receipt.get("build") != build
    ):
        return False
    if receipt.get("passed") is not True or receipt.get("slots") != 2:
        return False
    checks = receipt.get("checks", [])
    if (
        not isinstance(checks, list)
        or not checks
        or any(
            not isinstance(c, dict)
            or not is_hash(c.get("before"))
            or c.get("before") != c.get("after")
            or c.get("continuation_matches") is not True
            for c in checks
        )
    ):
        return False
    for precision in ("q8_0", "f16"):
        for slot in (0, 1):
            if not any(
                c.get("precision") == precision
                and c.get("slot") == slot
                and is_hash(c.get("before"))
                and c.get("before") == c.get("after")
                and c.get("continuation_matches") is True
                for c in checks
            ):
                return False
    return True


def plan(manifest: dict) -> list[dict]:
    if manifest.get("version") != VERSION:
        raise ValueError("unsupported protocol version")
    if manifest.get("operational_budget") != 2048:
        raise ValueError("v1 operational budget is frozen at 2048")
    if manifest.get("delegation_result_cache") is not False:
        raise ValueError("delegation result cache must be disabled")
    if any(not is_hash(manifest.get(k)) for k in ("tools", "grader")):
        raise ValueError("freeze identical tools and blind grade rules")
    if any(not is_hash(manifest.get("representations", {}).get(str(a))) for a in range(5)):
        raise ValueError("freeze each representation/selector/probe artifact on development data")
    for endpoint in (8070, 8083, 8074):
        provenance = manifest["fleet"][str(endpoint)]
        if any(not is_hash(provenance.get(k)) for k in PROVENANCE_FIELDS):
            raise ValueError("fleet provenance must pin all serving controls by hash")
    tasks = manifest["tasks"]
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("nonempty unique task population required")
    families: dict[str, str] = {}
    cells = []
    for task in tasks:
        split = task["split"]
        if split not in {"development", "calibration", "test"}:
            raise ValueError("invalid task split")
        if families.setdefault(task["family"], split) != split:
            raise ValueError("problem family overlaps sealed splits")
        if not is_hash(task["snapshot"]) or task["snapshot"] != sha(task.get("files", {})):
            raise ValueError("frozen task snapshot content hash required")
        for span in task.get("edit_spans", []):
            body = task["files"][span["path"]].splitlines(keepends=True)
            if span["start"] < 1 or span["end"] < span["start"] or span["end"] > len(body):
                raise ValueError("invalid mandatory edit span")
            exact = "".join(body[span["start"] - 1 : span["end"]])
            if span["text"] != exact:
                raise ValueError("edit span differs from frozen snapshot")
        for route, (source, target) in ROUTES.items():
            trace = task["traces"][route]
            if not 2 <= len(trace["turns"]) <= 6 or not trace.get("checkpoint"):
                raise ValueError("trace needs 2–6 pre-switch turns and checkpoint")
            if not trace.get("source_prompt") or not trace.get("failure_state"):
                raise ValueError("source prompt and failure state required")
            trace_hash = sha(trace)
            for arm in range(5):
                for budget in BUDGETS:
                    for cache in CACHE_STATES:
                        blocked = (
                            target == 8074
                            and cache == "WARM"
                            and arm != 0
                            and not warm_cache_qualified(
                                manifest.get("cache_qualification"),
                                manifest["fleet"]["8074"]["build"],
                            )
                        )
                        cell = {
                            "version": VERSION,
                            "task": task["id"],
                            "split": split,
                            "snapshot": task["snapshot"],
                            "route": route,
                            "source": source,
                            "target": target,
                            "trace": trace_hash,
                            "checkpoint": trace["checkpoint"],
                            "arm": arm,
                            "budget": budget,
                            "cache": cache,
                            "seed": manifest["seed"],
                            "fleet": sha(manifest["fleet"]),
                            "representation": manifest["representations"][str(arm)],
                            "tools": manifest["tools"],
                            "grader": manifest["grader"],
                            "delegation_result_cache": False,
                            "mode": "fixed_switch_shadow" if arm == 4 else "fixed_switch",
                            "status": "CACHE_UNQUALIFIED" if blocked else "ASSIGNED",
                            # Arm 0 keeps the current DS41F workaround even in WARM-labelled cells.
                            "recipient_cache": not (target == 8074 and arm == 0),
                            "initial_cache": "empty" if cache == "COLD" else "task_prefix_only",
                            "isolated_candidate": arm != 0,
                        }
                        cell["assignment"] = sha(cell)
                        cells.append(cell)
    return cells


def holm(pvalues: dict[int, float], alpha: float = 0.05) -> dict[int, bool]:
    if not pvalues or any(not math.isfinite(p) or not 0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("invalid p-values")
    result = dict.fromkeys(pvalues, False)
    for i, (arm, pvalue) in enumerate(sorted(pvalues.items(), key=lambda item: (item[1], item[0]))):
        if pvalue > alpha / (len(pvalues) - i):
            break
        result[arm] = True
    return result


def upper_budget_clear(rows: list[dict]) -> bool:
    upper = [r for r in rows if r["budget"] == 2048]
    return bool(upper) and sum(r["censored"] for r in upper) / len(upper) <= 0.05


def paired_bounds(pairs: list[tuple[bool, bool, float, float]], alpha: float) -> dict:
    """Conservative finite-sample Hoeffding bounds, clustered at task level.

    Pair: control pass, candidate pass, control WHOLE-episode s, candidate s.
    Quality differences lie in [-1,1]. For the joint cost test,
    .9*control - candidate lies in [-600,540]. Its positive lower bound
    proves >=10% ratio-of-mean savings. Both are one-sided tests; the max
    p-value is an intersection-union test, also across destinations/cache.
    """
    if not pairs:
        raise ValueError("no independent paired tasks")
    n = len(pairs)
    quality = sum(int(c) - int(b) for b, c, _, _ in pairs) / n
    baseline = sum(b for _, _, b, _ in pairs) / n
    contrast = sum(0.9 * b - c for _, _, b, c in pairs) / n
    if baseline <= 0 or any(
        not 0 < b <= MAX_EPISODE_S or not 0 < c <= MAX_EPISODE_S for _, _, b, c in pairs
    ):
        raise ValueError("latency outside predeclared episode bounds")
    q_p = math.exp(-n * max(0, quality + 0.02) ** 2 / 2)
    cost_range = 1.9 * MAX_EPISODE_S
    cost_p = math.exp(-2 * n * max(0, contrast) ** 2 / cost_range**2)
    radius = math.sqrt(math.log(1 / alpha) / (2 * n))
    return {
        "tasks": n,
        "quality_difference": quality,
        "quality_lb": quality - 2 * radius,
        "savings_lb": 0.1 + (contrast - cost_range * radius) / baseline,
        "p": max(q_p, cost_p),
    }


def evaluate(manifest: dict, receipts: list[dict]) -> dict:
    cells = plan(manifest)
    expected = {c["assignment"]: c for c in cells if c["split"] == "test"}
    by_id = {}
    generations = set()
    for row in receipts:
        ident = row["assignment"]
        if ident not in expected or ident in by_id:
            raise ValueError("unexpected or duplicate assignment")
        cell = expected[ident]
        if any(row.get(k) != v for k, v in cell.items() if k != "status"):
            raise ValueError("receipt differs from frozen assignment")
        if cell["status"] != "ASSIGNED":
            raise ValueError("warm-cache gate refused this assignment")
        if row.get("status") not in {"PASS", "FAIL", "TIMEOUT", "NOT_RUN"}:
            raise ValueError("invalid outcome status")
        if row["status"] == "NOT_RUN":
            by_id[ident] = row
            continue
        gid = row.get("generation_id")
        if not gid or gid in generations or row.get("fresh") is not True:
            raise ValueError("budgets require fresh independent continuations")
        generations.add(gid)
        if (
            row.get("requested_budget") != cell["budget"]
            or not 0 <= row["generated_tokens"] <= cell["budget"]
        ):
            raise ValueError("actual recipient cap differs (thinking included)")
        if not 1 <= row.get("recipient_turns", 0) <= 2:
            raise ValueError("recipient exceeds two tool-bearing turns")
        if type(row.get("censored")) is not bool or not is_hash(row.get("grade_receipt")):
            raise ValueError("censoring and blind grade receipt required")
        if row.get("finish_reason") not in {"stop", "length", "timeout", "error"}:
            raise ValueError("finish reason required")
        if type(row.get("thinking_closed")) is not bool:
            raise ValueError("thinking termination must be observed")
        if (
            row["finish_reason"] == "length"
            or not row["thinking_closed"]
            or row["generated_tokens"] == cell["budget"]
        ) and not row["censored"]:
            raise ValueError("length/unclosed-thinking censoring cannot be hidden")
        blocks = row.get("rendered_blocks")
        if (
            not isinstance(blocks, list)
            or not blocks
            or any(
                not isinstance(b.get("text"), str)
                or type(b.get("tokens")) is not int
                or b["tokens"] < 0
                for b in blocks
            )
        ):
            raise ValueError("actual rendered blocks and destination token counts required")
        if row["arm"] > 0:
            task = next(t for t in manifest["tasks"] if t["id"] == row["task"])
            rendered = "\n".join(b["text"] for b in blocks)
            if any(span["text"] not in rendered for span in task.get("edit_spans", [])):
                raise ValueError("mandatory verbatim edit-site evidence missing")
        costs = row["costs_s"]
        if any(
            k not in costs
            or not isinstance(costs[k], (int, float))
            or not math.isfinite(costs[k])
            or costs[k] < 0
            for k in COST_FIELDS
        ):
            raise ValueError("missing/invalid cost measurements; unknown is not zero")
        elapsed = row["elapsed_s"]
        if (
            not math.isfinite(elapsed)
            or not 0 < elapsed <= MAX_EPISODE_S
            or elapsed + 1e-6 < sum(costs[k] for k in COST_FIELDS)
        ):
            raise ValueError("whole-episode cost omits charged work or exceeds cap")
        by_id[ident] = row
    complete = (
        bool(expected)
        and len(by_id) == len(expected)
        and all(r["status"] != "NOT_RUN" for r in by_id.values())
        and all(c["status"] == "ASSIGNED" for c in expected.values())
    )
    result = {
        "version": VERSION,
        "decision": "INCONCLUSIVE",
        "assigned": len(expected),
        "received": len(by_id),
        "complete": complete,
        "comparisons": {},
        "cache_strata": {},
        "budget_strata": {},
        "assignment_statuses": {
            status: sum(
                by_id.get(ident, {}).get("status", "NOT_RUN") == status for ident in expected
            )
            for status in ("PASS", "FAIL", "TIMEOUT", "NOT_RUN")
        },
        "assigned_pass_rate": sum(r["status"] == "PASS" for r in by_id.values()) / len(expected)
        if expected
        else None,
    }
    if (
        not complete
        or manifest.get("calibration_passed") is not True
        or manifest.get("backend_correctness_passed") is not True
    ):
        return result
    groups = defaultdict(list)
    for row in by_id.values():
        groups[(row["route"], row["cache"], row["arm"])].append(row)
    for key, rows in groups.items():
        ordered = sorted(r["elapsed_s"] for r in rows)
        result["cache_strata"]["/".join(map(str, key))] = {
            "upper_budget_clear": upper_budget_clear(rows),
            "assigned": len(rows),
            "pass_rate": sum(r["status"] == "PASS" for r in rows) / len(rows),
            "p50_s": ordered[math.ceil(0.5 * len(ordered)) - 1],
            "p95_s": ordered[math.ceil(0.95 * len(ordered)) - 1],
        }
    for route in ROUTES:
        for cache in CACHE_STATES:
            for arm in range(5):
                for budget in BUDGETS:
                    rows = [r for r in groups[(route, cache, arm)] if r["budget"] == budget]
                    ordered = sorted(r["elapsed_s"] for r in rows)
                    result["budget_strata"][f"{route}/{cache}/{arm}/{budget}"] = {
                        "assigned": len(rows),
                        "pass_rate": sum(r["status"] == "PASS" for r in rows) / len(rows),
                        "generated_tokens": sum(r["generated_tokens"] for r in rows),
                        "p50_s": ordered[math.ceil(0.5 * len(ordered)) - 1],
                        "p95_s": ordered[math.ceil(0.95 * len(ordered)) - 1],
                    }
    # Descriptive Arm1-vs-current anchor: never part of the advanced-arm family.
    result["control_anchor"] = {
        f"{route}/{cache}": {
            "elapsed_s": sum(
                r["elapsed_s"] for r in groups[(route, cache, 1)] if r["budget"] == 2048
            ),
            "current_elapsed_s": sum(
                r["elapsed_s"] for r in groups[(route, cache, 0)] if r["budget"] == 2048
            ),
        }
        for route in ROUTES
        for cache in CACHE_STATES
    }
    pvalues = {}
    for arm in (2, 3, 4):
        stats = {}
        for route in ROUTES:
            for cache in CACHE_STATES:
                control = {r["task"]: r for r in groups[(route, cache, 1)] if r["budget"] == 2048}
                candidate = {
                    r["task"]: r for r in groups[(route, cache, arm)] if r["budget"] == 2048
                }
                pairs = [
                    (
                        r["status"] == "PASS",
                        candidate[t]["status"] == "PASS",
                        r["elapsed_s"],
                        candidate[t]["elapsed_s"],
                    )
                    for t, r in control.items()
                ]
                # Simultaneous conservative bounds for 3 arms x 6 route/cache strata x 2 endpoints.
                bounds = paired_bounds(pairs, 0.05 / 36)
                bounds["censoring_clear"] = all(
                    upper_budget_clear(groups[(route, cache, a)]) for a in (1, arm)
                )
                stats[f"{route}/{cache}"] = bounds
        pvalues[arm] = max(s["p"] if s["censoring_clear"] else 1.0 for s in stats.values())
        result["comparisons"][arm] = stats
    rejected = holm(pvalues)
    winners = [
        a
        for a in (2, 3, 4)
        if rejected[a]
        and all(
            s["quality_lb"] >= -0.02 and s["savings_lb"] >= 0.1
            for s in result["comparisons"][a].values()
        )
    ]
    result["holm"] = rejected
    result["decision"] = (
        f"BOUNDED_VALIDATION_ARM_{winners[0]}" if winners else "RETAIN_CONTROL_INCONCLUSIVE"
    )
    result["production_promotion"] = False
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "evaluate"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.mode == "evaluate" and not args.receipts:
        parser.error("evaluate requires --receipts")
    output = (
        plan(manifest)
        if args.mode == "plan"
        else evaluate(manifest, json.loads(args.receipts.read_text()))
    )
    print(json.dumps(output, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
