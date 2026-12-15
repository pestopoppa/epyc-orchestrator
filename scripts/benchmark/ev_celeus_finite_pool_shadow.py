"""Offline finite-pool shadow; no production verdicts or model calls.

Each one-sided fixed-bet wealth is a nonnegative test martingale at the true
pool mean. Its monotonicity in theta gives a conservative cell enclosure.
The two tests each spend alpha/2. Floating-point comparisons retain a cell
unless rejection clears a deliberately conservative numerical margin.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path


FIXTURE = Path(
    "/mnt/raid0/llm/views/epyc-inference-research-main/data/typed_decisions/cj15_judge_cascade_v1/source_records.jsonl"
)
FIXTURE_SHA256 = "01f2c0cedc015413bb8f64dbd88f03593c547d04cf1c86b3f231401fbd88060c"


def acquisition_probabilities(scores, beta):
    """Mix normalized predictable scores with beta-uniform exploration."""
    if not scores or not 0 < beta <= 1 or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("invalid acquisition inputs")
    total = sum(scores)
    if not math.isfinite(total):
        raise ValueError("invalid score total")
    n = len(scores)
    return [beta / n + (1 - beta) * (x / total if total else 1 / n) for x in scores]


def enclosure(history, grid_size, alpha, beta, feasible=(0.0, 1.0)):
    """Enclose every unrejected continuous theta, intersecting pool feasibility.

    For each interval, plus-wealth decreases and minus-wealth increases in
    theta. Evaluating their respective minima at opposite endpoints proves
    rejection of the *whole* cell; uncertain cells are retained. The bound is
    valid for these candidate-independent predictable bets, not arbitrary bets.
    """
    if grid_size < 1 or not 0 < alpha < 1 or not 0 < beta <= 1:
        raise ValueError("invalid confidence parameters")
    lo, hi = feasible
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi <= 1):
        return (0.0, 1.0), True
    scale = 1 + 1 / beta
    threshold = math.log(2 / alpha)
    cells = []
    for j in range(grid_size):
        left, right = j / grid_size, (j + 1) / grid_size
        if right < lo or left > hi:
            continue
        # Log factors are bounded away from zero by the half-sized bet.
        plus = math.fsum(math.log1p(0.5 * (s - right) / scale) for s in history)
        minus = math.fsum(math.log1p(0.5 * (left - s) / scale) for s in history)
        margin = 1e-10 * (1 + len(history))
        if max(plus, minus) <= threshold + margin:
            cells.append((max(lo, left), min(hi, right)))
    if not cells:
        return (0.0, 1.0), True
    return (
        max(0.0, math.nextafter(cells[0][0], -math.inf)),
        min(1.0, math.nextafter(cells[-1][1], math.inf)),
    ), False


def replay(labels, surrogates, *, seed=1, beta=0.4, alpha=0.05, grid_size=20, target_width=0.3):
    if (
        not labels
        or len(labels) != len(surrogates)
        or any(type(x) is not int or x not in (0, 1) for x in labels)
    ):
        raise ValueError("expected a nonempty binary pool")
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in surrogates):
        raise ValueError("invalid surrogates")
    rng = random.Random(seed)
    remaining = list(range(len(labels)))
    revealed, history, trajectory = {}, [], []
    n = len(labels)
    failed = False
    running = (0.0, 1.0)
    for _ in range(n):
        # Scores depend only on fixed surrogate values, never unseen labels.
        q = acquisition_probabilities([abs(surrogates[i] - 0.5) for i in remaining], beta)
        k = rng.choices(range(len(remaining)), weights=q, k=1)[0]
        i = remaining[k]
        actual_q = q[k] / sum(q)  # random.choices normalizes its weights
        base = (sum(revealed.values()) + sum(surrogates[j] for j in remaining)) / n
        signal = base + (labels[i] - surrogates[i]) / (n * actual_q)
        history.append(signal)
        revealed[i] = labels[i]
        remaining.pop(k)
        feasible = (sum(revealed.values()) / n, (sum(revealed.values()) + len(remaining)) / n)
        interval, invalid = enclosure(history, grid_size, alpha, beta, feasible)
        failed |= invalid
        running = (max(running[0], interval[0]), min(running[1], interval[1]))
        failed |= running[0] > running[1]
        if failed:
            interval = (0.0, 1.0)
        else:
            interval = running
        trajectory.append(
            {
                "index": i,
                "probability": actual_q,
                "floor": beta / (len(remaining) + 1),
                "signal": signal,
                "interval": interval,
                "fail_closed": failed,
            }
        )
        if not failed and interval[1] - interval[0] <= target_width:
            break
    return {
        "n": n,
        "true_mean": sum(labels) / n,
        "labels_used": len(trajectory),
        "interval": trajectory[-1]["interval"],
        "trajectory": trajectory,
    }


def cost_accounting(n, labels_used, *, surrogate_unit, ci_unit, retry_unit, oracle_unit, retries=0):
    values = (surrogate_unit, ci_unit, retry_unit, oracle_unit)
    if (
        n <= 0
        or not 0 <= labels_used <= n
        or retries < 0
        or any(not math.isfinite(x) or x < 0 for x in values)
        or oracle_unit <= 0
    ):
        raise ValueError("invalid costs")
    components = {
        "surrogate": n * surrogate_unit,
        "ci": labels_used * ci_unit,
        "retries": retries * retry_unit,
        "oracle": labels_used * oracle_unit,
    }
    total = sum(components.values())
    baseline = n * oracle_unit
    return {
        "units": "assumed oracle-label equivalents",
        "components": components,
        "total": total,
        "baseline": baseline,
        "full_budget_savings_percent": 100 * (baseline - total) / baseline,
    }


def cj16_replay():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("frozen fixture digest mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    labels = [int(x) for row in rows for x in row["expected_criterion_verdicts"]]
    # Constant, predeclared proxy: no access to the frozen labels.
    result = replay(labels, [0.5] * len(labels))
    result["fixture"] = {
        "sha256": FIXTURE_SHA256,
        "rows": len(rows),
        "split": "calibration_reference",
        "label": "frozen expected criterion verdict",
        "surrogate": "constant 0.5; no live calls",
    }
    result["cost"] = cost_accounting(
        len(labels),
        result["labels_used"],
        surrogate_unit=0.1,
        ci_unit=0.05,
        retry_unit=1,
        oracle_unit=1,
        retries=0,
    )
    return result


def make_receipt():
    stress = {}
    for name, labels in [
        ("boundary_zero", [0] * 8),
        ("boundary_one", [1] * 8),
        ("between_grid", [1, 0, 0, 0, 0, 0, 0, 0]),
    ]:
        result = replay(labels, [0.5] * len(labels), grid_size=10, target_width=0)
        stress[name] = {
            "true_mean": result["true_mean"],
            "steps": result["labels_used"],
            "all_steps_cover": all(
                x["interval"][0] <= result["true_mean"] <= x["interval"][1]
                for x in result["trajectory"]
            ),
        }
    interval, failed = enclosure([], 10, 0.05, 0.4, (0.8, 0.2))
    stress["empty_intersection"] = {"fail_closed": failed, "interval": interval}
    return {
        "study": "EV-CELEUS-FINITE-POOL-SHADOW-1",
        "mode": "offline_observe_only",
        "guarantee": "finite-pool mean; conditional on fixed losses and predictable sampling; not population coverage",
        "stress": stress,
        "cj16_fixture_replay": cj16_replay(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    receipt = make_receipt()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"stress": receipt["stress"], "cost": receipt["cj16_fixture_replay"]["cost"]}))


if __name__ == "__main__":
    main()
