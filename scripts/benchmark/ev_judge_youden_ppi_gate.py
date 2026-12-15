#!/usr/bin/env python3
"""Judge-gated retry diagnostics and independently tuned prediction-powered inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

BUDGETS = (1, 2, 3, 5, 10)
LOCAL_JOURNAL = Path("/mnt/raid0/llm/tmp/e23_smoke_1506_1510_archive/autopilot_journal_1.jsonl")


def intervals(successes: int, total: int) -> dict:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("counts must describe a nonempty binomial sample")
    p = successes / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return {
        "wilson": [max(0.0, min(p, center - radius)), min(1.0, max(p, center + radius))],
        "clopper_pearson": [
            float(beta.ppf(0.025, successes, total - successes + 1)) if successes else 0.0,
            float(beta.ppf(0.975, successes + 1, total - successes)) if successes < total else 1.0,
        ],
    }


def youden_diagnostic(tp: int, fp: int, tn: int, fn: int) -> dict:
    counts = (tp, fp, tn, fn)
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in counts):
        raise ValueError("counts must be nonnegative integers")
    n = sum(counts)
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("both gold classes are required")
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    j, fpr, p = tpr + tnr - 1, 1 - tnr, (tp + fp) / n
    curve = {
        str(k): {"judge_pass_rate": 1 - (1 - p) ** k, "inflation_vs_k1": 1 - (1 - p) ** k - p}
        for k in BUDGETS
    }
    return {
        "counts": dict(tp=tp, fp=fp, tn=tn, fn=fn),
        "sensitivity": tpr,
        "specificity": tnr,
        "fpr": fpr,
        "youden_j": j,
        "sensitivity_ci": intervals(tp, tp + fn),
        "specificity_ci": intervals(tn, tn + fp),
        "k1_pass_rate": p,
        "k1_pass_rate_ci": intervals(tp + fp, n),
        "retry_curve": curve,
        "curve_assumptions": "independent identically distributed attempts; report is any judge PASS",
        "gate": "UNSAFE_FOR_RETRY_GATE" if j <= 0 or (j < 0.3 and fpr >= 0.2) else "NOT_FLAGGED",
        "gate_policy": "unsafe if J <= 0 or J < 0.3 and FPR >= 0.2; heuristic, not authorization",
    }


def _binary(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) == 0 or not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must be a nonempty binary vector")
    return arr.astype(float)


def ppi_estimate(
    pool: object, gold: object, judged: object, tune_gold: object, tune_judged: object
) -> dict:
    """Independent i.i.d. target-population samples; tuning split independent of both means.

    Conditional on tuning, the estimate is unbiased. A union-bound Hoeffding
    interval remains valid for any independently selected (bounded) coefficient.
    """
    x, y, z = _binary(pool, "pool"), _binary(gold, "gold"), _binary(judged, "judged")
    ty, tz = _binary(tune_gold, "tune_gold"), _binary(tune_judged, "tune_judged")
    if len(y) != len(z) or len(ty) != len(tz) or len(ty) < 2:
        raise ValueError("paired samples must match; tuning requires at least two rows")
    variance = float(np.var(tz, ddof=1))
    cov = float(np.cov(ty, tz, ddof=1)[0, 1])
    lam = float(np.clip(cov / (variance * (1 + len(y) / len(x))), 0, 1)) if variance else 0.0
    estimate = float(np.mean(y - lam * z) + lam * np.mean(x))
    # Allocate alpha/2 to each independent sample, two-sided Hoeffding.
    radius = math.sqrt(math.log(80) / (2 * len(y))) * (1 + lam)
    radius += lam * math.sqrt(math.log(80) / (2 * len(x)))
    return {
        "estimate": estimate,
        "ci95": [max(0.0, estimate - radius), min(1.0, estimate + radius)],
        "lambda_hat": lam,
        "n_pool": len(x),
        "n_gold": len(y),
        "n_tune": len(ty),
        "interval": "finite-sample Hoeffding union bound; independent tuning, gold and pool",
        "assumptions": "independent representative i.i.d. loops; gold is correct; fixed retry budget and selection rule",
    }


def simulate(rng: np.random.Generator, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    truth = rng.random((n, k)) < 0.55
    judge = np.where(truth, rng.random((n, k)) < 0.8, rng.random((n, k)) < 0.35)
    selected = np.where(judge.any(axis=1), judge.argmax(axis=1), k - 1)
    return truth[np.arange(n), selected], judge[np.arange(n), selected]


def local_records(path: Path) -> dict:
    result = {
        "source": str(path),
        "label": "local records",
        "paired_gold_judge_rows": 0,
        "status": "not found",
    }
    if not path.exists():
        return result
    counts = [0, 0, 0, 0]
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for row in record.get("eval_details", {}).get("question_results", []):
            gold, judge = row.get("correct"), row.get("judge_pass")
            if isinstance(gold, bool) and isinstance(judge, bool):
                counts[0 if gold and judge else 1 if judge else 2 if not gold else 3] += 1
    result["paired_gold_judge_rows"] = sum(counts)
    result["status"] = (
        "paired labels found"
        if sum(counts)
        else "no explicit paired correct/judge_pass labels; no judge inferred"
    )
    if counts[0] + counts[3] and counts[1] + counts[2]:
        result["diagnostic"] = youden_diagnostic(*counts)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(20261215)
    gold, judged = simulate(rng, 100000, 1)
    diagnostic = youden_diagnostic(
        int(np.sum(gold & judged)),
        int(np.sum(~gold & judged)),
        int(np.sum(~gold & ~judged)),
        int(np.sum(gold & ~judged)),
    )
    fixtures = {}
    for k in BUDGETS:
        gy, gz = simulate(rng, 2000, k)
        ty, tz = simulate(rng, 1000, k)
        py, pz = simulate(rng, 100000, k)
        estimate = ppi_estimate(pz, gy, gz, ty, tz)
        fixtures[str(k)] = {
            "label": "synthetic",
            "ground_truth_selected": float(py.mean()),
            "naive_judge_pass_rate": float(pz.mean()),
            "ppi": estimate,
            "naive_minus_truth": float(pz.mean() - py.mean()),
            "ppi_minus_truth": float(estimate["estimate"] - py.mean()),
        }
    receipt = {
        "task": "EV-JUDGE-YOUDEN-PPI-GATE-1",
        "synthetic_diagnostic": diagnostic,
        "synthetic_optional_stopping": fixtures,
        "local_gold": local_records(LOCAL_JOURNAL),
        "caveat": "intake-4102 is abstract-only; paper derivations and implementation unverified. Synthetic results are not a replication.",
        "estimand": "true correctness of the final selected attempt, including the last attempt when no judge passes",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
