"""Validate offline TD-1d.0 receipts. A is JSON mode and B is native id_only.

Receipts declare n_reps, arm_order (one letter per run), worker_models (A/B),
and paired_latency_speedup (A/B latency ratio) and paired_accuracy_delta
(B minus A, in fraction units). Each statistic includes n_pairs, estimate,
confidence_level (0.95), and ci (inclusive lower and upper bounds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CURRENT_WORKER_MODEL = "Qwen3.6-35B-A3B"
LEGACY_RECEIPT = {
    "date": "2026-09-17",
    "n_reps": 1,
    "status": "best_effort_not_cleared",
    "verdict": "NOT_CLEARED",
    "reason": "best-effort 6.4-9.6x, bar not cleared; do not adopt id_only default",
}


def _not_cleared(reason: str) -> dict[str, str]:
    return {"verdict": "NOT_CLEARED", "reason": reason}


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and abs(value) < float("inf")
    except TypeError:
        return False


def _paired_ci(
    statistic: object, n_reps: int, minimum: float, maximum: float
) -> tuple[float, float] | None:
    if not isinstance(statistic, dict):
        return None
    n_pairs = statistic.get("n_pairs")
    if type(n_pairs) is not int or n_pairs != n_reps or statistic.get("confidence_level") != 0.95:
        return None
    ci = statistic.get("ci")
    estimate = statistic.get("estimate")
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return None
    low, high = ci
    if not all(_finite_number(value) for value in (low, estimate, high)):
        return None
    if minimum <= low <= estimate <= high <= maximum:
        return low, high
    return None


def evaluate_receipt(
    receipt: object, *, current_worker_model: str = CURRENT_WORKER_MODEL
) -> dict[str, Any]:
    """Return a fail-closed verdict for a single candidate or legacy receipt."""
    if not isinstance(receipt, dict):
        return _not_cleared("receipt must be a JSON object")
    n_reps = receipt.get("n_reps")
    if type(n_reps) is int and n_reps == 1 and receipt.get("date") == LEGACY_RECEIPT["date"]:
        return dict(LEGACY_RECEIPT)
    if type(n_reps) is not int or n_reps < 4:
        return _not_cleared("at least four paired repetitions are required")

    order = receipt.get("arm_order")
    if not isinstance(order, str) or len(order) != 2 * n_reps:
        return _not_cleared("arm order must include both runs of every pair")
    if not any(
        all(arm == pattern[i % 4] for i, arm in enumerate(order))
        for pattern in ("ABAB", "ABBA", "BABA", "BAAB")
    ):
        return _not_cleared("arm order must follow ABAB or ABBA, in either starting orientation")

    if (
        not isinstance(current_worker_model, str)
        or not current_worker_model.strip()
        or receipt.get("worker_models") != {"A": current_worker_model, "B": current_worker_model}
    ):
        return _not_cleared("both arms must match the current worker model identity")

    speedup_ci = _paired_ci(receipt.get("paired_latency_speedup"), n_reps, 0, float("inf"))
    accuracy_ci = _paired_ci(receipt.get("paired_accuracy_delta"), n_reps, -1, 1)
    if speedup_ci is None or speedup_ci[0] <= 0 or accuracy_ci is None:
        return _not_cleared(
            "valid paired latency and accuracy statistics with 95% CIs are required"
        )
    if speedup_ci[0] < 10:
        return _not_cleared("paired latency speedup does not clear the 10x bar at 95% confidence")
    return {"verdict": "CLEARED"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "receipt", nargs="?", type=Path, help="candidate JSON; omit for legacy ruling"
    )
    parser.add_argument("--current-worker-model", default=CURRENT_WORKER_MODEL)
    args = parser.parse_args()
    verdict = LEGACY_RECEIPT
    if args.receipt is not None:
        try:
            verdict = evaluate_receipt(
                json.loads(args.receipt.read_text()), current_worker_model=args.current_worker_model
            )
        except (OSError, ValueError, RecursionError):
            verdict = _not_cleared("unreadable or invalid JSON receipt")
    print(json.dumps(verdict))
    return 0 if verdict["verdict"] == "CLEARED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
