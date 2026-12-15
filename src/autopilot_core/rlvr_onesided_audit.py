"""Observe-only one-sided verifier audit; no training or promotion authority.

Intake-4118 is stage1-unverified and based on PDF text only, without verbatim
anchors. A trusted negative is a verifier failure signal, not a gold label.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.autopilot_core.rlvr_tiers import RLVRReward, wilson_interval

TRUSTED_NEGATIVE = "TRUSTED_NEGATIVE"
UNLABELED_PASS = "UNLABELED_PASS"
UNKNOWN = "UNKNOWN"
DEFAULT_LOG = Path(
    "/mnt/raid0/llm/tmp/autopilot-e23-runtime/orchestration/autopilot_journal_1.jsonl"
)
DEFAULT_OUT = Path("/mnt/raid0/llm/tmp/neurips26_s3_receipts/EV-RLVR-ONESIDED-QPOS-AUDIT-1.json")


def classify(record: RLVRReward | Mapping[str, Any]) -> str:
    """Classify explicit binary evidence; continuous rewards do not imply a pass."""
    row = record.as_dict() if isinstance(record, RLVRReward) else record
    details = row.get("eval_details") or {}
    if not isinstance(details, Mapping):
        details = {}
    for source in (row, details):
        if (
            source.get("invalidated") is True
            or str(source.get("search_evo_verdict", "")).upper() == "INVALIDATE"
        ):
            return TRUSTED_NEGATIVE
    if "INVALIDATE" in str(row.get("failure_analysis", "")).upper():
        return TRUSTED_NEGATIVE
    reward = details.get("rlvr_reward", row.get("rlvr_reward", row))
    if not isinstance(reward, Mapping):
        return UNKNOWN
    if reward.get("verifier_pass") is False or row.get("verifier_pass") is False:
        return TRUSTED_NEGATIVE
    if reward.get("verifier_pass") is True or row.get("verifier_pass") is True:
        return UNLABELED_PASS
    if reward.get("reward_signal") == "binary_outcome" and reward.get("tier") == 0:
        if reward.get("blockers"):
            return UNKNOWN
        if reward.get("reward") == 0:
            return TRUSTED_NEGATIVE
        if reward.get("reward") == 1:
            return UNLABELED_PASS
    return UNKNOWN


def audit_q_pos(
    gold: Iterable[Mapping[str, Any]], *, threshold: float = 0.05, min_gold_n: int = 30
) -> dict[str, Any]:
    """Audit independently gold-labeled verifier passes, excluding other items."""
    if not 0 <= threshold <= 1 or min_gold_n < 1:
        raise ValueError("invalid audit threshold or minimum sample size")
    audited = []
    for row in gold:
        if classify(row) != UNLABELED_PASS:
            continue
        label = row.get("true_fail")
        if type(label) is not bool:
            raise ValueError("gold-audited passes require a boolean true_fail label")
        audited.append(label)
    n = len(audited)
    failures = sum(audited)
    upper = wilson_interval(failures, n)[1] if n else None
    reasons = []
    if n < min_gold_n:
        reasons.append("insufficient_gold")
    if upper is not None and upper > threshold:
        reasons.append("q_pos_ub95_exceeds_threshold")
    return {
        "gold_n": n,
        "true_fail_n": failures,
        "q_pos": failures / n if n else None,
        "q_pos_ub95": upper,
        "threshold": threshold,
        "min_gold_n": min_gold_n,
        "verdict": "RL_USE_BLOCKED" if reasons else "AUDIT_THRESHOLD_MET",
        "reasons": reasons,
        "qwen4_rl": "BLOCKED",
    }


def audit_log(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    malformed = 0
    if not path.exists():
        return {
            "path": str(path),
            "present": False,
            "rows": 0,
            "tiers": {},
            "labels": {},
            "malformed_lines": 0,
        }
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not an object")
            except (ValueError, json.JSONDecodeError):
                malformed += 1
                continue
            tiers[str(row.get("tier"))] += 1
            counts[classify(row)] += 1
    return {
        "path": str(path),
        "present": True,
        "rows": sum(counts.values()),
        "tiers": dict(sorted(tiers.items())),
        "labels": dict(sorted(counts.items())),
        "malformed_lines": malformed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args()
    controls = [{"verifier_pass": True, "true_fail": False} for _ in range(100)]
    controls_bad = [{"verifier_pass": True, "true_fail": True} for _ in range(10)] + controls[:90]
    receipt = {
        "task": "EV-RLVR-ONESIDED-QPOS-AUDIT-1",
        "observe_only": True,
        "colab_g4_hours": 0,
        "qwen4_rl": "BLOCKED",
        "caveat": "intake-4118 is stage1-unverified, PDF-only, without verbatim anchors",
        "tier_log": audit_log(args.log),
        "q_pos_audit": audit_q_pos([]),
        "synthetic_controls": {
            "low_false_positive": audit_q_pos(controls),
            "high_false_positive": audit_q_pos(controls_bad),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
