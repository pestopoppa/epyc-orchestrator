#!/usr/bin/env python3
"""Offline pre-registration and replay scoring for the route comparison."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

ARM_A = "qwen4_fail_escalate"
ARM_B = "q38fn_early_specialist"
CODING = "coding_security"
THROUGHPUT = "dataset_prep_throughput"

# These task specifications, including their checks, are frozen before collection.
_TASKS = (
    (
        "auth_sessions",
        "Session creation and revocation",
        "session API tests",
        "reject expired and revoked sessions",
    ),
    (
        "tenant_access",
        "Tenant-scoped records API",
        "tenant CRUD tests",
        "reject cross-tenant access",
    ),
    (
        "upload_limits",
        "File upload and metadata API",
        "upload boundary tests",
        "reject traversal and oversized uploads",
    ),
    (
        "password_reset",
        "Password reset workflow",
        "reset lifecycle tests",
        "reject reused and expired tokens",
    ),
    (
        "rate_limits",
        "Rate-limited login endpoint",
        "limiter behavior tests",
        "reject repeated unauthenticated attempts",
    ),
    (
        "audit_events",
        "Audited administrative changes",
        "audit persistence tests",
        "exclude secrets from audit output",
    ),
    (
        "input_validation",
        "Validated search endpoint",
        "search validation tests",
        "reject injection payloads",
    ),
    (
        "role_policy",
        "Role-based project operations",
        "role permission tests",
        "reject unauthorized role changes",
    ),
    (
        "webhook_verify",
        "Authenticated webhook ingestion",
        "webhook processing tests",
        "reject invalid signatures and replays",
    ),
    (
        "export_access",
        "Asynchronous data export API",
        "export lifecycle tests",
        "reject another user's export",
    ),
    (
        "account_lock",
        "Account lock and recovery flow",
        "lockout and recovery tests",
        "reject locked account login",
    ),
    (
        "secret_config",
        "Service configuration loading",
        "configuration override tests",
        "redact credentials from errors",
    ),
)
_PREP = (
    ("normalize_records", "Normalize structured records"),
    ("deduplicate_rows", "Deduplicate tabular rows"),
    ("split_corpus", "Partition a corpus deterministically"),
    ("validate_schema", "Validate and classify records"),
    ("convert_format", "Convert line-oriented data formats"),
    ("aggregate_shards", "Aggregate and summarize data shards"),
)
MANIFEST = {
    "version": 1,
    "cohorts": {
        CODING: [
            {
                "id": i,
                "task": task,
                "files": ["backend.py", "api.py", "test_task.py"],
                "automated_test": test,
                "security_check": security,
            }
            for i, task, test, security in _TASKS
        ],
        THROUGHPUT: [{"id": i, "task": task} for i, task in _PREP],
    },
}
MANIFEST_SHA256 = hashlib.sha256(
    json.dumps(MANIFEST, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
).hexdigest()


def repair_inclusive_wall_s(initial_wall_s, repair_rounds_wall_s):
    values = [initial_wall_s, *repair_rounds_wall_s]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
        for v in values
    ):
        raise ValueError("wall times must be finite nonnegative numbers")
    return sum(values)


def mcnemar_exact(a_pass, b_pass):
    if len(a_pass) != len(b_pass):
        raise ValueError("paired samples must have equal lengths")
    b = sum(a and not c for a, c in zip(a_pass, b_pass))
    c = sum(not a and d for a, d in zip(a_pass, b_pass))
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1.0


def sign_flip_exact(deltas):
    """Two-sided exact sign-flip test on the mean paired delta."""
    vals = [float(x) for x in deltas]
    if any(not math.isfinite(x) for x in vals):
        raise ValueError("deltas must be finite")
    # Integer ratios make ties exact, including decimal-valued input floats.
    ratios = [x.as_integer_ratio() for x in vals if x != 0]
    if not ratios:
        return 1.0
    denominator = max(d for _, d in ratios)
    weights = [abs(n * (denominator // d)) for n, d in ratios]
    observed = abs(sum(n * (denominator // d) for n, d in ratios))
    counts = {0: 1}
    for weight in weights:
        updated = {}
        for total, count in counts.items():
            for candidate in (total - weight, total + weight):
                updated[candidate] = updated.get(candidate, 0) + count
        counts = updated
    return sum(count for total, count in counts.items() if abs(total) >= observed) / 2 ** len(
        weights
    )


def score_replay(data, tolerance=0.05):
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1)")
    if data.get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("manifest digest mismatch")
    rows = data.get("results")
    if not isinstance(rows, list):
        raise ValueError("results must be a list")
    expected = {
        (cohort, task["id"]) for cohort, tasks in MANIFEST["cohorts"].items() for task in tasks
    }
    keyed = {}
    for row in rows:
        key = (row["cohort"], row["task_id"])
        if key not in expected or key in keyed:
            raise ValueError("unknown or duplicate task")
        if set(row["arms"]) != {ARM_A, ARM_B}:
            raise ValueError("both arms are required")
        keyed[key] = row["arms"]
    if set(keyed) != expected:
        raise ValueError("a complete paired manifest is required")
    metrics = {}
    passes, walls = {}, {}
    for arm in (ARM_A, ARM_B):
        passes[arm], walls[arm] = [], []
        for task in MANIFEST["cohorts"][CODING]:
            trace = keyed[(CODING, task["id"])][arm]
            if (
                type(trace["tests_passed"]) is not bool
                or type(trace["security_passed"]) is not bool
            ):
                raise ValueError("pass fields must be booleans")
            passes[arm].append(trace["tests_passed"] and trace["security_passed"])
            walls[arm].append(
                repair_inclusive_wall_s(trace["initial_wall_s"], trace["repair_rounds_wall_s"])
            )
        prep_wall = sum(
            repair_inclusive_wall_s(keyed[(THROUGHPUT, t["id"])][arm]["wall_s"], [])
            for t in MANIFEST["cohorts"][THROUGHPUT]
        )
        if prep_wall <= 0:
            raise ValueError("dataset preparation wall time must be positive")
        metrics[arm] = {
            "pass_rate": statistics.mean(passes[arm]),
            "median_repair_inclusive_wall_s": statistics.median(walls[arm]),
            "mean_repair_inclusive_wall_s": statistics.mean(walls[arm]),
            "dataset_prep_tasks_per_hour": len(MANIFEST["cohorts"][THROUGHPUT]) * 3600 / prep_wall,
        }
    pass_p = mcnemar_exact(passes[ARM_A], passes[ARM_B])
    wall_p = sign_flip_exact([a - b for a, b in zip(walls[ARM_A], walls[ARM_B])])
    pass_improved = metrics[ARM_B]["pass_rate"] > metrics[ARM_A]["pass_rate"] and pass_p < 0.05
    wall_improved = (
        metrics[ARM_B]["mean_repair_inclusive_wall_s"]
        < metrics[ARM_A]["mean_repair_inclusive_wall_s"]
        and wall_p < 0.05
    )
    noninferior = (
        metrics[ARM_B]["dataset_prep_tasks_per_hour"]
        >= (1 - tolerance) * metrics[ARM_A]["dataset_prep_tasks_per_hour"]
    )
    return {
        "verdict": "GO" if (pass_improved or wall_improved) and noninferior else "STOP",
        "manifest_sha256": MANIFEST_SHA256,
        "arms": metrics,
        "mcnemar_p": pass_p,
        "sign_flip_p": wall_p,
        "dataset_prep_noninferior": noninferior,
        "throughput_tolerance": tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "score-replay", "live"), default="dry-run")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--confirm-inference-window", action="store_true")
    parser.add_argument("--throughput-tolerance", type=float, default=0.05)
    args = parser.parse_args()
    if args.mode == "live":
        if not args.confirm_inference_window:
            parser.error("live mode requires --confirm-inference-window")
        parser.error("live execution is not implemented in this offline harness")
    if args.mode == "score-replay":
        if args.input is None:
            parser.error("score-replay requires --input")
        try:
            result = score_replay(json.loads(args.input.read_text()), args.throughput_tolerance)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(str(exc))
    else:
        result = {
            "status": "OFFLINE_HARNESS_READY_AWAITING_INFERENCE_WINDOW",
            "live_endpoints_queried": False,
            "manifest_sha256": MANIFEST_SHA256,
            "manifest": MANIFEST,
        }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
