#!/usr/bin/env python3
"""Validate recorded Harbor results and size a hypothetical 4B smoke on CPU.

The optional JSON manifest contains "expected_strata" (a mapping of stratum
names to quotas totaling 50) and "tasks" (a list of rows). Each row has a
"task_id", "stratum", "instructions" (all agent-visible prompt text),
"oracle_metrics" and "nop_metrics" (matching maps of metric names to scores),
and "verifier" (a map of the four marker categories in LEAK_CATEGORIES to
lists of protected literals). Supply the quotas independently of the results
and include all verifier markers when exporting a manifest. This program
consumes recorded outcomes and does not run tasks or inspect verifier files.
"""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

DEFAULT_REPORT = Path("/mnt/raid0/llm/tmp/s2e_oracle_nop_budget_20261228.json")
SAMPLE_SIZE = 50
M1_PARITY_FLOOR = 47
LEAK_CATEGORIES = (
    "verifier_filenames",
    "assertion_constants",
    "hidden_test_cases",
    "rubric_keys",
)


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _valid_verifier(verifier):
    return (
        isinstance(verifier, dict)
        and set(verifier) == set(LEAK_CATEGORIES)
        and bool(verifier["verifier_filenames"])
        and all(
            isinstance(markers, list)
            and all(isinstance(marker, str) and _normalized(marker) for marker in markers)
            for markers in verifier.values()
        )
    )


def detect_test_rubric_leakage(instructions, verifier):
    """Return categories with literal matches, without returning protected text.

    Matching ignores case and repeated whitespace and respects word boundaries.
    Verifier paths are checked by basename as well. This is a static screen for
    supplied literals, with no inference about paraphrases or omitted markers.
    """
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text")
    if not _valid_verifier(verifier):
        raise ValueError("invalid verifier marker inventory")

    visible_text = _normalized(instructions)
    findings = []
    for category in LEAK_CATEGORIES:
        markers = [_normalized(marker) for marker in verifier[category]]
        if category == "verifier_filenames":
            markers.extend(
                basename for marker in list(markers) if (basename := re.split(r"[/\\]", marker)[-1])
            )
        for marker in markers:
            pattern = rf"(?<!\w){re.escape(marker)}(?!\w)"
            if re.search(pattern, visible_text):
                findings.append(category)
                break
    return findings


def _valid_metrics(metrics):
    return (
        isinstance(metrics, dict)
        and bool(metrics)
        and all(
            isinstance(name, str)
            and name.strip()
            and (type(score) in (int, float) or isinstance(score, Decimal) and score.is_finite())
            and 0 <= score <= 1
            for name, score in metrics.items()
        )
    )


def validate_oracle_nop_sample(tasks, expected_strata):
    """Apply the strict gate to a 50-task manifest and return aggregate counts."""
    errors = Counter()
    leakage = Counter()
    seen = set()
    observed_strata = Counter()
    total = len(tasks) if isinstance(tasks, list) else 0
    oracle_passes = nop_passes = parity_passes = scored = 0

    valid_quotas = (
        isinstance(expected_strata, dict)
        and len(expected_strata) >= 2
        and all(
            isinstance(name, str)
            and name.strip()
            and type(quota) is int
            and 0 < quota <= SAMPLE_SIZE
            for name, quota in expected_strata.items()
        )
        and sum(expected_strata.values()) == SAMPLE_SIZE
    )
    if not valid_quotas:
        errors["invalid_stratum_quotas"] += 1

    if total != SAMPLE_SIZE:
        errors["wrong_sample_size"] += 1

    for task in tasks if isinstance(tasks, list) else ():
        if not isinstance(task, dict):
            errors["invalid_task"] += 1
            continue
        task_id, stratum = task.get("task_id"), task.get("stratum")
        if not isinstance(task_id, str) or not task_id.strip():
            errors["invalid_task_id"] += 1
        elif task_id.strip() in seen:
            errors["duplicate_task_id"] += 1
        else:
            seen.add(task_id.strip())
        if not isinstance(stratum, str) or not stratum.strip():
            errors["invalid_stratum"] += 1
        else:
            observed_strata[stratum] += 1

        oracle, nop = task.get("oracle_metrics"), task.get("nop_metrics")
        if not _valid_metrics(oracle) or not _valid_metrics(nop) or oracle.keys() != nop.keys():
            errors["invalid_metric_pair"] += 1
        else:
            oracle_full = all(score == 1 for score in oracle.values())
            nop_nonzero = any(score > 0 for score in nop.values())
            scored += 1
            oracle_passes += oracle_full
            nop_passes += nop_nonzero
            parity_passes += oracle_full and not nop_nonzero
            if not oracle_full:
                errors["oracle_below_one"] += 1
            if nop_nonzero:
                errors["nop_above_zero"] += 1

        try:
            findings = detect_test_rubric_leakage(task.get("instructions"), task.get("verifier"))
        except ValueError:
            errors["invalid_leakage_input"] += 1
        else:
            if findings:
                errors["leakage_detected"] += 1
                leakage.update(findings)

    if valid_quotas and observed_strata != expected_strata:
        errors["stratum_quota_mismatch"] += 1

    complete_scores = total == SAMPLE_SIZE and scored == total
    valid_sample = complete_scores and not (
        errors.keys() - {"oracle_below_one", "nop_above_zero", "leakage_detected"}
    )
    oracle_rate = oracle_passes / total if valid_sample else None
    nop_rate = nop_passes / total if valid_sample else None
    return {
        "accepted": not errors and oracle_rate == 1.0 and nop_rate == 0.0,
        "task_count": total,
        "stratum_count": len(observed_strata),
        "scored_task_count": scored,
        "parity_pass_count": parity_passes,
        "m1_parity_floor_met": valid_sample and parity_passes >= M1_PARITY_FLOOR,
        "oracle_pass_rate": oracle_rate,
        "nop_pass_rate": nop_rate,
        "errors": dict(errors),
        "leakage": dict(leakage),
    }


def estimate_flash_reinforce_4b_budget(
    *,
    cu_ceiling=99.0,
    sample_accepted=False,
    harness_cleared=False,
    operator_cu_unheld=False,
):
    """Return a deterministic sizing scenario and M1 hold decision.

    Device capacities and T4/L4/A100 billing rates are planning assumptions.
    The G4 reference rate comes from the handoff's cited research intake.
    MI210 is a local capacity comparison with no Colab rate. Fit is a memory
    comparison and assumes suitable kernels and runtime support.
    """
    if type(cu_ceiling) not in (int, float) or not 0 <= cu_ceiling <= 1_000_000:
        raise ValueError("invalid CU ceiling")

    gib = 1024**3
    model_params = 4_000_000_000
    weight_copies = 2
    bytes_per_element = 2
    layers, hidden, query_width, kv_width, intermediate = 32, 2560, 4096, 1024, 9728
    rank = 16
    sequence_tokens = 4096
    rollout_concurrency = 16
    # LoRA covers Q, K, V, O and the three gated-MLP projections.
    adapter_params = (
        layers
        * rank
        * (2 * (hidden + query_width) + 2 * (hidden + kv_width) + 3 * (hidden + intermediate))
    )
    # One training microbatch. Keep one checkpoint per layer plus a per-layer
    # hidden/scratch proxy. Rollout cache covers every concurrent full trace.
    activation_elements = sequence_tokens * (layers * hidden + 8 * (hidden + intermediate))
    memory = {
        "base_weights": model_params * bytes_per_element * weight_copies,
        "lora_adapters_and_gradients": adapter_params * bytes_per_element * 3,
        "adamw_states_and_master_weights": adapter_params * 4 * 3,
        "checkpointed_activations": activation_elements * bytes_per_element,
        "rollout_kv": rollout_concurrency
        * sequence_tokens
        * layers
        * 2
        * kv_width
        * bytes_per_element,
        "runtime_headroom": 2 * gib,
    }
    peak_gib = sum(memory.values()) / gib

    steps, prompts_per_step, rollouts_per_prompt = 20, 4, 16
    rollouts = steps * prompts_per_step * rollouts_per_prompt
    minutes_per_rollout, training_overhead_hours = 5, 1
    rollout_hours = math.ceil(rollouts / rollout_concurrency) * minutes_per_rollout / 60
    total_hours = rollout_hours + training_overhead_hours

    devices = {}
    for device, capacity, rate in (
        ("T4", 16, 2.0),
        ("L4", 24, 5.0),
        ("A100", 40, 10.0),
        ("MI210", 64, None),
        ("G4", 96, 12.35),
    ):
        fits = peak_gib <= capacity
        estimated_cu = None if rate is None else total_hours * rate
        devices[device] = {
            "capacity_gib": capacity,
            "fits_vram": fits,
            "cu_per_hour": rate,
            "estimated_cu": None if estimated_cu is None else round(estimated_cu, 3),
            "fits_colab_budget": fits and estimated_cu is not None and estimated_cu <= cu_ceiling,
        }

    holds = []
    if sample_accepted is not True:
        holds.append("strict_sample_not_accepted")
    if harness_cleared is not True:
        holds.append("harness_adapter_not_cleared")
    if operator_cu_unheld is not True:
        holds.append("operator_cu_hold")
    if not any(device["fits_colab_budget"] for device in devices.values()):
        holds.append("no_colab_device_fits_vram_and_cu_ceiling")

    return {
        "assumptions": {
            "base_parameter_count": model_params,
            "weight_copies": weight_copies,
            "bytes_per_model_element": bytes_per_element,
            "layers": layers,
            "hidden_width": hidden,
            "query_width": query_width,
            "kv_width": kv_width,
            "mlp_intermediate_width": intermediate,
            "lora_rank": rank,
            "lora_parameter_count": adapter_params,
            "training_microbatch": 1,
            "sequence_tokens": sequence_tokens,
            "rollout_concurrency": rollout_concurrency,
            "steps": steps,
            "prompts_per_step": prompts_per_step,
            "rollouts_per_prompt": rollouts_per_prompt,
            "rollout_minutes": minutes_per_rollout,
            "training_overhead_hours": training_overhead_hours,
        },
        "memory_gib": {name: round(size / gib, 3) for name, size in memory.items()},
        "peak_gib": round(peak_gib, 3),
        "rollout_count": rollouts,
        "estimated_gpu_hours": round(total_hours, 3),
        "cu_ceiling": cu_ceiling,
        "devices": devices,
        "m1_hold": bool(holds),
        "m1_hold_reasons": holds,
        "colab_cu_spent": 0.0,
    }


def _unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, help="Local JSON manifest with recorded scores")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="Report JSON path")
    args = parser.parse_args()
    gate = {"accepted": False, "status": "no_manifest"}
    if args.manifest is not None:
        try:
            manifest = json.loads(
                args.manifest.read_text(encoding="utf-8"),
                object_pairs_hook=_unique_json_object,
                parse_float=Decimal,
            )
            if not isinstance(manifest, dict):
                raise ValueError("manifest must be an object")
        except (OSError, ValueError):
            gate["status"] = "invalid_manifest"
        else:
            gate = validate_oracle_nop_sample(
                manifest.get("tasks"), manifest.get("expected_strata")
            )
            gate["status"] = "accepted" if gate["accepted"] else "rejected"

    report = {
        "gate": gate,
        "budget": estimate_flash_reinforce_4b_budget(sample_accepted=gate["accepted"]),
    }
    args.output.write_text(
        json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return int(args.manifest is not None and not gate["accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
