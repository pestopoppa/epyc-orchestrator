#!/usr/bin/env python3
"""Project the November 27 Taskflow evidence into the offline system-card report input."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT_COMMIT = "06b010e1361768b7d1d65b83cb4428df28a0d1c3"
FRESH_VISION_COMMIT = "108c6e64e19cb3913c6e133b09eb83089c0f12a2"
FRESH_VISION = "artifacts/analysis/ap-local-driving-pilot"
FRESH_VISION_TASK = "AP-FRESH-VISION-DIMENSIONS"
A3B = "artifacts/analysis/taskflow-harness-revalidation-20261126/final-20261127"
REPEAT = "artifacts/analysis/27b-q38fn-full-tools-repeat-20261127"
A3B_ACCOUNTING = f"{A3B}/paid-final-40/ACCOUNTING.json.gz"
BUILD = "ce6fcbbde1ee58f165283fbfe74910f47bb2efba"
ORIGINAL_RUNTIME_PARENT = Path("/mnt/raid0/llm/tmp")
MODEL_IDS = {
    "a3b": "qwen3.6-35b-a3b-mtp-q8_0",
    "27b": "qwen3.8-27b-q8_0",
    "q38fn": "qwen3.8-flash-next-ud-iq4_xs",
}
TASKS = {
    "DS41-W-66": "implementation",
    "MM-5": "implementation",
    "TU-GR-1": "implementation",
    "PFXC-A3": "source_analysis",
    "PAW-5": "source_analysis",
    "NARIQ-LIBTRELLIS-MAP-1": "source_analysis",
}
TOOLS = [
    "edit",
    "execute",
    "glob",
    "grep",
    "question",
    "read",
    "shell",
    "skill",
    "subagent",
    "webfetch",
    "websearch",
    "write",
    "Code Mode catalog",
]


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _pinned(path: str, payload: bytes, commit: str = ROOT_COMMIT) -> str:
    return f"epyc-root@{commit}:{path}#sha256={hashlib.sha256(payload).hexdigest()}"


def _repeat_input(root: Path, name: str) -> tuple[dict, str]:
    layout = json.loads(gzip.decompress((root / REPEAT / "ARCHIVE-LAYOUT.json.gz").read_bytes()))
    (entry,) = [row for row in layout["members"] if row["original"] == name]
    with tarfile.open(root / REPEAT / entry["archive"], "r:gz") as archive:
        payload = archive.extractfile(entry["member"]).read()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"archive member digest mismatch for {name}")
    return json.loads(payload), _pinned(f"{REPEAT}/{entry['archive']}:{entry['member']}", payload)


def _call(data: dict, source: str, role: str | None = None) -> dict:
    return {
        "source": source,
        "role": role or data["role"],
        "usage": data["usage"],
        "cli_wall_s": data["execution"]["wall_s"],
        # Provider usage does not measure the actual private contents exported.
        "export_scope": None,
        "advisory": data.get("raw_semantic_review_advisory", data.get("semantic_advisory")),
        "qualification": data.get("qualification"),
    }


def _pinned_a3b_runtime(row: dict, source_unit: Path, runtime: Path, filename: str) -> dict:
    expected = row["source_hashes"].get(str(source_unit / filename))
    if expected is None:
        return {}
    path = runtime / source_unit.relative_to(ORIGINAL_RUNTIME_PARENT) / filename
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"A3B {filename} digest mismatch for {row['id']}")
    return json.loads(payload)


def _a3b_runtime_phase(row: dict, wall_rows: dict, a3b_runtime: Path) -> dict:
    source_unit = row["source_unit"]
    unit = Path(source_unit)
    result = _pinned_a3b_runtime(row, unit, a3b_runtime, "RESULT.json")
    job = _pinned_a3b_runtime(row, unit, a3b_runtime, "JOB.json")
    worker = _pinned_a3b_runtime(row, unit, a3b_runtime, "worker/receipt.json")
    raw = {**job, **result}
    report = wall_rows.get(source_unit, {})
    oracle = row.get("raw_oracle") or {}
    rc = oracle.get("rc")
    record_status = row["raw_status"] or row["worker_status"] or "unknown"
    guidance = raw.get("guidance_received")
    if not guidance and row["guidance_path"]:
        guidance = f"guided continuation per {Path(row['guidance_path']).name}"
    if not guidance and raw.get("fresh_session", not raw.get("resume")):
        guidance = "detailed task brief"
    wall_s = raw.get("model_wall_s")
    if (
        wall_s is None
        and worker.get("ended_at") is not None
        and worker.get("started_at") is not None
    ):
        wall_s = worker["ended_at"] - worker["started_at"]
    if wall_s is None and report.get("reported_model_wall_s"):
        wall_s = float(report["reported_model_wall_s"])
    fresh_session = raw.get("fresh_session")
    if fresh_session is None and job:
        fresh_session = not bool(job.get("resume"))
    return {
        "source": f"a3b_accounting:native_phases/{row['id']}",
        "profile": raw.get("profile") or row["mode"],
        "sampling": raw.get("sampling"),
        "thinking": raw.get("thinking", "-ON-" in row["mode"]),
        "fresh_session": fresh_session,
        "prompt_sha256": raw.get("prompt_sha256"),
        "task_spec_sha256": raw.get("task_packet_sha256", raw.get("case_sha256")),
        "wall_budget_s": raw.get("wall_s"),
        "primary_token_cap": raw.get("request_cap"),
        "chain_token_budget": raw.get("generated_ceiling"),
        "worker_wall_s": wall_s,
        "generated_known": row["generation_known_from_wire"],
        "generation_unknown_receipts": row["generation_unknown_receipts"],
        "worker_status": record_status,
        "censored": record_status in {"interrupted", "deadline", "supervision_deadline"}
        or raw.get("generated_budget_exhausted", False),
        "checks": [] if rc is None else ["pass" if rc == 0 else "fail"],
        "guidance": [guidance] if guidance else [],
    }


def project_a3b(root: Path, runtime: Path, bundle: dict) -> None:
    payload = (root / A3B_ACCOUNTING).read_bytes()
    ledger = json.loads(gzip.decompress(payload))
    bundle["sources"]["a3b_accounting"] = _pinned(A3B_ACCOUNTING, payload)
    goal_path = root / A3B / "paid-final-40/MANAGER-GOAL-COUNTER.json"
    goal = _json(goal_path)
    bundle["sources"]["a3b_manager_goal"] = _pinned(
        str(goal_path.relative_to(root)), goal_path.read_bytes()
    )
    bundle["campaign_overhead"]["a3b_manager_goal"] = {
        "scope": goal["scope"],
        "observed_at": goal["observed_at"],
        "goal_tokens": goal["value"]["goal"]["tokensUsed"],
        "goal_wall_s": goal["value"]["goal"]["timeUsedSeconds"],
    }
    owner_dir = root / A3B / "owner-quality-registry"
    sources = {}
    for path in owner_dir.rglob("*.json"):
        owner = _json(path)
        if owner.get("decision") in {"accepted", "rejected"}:
            sources[path.stem] = (owner, _pinned(str(path.relative_to(root)), path.read_bytes()))
    wall_path = root / A3B / "performance/export/TASKS.csv"
    with wall_path.open(newline="") as file:
        wall_rows = {row["source_path"]: row for row in csv.DictReader(file)}
    bundle["sources"]["a3b_performance"] = _pinned(
        str(wall_path.relative_to(root)), wall_path.read_bytes()
    )
    by_unit = {row["source_unit"]: row for row in ledger["native_phases"]}
    for raw_phase in by_unit.values():
        phase_id = f"a3b:{raw_phase['id']}"
        bundle["phases"][phase_id] = _a3b_runtime_phase(raw_phase, wall_rows, runtime)
        if raw_phase["id"] in sources:
            owner, ref = sources[raw_phase["id"]]
            phase = bundle["phases"][phase_id]
            if raw_phase["id"] == "gpu-PFXC-A3-on-coding-post-review-mechanical-3":
                # Preserve the earlier original oracle failure alongside qualified V6 PASS.
                phase.update(qualified_check="pass", qualified_check_evidence=ref)
            elif raw_phase["id"] == "gpu-DS41-W-66-off-common-light-v2":
                phase.update(qualified_check="fail", qualified_check_evidence=ref)
            elif raw_phase["id"] == "gpu-TU-GR-1-off-common-on-sampling-auto-ci-2":
                phase.update(qualified_check="fail", qualified_check_evidence=ref)
            elif owner.get("accepted_scope") and raw_phase["case"] == "MM-5":
                phase.update(qualified_check="pass", qualified_check_evidence=ref)
            if owner.get("normal_completion") is False:
                phase["censored"] = True
    bundle["paid_calls"].update(
        (row["call_id"], _call(row, f"a3b_accounting:calls/{row['call_id']}"))
        for row in ledger["calls"]
    )
    bundle["baselines"].extend(
        {
            "task": row["case"],
            "brief": row["condition"],
            "source": f"a3b_accounting:main_only_groups/{row['case']}/{row['condition']}",
            "paid_calls": row["calls"],
        }
        for row in ledger["main_only_groups"]
    )
    used_units = set()
    for row in ledger["alternative_arm_comparisons"]:
        units = sorted(
            row["native_phase_units"], key=lambda unit: by_unit[unit]["started_at"] or float("inf")
        )
        if not units:
            continue
        used_units.update(units)
        phases = [f"a3b:{by_unit[unit]['id']}" for unit in units]
        # The persisted owner dispositions identify the exact patch-bearing terminal.
        owner, owner_ref = sources.get(by_unit[units[-1]]["id"], ({}, None))
        row_id = ":".join(["a3b", row["case"], row["condition"], row["mode"], row["branch"]])
        device = row["mode"].split("-")[0]
        bundle["observations"][row_id] = {
            "task": row["case"],
            "brief": row["condition"],
            "source": f"a3b_accounting:alternative_arm_comparisons/{row_id}",
            "model_id": MODEL_IDS["a3b"],
            "device": device,
            "build": BUILD,
            "serving_context": f"a3b-{device}",
            "tool_profile": "opencode-2.2.5-full",
            "branch": row["branch"],
            "phases": phases,
            "paid_calls": row["paid_call_ids"],
            "paid_calls_complete": bool(row["paid_call_ids"]),
            "owner": owner.get("decision", "unresolved"),
            "owner_evidence": owner_ref,
            "acceptance_scope": (
                "impossible-cap robustness"
                if row["case"] == "MM-5" and row["branch"] == "supplemental-mechanical"
                else "original"
            ),
            "route_hint": owner.get("decision") == "accepted"
            and len(phases) == 1
            and row["case"] == "DS41-W-66",
        }
    # The alternative-arm collector can omit qualification/interrupted phases. Keep those
    # rows visible as phase evidence without assuming their paid attribution or verdict.
    for unit in by_unit.keys() - used_units:
        row = by_unit[unit]
        phase_id = f"a3b:{row['id']}"
        device = row["mode"].split("-")[0]
        if row["case"] not in TASKS or device not in {"cpu", "gpu"}:
            continue
        owner, owner_ref = sources.get(row["id"], ({}, None))
        brief = "accurate-light-v2" if row["condition"] == "accurate-light-v2" else "detailed"
        bundle["observations"][f"{phase_id}:native-phase-only"] = {
            "task": row["case"],
            "brief": brief,
            "source": f"a3b_accounting:native_phases/{row['id']}",
            "model_id": MODEL_IDS["a3b"],
            "device": device,
            "build": BUILD,
            "serving_context": f"a3b-{device}",
            "tool_profile": "opencode-2.2.5-full",
            "branch": "native-phase-only",
            "phases": [phase_id],
            "paid_calls": [],
            "paid_calls_complete": False,
            "owner": owner.get("decision", "unresolved"),
            "owner_evidence": owner_ref,
        }


def _repeat_guidance(row: dict) -> list[str]:
    profile = row["condition"].get("profile", "")
    guidance = [
        "detailed task brief"
        if "/detailed" in row["condition"]["case_key"]
        else "accurate light brief"
    ]
    if "generic-driving" in profile:
        guidance.append("case-neutral execution guidance")
    if row["feedback"]:
        guidance.append(f"feedback receipt sha256={row['feedback']['sha256']}")
    if row["paid_guidance_consumed"]:
        guidance.append(f"paid guidance consumed: {row['paid_guidance_consumed']}")
    if (
        row["condition"]["id"]
        in {
            "27b-PFXC-A3-detailed-off-common",
            "q38fn-PFXC-A3-detailed-off-common-ci-paid-artifact-fresh",
        }
        and row["accepted"]
    ):
        guidance.append("main factual/arithmetic reminder")
    return guidance


def project_repeat(root: Path, bundle: dict) -> None:
    quality, quality_ref = _repeat_input(root, "quality-final-closed-01/QUALITY.json")
    paid, paid_ref = _repeat_input(root, "report-data-final-closed-01/PAID-CALLS.json")
    bundle["sources"].update(repeat_quality=quality_ref, repeat_paid=paid_ref)
    management, management_ref = _repeat_input(root, "manager-usage/SUMMARY.json")
    config, config_ref = _repeat_input(root, "cpu-prep/CONFIG-cpu.json")
    bundle["sources"].update(repeat_management=management_ref, repeat_cpu_config=config_ref)
    bundle["campaign_overhead"]["repeat_management"] = {
        "scope": management["scope"],
        "cutoff": management["cutoff_timestamp"],
        "responses": management["responses"],
        "usage": management["manager_and_helpers"]["usage"],
    }
    bundle["serving_contexts"]["q38fn-cpu"]["historical_cpu_affinity"] = config["argv"][2]
    attempts = {f"{row['condition']['id']}:{row['ordinal']}": row for row in quality["attempts"]}
    attached_calls = defaultdict(list)
    coached = {
        row["condition"]["id"].removesuffix("-coached-fresh"): key
        for key, row in attempts.items()
        if row["condition"]["id"].endswith("-coached-fresh")
    }
    for index, row in enumerate(paid["calls"]):
        paid_id = f"thread:{row['paid_thread_id']}"
        condition_id = row["condition"]["id"]
        phase_id = (
            coached[condition_id]
            if row["role"] == "fresh-task-plan"
            else (f"{condition_id}:{row['native_ordinal']}")
        )
        if phase_id not in attempts:
            raise ValueError(f"unbound repeat paid execution {paid_id}")
        attached_calls[phase_id].append(paid_id)
        bundle["paid_calls"][paid_id] = _call(row, f"repeat_paid:calls/{index}")

    previous = {}
    for phase_id, row in attempts.items():
        condition = row["condition"]
        case, brief = condition["case_key"].split("/")
        brief = "accurate-light-v2" if brief == "light-v2" else brief
        model = condition["model_route_key"]
        profile = condition.get("profile", condition["sampler_profile"])
        accepted = row["accepted"]
        owner = row["owner_acceptance"] or row["owner_rejection"]
        checks = [
            "pass" if item["rc"] == 0 else "fail"
            for item in row["grades"]
            if item["same_patch"] and not item["withdrawn"]
        ]
        warning_enabled = "warning" in profile or "loopwarn" in condition["id"]
        bundle["phases"][phase_id] = {
            "source": f"repeat_quality:attempts/{phase_id}#sha256={row['worker_receipt']['sha256']}",
            "profile": profile,
            "sampling": condition["sampling"],
            "thinking": row["thinking"],
            "thinking_effort": condition.get("reasoning_effort", "native-default-xhigh")
            if row["thinking"]
            else None,
            "fresh_session": condition["fresh_session"] and row["ordinal"] == 0,
            "prompt_sha256": condition["prompt_sha256"],
            "task_spec_sha256": condition["case_spec_sha256"],
            "model_manifest_sha256": row["model"]["manifest_sha256"],
            "wall_budget_s": row["wall_budget_s"],
            "primary_token_cap": condition["max_primary_output"],
            "chain_token_budget": condition["max_chain_generated"],
            "worker_wall_s": row["worker_elapsed_s"],
            "generated_known": row["generated_observed"],
            "generation_unknown_receipts": row["generation_unknown"],
            "worker_status": row["worker_status"],
            "censored": row["worker_status"] == "interrupted",
            "checks": checks,
            "guidance": _repeat_guidance(row),
            "warning_enabled": warning_enabled,
            "warnings_delivered": 0 if profile == "repeated-tool-warning-v2" else None,
        }
        ancestors = previous.get(condition["id"], [])
        if row["ordinal"] == 0 and "artifact-carryover" in profile:
            ancestors = previous[condition["initial_condition"]]
        phases = [*ancestors, phase_id]
        previous[condition["id"]] = phases
        bundle["observations"][phase_id] = {
            "task": case,
            "brief": brief,
            "source": f"repeat_quality:attempts/{phase_id}",
            "model_id": MODEL_IDS[model],
            "device": row["backend"],
            "build": BUILD,
            "serving_context": f"{model}-{row['backend']}",
            "tool_profile": "opencode-2.2.5-full",
            "branch": "initial" if row["initial"] else profile,
            "phases": phases,
            "paid_calls": [call for item in phases for call in attached_calls[item]],
            "paid_calls_complete": not paid["unreported_executions"],
            "owner": "accepted"
            if accepted
            else "rejected"
            if row["owner_rejection"]
            else "unresolved",
            "owner_evidence": f"repeat_quality:attempts/{phase_id}/owner#sha256={owner['sha256']}"
            if owner
            else None,
            "route_hint": accepted and len(phases) == 1 and row["normal_self_completion"],
            "generic_execution_guidance": "generic-driving" in profile,
        }


def project_fresh_vision(root: Path, bundle: dict) -> None:
    qualification_path = f"{FRESH_VISION}/cases/qualification.json"
    qualification_bytes = (root / qualification_path).read_bytes()
    case = json.loads(qualification_bytes)["fresh_cases"][FRESH_VISION_TASK]
    bundle["sources"]["fresh_vision_qualification"] = _pinned(
        qualification_path, qualification_bytes, FRESH_VISION_COMMIT
    )
    bundle["tasks"][FRESH_VISION_TASK] = "implementation"
    context = "q38fn-c22-cpu-0-71-single-slot"
    bundle["serving_contexts"][context] = {
        "slots": 1,
        "context_per_slot": 131072,
        "draft": "shared MTP depth four",
        "placement": "CPU 0–71; memory nodes 0–2",
    }

    for name in ("stock", "patch-first"):
        source = f"{FRESH_VISION}/arms/vision-{name}.json"
        payload = (root / source).read_bytes()
        arm = json.loads(payload)
        quality = arm["quality"]
        review_path = f"{FRESH_VISION}/{quality['source_review_file']}"
        review_bytes = (root / review_path).read_bytes()
        review = json.loads(review_bytes)
        native = arm["native"]
        if (
            arm["task"] != FRESH_VISION_TASK
            or arm["arm"] != name
            or arm["held"]
            or arm["final"]["verdict"] != "verified"
            or quality["dispatcher_verdict"] != "verified"
            or quality["owner_grade"] != "pass"
            or quality["check_codes"] != [0, 0]
            or review["decision"] != "accept"
            or review["case"] != FRESH_VISION_TASK
            or review["arm"] != name
            or review["baseline"] != case["baseline_commit"]
            or quality["patch_sha256"] != review["candidate_patch_sha256"]
            or hashlib.sha256(review_bytes).hexdigest() != quality["source_review_sha256"]
            or arm["source"]["original_source_commit"] != case["original_source_revision"]
            or arm["source"]["scoped_path_count"] != 1
            or native["source_commit"] != BUILD
            or native["claim_cpus"] != list(range(72))
            or native["ready_model_alias"] != "qwen38_flash_next_ud_iq4xs_local"
        ):
            raise ValueError(f"fresh vision {name} lost its acceptance or scope binding")

        arm_id = f"fresh-vision:{name}"
        source_ref = _pinned(source, payload, FRESH_VISION_COMMIT)
        owner_ref = _pinned(review_path, review_bytes, FRESH_VISION_COMMIT)
        worker = arm["phases"]["worker"]
        guidance = ["detailed owner brief"]
        if arm["arm_guidance"]["delivered"]:
            guidance.append("patch-first instruction delivered; exact action order unverified")
        bundle["phases"][arm_id] = {
            "source": source_ref,
            "profile": name,
            "sampling": {"seed": 223355},
            "thinking": False,
            "fresh_session": arm["custody"]["fresh_session"],
            "task_spec_sha256": case["task_sha256"],
            "wall_budget_s": arm["local_deadline_s"],
            "primary_token_cap": None,
            "chain_token_budget": 120000,
            "worker_wall_s": arm["wall_s"],
            "generated_known": worker["output_observed"],
            "generation_unknown_receipts": worker["generation_unknown"],
            "worker_status": quality["dispatcher_verdict"],
            "censored": False,
            "checks": ["pass", "pass"],
            "qualified_check": "pass",
            "qualified_check_evidence": owner_ref,
            "guidance": guidance,
        }
        bundle["observations"][arm_id] = {
            "task": FRESH_VISION_TASK,
            "brief": "detailed",
            "source": source_ref,
            "model_id": MODEL_IDS["q38fn"],
            "device": "cpu",
            "build": BUILD,
            "serving_context": context,
            "tool_profile": "opencode-2.2.5-full",
            "branch": f"fresh-vision-{name}",
            "phases": [arm_id],
            "paid_calls": [],
            "paid_calls_complete": False,
            "owner": "accepted",
            "owner_evidence": owner_ref,
            "task_deadline_s": arm["operational_deadline_s"],
            "task_elapsed_s": arm["custody"]["launch_to_source_review_s"],
            "route_hint": True,
            "trusted_task_checks": {
                "task_sha256": case["task_sha256"],
                "source_revision": case["original_source_revision"],
                "validator_sha256": quality["validator_sha256"],
                "required_surfaces": [
                    "one_pixel_axes",
                    "proportional_lanczos_resize",
                    "original_and_resized_diagnostic",
                    "in_limit_identity",
                    "rgb_conversion",
                    "analyzer_entry",
                ],
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="EPYC root checkout with the committed evidence")
    parser.add_argument(
        "archived_runtime_parent",
        type=Path,
        help="parent of the KEEP-retained A3B runtime roots recorded in the A3B ledger",
    )
    args = parser.parse_args()
    bundle = {
        "schema_version": 1,
        "sources": {
            "a3b_report": f"epyc-root@{ROOT_COMMIT}:docs/reports/a3b-full-tools-canary-20261127.md",
            "repeat_report": f"epyc-root@{ROOT_COMMIT}:docs/reports/27b-q38fn-full-tools-repeat-20261127.md",
        },
        "tool_profiles": {"opencode-2.2.5-full": TOOLS},
        "serving_contexts": {
            "a3b-cpu": {
                "slots": 4,
                "context_per_slot": 131072,
                "draft": "MTP",
                "placement": "whole-host CPU",
            },
            "a3b-gpu": {
                "slots": 4,
                "context_per_slot": 131072,
                "draft": "MTP",
                "placement": "MI210 GPU",
            },
            "27b-gpu": {
                "slots": 4,
                "context_per_slot": 131072,
                "draft": "DFlash2",
                "placement": "MI210 GPU",
            },
            "q38fn-cpu": {
                "slots": 4,
                "context_per_slot": 131072,
                "draft": "shared MTP",
                "placement": "whole-host CPU",
            },
        },
        "tasks": TASKS,
        "phases": {},
        "observations": {},
        "paid_calls": {},
        "baselines": [],
        "campaign_overhead": {},
    }
    project_a3b(args.root, args.archived_runtime_parent, bundle)
    project_repeat(args.root, bundle)
    project_fresh_vision(args.root, bundle)
    print("{")
    for index, (key, value) in enumerate(bundle.items()):
        if index:
            print(",")
        print(f"  {json.dumps(key)}: ", end="")
        if type(value) is dict and key in {"phases", "observations", "paid_calls"}:
            print("{")
            print(
                ",\n".join(
                    f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(value.items())
                )
            )
            print("  }", end="")
        else:
            print(json.dumps(value), end="")
    print("\n}")


if __name__ == "__main__":
    main()
