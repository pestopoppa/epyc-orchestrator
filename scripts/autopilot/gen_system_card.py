#!/usr/bin/env python3
"""Generate the AutoPilot controller system card from live repository state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SCRIPT_DIR.parents[1]

if str(DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT))

from scripts.registry.render_stack_summary import (  # noqa: E402
    COMPILED_REGISTRY_FALLBACK_SOURCE,
    DEGRADED_REGISTRY_FALLBACK_SOURCE,
    STACK_PRIORS_SOURCE,
    clean_cell as _clean,
    compiled_registry_role_rows as _compiled_registry_role_rows,
    format_number as _format_number,
    load_stack_priors as _load_stack_priors,
    registry_role_rows as _registry_role_rows,
    stack_prior_role_rows as _stack_prior_role_rows,
)
from src.autopilot_core.baseline_ledger import reconcile_baseline_ledger  # noqa: E402
from scripts.autopilot.journal_shards import journal_shards  # noqa: E402

TRUST_BOUNDARY_FILES = [
    "scripts/benchmark/seed_specialist_routing.py",
    "scripts/benchmark/debug_scorer.py",
    "scripts/benchmark/dataset_adapters.py",
    "/mnt/raid0/llm/epyc-inference-research/scripts/benchmark/question_pool.py",
    "benchmarks/prompts/question_pool.jsonl",
    "scripts/autopilot/safety_gate.py",
    "scripts/autopilot/eval_tower.py",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text()) or {}
    except OSError:
        return {}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    except OSError:
        return []
    return rows


def _baseline_payload(
    root: Path,
    state: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    baseline_yaml = _load_yaml(root / "orchestration" / "autopilot_baseline.yaml")
    state_baseline = state.get("baseline_state") if isinstance(state, dict) else None
    if isinstance(state_baseline, dict) and state_baseline:
        return state_baseline, "orchestration/autopilot_state.json:baseline_state"
    # JRN-5: fold every rotated shard, not just the frozen base file.
    journal_rows: list[dict[str, Any]] = []
    for shard in journal_shards(root / "orchestration"):
        journal_rows.extend(_load_jsonl(shard))
    reconciliation = reconcile_baseline_ledger(journal_rows, None)
    if reconciliation.cutover_ready and isinstance(reconciliation.folded_state, dict):
        return (
            reconciliation.folded_state,
            "orchestration/autopilot_journal.jsonl:baseline_promotion fold",
        )
    return baseline_yaml, "orchestration/autopilot_baseline.yaml"


def _dict_for_tier(data: dict[str, Any], key: str, tier: int) -> dict[str, Any]:
    by_tier = data.get(key)
    if not isinstance(by_tier, dict):
        return {}
    payload = by_tier.get(str(tier))
    if payload is None:
        payload = by_tier.get(tier)
    return payload if isinstance(payload, dict) else {}


def _tier_sort_key(item: tuple[Any, Any]) -> int:
    try:
        return int(item[0])
    except (TypeError, ValueError):
        return 999


def _tier_baseline_lines(baseline: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    tier_values = baseline.get("baselines_by_tier") or {}
    if isinstance(tier_values, dict):
        for tier, quality in sorted(tier_values.items(), key=_tier_sort_key):
            counts = _dict_for_tier(baseline, "per_suite_counts_by_tier", int(tier))
            suite_count = len(_dict_for_tier(
                baseline,
                "per_suite_quality_by_tier",
                int(tier),
            ))
            count_note = f", {len(counts)} suites with counts" if counts else ""
            lines.append(
                f"- T{tier}: quality baseline {_format_number(quality)} "
                f"({suite_count} suites{count_note})"
            )
    if not lines and baseline.get("quality") is not None:
        lines.append(f"- Legacy flat quality baseline: {_format_number(baseline['quality'])}")
    return lines or ["- No baseline data found."]


def _active_suite_line(baseline: dict[str, Any]) -> str:
    suites = _dict_for_tier(baseline, "per_suite_quality_by_tier", 1)
    if not suites:
        suites = baseline.get("per_suite_quality") or {}
    suite_names = sorted(str(name) for name in suites if name)
    if not suite_names:
        return "- Active suites: not found in baseline state."
    return "- Active T1 suites: " + ", ".join(suite_names)


def _stack_prior_active_role_names(stack_priors: dict[str, Any]) -> set[str]:
    roles = stack_priors.get("roles")
    if not isinstance(roles, dict):
        return set()
    return {
        str(name)
        for name, record in roles.items()
        if isinstance(name, str)
        and isinstance(record, dict)
        and record.get("deployment_status") == "live_stack"
    }


def _runtime_state_lines(state: dict[str, Any]) -> list[str]:
    if not state:
        return ["- AutoPilot state file not found or unreadable."]
    lines = [
        f"- paused: {str(bool(state.get('paused'))).lower()}",
        f"- trial_counter: {state.get('trial_counter', 'unknown')}",
    ]
    pause_reason = state.get("pause_reason")
    if state.get("paused") and pause_reason:
        lines.append(f"- pause_reason: {_clean(pause_reason, 180)}")
    in_flight = state.get("in_flight_trial")
    if isinstance(in_flight, dict):
        action = in_flight.get("action") or {}
        action_type = action.get("type") if isinstance(action, dict) else None
        lines.append(
            "- in_flight_trial: "
            f"{in_flight.get('trial_id', 'unknown')} "
            f"({action_type or 'unknown action'})"
        )
    last_invalid = state.get("last_invalid_reason")
    if last_invalid:
        lines.append(f"- last_invalid_reason: {_clean(last_invalid, 180)}")
    pareto_epoch_ts = state.get("pareto_epoch_ts")
    if pareto_epoch_ts:
        lines.append(f"- pareto_epoch_ts: {pareto_epoch_ts}")
    pareto_exclude_before_ts = state.get("pareto_exclude_before_ts")
    if pareto_exclude_before_ts:
        lines.append(f"- pareto_exclude_before_ts: {pareto_exclude_before_ts}")
    active_eras = state.get("active_instrument_eras")
    if isinstance(active_eras, dict) and active_eras:
        eras = ", ".join(
            f"{_clean(str(scope), 80)}={_clean(str(era), 80)}"
            for scope, era in sorted(active_eras.items())
        )
        lines.append(f"- active_instrument_eras: {eras}")
    frontier_rerun = state.get("frontier_rerun_required")
    if isinstance(frontier_rerun, dict) and frontier_rerun.get("required"):
        reason = _clean(str(frontier_rerun.get("reason", "required")), 180)
        # E8-PANELS-a: show the progress counters the gate now keeps current on
        # the open marker. Previously this line carried the reason only, so the
        # banner said "rerun required" while the operator brief said 0/16 and
        # the live gate knew 15/16 — three surfaces, three answers.
        try:
            completed = int(frontier_rerun.get("completed_numeric_trials") or 0)
            minimum = int(frontier_rerun.get("min_numeric_trials") or 0)
        except (TypeError, ValueError):
            completed = minimum = 0
        progress = f" [{completed}/{minimum}]" if minimum else ""
        lines.append(f"- frontier_rerun_required: true{progress} ({reason})")
    return lines


def _tier_spec_lines(root: Path) -> list[str]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.autopilot_core.tier_specs import (  # type: ignore
            DEFAULT_FRONTIER_TIER,
            LEGACY_OBJECTIVE_POLICY,
            MIN_FRONTIER_EVAL_TIER,
            TASK_RATE_OBJECTIVE_POLICY,
            TIER_SPECS,
        )
    except Exception as exc:
        msg = _clean(f"{type(exc).__name__}: {exc}")
        return [f"- Tier spec import failed: {msg}"]

    lines = [
        f"- minimum frontier tier: T{MIN_FRONTIER_EVAL_TIER}",
        f"- default frontier tier: T{DEFAULT_FRONTIER_TIER}",
        f"- legacy objective policy: {LEGACY_OBJECTIVE_POLICY}",
        f"- task-rate shadow policy: {TASK_RATE_OBJECTIVE_POLICY}",
    ]
    for tier, spec in sorted(TIER_SPECS.items()):
        lines.append(f"- T{tier}: {_clean(spec.label)}")
    return lines


def generate_system_card(
    root: Path | str = DEFAULT_ROOT,
    *,
    state_override: dict[str, Any] | None = None,
) -> str:
    """Return the current AutoPilot system card as Markdown."""
    root_path = Path(root)
    registry = _load_yaml(root_path / "orchestration" / "model_registry.yaml")
    stack_priors = _load_stack_priors(
        root_path / "orchestration" / "derived" / "stack_priors.yaml"
    )
    state = state_override if state_override is not None else _load_json(
        root_path / "orchestration" / "autopilot_state.json"
    )
    baseline, baseline_source = _baseline_payload(root_path, state)
    role_source = STACK_PRIORS_SOURCE
    role_rows = _stack_prior_role_rows(stack_priors)
    if not role_rows:
        role_source = COMPILED_REGISTRY_FALLBACK_SOURCE
        role_rows = _compiled_registry_role_rows(
            registry_path=root_path / "orchestration" / "model_registry.yaml",
            descriptor_path=root_path / "orchestration" / "model_descriptors.yaml",
        )
    if not role_rows:
        role_source = DEGRADED_REGISTRY_FALLBACK_SOURCE
        role_rows = _registry_role_rows(registry)
    active_role_names = (
        _stack_prior_active_role_names(stack_priors)
        if role_source == STACK_PRIORS_SOURCE
        else {
            row.split("|")[1].strip()
            for row in role_rows
            if row.startswith("|") and not row.startswith("| Role")
        }
    )

    lines: list[str] = [
        "# AutoPilot Generated System Card",
        "",
        "Generated from repository files at controller-prompt assembly time.",
        "Do not hand-edit this file; edit the source registries or constitution.",
        "",
        "## Runtime State",
        "",
        *_runtime_state_lines(state),
        "",
        "## Active Model-Serving Roles",
        "",
        f"- Source: {role_source}",
        "",
    ]
    if role_rows:
        lines.extend(
            [
                "| Role | Port | Model | Tier | Acceleration | Requirements | Throughput | Description |",
                "|---|---:|---|---|---|---|---:|---|",
                *role_rows,
            ]
        )
    else:
        lines.append("- No active local server roles found in generated stack priors or registry.")
    legacy_architect_role = "architect" "_coding"
    live_architect_role = "architect_general"
    if legacy_architect_role not in active_role_names:
        lines.extend(
            [
                "",
                f"- {legacy_architect_role} is historical only; use {live_architect_role} "
                f"as the live architect server role and port. {legacy_architect_role} "
                "is not an active server role.",
            ]
        )

    lines.extend(
        [
            "",
            "## Evaluation Instrument",
            "",
            *_tier_spec_lines(root_path),
            _active_suite_line(baseline),
            "",
            "## Baselines",
            "",
            f"- Source: {baseline_source}",
            *_tier_baseline_lines(baseline),
            "",
            "## Eval Trust Boundary",
            "",
            "These files are measurement/trust-boundary surfaces, not autonomous "
            "experiment knobs:",
        ]
    )
    lines.extend(f"- `{path}`" for path in TRUST_BOUNDARY_FILES)
    lines.extend(
        [
            "",
            "## Generated-Card Rules",
            "",
            "- Runtime facts in this card supersede old handoffs, memories, and "
            "program text.",
            "- If this card contradicts an action idea, skip or choose an "
            "observational action.",
            "- If this card is missing a role, port, suite, or flag, do not invent it.",
            "- Regenerate this card after registry, baseline, tier-spec, or "
            "autopilot-state changes.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


REQUIRED_CARD_SECTIONS = (
    "# AutoPilot Generated System Card",
    "## Runtime State",
    "## Active Model-Serving Roles",
    "## Evaluation Instrument",
    "## Baselines",
    "## Eval Trust Boundary",
    "## Generated-Card Rules",
)


def write_system_card(root: Path | str = DEFAULT_ROOT, output: Path | None = None) -> Path:
    root_path = Path(root)
    out_path = output or (root_path / "scripts" / "autopilot" / "system_card.md")
    out_path.write_text(generate_system_card(root_path))
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stdout", action="store_true")
    parser.add_argument(
        "--local-canary-shadow",
        action="store_true",
        help="Replay saved local canaries as JSON on stdout",
    )
    parser.add_argument("--local-canary-evidence", type=Path)
    parser.add_argument("--local-canary-scenario", type=Path)
    args = parser.parse_args(argv)

    if args.local_canary_shadow:
        if args.check or args.output is not None:
            parser.error("the local canary shadow report only writes to stdout")
        from src.autopilot_core.local_canary import (
            CanaryEvidence,
            ShadowScenario,
            build_shadow_report,
        )

        evidence_path = args.local_canary_evidence or (
            args.root / "orchestration" / "local_canary_evidence.json"
        )
        try:
            evidence = CanaryEvidence.model_validate_json(evidence_path.read_bytes())
            scenario = (
                ShadowScenario.model_validate_json(args.local_canary_scenario.read_bytes())
                if args.local_canary_scenario
                else None
            )
            report = build_shadow_report(
                args.root / "orchestration" / "model_descriptors.yaml", evidence, scenario
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if args.local_canary_evidence or args.local_canary_scenario:
        parser.error("canary evidence and scenario options require --local-canary-shadow")

    if args.check:
        try:
            text = generate_system_card(args.root)
        except Exception as exc:
            print(f"gen_system_card --check failed: {exc}", file=sys.stderr)
            return 1
        missing = [section for section in REQUIRED_CARD_SECTIONS if section not in text]
        if missing:
            print(
                f"gen_system_card --check failed: missing required sections: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1
        return 0

    text = generate_system_card(args.root)
    output = args.output or (args.root / "scripts" / "autopilot" / "system_card.md")
    if args.stdout:
        print(text, end="")
        return 0
    output.write_text(text)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
