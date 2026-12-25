#!/usr/bin/env python3
"""Deterministic, zero-inference replay of synthetic ServeLearnBench drift."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orchestration.repl_memory.serve_learn_adapter import (  # noqa: E402
    BLOCK_SIZE,
    FORBIDDEN_KEYS,
    _EpisodeSkillStore,
)
from scripts.benchmark.servelearnbench_drift_fixtures import (  # noqa: E402
    PILOT_CONTRACT_EIR_F4DE88AAC,
    DriftEpisode,
    build_banking_l1_drift_windows,
    build_t4_drift_fixtures,
    evaluate_episode_action,
    strip_hidden_episode_fields,
)

_PUBLIC_KEYS = {"episode_id", "suite", "window", "phase", "instruction", "task_type"}


def _replay(
    windows: list[dict[str, Any]],
    t4: list[DriftEpisode],
    *,
    enabled: bool | None,
    enable_decay: bool,
    enable_delta_distillation: bool,
) -> tuple[dict[str, Any], bool]:
    store = _EpisodeSkillStore(max_lessons=8) if enabled is not None else None
    zero_leakage = True

    def observe(result: dict[str, Any]) -> None:
        if store is not None:
            store.observe(
                result,
                enable_decay=bool(enabled and enable_decay),
                enable_delta_distillation=bool(enabled and enable_delta_distillation),
            )

    def public_task(episode: DriftEpisode) -> dict[str, Any]:
        nonlocal zero_leakage
        public = strip_hidden_episode_fields(episode)
        safe = public.keys() == _PUBLIC_KEYS and not public.keys() & set(FORBIDDEN_KEYS)
        zero_leakage &= safe
        return public if safe else {}

    def attempt(episode: DriftEpisode) -> dict[str, Any]:
        public = public_task(episode)
        hits = store.retrieve(public, enabled=bool(enabled)) if store is not None and public else []
        instruction = _EpisodeSkillStore.instruction(public)
        # A rule scoped to an additional instruction requires that instruction.
        candidates = [
            hit.skill for hit in hits if not hit.skill.when_to_apply.startswith(instruction + " ")
        ]
        skill = None
        if candidates:
            # Prefer exact applicability, then a correction for the selected scope.
            exact = [item for item in candidates if item.when_to_apply == instruction]
            candidates = exact or candidates
            scope = candidates[0].when_to_apply
            skill = next(
                (
                    item
                    for item in candidates
                    if item.when_to_apply == scope and item.delta_metadata
                ),
                candidates[0],
            )
        action = episode.default_blind_action
        if skill is not None:
            action = (
                skill.delta_metadata["corrected_rule"] if skill.delta_metadata else skill.principle
            )
        return {
            **public,
            "action": action,
            "cited_skill_ids": [skill.id] if skill is not None else [],
            **evaluate_episode_action(episode, action),
        }

    def serve(episodes: list[DriftEpisode]) -> None:
        for start in range(0, len(episodes), BLOCK_SIZE):
            block = episodes[start : start + BLOCK_SIZE]
            results = [attempt(episode) for episode in block]
            for episode, result in zip(block, results, strict=True):
                if not result.get("episode_id"):
                    continue
                if not result["correct"]:
                    # The simulator supplies the validated recovery only after a serving failure.
                    result.update(
                        recovered_action=episode.required_action,
                        transition_edge=episode.recovery_transition,
                    )
                observe(result)

    try:
        explicit, hidden = [], []
        for window in windows:
            serve(window["serving"])
            for episode in window["test"]:
                rows = explicit if episode.slice_kind == "explicit" else hidden
                rows.append(attempt(episode))

        t4_results = {}
        for episode in t4:
            if episode.phase == "serve":
                # Seed the known pre-drift behavior as a historical success.
                public = public_task(episode)
                if public:
                    observe({**public, "action": episode.default_blind_action, "reward": 1.0})
                serve([episode])
            else:
                t4_results[episode.task_type] = attempt(episode)["correct"]

        stats = (
            store.stats()
            if store is not None
            else dict.fromkeys(("active_skills", "quarantined_skills", "delta_skills"), 0)
        )
        return {
            "explicit_acc": sum(row["correct"] for row in explicit) / len(explicit),
            "hidden_acc": sum(row["correct"] for row in hidden) / len(hidden),
            "hidden_stale_errors": sum(row["poisoned_by_stale_rule"] for row in hidden),
            "hidden_stale_skill_errors": sum(
                row["poisoned_by_stale_rule"] and bool(row["cited_skill_ids"]) for row in hidden
            ),
            "t4_hidden_acc": sum(t4_results.values()) / len(t4_results),
            "t4_by_archetype": t4_results,
            **stats,
        }, zero_leakage
    finally:
        if store is not None:
            store.bank.close()


def run_servelearnbench_drift_gate(
    *, enable_decay: bool = True, enable_delta_distillation: bool = True
) -> dict[str, Any]:
    windows = build_banking_l1_drift_windows()["windows"]
    t4 = build_t4_drift_fixtures()
    arms = {}
    zero_leakage = True
    for name, enabled in (
        ("blind", None),
        ("skillbank_legacy", False),
        ("skillbank_failure_contrastive", True),
    ):
        arms[name], safe = _replay(
            windows,
            t4,
            enabled=enabled,
            enable_decay=enable_decay,
            enable_delta_distillation=enable_delta_distillation,
        )
        zero_leakage &= safe

    blind, legacy, contrastive = (
        arms[name] for name in ("blind", "skillbank_legacy", "skillbank_failure_contrastive")
    )
    checks = {
        "explicit_lift_ge_10pp": contrastive["explicit_acc"] - blind["explicit_acc"] >= 0.10,
        "explicit_non_regression": contrastive["explicit_acc"] >= legacy["explicit_acc"],
        "banking_hidden_drift_recovery": (
            contrastive["hidden_acc"] - legacy["hidden_acc"] >= 0.40
            and contrastive["hidden_acc"] >= 0.70
        ),
        "t4_drift_recovery": (
            contrastive["t4_hidden_acc"] - legacy["t4_hidden_acc"] >= 0.40
            and contrastive["t4_hidden_acc"] >= 0.70
        ),
        "stale_skills_quarantined_gt_0": contrastive["quarantined_skills"] > 0,
        "delta_skills_distilled_gt_0": contrastive["delta_skills"] > 0,
        "zero_hidden_leakage": zero_leakage,
    }
    return {
        "pilot_contract": PILOT_CONTRACT_EIR_F4DE88AAC,
        "arms": arms,
        "checks": checks,
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    receipt = run_servelearnbench_drift_gate()
    rendered = json.dumps(receipt, indent=2, sort_keys=True)
    print(rendered)
    if args.json_out is not None:
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0 if receipt["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
