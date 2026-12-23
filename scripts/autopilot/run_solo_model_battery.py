#!/usr/bin/env python3
"""Run the standard EvalTower tiers with a single forced serving role."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from eval_tower import EvalTower, core_rotation_index, dataset_content_sha256  # noqa: E402
from journal_shards import JOURNAL_PATH, load_journal_rows  # noqa: E402
from t4_eval import VALID_T4_SPLITS  # noqa: E402

from src.api.routes.chat_pipeline.routing_decision import normalize_ingress_role  # noqa: E402
from src.solo_isolation import STRICT_SOLO_LITERAL_ROLES, resolve_strict_solo_role  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def _latest_t1_cohort() -> tuple[int, int]:
    path_override = os.environ.get("AUTOPILOT_JOURNAL_PATH")
    if path_override:
        path = Path(path_override)
    elif JOURNAL_PATH.exists():
        path = JOURNAL_PATH
    else:
        common_dir = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir"))
        path = common_dir.parent / JOURNAL_PATH.relative_to(REPO_ROOT)
    rows = (r for r in load_journal_rows(path) if r.get("tier") == 1)
    row = max(rows, key=lambda r: int(r["trial_id"]), default=None)
    if row is None:
        raise ValueError(f"No T1 trial found in the journal at {path}")
    trial_id = int(row["trial_id"])
    details = row.get("eval_details") or {}
    provenance = details.get("tier_mix_provenance") or {}
    rotation = provenance.get("core_rotation_index", details.get("core_rotation_index"))
    return trial_id, core_rotation_index(trial_id) if rotation is None else int(rotation)


def route_leaks(rows: list[dict[str, Any]], role: str) -> dict[str, Any]:
    """Count final routes and questions whose reported roles crossed the pin."""
    expected = resolve_strict_solo_role(role)
    counts: Counter[str] = Counter()
    leaked_qids = []
    for row in rows:
        route = row.get("route") or row.get("routed_to")
        history = row.get("role_history") or (row.get("details") or {}).get("role_history") or []
        if isinstance(history, str):
            history = [history]
        final_role = route or (history[-1] if history else None)
        counts[str(final_role) if final_role else "unknown"] += 1
        if expected in STRICT_SOLO_LITERAL_ROLES:
            leaked = (
                route != expected or not history or any(touched != expected for touched in history)
            )
        else:
            leaked = any(
                str(normalize_ingress_role(touched)) != expected
                for touched in [route, *history]
                if touched
            )
        if leaked:
            leaked_qids.append(row.get("qid") or row.get("question_id"))
    return {
        "route_counts": dict(sorted(counts.items())),
        "leak_count": len(leaked_qids),
        "leaked_qids": leaked_qids,
    }


class _DryRunDraw(Exception):
    def __init__(self, questions: list[dict[str, Any]]) -> None:
        self.questions = questions


class _DryRunTower(EvalTower):
    def _eval_batch(self, questions, client, **kwargs):
        # The production draw has finished. Stop before dispatch, scoring, or journal writes.
        raise _DryRunDraw(questions)


def _parse_tiers(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",")]
    if any(part not in {"1", "2", "3", "4"} for part in parts):
        raise argparse.ArgumentTypeError("expected a comma-separated subset of 1,2,3,4")
    return list(dict.fromkeys(map(int, parts)))


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="frontdoor")
    parser.add_argument("--tiers", type=_parse_tiers, default="1,2,3,4")
    parser.add_argument("--url", default="http://localhost:8000")
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--t1-trial-id", type=int)
    cohort.add_argument("--match-active-t1-cohort", action="store_true")
    parser.add_argument("--t4-split", choices=VALID_T4_SPLITS, default="all")
    parser.add_argument("--sidecar-dir", type=Path, default=Path("solo_battery_sidecars"))
    parser.add_argument("--output", type=Path, default=Path("solo_model_battery.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    role = args.role.strip()
    if not role:
        parser.error("--role must be nonempty")
    role = resolve_strict_solo_role(role)

    trial_id = args.t1_trial_id
    rotation = core_rotation_index(trial_id)
    if args.match_active_t1_cohort:
        try:
            trial_id, rotation = _latest_t1_cohort()
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    # A configured designed core has a fixed draw and does not rotate.
    if os.environ.get("AUTOPILOT_T1_CORE_ID", "").strip():
        rotation = None

    tower = (_DryRunTower if args.dry_run else EvalTower)(url=args.url)
    run_dir = None
    if not args.dry_run:
        args.sidecar_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.sidecar_dir)).resolve()
    receipt = {
        "meta": {
            "role": role,
            "allow_delegation": False,
            "url": args.url,
            "dry_run": args.dry_run,
            "t1_trial_id": trial_id,
            "t1_rotation": rotation,
            "t4_split": args.t4_split,
            "code_sha": _git("rev-parse", "HEAD"),
            "source_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
            "ts_start": _timestamp(),
        },
        "tiers": {},
    }
    failed = False
    for tier in args.tiers:
        started = _timestamp()
        tier_dir = run_dir / f"t{tier}" if run_dir is not None else None
        if tier_dir is not None:
            tower.set_question_artifact_dir(tier_dir)
        tower.set_trial_context(trial_id if tier == 1 else None)
        try:
            result = tower.evaluate(
                tier,
                trial_id=trial_id if tier == 1 else None,
                t1_rotation_index=rotation,
                t4_split=args.t4_split,
                force_role=role,
                allow_delegation=False,
            )
        except _DryRunDraw as draw:
            entry = {
                "n_questions": len(draw.questions),
                "dataset_content_sha256": dataset_content_sha256(draw.questions),
            }
        else:
            details = result.details
            if args.dry_run:
                entry = {"n_questions": 0, "error": result.quality_unmeasured_reason}
                failed = True
            else:
                leak_report = route_leaks(result.question_results, role)
                persistence = details.get("question_sidecar_persistence") or {}
                entry = {
                    "quality": result.quality if result.quality_measured else None,
                    "quality_unmeasured_reason": result.quality_unmeasured_reason,
                    "pass_rate": details.get("correct", 0) / result.n_questions
                    if result.n_questions
                    else None,
                    "task_rate_qph": details.get("task_rate_qph"),
                    "goodput_qph": details.get("goodput_qph"),
                    "reliability": result.reliability,
                    "auroc": result.auroc,
                    "eval_wall_s": result.eval_wall_s,
                    "n_questions": result.n_questions,
                    **leak_report,
                    "dataset": {
                        "core_id": result.core_id,
                        **{
                            key: details[key]
                            for key in (
                                "dataset_content_sha256",
                                "full_batch_dataset_content_sha256",
                                "test_profile",
                                "tier_mix_provenance",
                                "t3_policy",
                                "t4_policy",
                            )
                            if key in details
                        },
                    },
                    "sidecars": sorted(str(path) for path in tier_dir.glob("*.jsonl")),
                    "sidecar_persistence": persistence,
                }
                failed |= (
                    not result.quality_measured
                    or bool(leak_report["leak_count"])
                    or persistence.get("archive_complete") is not True
                )
        entry.update(ts_start=started, ts_end=_timestamp())
        receipt["tiers"][str(tier)] = entry
    receipt["meta"]["ts_end"] = _timestamp()
    payload = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.dry_run:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(args.output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
