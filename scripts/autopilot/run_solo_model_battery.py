#!/usr/bin/env python3
"""Run the standard EvalTower tiers with a single forced serving role."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from eval_tower import (  # noqa: E402
    DISPOSITION_TASK_FAILED,
    CircuitOpenRecovery,
    EvalTower,
    _question_result_qid,
    core_rotation_index,
    dataset_content_sha256,
)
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


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261226
SUBSET_MODE = "stratified_subset"


def _validate_subset(row: dict[str, Any]) -> None:
    selected = row["selected_qids"]
    strata = row["stratum_by_qid"]
    population = Counter(strata.values())
    sample = Counter(strata[qid] for qid in selected)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or len(selected) != row["subset_n"]
        or len(strata) != row["full_n"]
        or row["fraction"] != len(selected) / len(strata)
        or population != row["stratum_population_counts"]
        or sample != row["stratum_sample_counts"]
        or population.keys() != sample.keys()
    ):
        raise ValueError("inconsistent stratified subset counts or uncovered strata")


class _SubsetEvalTower(EvalTower):
    def __init__(self, *, url: str, manifest: dict[str, Any], dry_run: bool) -> None:
        super().__init__(url=url)
        self.manifest = manifest
        self.dry_run = dry_run
        self.subset_digest: str | None = None

    def _eval_batch(self, questions, client, **kwargs):
        tier = kwargs["label"].split(":")[0].removeprefix("T")
        spec = self.manifest["tiers"][tier]
        selected = spec["selected_qids"]
        by_qid = {}
        selected_ids = set(selected)
        for question in questions:
            qid = _question_result_qid(question)
            if qid in selected_ids:
                if qid in by_qid:
                    raise ValueError(f"T{tier}: duplicate manifest qid in draw: {qid}")
                by_qid[qid] = question
        missing = [qid for qid in selected if qid not in by_qid]
        if missing:
            raise ValueError(f"T{tier}: manifest qids missing from draw: {', '.join(missing)}")
        if dataset_content_sha256(questions) != spec["full_dataset_content_sha256"]:
            raise ValueError(f"T{tier}: full draw digest differs from the subset manifest")
        subset = [by_qid[qid] for qid in selected]
        self.subset_digest = dataset_content_sha256(subset)
        if self.dry_run:
            raise _DryRunDraw(subset)
        return super()._eval_batch(subset, client, **kwargs)


def _post_stratified_metrics(
    spec: dict[str, Any], rows: list[dict[str, Any]], raw_rate: float | None
) -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415

    by_qid = {row["qid"]: row for row in rows}
    selected = spec["selected_qids"]
    if len(by_qid) != len(rows) or by_qid.keys() != set(selected):
        raise ValueError("evaluated rows do not match the manifest selection")
    groups = defaultdict(list)
    for qid in selected:
        row = by_qid[qid]
        task_failed = row.get("disposition") == DISPOSITION_TASK_FAILED
        scored = task_failed or not row.get("error")
        correct = scored and not task_failed and row["correct"]
        groups[spec["stratum_by_qid"][qid]].append((correct, scored, row["latency_ms"]))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point = np.zeros(3)
    replicates = np.zeros((BOOTSTRAP_RESAMPLES, 3))
    raw_latency = 0.0
    for stratum, population in sorted(spec["stratum_population_counts"].items()):
        sample = np.asarray(groups[stratum], dtype=float)
        weight = population / spec["full_n"]
        point += weight * sample.mean(axis=0)
        raw_latency += sample[:, 2].sum()
        indices = rng.integers(len(sample), size=(BOOTSTRAP_RESAMPLES, len(sample)))
        replicates += weight * sample[indices].mean(axis=1)

    # Calibrate inverse per-question latency to observed batch throughput so
    # extrapolation retains the measured overlap and overhead of the runner.
    rate_scale = raw_rate * (raw_latency / len(selected)) if raw_rate else 0.0

    def estimate(totals):
        passed, scored, latency = totals.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                "quality": 3.0 * passed / scored,
                "pass_rate": passed,
                "task_rate_qph": rate_scale / latency
                if rate_scale
                else np.full_like(latency, np.nan),
            }

    values = estimate(point)
    intervals = {}
    for key, draws in estimate(replicates).items():
        finite = draws[np.isfinite(draws)]
        intervals[key] = np.quantile(finite, [0.025, 0.975]).tolist() if finite.size else None
    metrics = {key: float(value) if np.isfinite(value) else None for key, value in values.items()}
    rate = metrics["task_rate_qph"]
    return {
        **metrics,
        "goodput_qph": rate * metrics["pass_rate"] if rate is not None else None,
        "ci95": intervals,
    }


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
    parser.add_argument(
        "--circuit-open-retries",
        type=int,
        default=CircuitOpenRecovery.max_retries,
        help="Recovery attempts per question after a circuit-open response (0 disables retries).",
    )
    parser.add_argument(
        "--circuit-open-wait-s",
        type=float,
        default=CircuitOpenRecovery.base_wait_s,
        help="Initial breaker cooldown in seconds before exponential backoff.",
    )
    parser.add_argument(
        "--circuit-probe-prompt",
        default=CircuitOpenRecovery.probe_prompt,
        help="Lightweight prompt to send before retrying ('': retry without a probe).",
    )
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--t1-trial-id", type=int)
    cohort.add_argument("--match-active-t1-cohort", action="store_true")
    parser.add_argument("--t4-split", choices=VALID_T4_SPLITS)
    parser.add_argument("--subset-manifest", type=Path)
    parser.add_argument("--sidecar-dir", type=Path, default=Path("solo_battery_sidecars"))
    parser.add_argument("--output", type=Path, default=Path("solo_model_battery.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.circuit_open_retries < 0:
        parser.error("--circuit-open-retries must be nonnegative")
    if not math.isfinite(args.circuit_open_wait_s) or args.circuit_open_wait_s <= 0:
        parser.error("--circuit-open-wait-s must be finite and positive")
    role = args.role.strip()
    if not role:
        parser.error("--role must be nonempty")
    role = resolve_strict_solo_role(role)

    manifest = None
    manifest_sha256 = None
    if args.subset_manifest is not None:
        try:
            manifest_bytes = args.subset_manifest.read_bytes()
            manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
            manifest = json.loads(manifest_bytes)
            for tier in args.tiers:
                _validate_subset(manifest["tiers"][str(tier)])
                if not manifest["tiers"][str(tier)]["full_dataset_content_sha256"]:
                    raise ValueError(f"T{tier}: missing full draw digest")
            manifest_meta = manifest["meta"]
            manifest_cohort = manifest_meta["t1_trial_id"], manifest_meta["t1_rotation"]
            if manifest_meta["t4_split"] not in VALID_T4_SPLITS:
                raise ValueError("invalid T4 split")
            args.t4_split = args.t4_split or manifest_meta["t4_split"]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"invalid subset manifest: {exc}")

    args.t4_split = args.t4_split or "all"
    trial_id = args.t1_trial_id
    rotation = core_rotation_index(trial_id)
    if manifest is not None and not args.match_active_t1_cohort:
        if trial_id is None or trial_id == manifest_cohort[0]:
            trial_id, rotation = manifest_cohort
    if args.match_active_t1_cohort:
        try:
            trial_id, rotation = _latest_t1_cohort()
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    # A configured designed core has a fixed draw and does not rotate.
    if os.environ.get("AUTOPILOT_T1_CORE_ID", "").strip():
        rotation = None

    if manifest is None:
        tower = (_DryRunTower if args.dry_run else EvalTower)(url=args.url)
    else:
        tower = _SubsetEvalTower(url=args.url, manifest=manifest, dry_run=args.dry_run)
    run_dir = None
    if not args.dry_run:
        tower.circuit_open_recovery = CircuitOpenRecovery(
            max_retries=args.circuit_open_retries,
            base_wait_s=args.circuit_open_wait_s,
            probe_prompt=args.circuit_probe_prompt.strip(),
        )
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
    if manifest is not None:
        receipt["meta"].update(
            sampling_mode=SUBSET_MODE,
            subset_manifest=str(args.subset_manifest),
            subset_fraction_label="1/3",
        )
    failed = False
    for tier in args.tiers:
        started = _timestamp()
        rows = []
        tier_dir = run_dir / f"t{tier}" if run_dir is not None else None
        if tier_dir is not None:
            tower.set_question_artifact_dir(tier_dir)
        tower.set_trial_context(trial_id if tier == 1 else None)
        if isinstance(tower, _SubsetEvalTower):
            tower.subset_digest = None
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
        except ValueError as exc:
            if manifest is None:
                raise
            entry = {"n_questions": 0, "error": str(exc)}
            failed = True
        else:
            details = result.details
            if args.dry_run:
                entry = {"n_questions": 0, "error": result.quality_unmeasured_reason}
                failed = True
            else:
                rows = result.question_results
                leak_report = route_leaks(rows, role)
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
                if isinstance(tower, _SubsetEvalTower):
                    spec = manifest["tiers"][str(tier)]
                    for key in ("quality", "pass_rate", "task_rate_qph", "goodput_qph"):
                        entry[f"raw_subset_{key}"] = entry[key]
                        entry[key] = None
                    if tower.subset_digest is not None:
                        entry["dataset"].update(
                            dataset_content_sha256=tower.subset_digest,
                            full_batch_dataset_content_sha256=spec["full_dataset_content_sha256"],
                        )
                    try:
                        entry.update(
                            _post_stratified_metrics(
                                spec, result.question_results, entry["raw_subset_task_rate_qph"]
                            )
                        )
                    except ValueError as exc:
                        entry["error"] = str(exc)
                        failed = True
                    failed |= entry["task_rate_qph"] is None
        if manifest is not None:
            spec = manifest["tiers"][str(tier)]
            entry["sampling"] = {
                "mode": SUBSET_MODE,
                "subset_n": spec["subset_n"],
                "full_n": spec["full_n"],
                "fraction": spec["fraction"],
                "manifest_path": str(args.subset_manifest),
                "manifest_sha256": manifest_sha256,
                "n_strata": len(spec["stratum_population_counts"]),
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            }
        circuit_open_count = sum(row.get("infra_reason") == "circuit_open" for row in rows)
        entry.update(
            circuit_open_count=circuit_open_count,
            circuit_recoveries=sum(bool(row.get("circuit_recovered")) for row in rows),
            ts_start=started,
            ts_end=_timestamp(),
        )
        if circuit_open_count > 0.1 * entry["n_questions"]:
            print(
                f"WARNING: T{tier} circuit-open failures affected "
                f"{circuit_open_count}/{entry['n_questions']} questions",
                file=sys.stderr,
            )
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
