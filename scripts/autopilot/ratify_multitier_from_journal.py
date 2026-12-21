#!/usr/bin/env python3
"""Operator-ratified multitier baseline bundle built from verified journal rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.autopilot_core.multitier_decision import (  # noqa: E402
    MULTITIER_POLICY_VERSION,
    build_tier_baseline_evidence,
    evaluate_tier_validation,
)

ARTIFACT_SCHEMA = "epyc.multitier_incumbent_tier_baseline.v1"
BUNDLE_SCHEMA = "epyc.multitier_baseline_bundle.v1"
MIN_COUNTS = {1: 50, 2: 400, 3: 100}


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _load_rows(journal: Path, wanted: dict[int, int]) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    ids = set(wanted.values())
    with open(journal, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("trial_id") in ids:
                found[int(row["trial_id"])] = row
    out = {}
    for tier, tid in wanted.items():
        row = found.get(tid)
        if row is None:
            raise ValueError(f"trial {tid} (T{tier}) not found in {journal}")
        if int(row.get("tier") or 0) != tier:
            raise ValueError(f"trial {tid} has tier {row.get('tier')}, expected {tier}")
        out[tier] = row
    return out


def _ledger_sha(ledger: dict[str, Any], core_id: str) -> str | None:
    entry = ledger.get(core_id)
    if entry is None and isinstance(ledger.get("cores"), dict):
        entry = ledger["cores"].get(core_id)
    if isinstance(entry, dict):
        return entry.get("dataset_content_sha256")
    return None


def _write_immutable(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _blocked(entry: Any) -> str:
    return str(entry.get("blocked_reason") or "") if isinstance(entry, dict) else ""


def ratify_from_journal(
    *,
    operator_ratified_by: str,
    reason: str,
    t1_trial: int,
    t2_trial: int,
    t3_trial: int,
    journal_path: Path,
    state_path: Path,
    ledger_path: Path,
    artifacts_dir: Path,
    tag: str | None = None,
    refresh_production_best: bool = False,
    allow_ledger_mismatch: bool = False,
    dry_run: bool = False,
    min_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    if not (operator_ratified_by or "").strip():
        raise ValueError("operator_ratified_by is required")
    if not (reason or "").strip():
        raise ValueError("reason is required")
    mins = {**MIN_COUNTS, **(min_counts or {})}
    tag = tag or datetime.now(timezone.utc).strftime("%Y%m%d")
    trials = {1: t1_trial, 2: t2_trial, 3: t3_trial}
    rows = _load_rows(Path(journal_path), trials)

    baselines: dict[int, dict[str, Any]] = {}
    for t, row in rows.items():
        ed = row.get("eval_details") or {}
        b = build_tier_baseline_evidence(
            SimpleNamespace(
                tier=t,
                quality=row.get("quality"),
                reliability=row.get("reliability"),
                question_results=ed.get("question_results"),
                details=ed.get("details") or {},
            ),
            tier=t,
        )
        if b["n_questions"] < mins[t]:
            raise ValueError(f"T{t} has {b['n_questions']} questions < {mins[t]}")
        for key in ("core_id", "dataset_content_sha256", "test_profile"):
            if not b[key]:
                raise ValueError(f"T{t} baseline has empty {key}")
        baselines[t] = b

    ledger: dict[str, Any] = {}
    if Path(ledger_path).exists():
        ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    if not allow_ledger_mismatch:
        for t in (2, 3):
            b = baselines[t]
            if not isinstance(ledger, dict) or not ledger:
                raise ValueError(f"ledger missing/empty at {ledger_path}")
            if _ledger_sha(ledger, b["core_id"]) != b["dataset_content_sha256"]:
                raise ValueError(f"T{t} dataset_content_sha256 mismatches ledger for {b['core_id']}")

    for t, b in baselines.items():
        v = evaluate_tier_validation([b], b, tier=t)
        if v.instrument_match is not True or v.overlap_ratio != 1.0:
            raise ValueError(f"T{t} self-check failed: {v.to_dict()}")

    now = datetime.now(timezone.utc).isoformat()
    head = _git_head()
    payloads = {
        t: {
            "schema": ARTIFACT_SCHEMA,
            "source_trial_id": trials[t],
            "operator_ratified_by": operator_ratified_by,
            "ratification_reason": reason,
            "created_at": now,
            "git_head_sha": head,
            "baseline": baselines[t],
        }
        for t in (1, 2, 3)
    }
    d2 = (rows[2].get("eval_details") or {}).get("details") or {}
    bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA,
        "policy_version": MULTITIER_POLICY_VERSION,
        "status": "operator_ratified",
        "operator_ratified_by": operator_ratified_by,
        "ratification_reason": reason,
        "boundary": now,
        "execution_instrument_id": d2.get("eval_execution_instrument_id"),
        "scoring_schedule_id": d2.get("eval_scoring_schedule_id"),
        "objective_policy": (rows[2].get("eval_details") or {}).get("objective_policy_live"),
        "source_trials": {str(t): trials[t] for t in (1, 2, 3)},
        "artifacts": {},
        "tiers": {str(t): baselines[t] for t in (1, 2, 3)},
    }
    summary: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "tag": tag,
        "source_trials": bundle["source_trials"],
        "n_questions": {str(t): baselines[t]["n_questions"] for t in baselines},
        "artifacts": {},
    }
    for t in (1, 2, 3):
        path = Path(artifacts_dir) / f"multitier_incumbent_t{t}_{tag}.json"
        bundle["artifacts"][str(t)] = {"path": str(path), "sha256": None}
    if dry_run:
        summary["bundle"] = bundle
        return summary

    for t in (1, 2, 3):
        path = Path(artifacts_dir) / f"multitier_incumbent_t{t}_{tag}.json"
        data = (json.dumps(payloads[t], indent=2, sort_keys=True) + "\n").encode()
        sha = _write_immutable(path, data)
        bundle["artifacts"][str(t)] = {"path": str(path), "sha256": sha}
    summary["artifacts"] = bundle["artifacts"]

    sp = Path(state_path)
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    state["multitier_baseline_bundle"] = bundle
    state.pop("multitier_instrument_drift_alarm", None)
    if _blocked(state.get("multitier_last_rejected")).endswith("instrument identities differ"):
        state.pop("multitier_last_rejected", None)
    for key in ("multitier_rollback_pending", "multitier_pending_validation"):
        if _blocked(state.get(key)) == "instrument_mismatch":
            state.pop(key, None)
    _atomic_write_json(sp, state)
    summary["state_path"] = str(sp)

    if refresh_production_best:
        from scripts.autopilot.species.structural_lab import StructuralLab

        lab = StructuralLab()
        fn = getattr(lab, "save_checkpoint", None) or lab.checkpoint_state
        cp = fn(
            trial_id=t2_trial,
            notes=f"operator-ratified production_best ({reason})",
            mark_production_best=True,
        )
        summary["checkpoint_dir"] = str(cp)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--operator-ratified-by", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--t1-trial", type=int, required=True)
    ap.add_argument("--t2-trial", type=int, required=True)
    ap.add_argument("--t3-trial", type=int, required=True)
    ap.add_argument("--journal-path", type=Path, default=Path("orchestration/autopilot_journal_1.jsonl"))
    ap.add_argument("--state-path", type=Path, default=Path("orchestration/autopilot_state.json"))
    ap.add_argument("--ledger-path", type=Path, default=Path("orchestration/eval_instrument_ledger.json"))
    ap.add_argument("--artifacts-dir", type=Path, default=Path("/mnt/raid0/llm/epyc-root/artifacts/operator"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--refresh-production-best", action="store_true")
    ap.add_argument("--allow-ledger-mismatch", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    a = ap.parse_args(argv)
    if not a.operator_ratified_by.strip() or not a.reason.strip():
        print("error: --operator-ratified-by and --reason must be non-empty", file=sys.stderr)
        return 2
    try:
        s = ratify_from_journal(
            operator_ratified_by=a.operator_ratified_by,
            reason=a.reason,
            t1_trial=a.t1_trial,
            t2_trial=a.t2_trial,
            t3_trial=a.t3_trial,
            journal_path=a.journal_path,
            state_path=a.state_path,
            ledger_path=a.ledger_path,
            artifacts_dir=a.artifacts_dir,
            tag=a.tag,
            refresh_production_best=a.refresh_production_best,
            allow_ledger_mismatch=a.allow_ledger_mismatch,
            dry_run=a.dry_run,
        )
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(s, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
