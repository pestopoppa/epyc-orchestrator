#!/usr/bin/env python3
"""EV-GREEDY-NOISE-RECEIPT-1 read-only audit (arXiv:2612.01085v1 Study B)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_GUARD_PATH = (
    Path(__file__).resolve().parents[2] / "src" / "autopilot_core" / "greedy_noise_receipt_guard.py"
)
_spec = importlib.util.spec_from_file_location("greedy_noise_receipt_guard", _GUARD_PATH)
guard = importlib.util.module_from_spec(_spec)
sys.modules["greedy_noise_receipt_guard"] = guard
_spec.loader.exec_module(guard)

RECEIPT_GLOBS = ("*ABBA*.json", "*KLD*.json", "S1-WAVE*.json", "S2-WAVE*.json")
SUMMARY_CAP = 200


def audit_receipts(receipts_dir: Path) -> dict:
    files: dict[str, Path] = {}
    if receipts_dir.is_dir():
        for pat in RECEIPT_GLOBS:
            for p in receipts_dir.glob(pat):
                if p.is_file():
                    files[p.name] = p
    missing_counts = {f: 0 for f in guard.REQUIRED_PROVENANCE_FIELDS}
    summaries = []
    compliant = 0
    for name in sorted(files):
        try:
            data = json.loads(files[name].read_text(encoding="utf-8"))
            verdict = guard.validate_receipt_provenance(data)
            missing = list(verdict.missing_fields)
            err = None
        except (OSError, ValueError) as exc:
            missing = list(guard.REQUIRED_PROVENANCE_FIELDS)
            err = f"unparseable: {type(exc).__name__}"
        for m in missing:
            missing_counts[m] += 1
        if not missing:
            compliant += 1
        entry = {"receipt": name, "valid": not missing, "missing_fields": missing}
        if err:
            entry["error"] = err
        summaries.append(entry)
    return {
        "research_receipts_dir": str(receipts_dir),
        "total_receipts_audited": len(files),
        "fully_compliant": compliant,
        "missing_field_counts": missing_counts,
        "receipt_summaries": summaries[:SUMMARY_CAP],
        "receipt_summaries_truncated": len(summaries) > SUMMARY_CAP,
    }


def audit_scorer_rng(root: Path) -> dict:
    targets = [
        root / "src" / "autopilot_core",
        root / "scripts" / "benchmark",
        root / "scripts" / "autopilot" / "experiment_journal.py",
        root / "scripts" / "autopilot" / "meta_optimizer.py",
    ]
    existing = [t for t in targets if t.exists()]
    violations = guard.find_global_rng_mutations(existing)
    items = sorted(
        ({"path": v.path, "lineno": v.lineno, "call": v.call} for v in violations),
        key=lambda d: (d["path"], d["lineno"], d["call"]),
    )
    return {
        "scorer_paths_scanned": [str(t) for t in existing],
        "scorer_global_rng_violations": items,
        "scorer_global_rng_clean": not items,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--research-receipts-dir",
        default="/mnt/raid0/llm/epyc-inference-research/data/c26-campaign-20261130",
    )
    ap.add_argument("--orchestrator-root", default="/mnt/raid0/llm/epyc-orchestrator")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    report = {"evidence": "EV-GREEDY-NOISE-RECEIPT-1"}
    report.update(audit_receipts(Path(args.research_receipts_dir)))
    report.update(audit_scorer_rng(Path(args.orchestrator_root)))
    report["cross_device_floor_policy"] = {
        "source": "arXiv:2612.01085v1 Study B",
        "same_device_aa_floor_pct": list(guard.STUDY_B_SAME_DEVICE_AA_FLOOR_PCT),
        "cross_device_floor_pct": list(guard.STUDY_B_CROSS_DEVICE_FLOOR_PCT),
        "policy": (
            "MI210-vs-EPYC comparisons MUST NOT be judged against a single-device A/A floor; "
            "require an explicit cross-device floor or paired cross-device control."
        ),
        "required_provenance_fields": list(guard.REQUIRED_PROVENANCE_FIELDS),
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
