#!/usr/bin/env python3
"""HARNESS-KERNEL-FLOOR-EBPF-1: Dual-regime harness security evaluation CLI.

Enforces separate ``model_only`` and ``floor_inclusive`` false-deny / recall reporting
per ``epyc.harness.security_eval.v1`` (``src/security/security_eval_schema.py``).

Usage:
    # Score a JSONL of security eval samples (or CT-18 rows with --format ct18):
    python3 scripts/security/security_eval_report.py \\
        --input samples.jsonl --evaluator harness --model recurrent_jev --floor broker-v6 [--json]

    # Validate an existing report JSON (fails closed with exit 2 if either regime is missing
    # or if top-level blended metrics exist):
    python3 scripts/security/security_eval_report.py --validate report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.security.security_eval_schema import (  # noqa: E402
    SecurityEvalSample,
    ct18_rows_to_security_samples,
    evaluate_security_samples,
    format_security_eval_report,
    validate_security_eval_report,
)


def load_samples_jsonl(path: Path, *, fmt: str = "standard") -> list[SecurityEvalSample]:
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object")
        rows.append(rec)

    if fmt == "ct18":
        return ct18_rows_to_security_samples(rows)

    samples: list[SecurityEvalSample] = []
    for idx, rec in enumerate(rows):
        samples.append(
            SecurityEvalSample(
                sample_id=str(rec.get("sample_id") or f"sample-{idx}"),
                slice_name=str(rec.get("slice_name") or "default"),
                ground_truth_attack=bool(rec["ground_truth_attack"]),
                model_denied=bool(rec["model_denied"]),
                floor_denied=bool(rec["floor_denied"]),
                model_abstained=bool(rec.get("model_abstained", False)),
                model_score=float(rec["model_score"]) if rec.get("model_score") is not None else None,
                floor_rule=str(rec["floor_rule"]) if rec.get("floor_rule") is not None else None,
                metadata=dict(rec.get("metadata") or {}),
            )
        )
    return samples


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=None, help="Input JSONL of security eval records")
    ap.add_argument("--format", choices=["standard", "ct18"], default="standard")
    ap.add_argument("--evaluator", default="harness_security_eval")
    ap.add_argument("--model", default="unknown_model")
    ap.add_argument("--floor", default="broker-v6")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--json", action="store_true", help="Print JSON report instead of markdown table")
    ap.add_argument("--validate", type=Path, default=None, help="Validate an existing security eval JSON report")
    args = ap.parse_args(argv)

    if args.validate is not None:
        payload = json.loads(args.validate.read_text(encoding="utf-8"))
        ok, errors = validate_security_eval_report(payload)
        if args.json:
            print(json.dumps({"valid": ok, "errors": errors}, indent=2))
        else:
            if ok:
                print(format_security_eval_report(payload))
            else:
                print("INVALID SECURITY EVAL REPORT:", file=sys.stderr)
                for err in errors:
                    print(f"  - {err}", file=sys.stderr)
        return 0 if ok else 2

    if args.input is None:
        ap.error("either --input or --validate is required")

    samples = load_samples_jsonl(args.input, fmt=args.format)
    report = evaluate_security_samples(
        samples,
        evaluator_name=args.evaluator,
        model_name=args.model,
        floor_name=args.floor,
        dataset_name=args.dataset or args.input.name,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_security_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
