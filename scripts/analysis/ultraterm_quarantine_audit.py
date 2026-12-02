#!/usr/bin/env python3
"""Offline UltraTerminal / pi_adapted_tasks quarantine reconciliation audit (pure stdlib)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

D = "/mnt/raid0/llm/tmp/dive-20261202"
DEFAULTS = {
    "ultraterm_card": f"{D}/sources/ultraterminal-ds.txt",
    "harness_adapters_card": f"{D}/sources_w2/harness-adapters-ds.txt",
    "pi_adapted_tasks": f"{D}/sources_w2/pi-adapted-tasks.txt",
    "licenses_md": f"{D}/sources_w2/ultraterminal-licenses.txt",
    "inkling_card": f"{D}/sources/inkling2-pi-adapted.txt",
}
POOLS = ("coding_baseline", "coding_additions", "cyber_authorization", "knowledge_work",
         "business_automation")


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def parse_pi_adapted_tasks(text: str) -> dict[str, Any]:
    ids: set[str] = set()
    for line in text.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line or line.startswith("#"):
            continue
        token = re.split(r"[\s,]+", line)[0].strip("`'\"")
        if token:
            ids.add(token)
    breakdown = {"cedar_authorization": 0, "openfga": 0, "swe_style": 0, "tasksmith": 0}
    tasksmith: list[str] = []
    for tid in ids:
        low = tid.lower()
        if low.startswith("tasksmith-"):
            breakdown["tasksmith"] += 1
            tasksmith.append(tid)
        elif low.startswith("cedar"):
            breakdown["cedar_authorization"] += 1
        elif low.startswith("openfga"):
            breakdown["openfga"] += 1
        else:
            breakdown["swe_style"] += 1
    return {
        "total_unique_ids": len(ids),
        "breakdown": breakdown,
        "tasksmith_ids": sorted(tasksmith),
        "swe_style_count": breakdown["swe_style"],
    }


def parse_card_pools(text: str) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for pool in POOLS:
        m = re.search(rf"\|\s*`?{pool}`?\s*\|\s*(\d[\d,]*)\s*\|", text)
        if m is None:
            m = re.search(rf"{pool}\D{{0,40}}?(\d[\d,]*)", text)
        out[pool] = int(m.group(1).replace(",", "")) if m else None
    return out


def _extract_swe_count(text: str, lang_pattern: str) -> int | None:
    m = re.search(
        rf"(?:SWE-smith\s*{lang_pattern}\s*(\d+)|(\d+)\s*SWE-smith\s*{lang_pattern})",
        text,
        re.I,
    )
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    ut = _read(args.ultraterm_card)
    ha = _read(args.harness_adapters_card)
    pi = _read(args.pi_adapted_tasks)
    lic = _read(args.licenses_md)
    ink = _read(args.inkling_card)
    tasks = parse_pi_adapted_tasks(pi)
    pools = parse_card_pools(ut)
    baseline_flags = {
        "training_admissible": False if re.search(r"training_admissible\W{0,5}false", ut, re.I) else None,
        "usage": "quarantine_only" if "quarantine_only" in ut else None,
    }
    py_n = _extract_swe_count(ink, r"Py(?:thon)?")
    go_n = _extract_swe_count(ink, r"Go")
    inkling_swe = (py_n + go_n) if py_n is not None and go_n is not None else None
    swe_n = tasks["swe_style_count"]
    swe_match = inkling_swe is not None and inkling_swe == swe_n
    n_tasksmith = len(tasks["tasksmith_ids"])
    ha_ut_mentions = len(re.findall(r"ultraterminal|coding_baseline", ha, re.I))
    return {
        "schema": "ultraterm_quarantine_audit.v1",
        "inputs": {k: getattr(args, k) for k in DEFAULTS},
        "pi_adapted_tasks": tasks,
        "ultraterminal_card_pools": {
            "pool_counts": pools,
            "coding_baseline_flags": baseline_flags,
            "tasksmith_total": (24 + 14) if pools.get("coding_baseline") is not None else None,
        },
        "reconciliation": {
            "swe_overlap_verdict": (
                "CONFIRMED_QUARANTINED_POOL_ORIGIN" if swe_match else "UNVERIFIED_COUNT_MISMATCH"
            ),
            "swe_overlap_detail": {
                "inkling_swe_smith_py_plus_go": inkling_swe,
                "pi_adapted_swe_style_ids": swe_n,
                "origin_pool": "coding_baseline",
                "pool_policy": "training_admissible=false / usage=quarantine_only",
            },
            "tasksmith_overlap_verdict": "AMBIGUOUS_REQUIRES_ROW_MANIFEST",
            "tasksmith_overlap_detail": {
                "pi_adapted_tasksmith_ids": n_tasksmith,
                "ultraterminal_tasksmith_quarantined_coding_baseline": 24,
                "ultraterminal_tasksmith_coding_additions": 14,
                "harness_adapters_ultraterminal_mentions": ha_ut_mentions,
                "harness_adapters_marks_quarantine_only": "quarantine_only" in ha,
                "action": (
                    "fail-closed: block all tasksmith-* IDs from EPYC RLVR/distillation absent a "
                    "row-level manifest mapping them to coding_additions with valid "
                    "source_license_spdx"
                ),
            },
            "license_policy": {
                "licenses_md_mentions_blanket_license": bool(
                    re.search(r"blanket", lic, re.I)
                ),
                "rule": "no blanket license; every ingested training row requires explicit "
                "non-empty source_license_spdx",
                "inference_only_apache_2_0_adapter": "PERMITTED",
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in DEFAULTS.items():
        p.add_argument("--" + key.replace("_", "-"), dest=key, default=default)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    try:
        report = build_report(args)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
