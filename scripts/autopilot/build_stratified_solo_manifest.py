#!/usr/bin/env python3
"""Build a one-third solo manifest from JSON containing full, annotated T1–T4 draws.

The input has a meta object (cohort fields and optional seed_by_tier) and tiers
keyed by "1" through "4". Each tier contains questions in draw order and optional
calibration metadata for the chosen seed. Questions carry domain_group and an
optional empirical_difficulty_band (an absent band uses the domain alone).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval_tower import _question_result_qid, dataset_content_sha256

DEFAULT_SEED = 20261226
SUMMARY_FIELDS = ("used_in_seed_search", "delta_quality", "delta_qph_pct", "within_tolerance")


def build_manifest(source: dict[str, Any]) -> dict[str, Any]:
    source_meta = source["meta"]
    seeds = source_meta.get("seed_by_tier", {})
    tiers = {}
    meta = {
        "t1_trial_id": source_meta["t1_trial_id"],
        "t1_rotation": source_meta["t1_rotation"],
        "t4_split": source_meta["t4_split"],
        "target_counts": {},
        "fraction": 0.0,
        "seed_by_tier": {},
        "calibration_summary": {},
    }
    for tier in ("1", "2", "3", "4"):
        draw = source["tiers"][tier]
        questions = draw["questions"]
        full_n = len(questions)
        if not full_n:
            raise ValueError(f"T{tier}: empty draw")
        subset_n = (full_n + 2) // 3
        groups = defaultdict(list)
        stratum_by_qid = {}
        for question in questions:
            qid = _question_result_qid(question)
            if qid in stratum_by_qid:
                raise ValueError(f"T{tier}: duplicate qid {qid}")
            domain = question["domain_group"]
            band = question.get("empirical_difficulty_band")
            stratum = f"{domain}/{band}" if band else domain
            stratum_by_qid[qid] = stratum
            groups[stratum].append(qid)
        counts = {stratum: len(qids) for stratum, qids in groups.items()}
        quotas = {stratum: n * subset_n // full_n for stratum, n in counts.items()}
        remainder_order = sorted(counts, key=lambda s: (-(counts[s] * subset_n % full_n), s))
        for stratum in remainder_order[: subset_n - sum(quotas.values())]:
            quotas[stratum] += 1
        if not all(quotas.values()):
            raise ValueError(f"T{tier}: Hamilton allocation leaves an unsampled stratum")
        quotas = dict(sorted(quotas.items()))
        seed = int(seeds.get(tier, DEFAULT_SEED))
        rng = random.Random(seed)
        selected = [
            qid for stratum, n in quotas.items() for qid in rng.sample(sorted(groups[stratum]), n)
        ]
        calibration = draw.get("calibration", {})
        tiers[tier] = {
            "full_n": full_n,
            "subset_n": subset_n,
            "fraction": subset_n / full_n,
            "full_dataset_content_sha256": dataset_content_sha256(questions),
            "selected_qids": selected,
            "stratum_by_qid": stratum_by_qid,
            "stratum_population_counts": counts,
            "stratum_sample_counts": quotas,
            "calibration": calibration,
        }
        meta["target_counts"][tier] = subset_n
        meta["seed_by_tier"][tier] = seed
        meta["calibration_summary"][tier] = {
            model: {field: row[field] for field in SUMMARY_FIELDS}
            for model, row in calibration.items()
        }
    meta["fraction"] = sum(row["subset_n"] for row in tiers.values()) / sum(
        row["full_n"] for row in tiers.values()
    )
    return {"meta": meta, "tiers": tiers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(json.loads(args.input.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
