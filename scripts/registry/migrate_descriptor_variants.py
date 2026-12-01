#!/usr/bin/env python3
"""CLI for RTG-VAR-2 descriptor v3 variant sub-entry migration and validation.

Migrates ``orchestration/model_descriptors.yaml`` (or a specified descriptor v3
file) by adding validated ``variants`` sub-entries under each ``(model, quant)``
record while preserving the per-``(model, quant)`` identity invariant and
reusing SEC-ART launch-time GGUF fingerprint pins without re-hashing GGUFs.

Note: ``orchestration/model_descriptors.yaml`` is hash-pinned by
``orchestration/derived/stack_priors.yaml`` and
``docs/generated/current_stack_summary.md``. Use ``--dry-run`` or ``--check``
for read-only inspection; after writing in-place, refresh stack artifacts with:

    uv run python scripts/registry/stack_change_pipeline.py update
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.registry.model_descriptors import (  # noqa: E402
    DEFAULT_DESCRIPTOR_OUTPUT,
    DEFAULT_LEAN_REGISTRY,
    DescriptorVariantError,
    load_yaml_mapping,
    migrate_descriptors_add_variants,
    validate_descriptor_variants,
)


def _summarize(migrated: dict[str, Any]) -> dict[str, Any]:
    models_out: list[dict[str, Any]] = []
    pinned_count = 0
    total_variants = 0
    total_shard_pins = 0
    for model in migrated.get("models") or []:
        variants = model.get("variants") or []
        total_variants += len(variants)
        for variant in variants:
            if variant.get("sha256_provenance") == "sec_art_registry_pin":
                pinned_count += 1
            total_shard_pins += len(variant.get("shard_sha256") or {})
        models_out.append(
            {
                "model_id": model.get("model_id"),
                "quant": model.get("quant"),
                "role_count": len((model.get("role_bindings") or {}).get("roles") or []),
                "variant_count": len(variants),
                "variants": variants,
            }
        )
    return {
        "descriptor_version": migrated.get("descriptor_version"),
        "variant_policy": migrated.get("variant_policy"),
        "model_count": len(models_out),
        "variant_count": total_variants,
        "sec_art_registry_pinned_variants": pinned_count,
        "sec_art_shard_pins_reused": total_shard_pins,
        "models": models_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RTG-VAR-2: migrate/validate descriptor v3 variant sub-entries"
    )
    parser.add_argument(
        "--descriptors",
        type=Path,
        default=DEFAULT_DESCRIPTOR_OUTPUT,
        help="Input descriptor v3 YAML file (default: orchestration/model_descriptors.yaml)",
    )
    parser.add_argument(
        "--lean",
        type=Path,
        default=DEFAULT_LEAN_REGISTRY,
        help="Lean model registry YAML used for SEC-ART pins and serving device/path resolution",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output YAML path (defaults to --descriptors when writing in place)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print migrated descriptor YAML to stdout without modifying any file",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print a compact JSON summary of migrated variants without modifying any file",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 iff --descriptors already carries valid RTG-VAR-2 variants matching migration",
    )
    args = parser.parse_args(argv)

    current = load_yaml_mapping(args.descriptors)
    try:
        migrated = migrate_descriptors_add_variants(
            current,
            lean_registry_path=args.lean,
        )
    except DescriptorVariantError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.check:
        errors = validate_descriptor_variants(current, require_variants=True)
        if errors:
            for err in errors:
                print(f"DRIFT: {err}", file=sys.stderr)
            return 1
        if current != migrated:
            print(
                f"DRIFT: {args.descriptors} variants differ from fresh RTG-VAR-2 migration",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.descriptors} has valid up-to-date RTG-VAR-2 variants")
        return 0

    if args.json_summary:
        print(json.dumps(_summarize(migrated), indent=2, sort_keys=False))
        return 0

    rendered = yaml.safe_dump(
        migrated,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=200,
    )
    if args.dry_run:
        sys.stdout.write(rendered)
        return 0

    target = args.output or args.descriptors
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")
    summary = _summarize(migrated)
    print(
        f"OK: migrated {summary['model_count']} models -> {summary['variant_count']} variants "
        f"({summary['sec_art_registry_pinned_variants']} SEC-ART pinned) to {target}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
