"""Materialize shared_with projections for the launcher's YAML input.

Only generated alias ports and alias process removal are written. Host launch
policy and topology are inputs; an invalid alias topology is never auto-fixed.
The line-preserving writer keeps the current production artifact byte-identical.
"""

from __future__ import annotations

from pathlib import Path

from scripts.validate.check_shared_with_derivations import (
    Finding,
    apply_fixes,
    load_sources,
)
from src.registry.surface_derivation import derive_launch_manifest, validate_alias_numa


def sync_launch_manifest_aliases(
    *, master_path: Path, manifest_path: Path, topology_path: Path, check: bool = False
) -> bool:
    sources = load_sources(master_path, manifest_path, topology_path)
    validate_alias_numa(sources.master, sources.numa_config)
    expected = derive_launch_manifest(sources.master, sources.manifest)
    findings: list[Finding] = []
    for role, port in expected["port_map"].items():
        if sources.port_map.get(role) != port:
            findings.append(
                Finding(
                    "launch_manifest.port_map",
                    role,
                    str(manifest_path),
                    sources.manifest_lines.line("port_map", role),
                    str(sources.port_map.get(role)),
                    str(port),
                    "alias port derived from shared_with",
                    fix=f"port_map.{role}={port}",
                )
            )
    for role in sources.role_launch_meta.keys() - expected["role_launch_meta"].keys():
        findings.append(
            Finding(
                "launch_manifest.role_launch_meta",
                role,
                str(manifest_path),
                sources.manifest_lines.line("role_launch_meta", role),
                "present",
                "absent",
                "alias has no process of its own",
                fix=f"delete role_launch_meta.{role}",
            )
        )
    if check:
        return not findings
    if findings:
        _, skipped = apply_fixes(sources, findings)
        if skipped:
            raise ValueError("could not materialize launch alias surfaces")
        if not sync_launch_manifest_aliases(
            master_path=master_path,
            manifest_path=manifest_path,
            topology_path=topology_path,
            check=True,
        ):
            raise ValueError("launch alias surfaces still drift after synchronization")
    return True
