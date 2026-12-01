"""A5-20: one active-roles derivation, explicit per-call-site flags.

Pins today's per-call-site role sets (the pre-refactor inline derivations are
kept here as references) for the checked-in launch manifest and for a
synthetic launch meta that exercises launcher_only, aliases and tenants.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.registry.registry_compiler import active_roles_from_launch_meta, launcher_tenant_roles

SYNTHETIC: dict[str, Any] = {
    "frontdoor": {"shared_with_first_n": ["frontdoor_alias"]},
    "coder": {},
    "bare_role": None,  # non-dict meta: always a role
    "eval_batch_frontdoor": {"launcher_only": True, "shared_with_first_n": ["lo_alias"]},
    "tenant_host": {"launcher_only": True, "tenant_role": "shadow_tenant"},
}


def _legacy_pipeline_roles(meta: dict[str, Any]) -> set[str]:
    """stack_change_pipeline._roles_from_stack_manifest before A5-20."""
    roles = set(meta.keys())
    for value in meta.values():
        aliases = value.get("shared_with_first_n") if isinstance(value, dict) else None
        if isinstance(aliases, list):
            roles.update(str(alias) for alias in aliases)
    roles.update(launcher_tenant_roles(meta))
    return roles


def _legacy_descriptor_roles(meta: dict[str, Any]) -> set[str]:
    """scripts/server/stack_commands._descriptor_active_roles (launch keys + tenants)."""
    roles = {
        role
        for role, value in meta.items()
        if not (isinstance(value, dict) and value.get("launcher_only") is True)
    }
    roles.update(launcher_tenant_roles(meta))
    return roles


def test_synthetic_call_site_table() -> None:
    compiler_default = active_roles_from_launch_meta(SYNTHETIC)
    assert compiler_default == {
        "frontdoor", "frontdoor_alias", "coder", "bare_role", "shadow_tenant",
    }
    pipeline = active_roles_from_launch_meta(
        SYNTHETIC, include_launcher_only_keys=True, include_aliases=True, include_tenants=True
    )
    assert pipeline == _legacy_pipeline_roles(SYNTHETIC) == compiler_default | {
        "eval_batch_frontdoor", "lo_alias", "tenant_host",
    }
    descriptor = active_roles_from_launch_meta(SYNTHETIC, include_aliases=False)
    assert descriptor == _legacy_descriptor_roles(SYNTHETIC) == {
        "frontdoor", "coder", "bare_role", "shadow_tenant",
    }
    no_tenants = active_roles_from_launch_meta(SYNTHETIC, include_tenants=False)
    assert no_tenants == compiler_default - {"shadow_tenant"}


def _real_launch_meta() -> dict[str, Any]:
    try:
        from scripts.server.stack_manifest import ROLE_LAUNCH_META
    except Exception as exc:  # pragma: no cover - environment-dependent import gate
        pytest.skip(f"stack_manifest not importable here: {exc}")
    return ROLE_LAUNCH_META


def test_real_manifest_pipeline_set_unchanged() -> None:
    from scripts.registry import stack_change_pipeline

    meta = _real_launch_meta()
    assert stack_change_pipeline._roles_from_stack_manifest() == _legacy_pipeline_roles(meta)


def test_real_manifest_descriptor_set_matches_flags() -> None:
    meta = _real_launch_meta()
    assert active_roles_from_launch_meta(meta, include_aliases=False) == _legacy_descriptor_roles(
        meta
    )


def test_real_manifest_model_descriptors_uses_compiler_default() -> None:
    from src.registry import model_descriptors

    meta = _real_launch_meta()
    assert model_descriptors._roles_from_stack_manifest() == active_roles_from_launch_meta(meta)
