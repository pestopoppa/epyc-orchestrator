"""EV-24: Fail-closed GAIA web-egress contamination guard.

GAIA validation consists of 165 verbatim public questions whose answers and
walkthroughs exist on the open web. Running GAIA with web-search/fetch tools
enabled contaminates evaluation validity, so GAIA is only safe on the
direct-completion path (``execution_mode`` in ``{"direct", "direct_completion"}``),
with non-web roles (``web_access=False``), or inside a verified air-gapped
network sandbox (``network_egress_blocked=True``).

The canonical contaminating combination on the current stack is
``gaia*`` + non-direct mode (e.g. ``repl`` / ``delegated`` / ``auto``) +
``frontdoor`` (the sole ``web_access: true`` role in
``orchestration/model_registry.yaml``), as well as any future or custom role
that enables ``web_access: true`` or lacks verifiable capability metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping, overload

import yaml

DEFAULT_REGISTRY_PATH: Path = (
    Path(__file__).resolve().parents[2] / "orchestration" / "model_registry.yaml"
)

DIRECT_EXECUTION_MODES: frozenset[str] = frozenset({"direct", "direct_completion"})

_GAIA_SUITE_PATTERN: re.Pattern[str] = re.compile(
    r"(?:^|[^a-z0-9])gaia(?:$|[^a-z0-9]|\d)"
)

_REGISTRY_STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {"tier", "model", "description", "candidate_roles"}
)

_REMEDIATION = (
    "Use execution_mode='direct' (direct-completion path), switch to a non-web "
    "role (web_access=false, e.g. 'worker_general' or 'coder_escalation'), or "
    "run inside a verified air-gapped network namespace (network_egress_blocked=True)."
)


@dataclass(frozen=True)
class GaiaEgressCheckRequest:
    """Input contract for the EV-24 GAIA web-egress contamination guard."""

    suite_name: str
    execution_mode: str
    role_name: str
    role_web_access: bool | None = None
    allow_unsafe_override: bool = False
    network_egress_blocked: bool = False


@dataclass(frozen=True)
class GaiaEgressGuardResult:
    """Structured decision emitted by the EV-24 GAIA web-egress guard."""

    allowed: bool
    suite_is_gaia: bool
    contaminated_combination: bool
    reason: str
    role_name: str
    execution_mode: str
    web_access_enabled: bool
    remediation: str


class GaiaWebEgressError(ValueError):
    """Raised fail-closed when a GAIA run attempts an unsafe web-egress setup."""

    def __init__(
        self,
        message: str,
        *,
        result: GaiaEgressGuardResult | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result


def is_gaia_suite(suite_name: str | None) -> bool:
    """Return True if ``suite_name`` identifies a GAIA suite (case-insensitive)."""
    if not isinstance(suite_name, str):
        return False
    normalized = suite_name.strip().lower()
    if not normalized:
        return False
    return bool(_GAIA_SUITE_PATTERN.search(normalized))


def is_direct_execution_mode(execution_mode: str | None) -> bool:
    """Return True only for explicit direct-completion execution modes."""
    if not isinstance(execution_mode, str):
        return False
    return execution_mode.strip().lower() in DIRECT_EXECUTION_MODES


def _load_registry_roles(
    registry_path: Path | str | None = None,
) -> Mapping[str, Any] | None:
    """Load the ``roles`` mapping from ``model_registry.yaml``, or None on error."""
    path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    try:
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except Exception:
        return None
    if not isinstance(data, Mapping):
        return None
    roles = data.get("roles")
    if not isinstance(roles, Mapping):
        return None
    return roles


def _extract_web_access_from_entry(
    role_name: str,
    entry: Any,
    *,
    enforce_frontdoor_fail_closed: bool = True,
) -> tuple[bool, bool, str]:
    """Extract ``(web_access_enabled, metadata_resolved, source_detail)``."""
    if enforce_frontdoor_fail_closed and role_name.strip().lower() == "frontdoor":
        return True, True, "frontdoor_fail_closed"

    if isinstance(entry, bool):
        return entry, True, "role_configs_bool"

    if not isinstance(entry, Mapping) or len(entry) == 0:
        return True, False, "missing_or_empty_role_metadata"

    if "web_access" in entry:
        val = entry["web_access"]
        if not isinstance(val, bool):
            return True, False, "invalid_or_null_web_access"
        return val, True, "role_entry.web_access"

    if "tool_permissions" in entry:
        perms = entry["tool_permissions"]
        if perms is None:
            if any(k in entry for k in _REGISTRY_STRUCTURAL_KEYS):
                return False, True, "registry_role_no_tool_permissions"
            return True, False, "null_tool_permissions_without_role_metadata"
        if not isinstance(perms, Mapping):
            return True, False, "invalid_tool_permissions_type"
        if "web_access" in perms:
            val = perms["web_access"]
            if not isinstance(val, bool):
                return True, False, "invalid_or_null_tool_permissions_web_access"
            return val, True, "tool_permissions.web_access"
        allowed_cats = perms.get("allowed_categories") or []
        if isinstance(allowed_cats, (list, tuple, set, frozenset)) and any(
            str(cat).strip().lower() == "web" for cat in allowed_cats
        ):
            return True, True, "tool_permissions.allowed_categories_web"
        return False, True, "tool_permissions_default_false"

    if any(k in entry for k in _REGISTRY_STRUCTURAL_KEYS):
        return False, True, "registry_role_no_tool_permissions"

    return True, False, "missing_capability_metadata"


def audit_registry_web_access(
    registry_path: Path | str | None = None,
) -> dict[str, bool]:
    """Audit every role in ``model_registry.yaml`` and return ``{role: web_access}``."""
    path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Model registry not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping) or not isinstance(data.get("roles"), Mapping):
        raise ValueError(f"Invalid model registry schema (missing roles map): {path}")

    roles = data["roles"]
    audit: dict[str, bool] = {}
    for role_name, entry in roles.items():
        enabled, resolved, _ = _extract_web_access_from_entry(
            str(role_name),
            entry,
            enforce_frontdoor_fail_closed=False,
        )
        audit[str(role_name)] = bool(enabled) if resolved else True
    return audit


def resolve_role_web_access(
    role_name: str,
    *,
    role_web_access: bool | None = None,
    role_configs: Mapping[str, Any] | None = None,
    registry_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Resolve whether ``role_name`` has web access enabled (fail-closed)."""
    role_norm = (role_name or "").strip()
    if role_norm.lower() == "frontdoor":
        return True, "frontdoor_fail_closed"

    if role_web_access is not None:
        return bool(role_web_access), "explicit_role_web_access"

    if not role_norm:
        return True, "missing_role_name_fail_closed"

    roles_map = (
        role_configs
        if role_configs is not None
        else _load_registry_roles(registry_path)
    )
    if roles_map is None:
        return True, "registry_unavailable_fail_closed"

    if role_norm in roles_map:
        entry = roles_map[role_norm]
    else:
        ci_matches = [
            v for k, v in roles_map.items() if str(k).strip().lower() == role_norm.lower()
        ]
        if len(ci_matches) != 1:
            return True, "unknown_role_fail_closed"
        entry = ci_matches[0]

    enabled, _resolved, source_detail = _extract_web_access_from_entry(role_norm, entry)
    return enabled, source_detail


def evaluate_gaia_egress(
    request: GaiaEgressCheckRequest,
    *,
    role_configs: Mapping[str, Any] | None = None,
    registry_path: Path | str | None = None,
) -> GaiaEgressGuardResult:
    """Evaluate whether a GAIA (or non-GAIA) execution config is web-egress safe."""
    suite_name = (request.suite_name or "").strip()
    mode_norm = (request.execution_mode or "").strip()
    role_norm = (request.role_name or "").strip()

    suite_is_gaia = is_gaia_suite(suite_name)
    web_access_enabled, source_detail = resolve_role_web_access(
        role_norm,
        role_web_access=request.role_web_access,
        role_configs=role_configs,
        registry_path=registry_path,
    )
    direct_mode = is_direct_execution_mode(mode_norm)

    if not suite_is_gaia:
        return GaiaEgressGuardResult(
            allowed=True,
            suite_is_gaia=False,
            contaminated_combination=False,
            reason=f"non-GAIA suite {suite_name!r} is outside GAIA web-egress guard scope",
            role_name=role_norm,
            execution_mode=mode_norm,
            web_access_enabled=web_access_enabled,
            remediation="",
        )

    if direct_mode:
        return GaiaEgressGuardResult(
            allowed=True,
            suite_is_gaia=True,
            contaminated_combination=False,
            reason=(
                f"GAIA direct-completion path ({mode_norm}) invokes no web tools "
                f"(role={role_norm!r})"
            ),
            role_name=role_norm,
            execution_mode=mode_norm,
            web_access_enabled=web_access_enabled,
            remediation="",
        )

    if not web_access_enabled:
        return GaiaEgressGuardResult(
            allowed=True,
            suite_is_gaia=True,
            contaminated_combination=False,
            reason=(
                f"GAIA non-direct run permitted for non-web role {role_norm!r} "
                f"(web_access=False via {source_detail})"
            ),
            role_name=role_norm,
            execution_mode=mode_norm,
            web_access_enabled=False,
            remediation="",
        )

    mode_label = mode_norm or "<unspecified/auto>"
    if request.network_egress_blocked:
        return GaiaEgressGuardResult(
            allowed=True,
            suite_is_gaia=True,
            contaminated_combination=False,
            reason=(
                f"GAIA {mode_label} run for role={role_norm!r} permitted under "
                f"verified air-gapped isolation (network_egress_blocked=True, "
                f"web_access_source={source_detail})"
            ),
            role_name=role_norm,
            execution_mode=mode_norm,
            web_access_enabled=True,
            remediation="",
        )

    if request.allow_unsafe_override:
        return GaiaEgressGuardResult(
            allowed=True,
            suite_is_gaia=True,
            contaminated_combination=True,
            reason=(
                f"GAIA {mode_label} run for web-capable role={role_norm!r} "
                f"permitted only via explicit allow_unsafe_override=True "
                f"(web_access_source={source_detail})"
            ),
            role_name=role_norm,
            execution_mode=mode_norm,
            web_access_enabled=True,
            remediation=_REMEDIATION,
        )

    return GaiaEgressGuardResult(
        allowed=False,
        suite_is_gaia=True,
        contaminated_combination=True,
        reason=(
            f"GAIA web-egress contamination blocked fail-closed: "
            f"suite={suite_name!r}, mode={mode_label}, role={role_norm!r} "
            f"(web_access=True via {source_detail})"
        ),
        role_name=role_norm,
        execution_mode=mode_norm,
        web_access_enabled=True,
        remediation=_REMEDIATION,
    )


@overload
def assert_gaia_web_egress_safe(
    suite_or_request: GaiaEgressCheckRequest,
    execution_mode: None = None,
    role_name: None = None,
    *,
    role_web_access: bool | None = None,
    allow_unsafe_override: bool = False,
    network_egress_blocked: bool = False,
    role_configs: Mapping[str, Any] | None = None,
    registry_path: Path | str | None = None,
) -> GaiaEgressGuardResult: ...


@overload
def assert_gaia_web_egress_safe(
    suite_or_request: str,
    execution_mode: str,
    role_name: str,
    *,
    role_web_access: bool | None = None,
    allow_unsafe_override: bool = False,
    network_egress_blocked: bool = False,
    role_configs: Mapping[str, Any] | None = None,
    registry_path: Path | str | None = None,
) -> GaiaEgressGuardResult: ...


def assert_gaia_web_egress_safe(
    suite_or_request: str | GaiaEgressCheckRequest,
    execution_mode: str | None = None,
    role_name: str | None = None,
    *,
    role_web_access: bool | None = None,
    allow_unsafe_override: bool = False,
    network_egress_blocked: bool = False,
    role_configs: Mapping[str, Any] | None = None,
    registry_path: Path | str | None = None,
) -> GaiaEgressGuardResult:
    """Enforce the EV-24 GAIA web-egress guard, raising ``GaiaWebEgressError`` if blocked."""
    if isinstance(suite_or_request, GaiaEgressCheckRequest):
        req = suite_or_request
    else:
        if execution_mode is None or role_name is None:
            raise TypeError(
                "assert_gaia_web_egress_safe requires (suite_name, execution_mode, role_name) "
                "or a GaiaEgressCheckRequest instance"
            )
        req = GaiaEgressCheckRequest(
            suite_name=suite_or_request,
            execution_mode=execution_mode,
            role_name=role_name,
            role_web_access=role_web_access,
            allow_unsafe_override=allow_unsafe_override,
            network_egress_blocked=network_egress_blocked,
        )

    result = evaluate_gaia_egress(
        req,
        role_configs=role_configs,
        registry_path=registry_path,
    )
    if not result.allowed:
        raise GaiaWebEgressError(
            f"{result.reason}. Remediation: {result.remediation}",
            result=result,
        )
    return result


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "DIRECT_EXECUTION_MODES",
    "GaiaEgressCheckRequest",
    "GaiaEgressGuardResult",
    "GaiaWebEgressError",
    "assert_gaia_web_egress_safe",
    "audit_registry_web_access",
    "evaluate_gaia_egress",
    "is_direct_execution_mode",
    "is_gaia_suite",
    "resolve_role_web_access",
]
