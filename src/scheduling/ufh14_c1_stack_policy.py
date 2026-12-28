"""UFH14-C1 ratified holistic A/B stack policy: 5 roles x 6 dims, Delete-Lens, 422 guard.

Source: EIR@a97491ff1 data/ufh14-c1-holistic-audit-20261224 (UFH14_C1_MATRIX.json).
Gated by the ``ufh14_c1_stack_policy`` feature flag (default OFF = no behaviour change).
Fail-closed: unknown roles/dims/lens items and generic scopes raise PolicyViolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

ROLES: Mapping[str, int] = MappingProxyType(
    {
        "frontdoor": 8070,
        "coder_escalation": 8083,
        "architect_general": 8074,
        "worker_fast": 8084,
        "embedder": 8090,
    }
)
DIMENSIONS: tuple[str, ...] = (
    "routing",
    "admission",
    "compaction",
    "caching",
    "telemetry",
    "per_model_parameters",
)
_DIM_STATUS: Mapping[str, str] = MappingProxyType(
    {
        "routing": "role-scoped; frontdoor only multi-endpoint; passthrough 422 by design",
        "admission": "per-backend semaphores from stack_priors; embedders (8090-8095) ungated",
        "compaction": "B1 D1-D5 opt-in actor helpers; A4a re-prefill OPEN",
        "caching": "cache_ram/ctx_checkpoints per-role in registry; prefix_stable_order default off",
        "telemetry": "finish_reason persisted; LB2/LB6 OPEN",
        "per_model_parameters": "cache_ram 32768/65536 per role; B1c/B1d need live inference",
    }
)
MULTI_ENDPOINT_ROLES = frozenset({"frontdoor"})
GENERIC_SCOPES = frozenset({"*", "all", "any", "default", "generic", "global"})


class PolicyViolation(ValueError):
    """Ratified UFH14-C1 policy was violated (fail closed)."""


@dataclass(frozen=True)
class DeleteLensItem:
    key: str
    allowed_roles: frozenset[str]  # empty => opt-in only, never a role default
    reason: str


DELETE_LENS: Mapping[str, DeleteLensItem] = MappingProxyType(
    {
        "b1_d1_d5_compaction_overrides": DeleteLensItem(
            "b1_d1_d5_compaction_overrides", frozenset(), "actor-seat client quirks; opt-in only"
        ),
        "ds41f_cache_disable": DeleteLensItem(
            "ds41f_cache_disable", frozenset({"architect_general"}), "unpatched-DS41F invariant"
        ),
        "repl_answer_force": DeleteLensItem(
            "repl_answer_force",
            frozenset({"frontdoor", "coder_escalation", "architect_general"}),
            "REPL-role only; never worker_fast/embedder",
        ),
        "no_cache_idle_slots": DeleteLensItem(
            "no_cache_idle_slots", frozenset({"coder_escalation"}), "PFX-SEL-1 field for :8083 only"
        ),
        "per_role_request_timeouts": DeleteLensItem(
            "per_role_request_timeouts", frozenset(ROLES), "full-context prefill differs per role"
        ),
    }
)


def enabled() -> bool:
    try:
        from src.features import features

        return bool(getattr(features(), "ufh14_c1_stack_policy", False))
    except Exception:
        return False


def policy_matrix() -> dict[str, dict[str, str]]:
    """The full 5x6 matrix (every role carries every dimension)."""
    return {r: dict(_DIM_STATUS) for r in ROLES}


def lookup(role: str, dim: str) -> str:
    if role not in ROLES:
        raise PolicyViolation(f"unknown role {role!r}")
    if dim not in _DIM_STATUS:
        raise PolicyViolation(f"unknown dimension {dim!r}")
    return _DIM_STATUS[dim]


def check_delete_lens(item: str, role: str | None, scope: str = "role") -> None:
    """Reject unknown items, generic scopes, and application to a non-permitted role."""
    lens = DELETE_LENS.get(item)
    if lens is None:
        raise PolicyViolation(f"unknown delete-lens item {item!r}")
    if str(scope).lower() in GENERIC_SCOPES:
        raise PolicyViolation(f"delete-lens item {item!r} must not be generic (scope={scope!r})")
    if role not in ROLES:
        raise PolicyViolation(f"unknown role {role!r}")
    if role not in lens.allowed_roles:
        raise PolicyViolation(f"delete-lens item {item!r} not permitted for role {role!r}")


def check_passthrough(role: str, endpoints: list[str] | tuple[str, ...]) -> None:
    """422-by-design: multi-endpoint passthrough is rejected (operator 2026-11-02)."""
    if role not in ROLES:
        raise PolicyViolation(f"unknown role {role!r}")
    if len({e for e in endpoints if e}) > 1:
        raise PolicyViolation(f"multi-endpoint passthrough for {role!r} rejected (422 by design)")


def guard_request_urls(server_urls: Any) -> None:
    """Hook entry: no-op when flag OFF; else enforce the 422 guard on request.server_urls."""
    if not enabled() or not isinstance(server_urls, dict):
        return
    for role, url in server_urls.items():
        eps = [u.strip() for u in str(url).split(",")] if url else []
        if role in ROLES:
            check_passthrough(role, eps)
