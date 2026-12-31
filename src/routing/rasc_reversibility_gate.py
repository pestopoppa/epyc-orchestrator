"""Default-off shadow evaluation of tool proposals from lightweight workers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from src.typed_decisions.effect_contracts import EFFECT_CLASSES, load_contracts

ENV_RASC_SHADOW = "ORCHESTRATOR_RASC_REVERSIBILITY_SHADOW"
WORKER_TARGETS = {
    "worker": "frontdoor",
    "worker_fast": "frontdoor",
    "worker_general": "frontdoor",
    "worker_explore": "frontdoor",
    "worker_coder": "coder_escalation",
    "worker_math": "coder_escalation",
    "worker_summarize": "frontdoor",
    "worker_vision": "frontdoor",
}
MUTATING_EFFECTS = frozenset({"mutating", "external_side_effect", "irreversible"})


def rasc_shadow_enabled() -> bool:
    return os.getenv(ENV_RASC_SHADOW, "").strip().lower() in {"1", "true", "yes", "on"}


def classify_tool(tool_name: str, contracts: Mapping[str, object]) -> str:
    """Only an explicit read-only contract qualifies as a read."""
    entry = contracts.get(tool_name)
    effect = entry.get("effect_class") if isinstance(entry, Mapping) else None
    return effect if isinstance(effect, str) and effect in EFFECT_CLASSES else "unknown"


@dataclass(frozen=True)
class ShadowDeferralEvent:
    tool_name: str
    effect_class: str
    from_role: str
    to_role: str
    reason: str
    shadow_only: bool = field(default=True, init=False)
    blocked: bool = field(default=False, init=False)


def evaluate_shadow(
    role: str,
    proposals: Sequence[str],
    *,
    contracts: Mapping[str, object] | None = None,
    enabled: bool | None = None,
) -> tuple[Sequence[str], tuple[ShadowDeferralEvent, ...]]:
    """Return the original proposals by identity together with any shadow events."""
    if enabled is None:
        enabled = rasc_shadow_enabled()
    target = WORKER_TARGETS.get(role)
    if not enabled or target is None or not proposals:
        return proposals, ()

    # Import the canonical reason only when shadow evaluation is active.
    from src.graph.approval_gate import HaltReason

    if contracts is None:
        contracts = load_contracts()
    events = []
    for tool_name in proposals:
        effect = classify_tool(tool_name, contracts)
        if effect != "read-only":
            events.append(
                ShadowDeferralEvent(
                    tool_name=tool_name,
                    effect_class=effect,
                    from_role=role,
                    to_role=target,
                    reason=HaltReason.DESTRUCTIVE_TOOL.value,
                )
            )
    return proposals, tuple(events)
