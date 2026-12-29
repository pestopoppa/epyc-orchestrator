"""Five policy slots and capability-conditioned routing for offline harness replay."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class HarnessModule(StrEnum):
    PROMPT = "Prompt"
    PLAN = "Plan"
    TOOL = "Tool"
    MEMORY = "Memory"
    COMPACT = "Compact"


class Capability(StrEnum):
    PERCEPTION_STATE = "perception_state"
    HYPOTHESIS_COUNTERPART = "hypothesis_counterpart"
    CONSTRAINTS_REPAIR = "constraints_repair"
    GOAL_VALUE = "goal_value"
    VIDEO_EVIDENCE = "video_evidence"
    VIDEO_COMPREHENSION = "video_comprehension"


# Existing harness_layers policy surfaces. These are replay descriptors.
SURFACES = MappingProxyType(
    {
        "root_lm_system.md": HarnessModule.PROMPT,
        "rules.md": HarnessModule.PROMPT,
        "task_decomposition.md": HarnessModule.PLAN,
        "planning_agent.md": HarnessModule.PLAN,
        "repl_plan_narration_nudge": HarnessModule.PLAN,
        "tools.md": HarnessModule.TOOL,
        "tool_selector": HarnessModule.TOOL,
        "repl_turn_memory": HarnessModule.MEMORY,
        "history_append_only": HarnessModule.MEMORY,
        "compaction_index.md": HarnessModule.COMPACT,
        "session_compaction": HarnessModule.COMPACT,
    }
)


@dataclass(frozen=True)
class Trait:
    """A policy value keyed by its binding ID (the existing surface name)."""

    binding_id: str
    value: str | bool
    requires: frozenset[Capability] = frozenset()

    def __post_init__(self) -> None:
        if self.binding_id not in SURFACES:
            raise ValueError(f"unknown policy surface {self.binding_id!r}")
        expected_type = str if self.binding_id.endswith(".md") else bool
        if type(self.value) is not expected_type:
            raise ValueError(f"{self.binding_id} requires {expected_type.__name__}")
        object.__setattr__(self, "requires", frozenset(Capability(c) for c in self.requires))

    @property
    def module(self) -> HarnessModule:
        return SURFACES[self.binding_id]


@dataclass(frozen=True)
class HarnessRegistry:
    traits: tuple[Trait, ...] = ()

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.traits, key=lambda trait: trait.binding_id))
        if len({trait.binding_id for trait in ordered}) != len(ordered):
            raise ValueError("duplicate harness binding")
        object.__setattr__(self, "traits", ordered)

    def mutate(
        self, selected: Iterable[HarnessModule], replacements: Iterable[Trait]
    ) -> HarnessRegistry:
        """Replace only the supplied bindings in explicitly selected modules."""
        selected = frozenset(HarnessModule(module) for module in selected)
        changes = HarnessRegistry(tuple(replacements))
        if any(trait.module not in selected for trait in changes.traits):
            raise ValueError("mutation targets an unselected module")
        return self._overlay(changes)

    def _overlay(self, local: HarnessRegistry) -> HarnessRegistry:
        bindings = {trait.binding_id: trait for trait in self.traits}
        bindings.update((trait.binding_id, trait) for trait in local.traits)
        return HarnessRegistry(tuple(bindings.values()))

    def compatible(self, capabilities: frozenset[Capability]) -> HarnessRegistry:
        return HarnessRegistry(
            tuple(trait for trait in self.traits if trait.requires <= capabilities)
        )

    @property
    def digest(self) -> str:
        data = [(t.binding_id, t.value, sorted(t.requires)) for t in self.traits]
        return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class CapabilityCard:
    card_id: str
    description: str
    requirements: tuple[Capability, ...]
    registry: HarnessRegistry
    parent_id: str | None = None

    def __post_init__(self) -> None:
        requirements = tuple(Capability(c) for c in self.requirements)
        if not self.card_id or not self.description.strip():
            raise ValueError("card ID and description are required")
        if len(set(requirements)) != len(requirements):
            raise ValueError("repeated capability in card requirements")
        object.__setattr__(self, "requirements", requirements)


@dataclass(frozen=True)
class HarnessRoute:
    card_id: str
    registry: HarnessRegistry


def _is_parent(parent: CapabilityCard, child: CapabilityCard) -> bool:
    depth = len(parent.requirements)
    return (
        parent.card_id == child.parent_id
        and depth < len(child.requirements)
        and child.requirements[:depth] == parent.requirements
    )


def route_harness(
    cards: Iterable[CapabilityCard], task_capabilities: Iterable[Capability]
) -> HarnessRoute | None:
    """Select the most specific compatible card using public task requirements."""
    capabilities = frozenset(Capability(c) for c in task_capabilities)
    by_id: dict[str, CapabilityCard] = {}
    for card in cards:
        if card.card_id in by_id:
            raise ValueError("duplicate capability card ID")
        by_id[card.card_id] = card
    for card in by_id.values():
        if card.parent_id is not None:
            parent = by_id.get(card.parent_id)
            if parent is None or not _is_parent(parent, card):
                raise ValueError(f"invalid capability parent for {card.card_id!r}")
    compatible = [card for card in by_id.values() if set(card.requirements) <= capabilities]
    if not compatible:
        return None
    choice = min(compatible, key=lambda card: (-len(card.requirements), card.card_id))
    return HarnessRoute(choice.card_id, choice.registry.compatible(capabilities))


@dataclass(frozen=True)
class ValidationTrial:
    """Host-provided results from one matched held-out task, trial and token ceiling."""

    task_id: str
    trial: int
    token_budget: int
    incumbent_completed: bool
    candidate_completed: bool

    def __post_init__(self) -> None:
        if not self.task_id or self.trial < 0 or self.token_budget <= 0:
            raise ValueError("invalid matched validation trial")
        if type(self.incumbent_completed) is not bool or type(self.candidate_completed) is not bool:
            raise ValueError("validation completions must be booleans")


@dataclass(frozen=True)
class InheritanceEvidence:
    incumbent_digest: str
    candidate_digest: str
    trials: tuple[ValidationTrial, ...]

    def __post_init__(self) -> None:
        trials = tuple(self.trials)
        if not trials or len({(t.task_id, t.trial) for t in trials}) != len(trials):
            raise ValueError("validation trials must be nonempty and unique")
        object.__setattr__(self, "trials", trials)


def parent_candidate(
    incumbent: HarnessRegistry,
    parent: CapabilityCard,
    child: CapabilityCard,
    allowed_bindings: Iterable[str],
) -> HarnessRegistry:
    """Overlay explicitly selected, compatible parent traits and then child-local traits."""
    if not _is_parent(parent, child):
        raise ValueError("parent does not match the child's capability prefix")
    allowed = frozenset(allowed_bindings)
    if not allowed <= SURFACES.keys():
        raise ValueError("unknown inherited binding")
    capabilities = frozenset(child.requirements)
    inherited = HarnessRegistry(
        tuple(trait for trait in parent.registry.traits if trait.binding_id in allowed)
    ).compatible(capabilities)
    return (
        incumbent.compatible(capabilities)
        ._overlay(inherited)
        ._overlay(child.registry.compatible(capabilities))
    )


def inherit_parent(
    incumbent: HarnessRegistry,
    parent: CapabilityCard,
    child: CapabilityCard,
    allowed_bindings: Iterable[str],
    evidence: InheritanceEvidence,
) -> HarnessRegistry:
    """Promote the exact tested candidate on a strict gain in verified completions."""
    candidate = parent_candidate(incumbent, parent, child, allowed_bindings)
    if (incumbent.digest, candidate.digest) != (
        evidence.incumbent_digest,
        evidence.candidate_digest,
    ):
        raise ValueError("inheritance evidence describes different configurations")
    gain = sum(t.candidate_completed - t.incumbent_completed for t in evidence.trials)
    return candidate if gain > 0 else incumbent
