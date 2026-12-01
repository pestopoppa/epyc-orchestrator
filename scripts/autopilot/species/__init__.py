"""AutoPilot optimizer species (lazy PEP 562 exports to avoid eager Seeder/EnvSynth import cost)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "Seeder": (".seeder", "Seeder"),
    "NumericSwarm": (".numeric_swarm", "NumericSwarm"),
    "PromptForge": (".prompt_forge", "PromptForge"),
    "StructuralLab": (".structural_lab", "StructuralLab"),
    "EvolutionManager": (".evolution_manager", "EvolutionManager"),
    "EnvSynth": (".env_synth", "EnvSynth"),  # NIB2-44: Agent-World 5th species
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
