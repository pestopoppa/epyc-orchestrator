"""Registry of ad-hoc ORCHESTRATOR_* toggle flags (A2-19).

One place that records each toggle's code default, the production-launcher default
(``scripts/server/orchestrator_stack.py`` ``env.setdefault``), owner and purpose, so
the effective production configuration is visible in code. Parsing reuses
``src.env_parsing.env_bool``; ``tests/unit/test_runtime_env_flags.py`` keeps the
registry and the launcher in agreement.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.env_parsing import env_bool


@dataclass(frozen=True)
class EnvFlag:
    name: str
    default: bool  # value when the env var is unset (code default)
    prod_default: bool | None  # launcher setdefault, None = launcher leaves it unset
    owner: str
    description: str


_FLAGS = (
    EnvFlag("ORCHESTRATOR_PER_REGION_LOCKS", False, True, "src/backends/concurrency_aware.py",
            "Cross-process per-region CPU locks for dispatch."),
    EnvFlag("ORCHESTRATOR_PLACEMENT_STATE_MACHINE", False, True, "src/backends/concurrency_aware.py",
            "Topology-safe placement filter + poll-on-queue fallback."),
    EnvFlag("ORCHESTRATOR_CROSS_ROLE_DISJOINT_PLACEMENT", False, True, "src/backends/concurrency_aware.py",
            "Exclude regions held by other roles when placing."),
    EnvFlag("ORCHESTRATOR_REVERSE_MIGRATION", False, True, "src/backends/concurrency_aware.py",
            "Quarter->full reverse KV migration trigger."),
    EnvFlag("ORCHESTRATOR_CONTENTION_BACKFILL", False, None, "src/backends/concurrency_aware.py",
            "Contention backfill (also needs the shape-aware gate)."),
    EnvFlag("ORCHESTRATOR_FLEET_LAYER", False, True, "src/llm_primitives/backend.py",
            "Fleet layer routing for native batches."),
    EnvFlag("ORCHESTRATOR_FRONTDOOR_TRACE", False, None, "src/llm_primitives/inference.py",
            "Frontdoor request tracing."),
    EnvFlag("ORCHESTRATOR_GRAMMAR_LLGUIDANCE", True, True, "src/backends/llg_grammar.py",
            "Route GBNF grammars through llguidance (V11-122-PROMOTE-FLAG, default ON on v11+)."),
)

ENV_FLAGS: dict[str, EnvFlag] = {f.name: f for f in _FLAGS}


def env_flag(name: str) -> bool:
    """Read a registered toggle (code default applies when unset)."""
    return env_bool(name, ENV_FLAGS[name].default)


def flag_report() -> list[dict[str, object]]:
    """Registry snapshot with effective values, for /features-style reporting."""
    return [
        {"name": f.name, "default": f.default, "prod_default": f.prod_default,
         "effective": env_flag(f.name), "owner": f.owner, "description": f.description}
        for f in _FLAGS
    ]
