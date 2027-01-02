"""Typed decision plane (TD-1 core): one-pass choice/score/noul decisions.

This package turns a catalogue of typed ``Question`` objects into typed
``Decision`` records through ONE local-model call over the existing
``LLMPrimitives.llm_call`` seam. It exists to replace prose-and-parse
pseudo-decisions with an explicit contract: a question either resolves to a
typed value with its probability distribution and a local confidence
statistic, or it yields a typed ``ParseFailure`` — never a silent default.

Contents:
    * ``types`` — frozen ``Question`` / ``Decision`` / ``ParseFailure`` /
      ``DecisionResult`` values.
    * ``confidence`` — adapter-verified local confidence formulas from
      intake-1473 (NOT calibrated confidence; see the module docstring).
    * ``schema`` — Draft 2020-12 response-schema and GBNF builders.
    * ``runner`` — ``run_typed_decisions`` (mode="json"; mode="native"
      dispatches to ``native``).
    * ``native`` — ``run_typed_decisions_native`` (TD-1b): one constrained
      generation, one token per question, candidate-probability slicing. The
      candidates are bound to exact token ids through a tokenizer seam
      (``/tokenize`` by default); multi-token or un-tokenizable candidates
      fall back to JSON mode as typed failures instead of being guessed.

Scope note: TD-1 ships the core only. Nothing in this package is wired into
a live route; TD-5 performs that wiring, gated by the default-off
``typed_decisions`` feature flag in ``src/features.py``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

# Lazy public surface (A3-13): importing a light submodule such as
# ``src.typed_decisions.prepared_action`` no longer eagerly loads ``native`` and
# ``runner``. Names resolve on first attribute access.
_LAZY_EXPORTS: dict[str, str] = {
    "MobiusV7Calibration": "src.typed_decisions.utility_router_v7",
    "LiveHardwareSnapshot": "src.typed_decisions.utility_router_v7",
    "V7PreRouteDecision": "src.typed_decisions.utility_router_v7",
    "V7EscalationDecision": "src.typed_decisions.utility_router_v7",
    "dm_v7_utility_router_enabled": "src.typed_decisions.utility_router_v7",
    "evaluate_v7_pre_routing": "src.typed_decisions.utility_router_v7",
    "evaluate_v7_post_frontdoor": "src.typed_decisions.utility_router_v7",
    "evaluate_v7_post_specialist": "src.typed_decisions.utility_router_v7",
    "load_mobius_v7_calibration": "src.typed_decisions.utility_router_v7",
    "select_pre_routing_utility": "src.typed_decisions.utility_router_v7",
    "predict_live_latency_s": "src.typed_decisions.utility_router_v7",
    "stopharm_gamma": "src.typed_decisions.utility_router_v7",
    "Decision": "src.typed_decisions.types",
    "DecisionResult": "src.typed_decisions.types",
    "ELEPHANT1_PROFILE": "src.typed_decisions.sidecar_profiles",
    "EulerLoopSpec": "src.typed_decisions.sidecar_profiles",
    "KNOWLINE4B_PROFILE": "src.typed_decisions.sidecar_profiles",
    "MobiusDecisionClient": "src.typed_decisions.mobius_client",
    "active_dm_backend": "src.typed_decisions.mobius_client",
    "mobius_llamacpp_backend_active": "src.typed_decisions.mobius_client",
    "OPTION_C_PROFILES": "src.typed_decisions.sidecar_profiles",
    "ParseFailure": "src.typed_decisions.types",
    "QUESTION_FAMILY_TO_ROLE": "src.typed_decisions.sidecar_profiles",
    "Question": "src.typed_decisions.types",
    "QuestionFamily": "src.typed_decisions.sidecar_profiles",
    "QuestionKind": "src.typed_decisions.types",
    "ROLE_DOMAIN": "src.typed_decisions.sidecar_profiles",
    "ROLE_PRIORITY": "src.typed_decisions.sidecar_profiles",
    "SelfCheckInput": "src.typed_decisions.self_check",
    "SelfCheckTelemetry": "src.typed_decisions.self_check",
    "SelfCheckVerdict": "src.typed_decisions.self_check",
    "SidecarProfile": "src.typed_decisions.sidecar_profiles",
    "SidecarRouteResolution": "src.typed_decisions.sidecar_profiles",
    "build_primitives_self_check_checker": "src.typed_decisions.self_check",
    "build_self_check_question": "src.typed_decisions.self_check",
    "cpu_sidecar_enabled": "src.typed_decisions.sidecar_profiles",
    "get_sidecar_profile": "src.typed_decisions.sidecar_profiles",
    "load_self_check_jsonl": "src.typed_decisions.self_check",
    "offline_heuristic_self_check": "src.typed_decisions.self_check",
    "option_c_summary": "src.typed_decisions.sidecar_profiles",
    "per_turn_self_check_enabled": "src.typed_decisions.self_check",
    "resolve_sidecar_route": "src.typed_decisions.sidecar_profiles",
    "run_turn_self_check": "src.typed_decisions.self_check",
    "run_turn_self_check_async": "src.typed_decisions.self_check",
    "run_typed_decisions": "src.typed_decisions.runner",
    "run_typed_decisions_native": "src.typed_decisions.native",
    "split_questions_by_sidecar": "src.typed_decisions.sidecar_profiles",
    "summarize_self_check_disagreements": "src.typed_decisions.self_check"
}

if TYPE_CHECKING:  # pragma: no cover - static analysis only
    from src.typed_decisions.mobius_client import MobiusDecisionClient
    from src.typed_decisions.mobius_client import active_dm_backend
    from src.typed_decisions.mobius_client import mobius_llamacpp_backend_active
    from src.typed_decisions.native import run_typed_decisions_native
    from src.typed_decisions.runner import run_typed_decisions
    from src.typed_decisions.self_check import SelfCheckInput
    from src.typed_decisions.self_check import SelfCheckTelemetry
    from src.typed_decisions.self_check import SelfCheckVerdict
    from src.typed_decisions.self_check import build_primitives_self_check_checker
    from src.typed_decisions.self_check import build_self_check_question
    from src.typed_decisions.self_check import load_self_check_jsonl
    from src.typed_decisions.self_check import offline_heuristic_self_check
    from src.typed_decisions.self_check import per_turn_self_check_enabled
    from src.typed_decisions.self_check import run_turn_self_check
    from src.typed_decisions.self_check import run_turn_self_check_async
    from src.typed_decisions.self_check import summarize_self_check_disagreements
    from src.typed_decisions.sidecar_profiles import ELEPHANT1_PROFILE
    from src.typed_decisions.sidecar_profiles import EulerLoopSpec
    from src.typed_decisions.sidecar_profiles import KNOWLINE4B_PROFILE
    from src.typed_decisions.sidecar_profiles import OPTION_C_PROFILES
    from src.typed_decisions.sidecar_profiles import QUESTION_FAMILY_TO_ROLE
    from src.typed_decisions.sidecar_profiles import QuestionFamily
    from src.typed_decisions.sidecar_profiles import ROLE_DOMAIN
    from src.typed_decisions.sidecar_profiles import ROLE_PRIORITY
    from src.typed_decisions.sidecar_profiles import SidecarProfile
    from src.typed_decisions.sidecar_profiles import SidecarRouteResolution
    from src.typed_decisions.sidecar_profiles import cpu_sidecar_enabled
    from src.typed_decisions.sidecar_profiles import get_sidecar_profile
    from src.typed_decisions.sidecar_profiles import option_c_summary
    from src.typed_decisions.sidecar_profiles import resolve_sidecar_route
    from src.typed_decisions.sidecar_profiles import split_questions_by_sidecar
    from src.typed_decisions.types import Decision
    from src.typed_decisions.types import DecisionResult
    from src.typed_decisions.types import ParseFailure
    from src.typed_decisions.types import Question
    from src.typed_decisions.types import QuestionKind

__all__ = [
    "MobiusV7Calibration",
    "LiveHardwareSnapshot",
    "V7PreRouteDecision",
    "V7EscalationDecision",
    "dm_v7_utility_router_enabled",
    "evaluate_v7_pre_routing",
    "evaluate_v7_post_frontdoor",
    "evaluate_v7_post_specialist",
    "load_mobius_v7_calibration",
    "select_pre_routing_utility",
    "predict_live_latency_s",
    "stopharm_gamma",
    "Decision",
    "DecisionResult",
    "ELEPHANT1_PROFILE",
    "EulerLoopSpec",
    "KNOWLINE4B_PROFILE",
    "MobiusDecisionClient",
    "OPTION_C_PROFILES",
    "ParseFailure",
    "QUESTION_FAMILY_TO_ROLE",
    "Question",
    "QuestionFamily",
    "QuestionKind",
    "ROLE_DOMAIN",
    "ROLE_PRIORITY",
    "SelfCheckInput",
    "SelfCheckTelemetry",
    "SelfCheckVerdict",
    "SidecarProfile",
    "SidecarRouteResolution",
    "active_dm_backend",
    "build_primitives_self_check_checker",
    "build_self_check_question",
    "cpu_sidecar_enabled",
    "get_sidecar_profile",
    "load_self_check_jsonl",
    "mobius_llamacpp_backend_active",
    "offline_heuristic_self_check",
    "option_c_summary",
    "per_turn_self_check_enabled",
    "resolve_sidecar_route",
    "run_turn_self_check",
    "run_turn_self_check_async",
    "run_typed_decisions",
    "run_typed_decisions_native",
    "split_questions_by_sidecar",
    "summarize_self_check_disagreements",
]


def __getattr__(name: str) -> Any:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
