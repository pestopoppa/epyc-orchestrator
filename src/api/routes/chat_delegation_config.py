"""Delegation config + valid-role registry + recursion-depth helpers.

Extracted from src/api/routes/chat_delegation.py during the 2026-05-22 Task-C
Phase 1 refactor. chat_delegation.py re-exports every public name here so test
patches against src.api.routes.chat_delegation.* keep working.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection
import threading
from dataclasses import dataclass

from src.env_parsing import env_int as _env_int
from src.roles import Role
from src.registry.stack_priors import live_stack_role_records

DS41F_INVESTIGATION_EFFORT = 20
DS41F_SYNTHESIS_EFFORT = 20
DS41F_INVESTIGATION_BUDGET_TOKENS = 1536
DS41F_SYNTHESIS_BUDGET_TOKENS = 1280

DS41F_CONCISE_EFFORT = 20
DS41F_CONCISE_BUDGET_TOKENS = 1024
DS41F_DEEP_EFFORT = 25
DS41F_DEEP_BUDGET_TOKENS = 1792
DS41F_QUEUE_CONCISE_DEPTH = 2
DS41F_SYNTHESIS_QUEUE_OFFLOAD_DEPTH = 2


def _live_architect_queue_depth(
    role: str, *, state: object | None = None, primitives: object | None = None
) -> int:
    try:
        from src.runtime.cpu_region_lock import get_role_queue_depth

        region_total = int((get_role_queue_depth(role) or {}).get("total", 0))
    except Exception:
        region_total = 0
    admission = getattr(state, "admission", None) if state is not None else None
    urls = getattr(primitives, "server_urls", None) if primitives is not None else None
    raw = urls.get(role, "") if isinstance(urls, dict) else ""
    if admission is None or not isinstance(raw, str) or not raw:
        return region_total
    try:
        total = 0
        for url in raw.split(","):
            u = url.strip()
            if not u:
                continue
            snap = admission.slot_capacity(u, role=role)
            if snap is not None:
                total += int(getattr(snap, "running", 0)) + int(getattr(snap, "queued", 0))
        return max(region_total, total)
    except Exception:
        return region_total


def resolve_ds41f_thinking_profile(
    *, synthesis: bool = False, thinking_tier: str = "", queue_depth: int = 0
) -> tuple[str, int, int]:
    if os.environ.get("ORCHESTRATOR_DS41F_DYNAMIC_THINKING_POLICY", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return (
            "static",
            DS41F_SYNTHESIS_EFFORT if synthesis else DS41F_INVESTIGATION_EFFORT,
            DS41F_SYNTHESIS_BUDGET_TOKENS if synthesis else DS41F_INVESTIGATION_BUDGET_TOKENS,
        )
    concise_eff = max(
        1, min(100, _env_int("ORCHESTRATOR_DS41F_CONCISE_EFFORT", DS41F_CONCISE_EFFORT))
    )
    concise_bud = max(
        256, _env_int("ORCHESTRATOR_DS41F_CONCISE_BUDGET_TOKENS", DS41F_CONCISE_BUDGET_TOKENS)
    )
    deep_eff = max(1, min(100, _env_int("ORCHESTRATOR_DS41F_DEEP_EFFORT", DS41F_DEEP_EFFORT)))
    deep_bud = max(256, _env_int("ORCHESTRATOR_DS41F_DEEP_BUDGET_TOKENS", DS41F_DEEP_BUDGET_TOKENS))
    threshold = max(
        1, _env_int("ORCHESTRATOR_DS41F_QUEUE_CONCISE_DEPTH", DS41F_QUEUE_CONCISE_DEPTH)
    )
    if synthesis:
        return (
            "concise",
            concise_eff,
            _env_int(
                "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS",
                DS41F_SYNTHESIS_BUDGET_TOKENS,
            ),
        )
    if queue_depth >= threshold or thinking_tier in ("none", "concise"):
        return ("concise", concise_eff, concise_bud)
    if thinking_tier == "deep":
        return ("deep", deep_eff, deep_bud)
    return ("default", DS41F_INVESTIGATION_EFFORT, DS41F_INVESTIGATION_BUDGET_TOKENS)


def _architect_thinking_controls(
    role: str,
    max_tokens: int,
    *,
    synthesis: bool = False,
    thinking_tier: str = "",
    queue_depth: int | None = None,
) -> dict[str, object]:
    """DS41F phase defaults, with request-local caller controls taking precedence."""
    from src.backends.repl_thinking_budget import DS41F_ROLES, current_thinking_controls

    if role not in DS41F_ROLES:
        return {}

    effort_env = (
        "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_EFFORT"
        if synthesis
        else "ORCHESTRATOR_DS41F_ARCHITECT_EFFORT"
    )
    budget_env = (
        "ORCHESTRATOR_DS41F_ARCHITECT_SYNTHESIS_BUDGET_TOKENS"
        if synthesis
        else "ORCHESTRATOR_DS41F_ARCHITECT_INVESTIGATION_BUDGET_TOKENS"
    )
    effort_default = DS41F_SYNTHESIS_EFFORT if synthesis else DS41F_INVESTIGATION_EFFORT
    budget_default = (
        DS41F_SYNTHESIS_BUDGET_TOKENS if synthesis else DS41F_INVESTIGATION_BUDGET_TOKENS
    )
    if thinking_tier or queue_depth is not None:
        _, effort_default, budget_default = resolve_ds41f_thinking_profile(
            synthesis=synthesis, thinking_tier=thinking_tier, queue_depth=queue_depth or 0
        )
    controls = {
        "enable_thinking": os.environ.get("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "1")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"},
        "reasoning_effort": max(1, min(100, _env_int(effort_env, effort_default))),
        "reasoning_budget_tokens": min(
            max(256, _env_int(budget_env, budget_default)),
            max(256, max_tokens - 768) if max_tokens >= 1536 else max(256, max_tokens // 2),
        ),
    }
    controls.update(current_thinking_controls())
    return controls


_log = logging.getLogger(__name__)

_VALID_DELEGATE_ROLE_FALLBACKS = frozenset(
    {
        "coder_escalation",
        "worker_summarize",
        "worker_general",
        "worker_math",
        "worker_vision",
        "vision_escalation",
    }
)


def _normalize_delegate_role(role: object) -> str:
    """Normalize legacy/model-generated delegate labels to live stack roles."""
    if not isinstance(role, str):
        return "coder_escalation"
    normalized = Role.from_string(role)
    if normalized is not None:
        return normalized.value
    if role in {"worker_coder", "worker_code"}:
        return Role.CODER_ESCALATION.value
    return role


_VISION_DELEGATE_ROLES = frozenset({"worker_vision", "vision_escalation"})


def _valid_delegate_roles(*, include_vision: bool = True) -> frozenset[str]:
    """Return the live delegate-role allowlist from stack priors."""
    live_roles = live_stack_role_records()
    allowed = {role for role in _VALID_DELEGATE_ROLE_FALLBACKS if role in live_roles}
    roles = frozenset(allowed or _VALID_DELEGATE_ROLE_FALLBACKS)
    if not include_vision:
        roles = frozenset(r for r in roles if r not in _VISION_DELEGATE_ROLES) or frozenset(
            {"worker_general"}
        )
    return roles


def _sanitize_delegate_role(
    role: object,
    *,
    has_image: bool,
    available_roles: Collection[str] | None = None,
) -> str:
    """Redirect vision delegates on text-only tasks or when the vision role is unserved."""
    normalized = _normalize_delegate_role(role)
    if normalized not in _VISION_DELEGATE_ROLES:
        return normalized
    unserved = available_roles is not None and normalized not in available_roles
    if has_image and not unserved:
        return normalized
    allowed = _valid_delegate_roles(include_vision=False)
    target = "coder_escalation" if "coder_escalation" in allowed else "worker_general"
    _log.info(
        "Vision delegate %s redirected to %s (%s)",
        normalized,
        target,
        "vision role unserved" if has_image else "text-only task",
    )
    return target


# Thread-local delegation depth counter to detect re-entrance
# (specialist escalating back to the architect starts a fresh loop counter)
_delegation_local = threading.local()


def _get_delegation_depth() -> int:
    return getattr(_delegation_local, "depth", 0)


@dataclass(frozen=True)
class DelegationConfig:
    specialist_turn_n_tokens: int
    specialist_turn_n_tokens_summary: int
    specialist_turn_n_tokens_code: int
    specialist_turn_n_tokens_default: int
    forced_synthesis_n_tokens: int
    specialist_max_turns_react: int
    specialist_max_turns_repl: int
    specialist_max_seconds: float
    total_max_seconds: float
    skip_synthesis_on_timeout: bool
    trace_enabled: bool
    summarize_long_reports: bool
    summarize_report_chars: int
    summarize_n_tokens: int
    specialist_question_chars: int
    specialist_brief_chars: int
    specialist_context_chars: int
    specialist_corpus_context: bool
    compact_specialist_prompt: bool
    report_handles: bool
    report_handle_chars: int
    architect_decision_n_tokens_override: int
    architect_compute_n_tokens_override: int
    # WAVE-BS-1: DS41F Phase-A (non-synthesis) turn cap; bounded so a single
    # Phase-A decision cannot chain into multi-hundred-second hangs.
    architect_phase_a_max_turns: int = 2

    @classmethod
    def from_env(cls) -> "DelegationConfig":
        return cls(
            specialist_turn_n_tokens=_env_int(
                "ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS", 1024
            ),
            specialist_turn_n_tokens_summary=_env_int(
                "ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS_SUMMARY", 192
            ),
            specialist_turn_n_tokens_code=_env_int(
                "ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS_CODE", 4096
            ),
            specialist_turn_n_tokens_default=_env_int(
                "ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS_DEFAULT", 1024
            ),
            forced_synthesis_n_tokens=max(
                512,
                _env_int("ORCHESTRATOR_DELEGATION_FORCED_SYNTHESIS_N_TOKENS", 1024),
            ),
            specialist_max_turns_react=max(
                1,
                _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_MAX_TURNS_REACT", 3),
            ),
            specialist_max_turns_repl=max(
                1,
                _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_MAX_TURNS_REPL", 4),
            ),
            specialist_max_seconds=float(
                max(10, _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_MAX_SECONDS", 45))
            ),
            total_max_seconds=float(
                max(20, _env_int("ORCHESTRATOR_DELEGATION_TOTAL_MAX_SECONDS", 180))
            ),
            skip_synthesis_on_timeout=os.environ.get(
                "ORCHESTRATOR_DELEGATION_SKIP_SYNTHESIS_ON_TIMEOUT", "0"
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            trace_enabled=os.environ.get("ORCHESTRATOR_DELEGATION_TRACE", "0").strip().lower()
            in {"1", "true", "yes", "on"},
            summarize_long_reports=os.environ.get(
                "ORCHESTRATOR_DELEGATION_SUMMARIZE_LONG_REPORTS", "1"
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            summarize_report_chars=max(
                800,
                _env_int("ORCHESTRATOR_DELEGATION_SUMMARIZE_REPORT_CHARS", 2800),
            ),
            summarize_n_tokens=max(
                96,
                _env_int("ORCHESTRATOR_DELEGATION_SUMMARIZE_N_TOKENS", 384),
            ),
            specialist_question_chars=max(
                600,
                _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_QUESTION_CHARS", 2200),
            ),
            specialist_brief_chars=max(
                240,
                _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_BRIEF_CHARS", 700),
            ),
            specialist_context_chars=max(
                0,
                _env_int("ORCHESTRATOR_DELEGATION_SPECIALIST_CONTEXT_CHARS", 800),
            ),
            specialist_corpus_context=os.environ.get(
                "ORCHESTRATOR_DELEGATION_SPECIALIST_CORPUS_CONTEXT", "0"
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            compact_specialist_prompt=os.environ.get(
                "ORCHESTRATOR_DELEGATION_COMPACT_SPECIALIST_PROMPT", "1"
            )
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            report_handles=os.environ.get("ORCHESTRATOR_DELEGATION_REPORT_HANDLES", "1")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"},
            report_handle_chars=max(
                1200,
                _env_int("ORCHESTRATOR_DELEGATION_REPORT_HANDLE_CHARS", 2600),
            ),
            architect_decision_n_tokens_override=_env_int(
                "ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", -1
            ),
            architect_compute_n_tokens_override=_env_int(
                "ORCHESTRATOR_DELEGATION_ARCHITECT_COMPUTE_N_TOKENS", -1
            ),
            architect_phase_a_max_turns=max(
                1, _env_int("ORCHESTRATOR_ARCHITECT_PHASE_A_MAX_TURNS", 2)
            ),
        )


def _delegation_config() -> DelegationConfig:
    return DelegationConfig.from_env()


def _delegation_specialist_turn_token_cap(
    delegate_mode: str,
    question: str,
    brief: str,
    delegate_to: str,
    cfg: DelegationConfig | None = None,
) -> int:
    """Task-aware specialist turn cap to reduce over-generation latency."""
    cfg = cfg or _delegation_config()
    base = cfg.specialist_turn_n_tokens
    q = f"{question}\n{brief}".lower()
    summary_signals = ("summarize", "summary", "extract key", "bullet")
    coding_signals = (
        "implement",
        "write code",
        "class ",
        "function",
        "refactor",
        "patch",
        "multi-file",
        "api",
        "middleware",
        "algorithm",
        "sample input",
        "input format",
        "output format",
        "stdin",
        "write a python",
    )
    if any(s in q for s in coding_signals):
        base = max(base, cfg.specialist_turn_n_tokens_code)
    elif delegate_to == "worker_summarize" or any(s in q for s in summary_signals):
        base = min(base, cfg.specialist_turn_n_tokens_summary)
    elif delegate_to == "worker_math" or any(
        s in q for s in ("compute", "calculate", "sympy", "symbolic", "derive", "equation", "math")
    ):
        base = max(base, 2048)
    else:
        base = min(base, cfg.specialist_turn_n_tokens_default)
    return max(96, base)


# WAVE-BS-1: Phase-A wall-clock share of the total delegation budget.
def _env_float(name: str, default: float) -> float:
    import os

    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


PHASE_A_BUDGET_FRACTION = _env_float("ORCHESTRATOR_ARCHITECT_PHASE_A_BUDGET_FRACTION", 0.85)
# CPU architect roles queue behind the CPU region lock; floor the Phase-A budget
# so a queued first turn is not killed while waiting for admission.
PHASE_A_CPU_MIN_SECONDS = _env_float("ORCHESTRATOR_ARCHITECT_PHASE_A_MIN_SECONDS", 300.0)


def synthesis_queue_offload_depth() -> int:
    """Wave CI: queue depth at which loop>0 synthesis offloads to GPU (0 = disabled)."""
    val = _env_int(
        "ORCHESTRATOR_DELEGATION_SYNTHESIS_QUEUE_OFFLOAD_DEPTH",
        DS41F_SYNTHESIS_QUEUE_OFFLOAD_DEPTH,
    )
    return 0 if val <= 0 else int(val)
