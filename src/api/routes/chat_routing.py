"""Intent classification and mode selection for chat endpoints.

Extracted from chat.py during Phase 1 decomposition.
Contains: direct mode detection, mode selection (REPL as unified default),
MemRL-informed mode selection, and proactive intent classification.

NOTE (2026-02-04): React mode has been unified into REPL with structured_mode=True.
The _select_mode() function now only returns "direct" or "repl".
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.classifiers.code_prompt_intent import _is_strict_budget_compaction_prompt
from src.constants import TASK_IR_OBJECTIVE_LEN
from src.registry.stack_priors import live_stack_role_records
from src.runtime import routing_stage_timing
from src.task_ir import canonicalize_task_ir

log = logging.getLogger(__name__)


# ── Direct-mode heuristic ─────────────────────────────────────────────

# MCQ answer patterns: "(A)", "A)", "A.", etc. — at least 3 choices
_MCQ_CHOICE_RE = re.compile(
    r"(?:^|\n)\s*(?:\(?[A-E]\)|[A-E]\.|[A-E]\))\s+\S",
)

# Question-word prefixes for short factual questions
_QUESTION_WORDS = (
    "what", "which", "who", "whom", "where", "when",
    "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "will", "would", "should", "has", "have", "had",
    "name", "list", "define",
)

# Keywords that indicate the prompt needs REPL (code execution, tools, etc.)
_REPL_KEYWORDS = (
    "implement", "code", "function", "class ", "method", "debug",
    "refactor", "write a program", "write a script", "write code",
    "algorithm", "data structure", "fix the bug", "compile",
    "step by step", "step-by-step", "multi-step", "research",
    "analyze", "investigate", "explore", "search for",
    "web search", "search the web", "search online", "look up online",
    "browse the web", "fix the bugs", "bug fixing",
    "read the file", "run the", "execute", "calculate",
    "```",  # code blocks in prompt
)

# Keywords that strongly indicate tool use is required (not just REPL mode).
# Used for forced tool use: if matched, model must invoke a tool on first turn.
_TOOL_REQUIRED_KEYWORDS = {
    "web search": "web_search",
    "search the web": "web_search",
    "search online": "web_search",
    "look up online": "web_search",
    "grep": "grep",
    "read the file": "peek",
    "list the files": "list_dir",
    "run the": "run_shell",
}
_TOOL_REQUIRED_PATTERNS = tuple(
    (re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE), hint)
    for keyword, hint in _TOOL_REQUIRED_KEYWORDS.items()
)
# Prose verbs that should keep REPL mode available (preventing MemRL demotion to direct)
# without forcing an external CALL(...) invocation on turn 1.
_REPL_KEEP_PROSE_RE = re.compile(
    r"\b(?:calculate|compute|search for|find in|look up)\b", re.IGNORECASE
)


def _directive_window(prompt: str) -> str:
    return prompt if len(prompt) <= 4000 else prompt[:1000] + "\n" + prompt[-1000:]
_EXPLICIT_TOOL_CALL_RE = re.compile(
    r"\b(?:TOOL|CALL)\s*\(\s*['\"]([A-Za-z_][A-Za-z0-9_.:-]*)['\"]"
)
_EXPLICIT_TOOL_FORCE_CONTEXT_RE = re.compile(
    r"\b("
    r"return executable python only|"
    r"use exactly (?:these )?(?:two )?lines|"
    r"must (?:call|invoke|use)|"
    r"call the (?:required )?tool|"
    r"only available from the tool"
    r")\b",
    re.IGNORECASE,
)

_EMERGENCY_HEURISTIC_PRIOR_ROLES = ("frontdoor",)


def detect_tool_requirement(prompt: str) -> tuple[bool, str | None]:
    """Detect if a prompt strongly requires tool use.

    Returns:
        (tool_required, tool_hint) — tool_hint is a specific tool name or None.
    """
    explicit_tool = _EXPLICIT_TOOL_CALL_RE.search(prompt)
    if explicit_tool and _EXPLICIT_TOOL_FORCE_CONTEXT_RE.search(prompt):
        return True, explicit_tool.group(1)

    directive_text = _directive_window(prompt)
    for pattern, hint in _TOOL_REQUIRED_PATTERNS:
        if pattern.search(directive_text):
            return True, hint
    if _requires_web_research_repl(directive_text):
        return True, "web_search"
    return False, None


def _should_use_direct(prompt: str, context: str | None) -> bool:
    """Heuristic: should this prompt bypass REPL and use direct mode?

    Short-circuits self-contained compaction and obvious simple questions:
    - MCQ with choices in prompt (< 2000 chars)
    - Short factual questions (< 300 chars, starts with question word)

    Other coding tasks, long contexts, and multi-step indicators fall through
    to MemRL/REPL.

    Args:
        prompt: The user's prompt.
        context: Optional context text.

    Returns:
        True if direct mode is appropriate.
    """
    if _is_strict_budget_compaction_prompt(prompt):
        return True

    prompt_len = len(prompt)
    context_len = len(context) if context else 0

    # Never short-circuit long contexts — REPL needed for exploration
    if context_len > 8000 or prompt_len > 4000:
        return False

    prompt_lower = prompt.lower()

    # Code-execution prediction tasks must run in the REPL (exact vs. mental simulation)
    if _requires_executable_verification(prompt, context):
        return False
    if _requires_web_research_repl(prompt, context):
        return False

    # Never short-circuit coding tasks or multi-step indicators
    if any(kw in prompt_lower for kw in _REPL_KEYWORDS):
        return False

    # MCQ pattern: at least 3 answer choices + prompt under 2000 chars
    if prompt_len < 2000:
        choices = _MCQ_CHOICE_RE.findall(prompt)
        if len(choices) >= 3:
            log.debug("Direct-mode heuristic: MCQ detected (%d choices)", len(choices))
            return True

    # Short factual question: < 300 chars, starts with question word
    if prompt_len < 300:
        first_word = prompt_lower.lstrip().split()[0] if prompt_lower.strip() else ""
        if first_word in _QUESTION_WORDS:
            log.debug("Direct-mode heuristic: short factual question (%r...)", prompt[:50])
            return True

    return False


_UCI_MOVE_RE = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")
_STEP_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+[.):]|[-*])\s*\S+", re.MULTILINE
)
_STATE_OUTPUT_RE = re.compile(
    r"\b(?:final|resulting|end(?:ing)?)\s+(?:fen|board|state|position|grid|"
    r"register|registers|tape|memory|configuration|trace|output)\b|"
    r"\bsolution\s*=|\bwhat is the (?:fen|final state)\b",
    re.IGNORECASE,
)
_SIM_CUE_RE = re.compile(
    r"\b(?:simulat\w*|apply (?:the|these|all)|execute (?:the|these)|"
    r"after (?:all|the following|these) (?:moves|steps|operations|instructions)|"
    r"starting (?:from|position|state))\b",
    re.IGNORECASE,
)
_SYMBOLIC_MIN_STEPS = 15


def _requires_symbolic_repl(prompt: str, context: str | None = None) -> bool:
    """True for genuine multi-step state-tracking/simulation tasks needing code."""
    import os

    env = os.environ.get("ORCHESTRATOR_REPL_SYMBOLIC_GUARD")
    if env is not None:
        if env.strip() == "0":
            return False
    else:
        try:
            from src.features import features

            if not getattr(features(), "repl_symbolic_guard", True):
                return False
        except Exception:
            pass
    text = f"{context}\n{prompt}" if context else (prompt or "")
    if not _STATE_OUTPUT_RE.search(text):
        return False
    if len(re.findall(r"\b(?:problem\s+node_\d+|subproblem\s+\d+|node_\d+:)", text, re.IGNORECASE)) >= 3:
        return True
    uci = len(_UCI_MOVE_RE.findall(text))
    if uci >= _SYMBOLIC_MIN_STEPS:
        return True
    if _SIM_CUE_RE.search(text) and len(_STEP_LINE_RE.findall(text)) >= _SYMBOLIC_MIN_STEPS:
        return True
    return False


_EXEC_DEF_RE = re.compile(r"(?:^|\n)\s*def\s+[A-Za-z_]\w*\s*\(")
_EXEC_ASSERT_RE = re.compile(r"assert\s+[A-Za-z_]\w*\s*\(")
_EXEC_CUE_RE = re.compile(
    r"\b(?:predict\s+the\s+(?:exact\s+)?output|"
    r"what\s+(?:is\s+the\s+output|does\s+\w+\s+return|will\s+be\s+(?:returned|printed|output))|"
    r"output\s+of\s+(?:calling\s+)?[A-Za-z_]\w*\s*\(|"
    r"find\s+(?:an?\s+)?input\b.*?\b(?:produces|returns|outputs|gives)|"
    r"given\s+the\s+(?:following\s+)?(?:python\s+)?(?:function|code)\b.*?\b(?:output|input|assert|return))\b",
    re.IGNORECASE | re.DOTALL,
)
_EXEC_MCQ_RE = re.compile(r"(?:^|\n)\s*\(?[A-J]\s*[).\]]")

_WEB_RESEARCH_RE = re.compile(
    r"\b(?:web\s+search|search\s+the\s+web|search\s+online|look\s+up\s+online|"
    r"check\s+online|find\s+online|browse\s+the\s+web|"
    r"fetch\s+(?:the\s+)?(?:url|webpage|page)|use\s+web_search|"
    r"search\s+for\b.{0,40}\bonline|who\s+is\s+the\s+current|"
    r"what\s+is\s+the\s+current|current\s+(?:ceo|president|prime\s+minister|"
    r"chancellor|chair|leader|version|release|price|status|holder|champion|ranking)|"
    r"latest\s+(?:release|version|update|news|paper|benchmark|stable\s+release)|"
    r"most\s+recent\s+(?:release|version|update|winner|report)|as\s+of\s+202[5-9]|"
    r"release\s+notes\s+for|official\s+(?:website|documentation|docs)\s+(?:for|of))\b",
    re.IGNORECASE,
)


def _requires_web_research_repl(prompt: str, context: str | None = None) -> bool:
    """Identify live research questions that need web access."""
    import os

    if os.environ.get("ORCHESTRATOR_REPL_WEB_RESEARCH_GUARD", "1").strip() == "0":
        return False
    if len((context or "").strip()) >= 200 or len(_EXEC_MCQ_RE.findall(prompt)) >= 2:
        return False
    return bool(_WEB_RESEARCH_RE.search(prompt))


def _requires_executable_verification(prompt: str, context: str | None = None) -> bool:
    """True for short code-output/input prediction prompts best answered by executing code."""
    import os

    if os.environ.get("ORCHESTRATOR_REPL_EXEC_VERIFY_GUARD", "1").strip() == "0":
        return False
    if len((context or "").strip()) >= 4000:
        return False
    prompt = prompt or ""
    if not _EXEC_DEF_RE.search(prompt):
        return False
    if len(_EXEC_MCQ_RE.findall(prompt)) >= 2:
        return False
    return bool(_EXEC_ASSERT_RE.search(prompt) or _EXEC_CUE_RE.search(prompt))


@routing_stage_timing.timed_stage("mode")
def _select_mode(
    prompt: str,
    context: str,
    state: "Any",
    *,
    episodic_lookups: bool = True,
) -> str:
    """Select execution mode: direct or repl.

    React mode has been unified into REPL with structured_mode=True.
    This function now only returns "direct" or "repl".

    Uses a conservative heuristic for obvious simple questions (MCQ, short
    factual), then MemRL route_with_mode() if available, falls back to REPL.
    REPL is the universal superset: models can FINAL() immediately for simple
    questions, or use tools/escalate/delegate for complex ones.

    Args:
        prompt: The user's prompt.
        context: Optional context text.
        state: Application state (may have hybrid_router).

    Returns:
        One of "direct" or "repl".
    """
    # Heuristic short-circuit for obviously simple questions (never triggers on _REPL_KEYWORDS)
    if _should_use_direct(prompt, context):
        log.debug("Heuristic: direct mode for simple question")
        return "direct"

    # Symbolic state-simulation & explicit tool-requiring requests need REPL; MemRL must not demote them.
    if _requires_symbolic_repl(prompt, context):
        return "repl"

    # Executable code verification: running the code is exact, mental simulation is not.
    if _requires_executable_verification(prompt, context):
        return "repl"

    if _requires_web_research_repl(prompt, context):
        return "repl"

    if detect_tool_requirement(prompt)[0] or _REPL_KEEP_PROSE_RE.search(_directive_window(prompt)):
        return "repl"

    # Try MemRL-based mode selection if available
    # (M-12k: episodic_lookups=False skips this lookup; the caller computes it via episodic_lookups_enabled.)
    if episodic_lookups and hasattr(state, "hybrid_router") and state.hybrid_router is not None:
        try:
            task_ir = {
                "task_type": "chat",
                "objective": prompt[:TASK_IR_OBJECTIVE_LEN],
                "priority": "interactive",
                "context_length": len(context) if context else 0,
            }
            task_ir = canonicalize_task_ir(task_ir)
            from orchestration.repl_memory.embedder import (
                request_embedding_cache,
                routing_embedding_cache,
            )

            with request_embedding_cache(routing_embedding_cache.get()):
                _routing, _strategy, mode = state.hybrid_router.route_with_mode(task_ir)
            # Map legacy "react" to "repl" (React is now unified)
            if mode == "react":
                mode = "repl"
            if mode in ("direct", "repl"):
                return mode
        except Exception as exc:
            log.debug("MemRL route_with_mode failed, using heuristic: %s", exc)

    # Heuristic fallback: REPL is the default (superset of direct + react)
    # Model can FINAL("answer") immediately for simple questions, or use
    # tools/escalate/delegate for complex ones. The REPL can also operate
    # in structured_mode=True for React-style one-tool-per-turn execution.
    #
    # Direct mode is only used when explicitly forced via request.force_mode.
    # The model-initiated mode selection defaults to REPL for MemRL exposure.
    return "repl"


def _classify_and_route(
    prompt: str,
    context: str = "",
    has_image: bool = False,
    binding_router: "Any | None" = None,
) -> tuple[str, str]:
    """Classify prompt intent and proactively route to the best specialist.

    Zero-latency keyword heuristic. Returns (role, strategy).
    Falls back to frontdoor if no strong signal.

    If binding_routing is enabled and a binding_router is provided,
    checks for higher-priority overrides after classification.

    Args:
        prompt: The user's prompt.
        context: Optional context text.
        has_image: Whether the request includes an image.
        binding_router: Optional BindingRouter for priority overrides.

    Returns:
        Tuple of (role_name, routing_strategy).
    """
    from src.classifiers import classify_and_route

    result = classify_and_route(prompt, context, has_image)
    role, strategy = result.role, result.strategy

    # Check binding overrides (OpenClaw pattern)
    if binding_router is not None:
        from src.features import features as _get_features

        if _get_features().binding_routing:
            # Map role to task_type for binding lookup
            task_type = _role_to_task_type(role)
            override = binding_router.resolve(task_type)
            if override is not None and override != role:
                log.info(
                    "Binding override: %s → %s (task_type=%s)",
                    role, override, task_type,
                )
                role = override
                strategy = f"binding:{strategy}"

    return role, strategy


def _role_to_task_type(role: str) -> str:
    """Map a role name to a task type for binding lookup."""
    if "coder" in role:
        return "code"
    if "ingest" in role:
        return "ingest"
    if "architect" in role:
        return "reasoning"
    if "worker_math" in role:
        return "math"
    if "worker_vision" in role:
        return "vision"
    if "worker" in role:
        return "explore"
    return "general"


def _role_record_float(
    record: dict[str, Any],
    section: str,
    field: str,
    default: float = 0.0,
) -> float:
    block = record.get(section)
    if not isinstance(block, dict):
        return default
    value = block.get(field, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _role_residency_rank(record: dict[str, Any]) -> int:
    serving = record.get("serving")
    tier = str(serving.get("tier", "") if isinstance(serving, dict) else "").lower()
    return {"hot": 0, "warm": 1, "cold": 2}.get(tier, 3)


def _heuristic_prior_role_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, float, str]:
    role, record = item
    return (
        0 if role == "frontdoor" else 1,
        _role_residency_rank(record),
        -_role_record_float(record, "model", "mem_gb"),
        role,
    )


def _degraded_heuristic_prior_roles() -> tuple[str, ...]:
    """Return the emergency heuristic-prior fallback without live topology facts."""
    return _EMERGENCY_HEURISTIC_PRIOR_ROLES


def _live_heuristic_prior_roles() -> tuple[str, ...]:
    live_records = live_stack_role_records()
    if not live_records:
        return _degraded_heuristic_prior_roles()
    role_ids = tuple(
        role
        for role, _record in sorted(
            live_records.items(),
            key=_heuristic_prior_role_sort_key,
        )
    )
    return role_ids or _degraded_heuristic_prior_roles()


def _heuristic_role_priors(
    prompt: str,
    context: str = "",
    has_image: bool = False,
) -> dict[str, float]:
    """Build lightweight heuristic priors over routing roles.

    Priors are advisory only and should be combined with learned evidence.
    """
    role, _ = _classify_and_route(prompt, context, has_image=has_image)
    prior_roles = _live_heuristic_prior_roles()
    role_id = str(role)
    baseline_denominator = (
        len(prior_roles)
        if role_id not in prior_roles
        else max(len(prior_roles) - 1, 1)
    )
    baseline_prior = 0.45 / baseline_denominator if baseline_denominator else 0.15
    priors: dict[str, float] = {candidate: baseline_prior for candidate in prior_roles}
    priors[role_id] = max(priors.get(role_id, 0.0), 0.55)
    if _should_use_direct(prompt, context):
        priors["frontdoor"] = max(priors.get("frontdoor", 0.0), 0.7)
    total = sum(priors.values())
    if total > 0:
        priors = {k: v / total for k, v in priors.items()}
    return priors
