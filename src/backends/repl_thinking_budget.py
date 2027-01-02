"""Opt-in request-local thinking budget for REPL chat-lane turns."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from src.backends.serving_params import thinking_budget_fields
from src.env_parsing import env_int

_BUDGET: ContextVar[int | None] = ContextVar("repl_thinking_budget", default=None)
_GENERATION_CAP: ContextVar[int | None] = ContextVar("repl_generation_cap", default=None)


def enabled() -> bool:
    from src.features import features

    return bool(getattr(features(), "repl_thinking_budget", False))


@contextmanager
def budget_scope(tokens: int | None) -> Iterator[None]:
    """Carry the caller's per-turn value; always restore the previous context."""
    if not enabled():
        yield
        return
    if tokens is not None:
        thinking_budget_fields(tokens)  # Existing contract: zero emits no budget fields.
    token = _BUDGET.set(tokens or None)
    try:
        yield
    finally:
        _BUDGET.reset(token)


def current_budget() -> int | None:
    return _BUDGET.get() if enabled() else None


def current_generation_cap() -> int | None:
    return _GENERATION_CAP.get() if enabled() else None


def cap_generation_tokens(n_tokens: int) -> int:
    """Apply the optional routed cap while preserving zero-token prefill requests."""
    cap = current_generation_cap()
    if cap is None or n_tokens == 0:
        return n_tokens
    return cap if n_tokens < 0 else min(n_tokens, cap)


def effective_request_budget(request: Any, routing: Any = None) -> int | None:
    """Resolve explicit caller budget before the optional router-selected budget.

    Zero retains the established inherit semantics; it does not disable a configured
    route budget. The feature gate remains enforced by ``budget_scope``.
    """
    explicit = getattr(request, "thinking_budget", 0)
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
        return explicit
    routed = getattr(routing, "reasoning_budget", None)
    return (
        routed if isinstance(routed, int) and not isinstance(routed, bool) and routed > 0 else None
    )


def routed_budget_for_band(
    difficulty_band: str | None,
    *,
    easy: int | None,
    hard: int | None,
) -> int | None:
    """Apply only explicitly configured values for known existing difficulty bands."""
    band = str(difficulty_band or "").strip().lower()
    if band == "easy":
        return easy
    if band == "hard":
        return hard
    return None


def routed_generation_cap_for_band(
    difficulty_band: str | None,
    *,
    easy: int | None,
    hard: int | None,
) -> int | None:
    """Return the configured cap after limiting it to routing's admitted decode reserve."""
    requested = routed_budget_for_band(difficulty_band, easy=easy, hard=hard)
    if requested is None:
        return None
    from src.api.routes.chat_pipeline.routing_decision import DEFAULT_ROUTING_DECODE_RESERVE_TOKENS

    return min(int(requested), DEFAULT_ROUTING_DECODE_RESERVE_TOKENS)


def routing_budget_outputs(
    request: Any, difficulty_band: str | None, config: Any
) -> tuple[int | None, int | None]:
    """Resolve the two optional policy outputs after routing assessment."""
    reasoning = routed_budget_for_band(
        difficulty_band,
        easy=getattr(config, "reasoning_budget_easy", None),
        hard=getattr(config, "reasoning_budget_hard", None),
    )
    if isinstance(reasoning, int) and not isinstance(reasoning, bool) and reasoning > 0:
        from src.api.routes.chat_pipeline.routing_decision import (
            DEFAULT_ROUTING_DECODE_RESERVE_TOKENS,
        )

        request_cap = getattr(request, "max_tokens", None)
        admitted_cap = (
            int(request_cap)
            if isinstance(request_cap, int)
            and not isinstance(request_cap, bool)
            and request_cap > 0
            else DEFAULT_ROUTING_DECODE_RESERVE_TOKENS
        )
        reasoning = min(reasoning, admitted_cap)
    generation = None
    if getattr(request, "max_tokens", None) is None:
        generation = routed_generation_cap_for_band(
            difficulty_band,
            easy=getattr(config, "generation_max_tokens_easy", None),
            hard=getattr(config, "generation_max_tokens_hard", None),
        )
    return reasoning, generation


def active_routed_policy_applies(request: Any, config: Any) -> bool:
    """Whether this request can use configured policy without overriding caller caps."""
    if not enabled():
        return False
    caller_thinking = getattr(request, "thinking_budget", 0)
    needs_reasoning = not (isinstance(caller_thinking, int) and caller_thinking > 0) and any(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (
            getattr(config, "reasoning_budget_easy", None),
            getattr(config, "reasoning_budget_hard", None),
        )
    )
    needs_generation = getattr(request, "max_tokens", None) is None and any(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (
            getattr(config, "generation_max_tokens_easy", None),
            getattr(config, "generation_max_tokens_hard", None),
        )
    )
    return needs_reasoning or needs_generation


def assess_request_budgets(
    request: Any, role: str, task_id: str, config: Any
) -> tuple[int | None, int | None]:
    """Assess difficulty only when an enabled configured policy can affect the request."""
    if not active_routed_policy_applies(request, config):
        return None, None
    from src.api.routes.chat_pipeline.routing_decision import assess_difficulty

    band = assess_difficulty(request.prompt, role, task_id)[1]
    return routing_budget_outputs(request, band, config)


def effective_generation_cap(request: Any, routing: Any = None) -> int | None:
    """Caller max_tokens is authoritative; otherwise return the optional routed cap."""
    if getattr(request, "max_tokens", None) is not None:
        return None
    routed = getattr(routing, "generation_max_tokens", None)
    return (
        routed if isinstance(routed, int) and not isinstance(routed, bool) and routed > 0 else None
    )


@contextmanager
def request_budget_scope(request: Any, routing: Any = None) -> Iterator[None]:
    """Carry both resolved budgets in request-local context across async/thread hops."""
    reasoning = effective_request_budget(request, routing)
    generation_cap = effective_generation_cap(request, routing)
    with budget_scope(reasoning):
        if not enabled():
            yield
            return
        token = _GENERATION_CAP.set(generation_cap)
        try:
            yield
        finally:
            _GENERATION_CAP.reset(token)


def request_fields(request: Any, template_kwargs: dict | None) -> dict[str, Any]:
    """Fields for this chat body only; thinking-off calls remain thinking-off."""
    if not enabled() or (template_kwargs or {}).get("enable_thinking") is False:
        return {}
    tokens = getattr(request, "thinking_budget", None)
    return thinking_budget_fields(tokens) if tokens is not None else {}


# -- AEI-THINK-HEADROOM (flag ``thinking_budget_headroom``, default off) -----------------
DEFAULT_ANSWER_FLOOR_TOKENS = 256
_BUDGET_KEYS = ("reasoning_budget_tokens", "reasoning_budget", "thinking_budget_tokens")
ANSWER_FLOOR_ENV = "ORCHESTRATOR_THINKING_ANSWER_FLOOR_TOKENS"


def headroom_enabled() -> bool:
    from src.features import features

    return bool(getattr(features(), "thinking_budget_headroom", False))


def answer_floor_tokens() -> int:
    """Answer tokens kept free of thinking; autopilot sweeps ``thinking.answer_floor_tokens``."""
    from src.env_parsing import env_int

    return max(0, env_int(ANSWER_FLOOR_ENV, DEFAULT_ANSWER_FLOOR_TOKENS))


DEFAULT_CAP_ENV = "ORCHESTRATOR_THINKING_DEFAULT_CAP_TOKENS"
ARCHITECT_CAP_ENV = "ORCHESTRATOR_ARCHITECT_THINKING_CAP_TOKENS"
DEFAULT_CAP_ENABLED_ENV = "ORCHESTRATOR_THINKING_DEFAULT_CAP_ENABLED"
DEFAULT_ROLE_THINKING_CAP = 1536
DEFAULT_ARCHITECT_THINKING_CAP = 2048
FRONTDOOR_CAP_ENV = "ORCHESTRATOR_FRONTDOOR_THINKING_CAP_TOKENS"
DEFAULT_FRONTDOOR_THINKING_CAP = 3072


def _default_thinking_cap(role_name: str | None) -> int:
    """Default thinking cap for a body with no explicit budget (0 = do not inject)."""
    from src.env_parsing import env_int

    generic = env_int(DEFAULT_CAP_ENV, 0)
    enabled = env_int(DEFAULT_CAP_ENABLED_ENV, 0) > 0
    if not role_name and generic <= 0 and not enabled:
        return 0  # legacy call shape: stay a no-op
    if role_name in FAST_NO_THINK_ROLES:
        return 0
    if role_name == "frontdoor":
        return max(0, env_int(FRONTDOOR_CAP_ENV, DEFAULT_FRONTDOOR_THINKING_CAP))
    if role_name and role_name.startswith("architect"):
        return max(0, env_int(ARCHITECT_CAP_ENV, DEFAULT_ARCHITECT_THINKING_CAP))
    return generic if generic > 0 else DEFAULT_ROLE_THINKING_CAP


def _inject_default_budget(payload: dict[str, Any], role_name: str | None, room: int) -> None:
    """llama-server v13.1 treats a missing reasoning_budget_tokens as -1 (unbounded thinking)."""
    if room <= 0 or any(k in payload for k in _BUDGET_KEYS):
        return
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
        return
    if any(payload.get(k) for k in ("grammar", "json_schema", "response_format")):
        return
    cap = _default_thinking_cap(role_name)
    if cap <= 0:
        return
    budget = min(room, cap)
    if role_name and role_name.startswith("architect") and room >= DS41F_MIN_THINKING_BUDGET:
        budget = max(budget, DS41F_MIN_THINKING_BUDGET)
    payload["reasoning_budget_tokens"] = budget


def clamp_payload_thinking_budget(payload: dict[str, Any], *, role_name: str | None = None) -> None:
    """Clamp thinking budgets to ``max_tokens - floor`` in a chat body, in place.

    Clamping needs the ``thinking_budget_headroom`` flag. With ``role_name`` (or the default-cap
    env opt-in) a body lacking any budget key gets ``reasoning_budget_tokens=min(room, cap)``
    so thinking is never unbounded. Without role_name/env this is a no-op for budget-less bodies.
    """
    cap = payload.get("max_tokens")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        return
    specialist = role_name in SPECIALIST_THINK_ROLES and headroom_enabled()
    floor = max(answer_floor_tokens(), cap // 4) if specialist else answer_floor_tokens()
    room = max(1, cap - floor) if specialist else cap - floor
    _inject_default_budget(payload, role_name, room)
    if not headroom_enabled():
        return
    # llama-server v13.1 reads reasoning_budget_tokens; clamp every budget key, not just the
    # legacy thinking_budget_tokens (root cause of coder_escalation thinking_exhausted).
    for key in _BUDGET_KEYS:
        budget = payload.get(key)
        if isinstance(budget, bool) or not isinstance(budget, int):
            continue
        if (
            specialist
            and (payload.get("chat_template_kwargs") or {}).get("enable_thinking") is not False
        ):
            minimum = (
                min(room, DS41F_MIN_THINKING_BUDGET)
                if role_name.startswith("architect") and cap >= DS41F_GUARD_MIN_MAX_TOKENS
                else 1
            )
            payload[key] = max(minimum, room if budget < 0 else min(budget, room))
            continue
        if budget <= 0:
            continue
        if room <= 0:
            import logging

            logging.getLogger(__name__).warning(
                "thinking_budget_headroom: max_tokens=%d leaves no room above the %d-token answer "
                "floor; %s=%d left unclamped",
                cap,
                floor,
                key,
                budget,
            )
            continue
        if budget > room:
            payload[key] = room


@contextmanager
def fixed_cap_budget_scope(n_tokens: int) -> Iterator[None]:
    """HF-THINK-CAPS-2: guard a call site that hardcodes ``n_tokens`` (stages.py escalation 2048,
    stream_adapter 1024) against an inherited thinking budget that would eat the whole cap.

    Flag ``thinking_budget_headroom`` off, no inherited budget, or a budget that already fits:
    yields with the context untouched. Otherwise the budget is clamped to ``n_tokens - floor``;
    when no room exists above the floor the budget is refused (dropped) for this call only.
    """
    budget = current_budget()
    if (
        budget is None
        or not headroom_enabled()
        or isinstance(n_tokens, bool)
        or not isinstance(n_tokens, int)
        or n_tokens <= 0
    ):
        yield
        return
    room = n_tokens - answer_floor_tokens()
    if budget <= room:
        yield
        return
    with budget_scope(room if room > 0 else None):
        yield


def is_thinking_exhausted(
    output: str | None,
    reasoning_content: str | None,
    finish_reason: str | None,
    tool_calls: Any = None,
) -> bool:
    """Empty content, non-empty reasoning, finish_reason=length: the cap was spent thinking."""
    if not headroom_enabled() or tool_calls:
        return False
    return (
        not (output or "").strip()
        and bool((reasoning_content or "").strip())
        and finish_reason == "length"
    )


# -- TOC-CMP-11: per-role enable_thinking / reasoning_budget_tokens defaults ---------------
# 2026-12-29 (v14.2.1 T2/T3 recovery): Qwen4-35B-A3B (:8070 frontdoor) is a native thinking
# model that collapses to 2-token guesses when enable_thinking=False (T#1954 83.6%->60.0%).
# frontdoor now thinks by default with bounded answer headroom; voice/UFH fast-paths pass
# explicit enable_thinking=False and strict grammar/json_schema calls stay thinking-off.
FAST_NO_THINK_ROLES = frozenset(
    {
        "worker",
        "worker_summarize",
        "worker_general",
        "worker_explore",
        "worker_math",
        "toolrunner",
    }
)
SPECIALIST_THINK_ROLES = frozenset(
    {"frontdoor", "coder_escalation", "architect_critic", "architect_general"}
)
SPECIALIST_ROLE_BUDGET = 16384
MIN_REASONING_BUDGET = 64
# DS41F (architect_general, deepseek-v41-flash-epyc-v1.jinja): enable_thinking=False + budget 0 on a
# long-context, non-short-answer call returns an immediate empty EOS; native thinking with >=160 tokens
# measured 12/12 at 1.47x. Tight calls (max_tokens <= 256) keep the budget-0 / thinking-off path.
DS41F_MIN_THINKING_BUDGET = 160
DS41F_GUARD_MIN_MAX_TOKENS = 512


def _caller_enable_thinking(request: Any) -> bool | None:
    """enable_thinking set explicitly by the caller (not the registry), else None."""
    explicit = current_thinking_controls().get("enable_thinking")
    if isinstance(explicit, bool):
        return explicit
    sources = (
        getattr(request, "chat_template_kwargs", None),
        (getattr(request, "extra", None) or {}).get("chat_template_kwargs")
        if isinstance(getattr(request, "extra", None), dict)
        else None,
    )
    for source in sources:
        if isinstance(source, dict) and isinstance(source.get("enable_thinking"), bool):
            return source["enable_thinking"]
    return None


def bounded_reasoning_budget(role_budget: int, max_tokens: int, headroom: int) -> int:
    """min(role_budget, max_tokens - headroom), or 0 when that leaves < MIN_REASONING_BUDGET."""
    room = max_tokens - headroom
    if room < MIN_REASONING_BUDGET:
        return 0
    if role_budget < 0:  # -1 = unrestricted -> bound it by the cap
        return room
    return min(role_budget, room)


def apply_role_thinking_defaults(payload: dict[str, Any], role: str, request: Any) -> None:
    """Per-role thinking defaults on a /v1/chat/completions body, in place.

    Fast/strict roles (and grammar/json_schema bodies) default to enable_thinking=False;
    specialist roles that may think get a reasoning_budget_tokens leaving answer headroom
    below max_tokens, so the stream ends with content rather than reasoning-only.
    """
    role = str(role or "")
    caller = _caller_enable_thinking(request)
    ctk = payload.get("chat_template_kwargs")
    ctk = dict(ctk) if isinstance(ctk, dict) else {}
    strict = any(payload.get(k) for k in ("grammar", "json_schema", "response_format"))
    if caller is None and (role in FAST_NO_THINK_ROLES or strict):
        ctk["enable_thinking"] = False
        payload["chat_template_kwargs"] = ctk
        return
    if role not in SPECIALIST_THINK_ROLES or ctk.get("enable_thinking") is False:
        return
    cap = payload.get("max_tokens")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        return
    existing = next(
        (
            payload[k]
            for k in _BUDGET_KEYS
            if isinstance(payload.get(k), int) and not isinstance(payload.get(k), bool)
        ),
        None,
    )
    ds41f_guard = (
        role.startswith("architect") and cap >= DS41F_GUARD_MIN_MAX_TOKENS and headroom_enabled()
    )
    if headroom_enabled():
        room = max(1, cap - max(answer_floor_tokens(), cap // 4))
        minimum = min(room, DS41F_MIN_THINKING_BUDGET) if ds41f_guard else 1
        for key in _BUDGET_KEYS:
            value = payload.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                payload[key] = max(minimum, room if value < 0 else min(value, room))
        if existing is None:
            payload["reasoning_budget_tokens"] = max(minimum, min(SPECIALIST_ROLE_BUDGET, room))
        elif "reasoning_budget_tokens" not in payload:
            # The server consumes the canonical key, even when callers use an older alias.
            payload["reasoning_budget_tokens"] = next(
                payload[key] for key in _BUDGET_KEYS if key in payload
            )
        return
    if existing is not None and existing >= 0:
        return
    headroom = max(answer_floor_tokens(), cap // 4)
    budget = bounded_reasoning_budget(
        SPECIALIST_ROLE_BUDGET if existing is None else existing, cap, headroom
    )
    if ds41f_guard:
        budget = max(budget, DS41F_MIN_THINKING_BUDGET)
    payload.pop("reasoning_budget", None)
    # llama-server v13.1 (server-common.cpp) reads reasoning_budget_tokens.
    payload["reasoning_budget_tokens"] = budget
    if (
        budget == 0
        and not ds41f_guard
        and caller is None
        and ("enable_thinking" not in ctk or headroom_enabled())
    ):
        # No thinking headroom: disable thinking outright so custom jinja
        # templates (e.g. DS41F) don't burn max_tokens in reasoning_content.
        ctk["enable_thinking"] = False
        payload["chat_template_kwargs"] = ctk


# -- Wave O.1: explicit per-call thinking controls (flag-independent) -----------------------
# The consultation cascade / request callers pass enable_thinking, reasoning_effort and
# reasoning_budget_tokens. ``budget_scope`` above is a no-op while ``repl_thinking_budget`` is
# off, so those controls used to vanish before the wire. This scope always carries them; the
# chat payload builder applies them (``apply_thinking_controls``) after registry defaults.
_THINKING_CONTROLS: ContextVar[dict[str, Any] | None] = ContextVar(
    "explicit_thinking_controls", default=None
)
# deepseek-v41-flash-epyc-v1.jinja: low=50, high=75, max=100 or an int 1..100;
# other values are rejected by the template.
DS41F_ROLES = frozenset({"architect_general"})
DS41F_VALID_EFFORTS = frozenset({"low", "high", "max"})
DS41F_DEFAULT_EFFORT = 20


@contextmanager
def thinking_controls_scope(
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | int | None = None,
    reasoning_budget_tokens: int | None = None,
) -> Iterator[None]:
    """Carry explicit caller thinking controls to the wire payload; None fields are inherited."""
    controls = dict(_THINKING_CONTROLS.get() or {})
    if isinstance(enable_thinking, bool):
        controls["enable_thinking"] = enable_thinking
    if reasoning_effort is not None and not isinstance(reasoning_effort, bool):
        controls["reasoning_effort"] = reasoning_effort
    if (
        isinstance(reasoning_budget_tokens, int)
        and not isinstance(reasoning_budget_tokens, bool)
        and reasoning_budget_tokens >= 0
    ):
        controls["reasoning_budget_tokens"] = reasoning_budget_tokens
    token = _THINKING_CONTROLS.set(controls or None)
    try:
        yield
    finally:
        _THINKING_CONTROLS.reset(token)


def current_thinking_controls() -> dict[str, Any]:
    return dict(_THINKING_CONTROLS.get() or {})


QWEN4_EFFORT_ROLES = frozenset({
    "frontdoor",
    "ingest_long_context",
    "worker",
    "worker_general",
    "worker_summarize",
    "worker_explore",
    "worker_math",
    "toolrunner",
})


def non_ds41f_reasoning_effort(value: Any, *, role: str | None = None) -> str:
    """Coerce any effort to a template-valid value (:8083 low/medium/xhigh; :8070 Qwen4 low/high/xhigh)."""
    qwen4 = str(role or "") in QWEN4_EFFORT_ROLES
    mid = "high" if qwen4 else "medium"
    if isinstance(value, bool) or value is None:
        return "low"
    text = str(value).strip().lower()
    if text in ("low", "xhigh"):
        return text
    if text == "medium":
        return mid
    if text == "high":
        return "high" if qwen4 else "xhigh"
    if text == "max":
        return "xhigh"
    try:
        num = float(text)
    except ValueError:
        return "low"
    return "low" if num <= 33 else mid if num <= 66 else "xhigh"


ENV_NON_DS41F_EFFORT = "ORCHESTRATOR_NON_DS41F_REASONING_EFFORT"


def routine_tool_effort(payload: dict[str, Any], role: str | None) -> str | None:
    """Default-OFF: 'medium'/'low' for a routine tool-result continuation turn on a non-DS41F role.

    None (leave effort untouched) when the env is empty/off/invalid, for DS41F roles, architect
    roles, first turns (no prior tool result) and turns without tools.
    """
    import os

    want = os.environ.get(ENV_NON_DS41F_EFFORT, "").strip().lower()
    if want not in ("medium", "low"):
        return None
    name = str(role or "")
    if name in DS41F_ROLES or "architect" in name:
        return None
    msgs = payload.get("messages")
    if not payload.get("tools") or not isinstance(msgs, list) or not msgs:
        return None
    last = msgs[-1]
    if not (isinstance(last, dict) and last.get("role") == "tool"):
        return None
    return want


def ds41f_reasoning_effort(value: Any) -> str | int:
    """Keep template-valid efforts; fall back to the compact, env-configured integer."""
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 100:
        return value
    text = str(value or "").strip().lower()
    if text in DS41F_VALID_EFFORTS:
        return text
    return max(1, min(100, env_int("ORCHESTRATOR_DS41F_ARCHITECT_EFFORT", DS41F_DEFAULT_EFFORT)))


def apply_thinking_controls(payload: dict[str, Any], role: str | None) -> None:
    """Overlay explicit caller controls on a chat body, then make DS41F effort template-valid."""
    controls = current_thinking_controls()
    ctk = payload.get("chat_template_kwargs")
    ctk = dict(ctk) if isinstance(ctk, dict) else {}
    if "enable_thinking" in controls:
        ctk["enable_thinking"] = controls["enable_thinking"]
    if "reasoning_effort" in controls:
        ctk["reasoning_effort"] = controls["reasoning_effort"]
    budget = controls.get("reasoning_budget_tokens")
    if budget is not None and ctk.get("enable_thinking") is not False:
        for key in _BUDGET_KEYS:
            payload.pop(key, None)
        if budget > 0:
            payload["reasoning_budget_tokens"] = budget
    if "reasoning_effort" not in controls and "reasoning_effort" not in ctk:
        routed = routine_tool_effort(payload, role)
        if routed is not None:
            ctk["reasoning_effort"] = routed
    if str(role or "") in DS41F_ROLES:
        if "reasoning_effort" in ctk:
            ctk["reasoning_effort"] = ds41f_reasoning_effort(ctk["reasoning_effort"])
        if "reasoning_effort" in payload:
            payload["reasoning_effort"] = ds41f_reasoning_effort(payload["reasoning_effort"])
    else:
        if "reasoning_effort" in ctk:
            ctk["reasoning_effort"] = non_ds41f_reasoning_effort(ctk["reasoning_effort"], role=role)
        if "reasoning_effort" in payload:
            payload["reasoning_effort"] = non_ds41f_reasoning_effort(payload["reasoning_effort"], role=role)
    if ctk or "chat_template_kwargs" in payload:
        payload["chat_template_kwargs"] = ctk


def split_orphan_think(text: str | None) -> tuple[str, str]:
    """Split ``reasoning</think>answer`` when ``</think>`` has no preceding ``<think>``.

    DS41F with enable_thinking=true opens ``<think>`` inside the prompt prefix, so llama-server
    returns ``content="...reasoning...</think>answer"`` with no reasoning_content (live :8074
    probe). Returns ``(reasoning, answer)``; text without an orphan close tag (including
    balanced ``<think>...</think>``) comes back unchanged as ``("", text)``.
    """
    text = text or ""
    close = text.find("</think>")
    if close < 0:
        return "", text
    opened = text.find("<think>")
    if 0 <= opened < close:
        return "", text
    return text[:close].strip(), text[close + len("</think>") :].lstrip()
