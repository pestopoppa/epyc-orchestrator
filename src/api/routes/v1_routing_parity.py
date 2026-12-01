"""HS-4-P4: /chat routing parity and x_max_escalation enforcement for /v1."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException

from src.api.models import ChatRequest
from src.api.models.openai import OpenAIChatRequest
from src.api.routes.chat_pipeline.routing import _route_request, _route_request_async
from src.api.routes.chat_pipeline.routing_decision import normalize_ingress_role
from src.api.routes.chat_routing import _select_mode
from src.api.routes.chat_utils import RoutingResult
from src.api.services.episodic_switch import episodic_lookups_enabled
from src.roles import Role

_MAX_ESCALATION_RANKS: dict[str, int] = {
    "C": 0,
    "A": 1,
    "B1": 2,
    "B2": 3,
}

_MAX_ESCALATION_CEILING_ROLES: dict[str, Role] = {
    "C": Role.WORKER_GENERAL,
    "A": Role.FRONTDOOR,
    "B1": Role.CODER_ESCALATION,
    "B2": Role.ARCHITECT_GENERAL,
}

_ROLE_ESCALATION_RANK: dict[str, int] = {
    Role.WORKER_GENERAL.value: 0,
    Role.WORKER_MATH.value: 0,
    Role.WORKER_SUMMARIZE.value: 0,
    Role.WORKER_VISION.value: 0,
    Role.VISION_ESCALATION.value: 0,
    Role.TOOLRUNNER.value: 0,
    Role.DRAFT_CODER.value: 0,
    Role.DRAFT_GENERAL.value: 0,
    Role.FRONTDOOR.value: 1,
    Role.CODER_ESCALATION.value: 2,
    Role.ARCHITECT_GENERAL.value: 3,
    Role.ARCHITECT_CRITIC.value: 3,
    Role.INGEST_LONG_CONTEXT.value: 3,
}


@dataclass(frozen=True)
class V1ParityRoutingDecision:
    """Resolved /chat-parity routing decision for a /v1 model='orchestrator' turn."""

    role: Role | str
    routing_strategy: str
    routing_mode: str
    disable_repl: bool
    clamped_from_role: str | None = None
    max_escalation_applied: str | None = None
    routing_result: RoutingResult | None = None

    def metadata(self) -> dict[str, Any]:
        """Return x_orchestrator_metadata fields describing the parity route."""
        meta: dict[str, Any] = {
            "routing_parity": "chat_pipeline",
            "routing_strategy": self.routing_strategy,
            "routing_mode": self.routing_mode,
        }
        if self.clamped_from_role is not None:
            meta["max_escalation_clamped_from"] = self.clamped_from_role
        if self.max_escalation_applied is not None:
            meta["max_escalation_enforced"] = self.max_escalation_applied
        return meta


def _role_str(role: Role | str) -> str:
    return role.value if isinstance(role, Role) else str(role)


def validate_max_escalation(value: str | None) -> str | None:
    """Validate x_max_escalation against the documented closed tier set."""
    if value is None:
        return None
    if value not in _MAX_ESCALATION_RANKS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Invalid x_max_escalation={value!r}; legal values are "
                "'C', 'A', 'B1', 'B2'."
            ),
        )
    return value


def role_escalation_rank(role: Role | str) -> int:
    """Return ordinal escalation rank for a role (C=0 < A=1 < B1=2 < B2=3)."""
    normalized = normalize_ingress_role(_role_str(role))
    key = _role_str(normalized)
    return _ROLE_ESCALATION_RANK.get(key, 1)


def cap_role_by_max_escalation(
    role: Role | str,
    max_escalation: str | None,
) -> tuple[Role | str, bool, str | None]:
    """Clamp an auto-routed role when it exceeds x_max_escalation."""
    if max_escalation is None:
        return role, False, None
    validate_max_escalation(max_escalation)
    max_rank = _MAX_ESCALATION_RANKS[max_escalation]
    if role_escalation_rank(role) <= max_rank:
        return role, False, None
    orig = _role_str(role)
    return _MAX_ESCALATION_CEILING_ROLES[max_escalation], True, orig


def escalation_target_exceeds_max_escalation(
    target_role: Role | str,
    max_escalation: str | None,
) -> bool:
    """Return True when an escalation target exceeds the caller's x_max_escalation cap."""
    if max_escalation is None:
        return False
    validate_max_escalation(max_escalation)
    return role_escalation_rank(target_role) > _MAX_ESCALATION_RANKS[max_escalation]


async def resolve_v1_chat_parity_route(
    *,
    request: OpenAIChatRequest,
    prompt: str,
    history_context: str,
    image_base64: str | None,
    use_real_mode: bool,
    client_mode: bool,
    has_repl_tools: bool,
    chat_id: str,
    state: Any,
    x_request_source: str | None = None,
) -> V1ParityRoutingDecision:
    """Route a /v1 model='orchestrator' request through /chat's routing pipeline."""
    validated_cap = validate_max_escalation(request.x_max_escalation)
    explicit_max_tokens = (
        request.max_tokens if "max_tokens" in getattr(request, "model_fields_set", set()) else None
    )
    chat_req = ChatRequest(
        prompt=prompt,
        context=history_context,
        mock_mode=not use_real_mode,
        real_mode=use_real_mode,
        max_tokens=explicit_max_tokens,
        image_base64=image_base64,
        session_id=request.x_session_id,
        request_id=chat_id,
        x_request_source=x_request_source,
    )

    routing_result = await _route_request_async(
        chat_req,
        state,
        routing_path="/v1/chat/completions",
        route_fn=_route_request,
    )
    raw_role = routing_result.routing_decision[0] if routing_result.routing_decision else Role.FRONTDOOR
    normalized = normalize_ingress_role(_role_str(raw_role))
    resolved_role: Role | str = (
        normalized if isinstance(normalized, Role) else Role.from_string(str(normalized)) or str(normalized)
    )

    resolved_role, clamped, clamped_from = cap_role_by_max_escalation(resolved_role, validated_cap)
    strategy = routing_result.routing_strategy
    if clamped and validated_cap is not None:
        strategy = f"{strategy}:max_escalation_{validated_cap}"

    if client_mode:
        routing_mode = "client"
        disable_repl = bool(request.x_disable_repl)
    elif image_base64:
        routing_mode = "vision"
        disable_repl = bool(request.x_disable_repl)
    elif request.x_disable_repl:
        routing_mode = "direct"
        disable_repl = True
    elif has_repl_tools:
        routing_mode = "repl"
        disable_repl = False
    elif not use_real_mode:
        routing_mode = "repl"
        disable_repl = False
    else:
        selected = await asyncio.to_thread(
            _select_mode,
            prompt,
            history_context,
            state,
            episodic_lookups=episodic_lookups_enabled(chat_req),
        )
        routing_mode = selected if selected in {"direct", "repl"} else "repl"
        disable_repl = routing_mode == "direct"

    return V1ParityRoutingDecision(
        role=resolved_role,
        routing_strategy=strategy,
        routing_mode=routing_mode,
        disable_repl=disable_repl,
        clamped_from_role=clamped_from,
        max_escalation_applied=validated_cap,
        routing_result=routing_result,
    )
