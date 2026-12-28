"""Ratified HS-19 boundary for the shell turn gateway and MCP planning door."""

from collections.abc import Mapping

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.api.models.openai import OpenAIChatRequest

LOGICAL_MODEL = "orchestrator"
QUALIFIED_LOGICAL_MODEL = "epyc-orchestrator/orchestrator"
EVAL_HEADER = "x-orchestrator-eval"
ROLE_OVERRIDE_FIELDS = ("x_force_role", "x_force_model", "x_orchestrator_role")

# These names reserve the frozen parts of the harness wire. The x_hs19_ namespace
# is reserved in full so a newer shell cannot silently activate an unknown control.
_FROZEN_FIELDS = frozenset(
    {"x_result_pointer", "x_context_pointer", "x_shared_repl", "x_dispatch", "x_scouts"}
)


class Stage25ResultPointer(BaseModel):
    """Read-only Stage 2.5 result descriptor. Publication and dereference are frozen."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    ref: str = Field(min_length=1, description="Opaque result reference")
    gist: str
    size: int = Field(ge=0, description="Result size in bytes")


async def enforce_v1_contract(
    request: OpenAIChatRequest, http_request: Request, *, allow_eval_pins: bool
) -> OpenAIChatRequest:
    """Validate Front Door B before control packets, routing, or admission."""
    # The OpenAI request model ignores unknown extensions for compatibility.
    # Inspect the original JSON keys to refuse frozen controls only in HS-19 mode.
    body = await http_request.json()
    if isinstance(body, Mapping):
        frozen = sorted(key for key in body if key in _FROZEN_FIELDS or key.startswith("x_hs19_"))
        if frozen:
            raise HTTPException(
                status_code=422,
                detail=f"HS-19b/c/d controls are frozen: {', '.join(frozen)}",
            )

    if request.model not in (LOGICAL_MODEL, QUALIFIED_LOGICAL_MODEL):
        raise HTTPException(status_code=422, detail="HS-19 requires model='orchestrator'")

    overrides = [field for field in ROLE_OVERRIDE_FIELDS if getattr(request, field) is not None]
    if request.x_escalation in {"architect_general", "force_architect_general"}:
        overrides.append("x_escalation")
    if overrides and not (allow_eval_pins and http_request.headers.get(EVAL_HEADER) == "1"):
        raise HTTPException(
            status_code=403,
            detail=f"HS-19 role overrides require operator-enabled eval mode: {', '.join(overrides)}",
        )

    if request.model == QUALIFIED_LOGICAL_MODEL:
        return request.model_copy(update={"model": LOGICAL_MODEL})
    return request


def mcp_planning_error(force_role: str, force_mode: str) -> str | None:
    """Front Door A selects its own role and execution mode."""
    if force_role or force_mode:
        return "Error: HS-19 MCP planning requires automatic role and mode selection."
    return None
