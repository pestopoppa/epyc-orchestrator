"""Standalone UFH feedback and drawer router."""

from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.api.a2ui_preference_capture import A2UIFrame, A2UIValidationError
from src.api.multimodal_drawer import DrawerTenant, DrawerUnavailableError, MultimodalDrawer, default_drawer
from src.api.ufh_feedback_bridge import (
    Actor,
    Signal,
    UfhFeedbackBridge,
    drain_staged_to_skillbank,
)

router = APIRouter(prefix="/v1/ufh", tags=["UFH"])


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal: Signal
    turn_id: str = Field(min_length=1)
    role_path: str = Field(default="unknown", min_length=1)
    actor: Actor = "human"
    session_id: str = ""
    revised_text: str | None = None
    effort_from: str | None = None
    effort_to: str | None = None


class DrawerInvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant: DrawerTenant
    payload: dict[str, Any] = Field(default_factory=dict)
    shape: str | None = Field(default=None, min_length=1, max_length=128)


async def get_feedback_bridge(request: Request) -> UfhFeedbackBridge:
    bridge = getattr(request.app.state, "ufh_feedback_bridge", None)
    if bridge is None:
        bridge = request.app.state.ufh_feedback_bridge = UfhFeedbackBridge()
    return bridge


async def get_drawer(request: Request) -> MultimodalDrawer:
    drawer = getattr(request.app.state, "ufh_multimodal_drawer", None)
    if drawer is None:
        drawer = request.app.state.ufh_multimodal_drawer = default_drawer()
    return drawer


FeedbackBridge = Annotated[UfhFeedbackBridge, Depends(get_feedback_bridge)]
Drawer = Annotated[MultimodalDrawer, Depends(get_drawer)]


@router.post("/feedback")
def capture_feedback(body: FeedbackRequest, bridge: FeedbackBridge) -> dict[str, Any]:
    try:
        event = bridge.capture(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {"event_index": event.index, "chain_hash": event.chain_hash}


@router.get("/feedback/verify")
def verify_feedback(bridge: FeedbackBridge) -> dict[str, Any]:
    return bridge.verification_report()


@router.post("/feedback/stage-skillbank")
def stage_skillbank(bridge: FeedbackBridge) -> dict[str, Any]:
    try:
        return asdict(bridge.stage_skillbank_contrastive())
    except ValueError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


class DrainSkillbankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drift_result: dict[str, Any] | None = None


@router.post("/feedback/drain-skillbank")
def drain_skillbank(
    body: DrainSkillbankRequest, bridge: FeedbackBridge, request: Request
) -> dict[str, Any]:
    skillbank = getattr(request.app.state, "ufh_skillbank", None)
    return drain_staged_to_skillbank(bridge, skillbank, body.drift_result)


@router.get("/drawer/status")
async def drawer_status(drawer: Drawer) -> dict[str, Any]:
    return drawer.status()


@router.post("/drawer/invoke")
async def invoke_drawer(body: DrawerInvokeRequest, drawer: Drawer) -> dict[str, Any]:
    try:
        result = await drawer.invoke(body.tenant, body.payload, shape=body.shape)
    except DrawerUnavailableError as exc:
        raise HTTPException(503, detail=exc.detail) from exc
    except A2UIValidationError as exc:
        raise HTTPException(502, detail={"reason": "invalid_image_output"}) from exc
    if isinstance(result, A2UIFrame):
        return {"frame": asdict(result)}
    return {"result": result}


@router.post("/drawer/evict")
async def evict_drawer(drawer: Drawer) -> dict[str, bool]:
    try:
        return asdict(await drawer.evict_active_tenant())
    except DrawerUnavailableError as exc:
        raise HTTPException(503, detail=exc.detail) from exc
