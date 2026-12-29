"""Android CUA planning endpoint."""

from fastapi import APIRouter

from src.cua.android_cua_planner import (
    AndroidCuaPlanRequest,
    AndroidCuaPlanResponse,
    plan_android_cua_action,
)

router = APIRouter(prefix="/cua/android")


@router.post("/plan")
def plan_android(req: AndroidCuaPlanRequest) -> AndroidCuaPlanResponse:
    return plan_android_cua_action(req)
