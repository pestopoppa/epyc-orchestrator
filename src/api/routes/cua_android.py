"""Android CUA planning, confirmation, and screenshot eligibility endpoints."""

from fastapi import APIRouter

from src.cua.android_cua_planner import (
    AndroidCuaConfirmRequest,
    AndroidCuaConfirmResponse,
    AndroidCuaPlanRequest,
    AndroidCuaPlanResponse,
    AndroidCuaScreenshotFallbackRequest,
    AndroidCuaScreenshotFallbackResponse,
    android_cua_confirmation_service,
    evaluate_screenshot_fallback,
    plan_android_cua_action,
)

router = APIRouter(prefix="/cua/android")


@router.post("/plan")
def plan_android(req: AndroidCuaPlanRequest) -> AndroidCuaPlanResponse:
    return plan_android_cua_action(req)


@router.post("/confirm")
def confirm_android(req: AndroidCuaConfirmRequest) -> AndroidCuaConfirmResponse:
    return android_cua_confirmation_service.confirm_android_cua_action(req)


@router.post("/screenshot-fallback")
def screenshot_fallback(
    req: AndroidCuaScreenshotFallbackRequest,
) -> AndroidCuaScreenshotFallbackResponse:
    return evaluate_screenshot_fallback(req)
