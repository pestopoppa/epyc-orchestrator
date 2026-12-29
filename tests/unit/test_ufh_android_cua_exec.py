"""Guarded Android CUA dispatch, confirmation, and screenshot eligibility."""

import pytest
from fastapi.testclient import TestClient

from src.cua.android_cua_planner import (
    AndroidAxNode,
    AndroidAxSnapshot,
    AndroidCuaConfirmationService,
    AndroidCuaConfirmRequest,
    AndroidCuaPlanRequest,
    AndroidCuaScreenshotFallbackRequest,
    StaleScreenGenerationError,
    compute_screen_generation_hash,
    evaluate_screenshot_fallback,
    plan_android_cua_action,
    verify_screen_generation,
)

PACKAGE = "org.example.notes"
BASE = "/v1/cua/android"


def _snapshot(*nodes, package=PACKAGE, secure=False):
    snapshot = AndroidAxSnapshot(
        package_name=package, window_id=4, seq=8, flag_secure=secure, nodes=nodes
    )
    return snapshot, compute_screen_generation_hash(package, 4, nodes, 8)


def _node(text="", **fields):
    return AndroidAxNode(node_id="button", bounds=(10, 20, 50, 60), text=text, **fields)


def _plan(utterance="go back", *nodes, allowlist=(PACKAGE,), dry_run=False, **surface):
    snapshot, generation = _snapshot(*nodes, **surface)
    return AndroidCuaPlanRequest(
        snapshot=snapshot,
        screen_generation=generation,
        utterance=utterance,
        dry_run=dry_run,
        execution_mode="guarded_exec",
        allowlisted_packages=list(allowlist),
    )


def _confirm(plan, **updates):
    return AndroidCuaConfirmRequest(
        **{
            "proposal_id": plan.confirmation_proposal_id,
            "nonce": plan.confirmation_nonce,
            "signature": plan.confirmation_signature,
            "current_generation": plan.screen_generation,
            "approved": True,
            **updates,
        }
    )


@pytest.mark.parametrize(
    ("utterance", "kind"),
    [
        ("tap Details", "tap"),
        ("swipe up", "swipe"),
        ("go back", "back"),
        ("go home", "home"),
        ("open recents", "recents"),
        ("open org.example.notes", "open_app"),
    ],
)
def test_safe_allowlisted_action_executes(utterance, kind):
    req = _plan(utterance, _node("Details", clickable=True, scrollable=True))
    result = plan_android_cua_action(req)
    assert result.ok and result.execute and result.live_dispatch_allowed
    assert result.allowlist_checked and not result.requires_confirmation
    assert result.action["kind"] == kind


@pytest.mark.parametrize(
    ("utterance", "allowlist", "rejected_package"),
    [
        ("go back", (), PACKAGE),
        ("go back", ("org.example.other",), PACKAGE),
        ("open org.example.other", (PACKAGE,), "org.example.other"),
    ],
)
def test_allowlist_fails_closed(utterance, allowlist, rejected_package):
    result = plan_android_cua_action(_plan(utterance, allowlist=allowlist))
    assert result.blocked and result.allowlist_checked and not result.ok and not result.execute
    assert result.reason == f"package_not_allowlisted:{rejected_package}"


def test_guarded_mode_still_defaults_to_read_only():
    req = _plan("tap Send", _node("Send", clickable=True), dry_run=True)
    req = AndroidCuaPlanRequest.model_validate(req.model_dump(exclude={"dry_run"}))
    result = plan_android_cua_action(req)
    assert result.ok and result.dry_run
    assert not result.execute and not result.requires_confirmation and not result.allowlist_checked


@pytest.mark.parametrize(
    ("utterance", "surface", "reason"),
    [
        ("go back", {"secure": True}, "flag_secure"),
        ("go back", {"package": "com.android.settings"}, "settings_or_security"),
        ("tap CAPTCHA", {}, "captcha_or_anti_bot"),
    ],
)
def test_sensitive_surfaces_block_before_allowlist(utterance, surface, reason):
    result = plan_android_cua_action(_plan(utterance, allowlist=(), **surface))
    assert result.blocked and result.reason == reason
    assert not result.ok and not result.execute and not result.allowlist_checked


@pytest.fixture
def client():
    from src.api import app

    return TestClient(app)


def _post(client, endpoint, request):
    response = client.post(f"{BASE}/{endpoint}", json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(
    ("field", "value"),
    [("package_name", "org.example.other"), ("window_id", 5), ("tree_sha256", "0" * 64)],
)
def test_generation_drift_in_guard_planner_and_confirm_route(client, field, value):
    req = _plan("tap Send", _node("Send", clickable=True))
    stale = req.screen_generation.model_copy(update={field: value})
    with pytest.raises(StaleScreenGenerationError):
        verify_screen_generation(req.screen_generation, stale)
    blocked = plan_android_cua_action(req.model_copy(update={"screen_generation": stale}))
    assert blocked.blocked and not blocked.execute and blocked.reason == "stale_screen_generation"

    planned = plan_android_cua_action(req)
    confirm = _confirm(planned, current_generation=stale)
    result = _post(client, "confirm", confirm)
    assert result["blocked"] and not result["ok"] and not result["execute"]
    assert result["reason"] == "stale_screen_generation"
    assert _post(client, "confirm", _confirm(planned))["reason"] == "invalid_or_replayed_nonce"


@pytest.mark.parametrize(
    "label",
    [
        "Send",
        "Delete",
        "Call",
        "Pay",
        "Submit",
        "Install",
        "Remove",
        "Purchase",
        "Transfer",
        "Uninstall",
        "Erase",
        "Reset",
    ],
)
@pytest.mark.parametrize("gesture", ["tap", "long press"])
def test_mutating_labels_stage_signed_confirmation(label, gesture):
    result = plan_android_cua_action(_plan(f"{gesture} {label}", _node(label, clickable=True)))
    assert result.ok and result.requires_confirmation and not result.execute
    assert not result.live_dispatch_allowed
    assert result.confirmation_proposal_id and result.confirmation_nonce
    assert len(result.confirmation_signature) == 64
    assert result.confirmation_expires_at and label in result.confirmation_summary


@pytest.mark.parametrize("label_field", ["content_description", "resource_id"])
def test_mutation_detected_in_accessibility_metadata(label_field):
    node = _node("Details", clickable=True, **{label_field: "send_message"})
    result = plan_android_cua_action(_plan("tap Details", node))
    assert result.requires_confirmation and not result.execute


def test_bare_pay_does_not_override_finance_denylist():
    pay = _node("Pay", clickable=True)
    bank_label = AndroidAxNode(node_id="title", bounds=(0, 0, 10, 10), text="Banking")
    for req in (_plan("tap Pay", pay, bank_label), _plan("go back", pay)):
        result = plan_android_cua_action(req)
        assert result.blocked and result.reason == "banking_wallet_or_payment"


@pytest.mark.parametrize("channel", ["button", "voice"])
def test_set_text_approval_and_single_use_via_routes(client, channel):
    from src.cua.android_cua_planner import AndroidCuaPlanResponse

    req = _plan("type hello into Message", _node("Message", editable=True))
    plan = AndroidCuaPlanResponse.model_validate(_post(client, "plan", req))
    assert plan.requires_confirmation and not plan.execute
    confirm = _confirm(plan, approval_channel=channel)
    result = _post(client, "confirm", confirm)
    assert result["ok"] and result["approved"] and result["execute"]
    assert result["action"] == plan.action
    replay = _post(client, "confirm", confirm)
    assert replay["blocked"] and not replay["execute"]
    assert replay["reason"] == "invalid_or_replayed_nonce"


@pytest.mark.parametrize("signature", ["0" * 64, "é"])
def test_tampered_signature_cannot_consume_proposal(signature):
    service = AndroidCuaConfirmationService()
    plan = plan_android_cua_action(
        _plan("tap Send", _node("Send", clickable=True)), confirmation_service=service
    )
    denied = service.confirm_android_cua_action(_confirm(plan, signature=signature))
    assert denied.blocked and not denied.execute and denied.reason == "invalid_or_replayed_nonce"
    assert service.confirm_android_cua_action(_confirm(plan)).execute


@pytest.mark.parametrize(
    ("updates", "reason", "ok"),
    [
        ({"approved": False}, "user_rejected", True),
        ({"emergency_stopped": True, "signature": "invalid"}, "emergency_stop_active", False),
    ],
)
def test_rejection_and_emergency_stop_cancel_proposal(client, updates, reason, ok):
    plan = plan_android_cua_action(_plan("tap Send", _node("Send", clickable=True)))
    result = _post(client, "confirm", _confirm(plan, **updates))
    assert result["ok"] is ok and result["reason"] == reason
    assert not result["execute"] and not result["approved"] and result["action"] is None
    assert result["blocked"] is not ok
    assert _post(client, "confirm", _confirm(plan))["reason"] == "invalid_or_replayed_nonce"


def test_expired_confirmation():
    now = 100.0
    service = AndroidCuaConfirmationService(clock=lambda: now)
    plan = plan_android_cua_action(
        _plan("tap Send", _node("Send", clickable=True)), confirmation_service=service
    )
    now = plan.confirmation_expires_at + 1
    result = service.confirm_android_cua_action(_confirm(plan))
    assert result.blocked and not result.execute and result.reason == "invalid_or_replayed_nonce"


@pytest.mark.parametrize(
    ("opt_in", "secure", "package", "node", "reason"),
    [
        (False, True, PACKAGE, None, "screenshot_fallback_not_opted_in"),
        (True, True, PACKAGE, None, "denylisted_or_flag_secure"),
        (True, False, "com.android.settings", None, "denylisted_or_flag_secure"),
        (True, False, PACKAGE, _node("Details", clickable=True), "ax_labels_present"),
        (True, False, PACKAGE, _node("Details", focusable=True), "ax_labels_present"),
        (
            True,
            False,
            PACKAGE,
            _node(editable=True, content_description="Details"),
            "ax_labels_present",
        ),
    ],
)
def test_screenshot_fallback_refusals(opt_in, secure, package, node, reason):
    snapshot, generation = _snapshot(*([node] if node else []), package=package, secure=secure)
    result = evaluate_screenshot_fallback(
        AndroidCuaScreenshotFallbackRequest(
            snapshot=snapshot,
            screen_generation=generation,
            opt_in_enabled=opt_in,
            width=1000,
            height=800,
        )
    )
    assert not result.ok and not result.accepted and result.reason == reason


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1440, 1080, (720, 540)),
        (1080, 1440, (540, 720)),
        (320, 640, (320, 640)),
        (1, 2000, (1, 720)),
    ],
)
def test_screenshot_fallback_route_accepts_and_caps_dimensions(client, width, height, expected):
    snapshot, generation = _snapshot(_node(clickable=True))
    req = AndroidCuaScreenshotFallbackRequest(
        snapshot=snapshot,
        screen_generation=generation,
        opt_in_enabled=True,
        width=width,
        height=height,
    )
    result = _post(client, "screenshot-fallback", req)
    assert result["ok"] and result["accepted"]
    assert (result["width"], result["height"]) == expected
    stale = generation.model_copy(update={"tree_sha256": "0" * 64})
    refused = _post(
        client, "screenshot-fallback", req.model_copy(update={"screen_generation": stale})
    )
    assert not refused["accepted"] and refused["reason"] == "stale_screen_generation"
