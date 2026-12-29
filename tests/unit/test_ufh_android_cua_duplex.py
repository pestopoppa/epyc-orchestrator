"""Replay the server-side Android duplex loop and its HTTP transport."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from src.cua import android_cua_duplex as duplex
from src.cua.android_cua_duplex import (
    AndroidCuaDuplexController,
    AndroidCuaDuplexDeltaRequest,
    AndroidCuaDuplexInterruptRequest,
    AndroidCuaDuplexSessionRequest,
    CuaEvent,
    is_lan_or_tailscale_host,
)
from src.cua.android_cua_planner import (
    AndroidAxNode,
    AndroidAxSnapshot,
    AndroidCuaConfirmRequest,
    android_cua_confirmation_service,
    compute_screen_generation_hash,
)

PACKAGE = "org.example.notes"
BASE = "/v1/cua/android/duplex"


def open_session(controller, **updates):
    result = controller.open_session(
        AndroidCuaDuplexSessionRequest.model_validate(
            {"opt_in_enabled": True, "allowlisted_packages": [PACKAGE], **updates}
        )
    )
    assert result.ok
    return result.session_id


def delta(
    session_id,
    *,
    req_id="action",
    package=PACKAGE,
    secure=False,
    label="Details",
    class_name="android.widget.Button",
    **updates,
):
    node = AndroidAxNode(
        node_id="button",
        bounds=(10, 20, 50, 60),
        text=label,
        clickable=True,
        class_name=class_name,
    )
    snapshot = AndroidAxSnapshot(
        package_name=package, window_id=4, seq=8, flag_secure=secure, nodes=(node,)
    )
    return AndroidCuaDuplexDeltaRequest(
        session_id=session_id,
        req_id=req_id,
        snapshot=snapshot,
        screen_generation=compute_screen_generation_hash(package, 4, (node,), 8),
        **{"utterance": "tap Details", **updates},
    )


def interrupt(controller, session_id, mode="barge_in", req_id="stop", transcript="Wait, stop!"):
    return controller.interrupt(
        AndroidCuaDuplexInterruptRequest(
            session_id=session_id,
            req_id=req_id,
            mode=mode,
            transcript=transcript,
        )
    )


def confirmation(plan):
    return AndroidCuaConfirmRequest(
        proposal_id=plan.confirmation_proposal_id,
        nonce=plan.confirmation_nonce,
        signature=plan.confirmation_signature,
        current_generation=plan.screen_generation,
        approved=True,
        approval_channel="voice",
    )


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("localhost", True),
        ("127.0.0.1", True),
        ("127.8.9.10", True),
        ("::1", True),
        ("10.0.0.5", True),
        ("172.31.0.9", True),
        ("192.168.1.5", True),
        ("100.100.1.2", True),
        ("box.ts.net", True),
        ("box.local", True),
        ("8.8.8.8", False),
        ("example.com", False),
        ("0.0.0.0", False),
        ("172.32.0.1", False),
        ("100.128.0.1", False),
        ("box.ts.net.example.com", False),
        ("fd00::1", False),
    ],
)
def test_host_policy(host, allowed):
    assert is_lan_or_tailscale_host(host) is allowed
    req = AndroidCuaDuplexSessionRequest(opt_in_enabled=True, client_host=host)
    assert AndroidCuaDuplexController().open_session(req).ok is allowed
    assert AndroidCuaDuplexController(bind_host=host).open_session(req).ok is allowed


def test_opt_in_is_off_by_default():
    resp = AndroidCuaDuplexController().open_session(AndroidCuaDuplexSessionRequest())
    assert not resp.ok and resp.reason == "duplex_not_opted_in" and resp.session_id is None


def test_incremental_delta_still_ticks_stuck_guard():
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    first = delta(session, utterance=None, changed_only=True)
    unchanged = first.model_copy(update={"prev_tree_sha256": first.screen_generation.tree_sha256})
    assert not controller.process_delta(unchanged).skipped_unchanged
    for _ in range(2):
        result = controller.process_delta(unchanged)
        assert result.skipped_unchanged and not result.execute and result.guard_tick_ms < 20
    (event,) = controller.drain_events(session, after_seq=1)
    assert isinstance(event, CuaEvent) and event.event_type == "screen_unchanged"
    assert event.detail["message"] == "screen unchanged for 3 ticks"
    changed = delta(
        session,
        label="New",
        utterance=None,
        changed_only=True,
        prev_tree_sha256=first.screen_generation.tree_sha256,
    )
    assert not controller.process_delta(changed).skipped_unchanged
    assert controller.drain_events(session, after_seq=event.seq) == []


def test_dialog_halts_a_matching_action():
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    result = controller.process_delta(delta(session, class_name="android.app.AlertDialog"))
    assert not result.execute and result.reason == "dialog_appeared" and result.guard_tick_ms < 20
    event = controller.drain_events(session)[-1]
    assert isinstance(event, CuaEvent) and event.event_type == "dialog_appeared"


def test_barge_in_flushes_and_retires_gesture_and_confirmation():
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    safe = delta(session)
    assert controller.process_delta(safe).execute
    mutation = delta(session, req_id="mutation", label="Send", utterance="tap Send")
    plan = controller.process_delta(mutation).plan
    assert plan.requires_confirmation and not plan.execute
    other = open_session(controller)
    other_plan = controller.process_delta(delta(other, label="Send", utterance="tap Send")).plan
    assert interrupt(controller, session, "turn_queue", transcript="Next page").ok
    response = interrupt(controller, session)
    assert response.cancelled and response.active_touch_released
    assert response.invalidated_confirmations == 1
    assert not controller._sessions[session].pending_queue
    assert controller.drain_events(session)[-1].event_type == "barge_in_cancelled"
    replay = android_cua_confirmation_service.confirm_android_cua_action(confirmation(plan))
    assert replay.reason == "invalid_or_replayed_nonce" and not replay.execute
    assert android_cua_confirmation_service.confirm_android_cua_action(
        confirmation(other_plan)
    ).execute
    before = controller.drain_events(session)
    for req in (safe, mutation, delta(session, req_id="stop", secure=True), safe):
        resp = controller.process_delta(req)
        assert resp.ok and resp.cancelled and not resp.execute and resp.actions == []
        assert resp.reason == "req_id_cancelled"
    assert controller.drain_events(session) == before
    assert controller.process_delta(delta(session, req_id="fresh")).execute


def test_live_steering_cancels_and_turn_queue_preserves_active_request():
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    req = delta(session)
    assert controller.process_delta(req).execute
    response = interrupt(controller, session, "turn_queue", transcript="Next page")
    assert response.ok and not response.cancelled
    assert list(controller._sessions[session].queued_turns) == ["Next page"]
    assert controller.process_delta(req).execute
    result = interrupt(controller, session, "live_steering", transcript="Go home instead")
    assert result.cancelled and result.active_touch_released
    assert controller.process_delta(req).cancelled
    assert not controller._sessions[session].queued_turns
    assert controller._sessions[session].steering_utterance == "Go home instead"
    assert [ev.event_type for ev in controller.drain_events(session)][-3:] == [
        "turn_queued",
        "delta_planned",
        "live_steering_applied",
    ]


def test_barge_in_while_planner_is_running(monkeypatch):
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    entered, resume = Event(), Event()
    planner = duplex.plan_android_cua_action
    staged = []

    def delayed_plan(req):
        entered.set()
        assert resume.wait(5)
        result = planner(req)
        staged.append(result)
        return result

    monkeypatch.setattr(duplex, "plan_android_cua_action", delayed_plan)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            controller.process_delta, delta(session, label="Send", utterance="tap Send")
        )
        try:
            assert entered.wait(5)
            assert interrupt(controller, session).cancelled
        finally:
            resume.set()
        result = future.result(timeout=5)
    assert result.cancelled and not result.execute and result.plan is None
    assert not android_cua_confirmation_service.confirm_android_cua_action(
        confirmation(staged[0])
    ).execute
    assert [ev.event_type for ev in controller.drain_events(session)] == [
        "session_opened",
        "barge_in_cancelled",
    ]


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_steps": 1}, "step_ceiling_hit"),
        ({"idle_timeout_s": 1}, "idle_timeout"),
        ({"idle_timeout_s": 5, "wall_timeout_s": 1}, "wall_timeout"),
    ],
)
def test_session_ceilings(limits, reason):
    now = [0.0]
    controller = AndroidCuaDuplexController(clock=lambda: now[0])
    session = open_session(controller, **limits)
    assert controller.process_delta(delta(session)).execute
    now[0] = 1.0
    resp = controller.process_delta(delta(session, req_id="next"))
    assert not resp.execute and not resp.ok and resp.reason == reason
    event = controller.drain_events(session)[-1]
    assert event.event_type == (reason if reason == "step_ceiling_hit" else "timeout_hit")
    assert event.detail["reason"] == reason


@pytest.mark.parametrize(
    "limits",
    [{"max_steps": 101}, {"idle_timeout_s": 601}, {"wall_timeout_s": 901}, {"stuck_threshold": 0}],
)
def test_invalid_ceilings_are_rejected(limits):
    with pytest.raises(ValueError):
        AndroidCuaDuplexSessionRequest(**limits)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"secure": True}, "flag_secure"),
        ({"package": "com.android.settings"}, "settings_or_security"),
    ],
)
def test_sensitive_surface_before_guards_and_dispatch(updates, reason):
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    result = controller.process_delta(delta(session, class_name="AlertDialog", **updates))
    assert result.blocked and not result.execute and result.reason == reason
    event = controller.drain_events(session)[-1]
    assert event.event_type == "sensitive_surface_blocked" and event.detail["reason"] == reason


def test_all_duplex_routes_and_sse(monkeypatch):
    from src.api import app
    from src.api.routes import cua_android

    monkeypatch.setattr(cua_android, "android_cua_duplex_controller", AndroidCuaDuplexController())
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    assert client.post(f"{BASE}/session", json={}).json()["reason"] == "duplex_not_opted_in"
    public = TestClient(app, base_url="http://localhost", client=("8.8.8.8", 50000))
    assert (
        public.post(
            f"{BASE}/session",
            json={
                "opt_in_enabled": True,
                "client_host": "localhost",
            },
        ).json()["reason"]
        == "duplex_host_not_allowed"
    )
    opened = client.post(
        f"{BASE}/session", json={"opt_in_enabled": True, "allowlisted_packages": [PACKAGE]}
    )
    assert opened.status_code == 200 and opened.json()["ok"]
    session_id = opened.json()["session_id"]
    req = delta(session_id).model_dump(mode="json")
    generation = req.pop("screen_generation")
    generation.pop("composite_hash")
    for key in ("package_name", "window_id", "seq"):
        req["snapshot"].pop(key)
    req["snapshot"].pop("flag_secure")
    req["snapshot"]["generation"] = generation
    result = client.post(f"{BASE}/delta", json=req)
    assert result.status_code == 200 and result.json()["execute"]
    staged = client.post(
        f"{BASE}/delta",
        json=delta(
            session_id,
            req_id="mutation",
            label="Send",
            utterance="tap Send",
        ).model_dump(mode="json"),
    ).json()["plan"]
    assert staged["requires_confirmation"]
    stopped = client.post(
        f"{BASE}/interrupt",
        json={
            "session_id": session_id,
            "req_id": "action",
            "mode": "barge_in",
            "transcript": "Wait, stop!",
        },
    )
    assert stopped.status_code == 200 and stopped.json()["active_touch_released"]
    assert stopped.json()["invalidated_confirmations"] == 1
    assert client.post(f"{BASE}/delta", json=req).json()["cancelled"]
    assert client.post(f"{BASE}/close", json={"session_id": session_id}).json()["ok"]
    response = client.get(f"{BASE}/events/{session_id}?once=true&after_seq=1")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert public.get(f"{BASE}/events/{session_id}?once=true").status_code == 403
    events = [
        CuaEvent.model_validate(json.loads(line[6:]))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [ev.event_type for ev in events] == [
        "delta_planned",
        "delta_planned",
        "barge_in_cancelled",
        "session_closed",
    ]
    assert [ev.seq for ev in events] == [2, 3, 4, 5]
    assert "id: 5\nevent: session_closed\n" in response.text


def test_close_revokes_pending_confirmation_and_is_idempotent():
    controller = AndroidCuaDuplexController()
    session = open_session(controller)
    req = delta(session, label="Send", utterance="tap Send")
    plan = controller.process_delta(req).plan
    assert plan.requires_confirmation
    assert interrupt(controller, session, "turn_queue", transcript="Next page").ok
    assert controller.close_session(session).ok
    assert controller.close_session(session).ok
    assert not controller._sessions[session].queued_turns
    assert not android_cua_confirmation_service.confirm_android_cua_action(
        confirmation(plan)
    ).execute
    assert controller.process_delta(req).reason == "session_closed"
    events = controller.drain_events(session)
    assert [ev.event_type for ev in events].count("session_closed") == 1
    assert events[-1].detail["invalidated_confirmations"] == 1
