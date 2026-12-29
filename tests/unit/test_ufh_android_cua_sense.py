"""Android RIL, generation binding, and the Phase 1 AX planning route."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from src.cua.android_cua_planner import (
    AndroidCuaPlanRequest,
    compute_screen_generation_hash,
    plan_android_cua_action,
)
from src.tools import flashcua_ril as ril

_NODES = [
    {"node_id": "save", "bounds": [10, 20, 50, 60], "text": "Save", "clickable": True},
    {
        "node_id": 7,
        "bounds": [20, 70, 180, 110],
        "content_description": "Note field",
        "resource_id": "org.example.notes:id/note_input",
        "editable": True,
    },
    {"node_id": "list", "bounds": [0, 0, 200, 400], "scrollable": True},
]


def _payload(utterance="tap Save", **snapshot_overrides):
    snapshot = {
        "package_name": "org.example.notes",
        "window_id": 4,
        "seq": 8,
        "flag_secure": False,
        "nodes": _NODES,
        **snapshot_overrides,
    }
    generation = compute_screen_generation_hash(
        snapshot["package_name"], snapshot["window_id"], snapshot["nodes"], snapshot["seq"]
    )
    return {
        "snapshot": snapshot,
        "screen_generation": generation.model_dump(),
        "utterance": utterance,
    }


@pytest.mark.parametrize(
    ("action", "token"),
    [
        (ril.tap(0, 65535), "[at0,65535]"),
        (ril.long_press(4, 5), "[al4,5,600]"),
        (ril.swipe(1, 2, 3, 4), "[as1,2,3,4,300]"),
        (ril.set_text(7, ""), '[ax7,""]'),
        (ril.set_text("note]", 'a["b"] ☃\n'), r'[ax"note]","a[\"b\"] ☃\n"]'),
        (ril.back(), "[ab]"),
        (ril.home(), "[ah]"),
        (ril.recents(), "[ar]"),
        (ril.open_app("Café Notes"), '[ao"Café Notes"]'),
    ],
)
def test_android_ril_roundtrip(action, token):
    assert ril.encode_android_ril_action(action) == token
    assert ril.decode_android_ril_action(token) == action


@pytest.mark.parametrize(
    "action",
    [
        ril.tap(-1, 2),
        ril.tap(65536, 0),
        ril.tap(True, 0),
        ril.tap(1.0, 0),
        ril.long_press(0, 0, 0),
        ril.swipe(1, 2, 3, 4, 10001),
        ril.swipe(1, 2, 1, 2),
        ril.set_text(-1, ""),
        ril.set_text(2**63, ""),
        ril.set_text("   ", ""),
        ril.set_text(1, "x" * 4097),
        ril.set_text(1, "\ud800"),
        ril.open_app("notes\nnext"),
        ril.open_app("x" * 256),
        {"kind": "back", "x": 0},
        {"kind": "tap", "x": 0},
        {"kind": "wait"},
    ],
)
def test_android_ril_rejects_bad_actions(action):
    with pytest.raises(ril.RilParseError):
        ril.encode_android_ril_action(action)


@pytest.mark.parametrize(
    "token",
    [
        "",
        "[c1,2]",
        "[atz]",
        "[attrue,0]",
        "[at1.5,2]",
        "[at-0,2]",
        "[at1, 2]",
        "[ab0]",
        "[ab][ah]",
        '[ax{"node":1},"hi"]',
        r'[ax1,"\ud800"]',
        '[ao"unclosed]',
        '[ao"' + "x" * 65536 + '"]',
    ],
)
def test_android_ril_rejects_bad_tokens(token):
    with pytest.raises(ril.RilParseError):
        ril.decode_android_ril_action(token)


def test_screen_generation_canonical_hash():
    node = {"node_id": "c", "text": "Café", "bounds": [0, 0, 20, 30]}
    generation = compute_screen_generation_hash("org.example.notes", 4, [node], 8)
    canonical_tree = "c\x1f\x1fCafé\x1f\x1f\x1f0,0,20,30\x1f0\x1f0\x1f0\x1f0\x1f0"
    tree_digest = hashlib.sha256(canonical_tree.encode()).hexdigest()
    canonical_composite = (
        '{"package_name":"org.example.notes","seq":8,'
        f'"tree_sha256":"{tree_digest}","window_id":4}}'
    )
    assert generation.tree_sha256 == tree_digest
    assert generation.composite_hash == hashlib.sha256(canonical_composite.encode()).hexdigest()
    assert generation == compute_screen_generation_hash(
        "org.example.notes", 4, [dict(reversed(list(node.items())), clickable=False)], 8
    )
    assert (
        compute_screen_generation_hash("org.example.notes", 4, _NODES, 8).tree_sha256
        != compute_screen_generation_hash(
            "org.example.notes", 4, list(reversed(_NODES)), 8
        ).tree_sha256
    )


@pytest.mark.parametrize(
    ("location", "key", "changed"),
    [
        ("snapshot", "package_name", "org.example.other"),
        ("snapshot", "window_id", 5),
        ("snapshot", "seq", 9),
        ("snapshot", "nodes", [{**_NODES[0], "bounds": [0, 0, 1, 1]}, *_NODES[1:]]),
        ("screen_generation", "tree_sha256", "0" * 64),
        ("screen_generation", "composite_hash", "0" * 64),
    ],
)
def test_generation_mismatch_blocks_any_plan(location, key, changed):
    payload = _payload("go home")
    payload[location][key] = changed
    req = AndroidCuaPlanRequest.model_validate(payload)
    result = plan_android_cua_action(req)
    assert (result.status, result.blocked_reason) == ("blocked", "screen_generation_mismatch")
    assert result.screen_generation == req.screen_generation
    _assert_no_action(result)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"flag_secure": True}, "flag_secure"),
        ({"package_name": "com.chase.sig.android"}, "banking_wallet_or_payment"),
        ({"package_name": "com.google.android.apps.walletnfcrel"}, "banking_wallet_or_payment"),
        ({"app_label": "Online Banking"}, "banking_wallet_or_payment"),
        ({"package_name": "com.squareup.cash"}, "banking_wallet_or_payment"),
        ({"nodes": [{**_NODES[0], "text": "Payment details"}]}, "banking_wallet_or_payment"),
        ({"package_name": "com.x8bit.bitwarden"}, "password_manager"),
        ({"app_label": "Password Vault"}, "password_manager"),
        ({"package_name": "com.callpod.android_apps.keeper"}, "password_manager"),
        ({"package_name": "com.android.settings.intelligence"}, "settings_or_security"),
        ({"package_name": "app.grapheneos.security"}, "settings_or_security"),
        ({"app_label": "GrapheneOS Settings"}, "settings_or_security"),
        ({"app_label": "2FA"}, "authentication_or_lock_screen"),
        ({"package_name": "com.beemdevelopment.aegis"}, "authentication_or_lock_screen"),
        (
            {"nodes": [{**_NODES[0], "resource_id": "org.example.notes:id/otp_field"}]},
            "authentication_or_lock_screen",
        ),
        ({"app_label": "Authenticator"}, "authentication_or_lock_screen"),
        ({"app_label": "LockScreen"}, "authentication_or_lock_screen"),
        ({"nodes": [{**_NODES[1], "password": True}]}, "authentication_or_lock_screen"),
        (
            {"nodes": [{**_NODES[0], "content_description": "Verify you're human"}]},
            "captcha_or_anti_bot",
        ),
        ({"nodes": [{**_NODES[0], "resource_id": "cf-challenge"}]}, "captcha_or_anti_bot"),
        ({"nodes": [{**_NODES[0], "text": "CAP\u200bTCHA"}]}, "captcha_or_anti_bot"),
        ({"nodes": [{**_NODES[0], "class_name": "CaptchaView"}]}, "captcha_or_anti_bot"),
        ({"app_label": "reCAPTCHA"}, "captcha_or_anti_bot"),
    ],
)
def test_denied_surfaces_block_every_action(overrides, reason):
    req = AndroidCuaPlanRequest.model_validate(_payload("go back", **overrides))
    result = plan_android_cua_action(req)
    assert (result.status, result.blocked_reason) == ("blocked", reason)
    _assert_no_action(result)


@pytest.mark.parametrize(
    "target", ["com.android.settings", "Google Wallet", "Bitwarden", "CAPTCHA"]
)
def test_open_app_denies_sensitive_destination(target):
    result = plan_android_cua_action(
        AndroidCuaPlanRequest.model_validate(_payload(f"open {target}"))
    )
    assert result.status == "blocked"
    _assert_no_action(result)


def test_captcha_intent_is_refused_on_an_ordinary_snapshot():
    req = AndroidCuaPlanRequest.model_validate(_payload("solve the CAPTCHA"))
    result = plan_android_cua_action(req)
    assert (result.status, result.blocked_reason) == ("blocked", "captcha_or_anti_bot")
    _assert_no_action(result)


@dataclass(frozen=True)
class _Match:
    action: dict
    node_id: int | str | None = None
    target: dict | None = None


_SAVE_BOUNDS = {"x": 30, "y": 40, "bbox": (10, 20, 50, 60)}
_NOTE_BOUNDS = {"x": 100, "y": 90, "bbox": (20, 70, 180, 110)}
_LIST_BOUNDS = {"x": 100, "y": 200, "bbox": (0, 0, 200, 400)}


@pytest.mark.parametrize(
    ("utterance", "match"),
    [
        ("tap Save", _Match(ril.tap(30, 40), "save", _SAVE_BOUNDS)),
        ("CLICK  save  ", _Match(ril.tap(30, 40), "save", _SAVE_BOUNDS)),
        ("long press Save", _Match(ril.long_press(30, 40), "save", _SAVE_BOUNDS)),
        ("swipe up", _Match(ril.swipe(100, 300, 100, 99), "list", _LIST_BOUNDS)),
        ("swipe down", _Match(ril.swipe(100, 99, 100, 300), "list", _LIST_BOUNDS)),
        ("swipe left", _Match(ril.swipe(150, 200, 49, 200), "list", _LIST_BOUNDS)),
        ("swipe right", _Match(ril.swipe(49, 200, 150, 200), "list", _LIST_BOUNDS)),
        ("type  MiXed  into Note field", _Match(ril.set_text(7, " MiXed "), 7, _NOTE_BOUNDS)),
        ("type a into b into note_input", _Match(ril.set_text(7, "a into b"), 7, _NOTE_BOUNDS)),
        ("go back", _Match(ril.back())),
        ("go home", _Match(ril.home())),
        ("open recents", _Match(ril.recents())),
        ("open org.example.camera", _Match(ril.open_app("org.example.camera"))),
        ("open Photo Gallery", _Match(ril.open_app("Photo Gallery"))),
    ],
)
def test_skyfall_fast_path(utterance, match):
    req = AndroidCuaPlanRequest.model_validate(_payload(utterance))
    result = plan_android_cua_action(req)
    assert result.status == "planned"
    assert result.fast_path is True
    assert result.blocked_reason is None
    assert result.screen_generation == req.screen_generation
    assert result.action == ril.decode_android_ril_action(result.ril_token) == match.action
    assert result.matched_node_id == match.node_id
    target = result.target_bounds.model_dump() if result.target_bounds else None
    assert target == match.target
    _assert_dry_run(result.model_dump())


@pytest.mark.parametrize(
    ("utterance", "nodes"),
    [
        ("tap Missing", _NODES),
        ("tap Note field", _NODES),
        ("type test into Save", _NODES),
        ("tap     ", _NODES),
        ("swipe up", _NODES[:2]),
        ("tap Save", [{**_NODES[0], "bounds": [0, 0, 0, 0]}]),
        ("tap Save", [{**_NODES[0], "bounds": [-50, 0, -10, 40]}]),
        ("tap Save", [*_NODES, {**_NODES[0], "node_id": "other"}]),
        ("swipe up", [*_NODES, {**_NODES[2], "node_id": "other"}]),
        ("find the save button", _NODES),
    ],
)
def test_unmatched_or_ambiguous_intent_has_no_action(utterance, nodes):
    req = AndroidCuaPlanRequest.model_validate(_payload(utterance, nodes=nodes))
    result = plan_android_cua_action(req)
    assert result.status == "no_match"
    _assert_no_action(result)


def _assert_dry_run(body):
    assert body["dry_run"] is True
    assert body["execute"] is False
    assert body["live_dispatch_allowed"] is False


def _assert_no_action(result):
    _assert_dry_run(result.model_dump())
    assert result.fast_path is False
    assert (
        result.action is result.ril_token is result.matched_node_id is result.target_bounds is None
    )


@pytest.fixture
def client():
    from src.api import app

    return TestClient(app)


@pytest.mark.parametrize(
    ("utterance", "secure", "status"),
    [
        ("tap Save", False, "planned"),
        ("tap Save", True, "blocked"),
        ("tap Missing", False, "no_match"),
    ],
)
def test_android_plan_endpoint(client, utterance, secure, status):
    payload = _payload(utterance, flag_secure=secure)
    payload["intent"] = payload.pop("utterance")
    response = client.post("/v1/cua/android/plan", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == status
    assert body["screen_generation"] == payload["screen_generation"]
    _assert_dry_run(body)
    if status == "planned":
        assert body["target_bounds"] == {"x": 30, "y": 40, "bbox": [10, 20, 50, 60]}
        assert body["action"] == ril.decode_android_ril_action(body["ril_token"])
    else:
        assert body["ril_token"] is None
        assert body["blocked_reason"] == ("flag_secure" if secure else None)


def test_android_plan_rejects_dispatch_controls_and_missing_secure_flag(client):
    payload = _payload()
    response = client.post("/v1/cua/android/plan", json={**payload, "execute": True})
    assert response.status_code == 422
    del payload["snapshot"]["flag_secure"]
    response = client.post("/v1/cua/android/plan", json=payload)
    assert response.status_code == 422


def test_android_plan_accepts_device_snapshot_and_checks_its_tree_digest(client):
    node = {**_NODES[0], "node_id": "0.1", "class_name": "android.widget.Button", "focused": True}
    canonical_node = (
        "0.1\x1fandroid.widget.Button\x1fSave\x1f\x1f\x1f10,20,50,60\x1f1\x1f0\x1f0\x1f1\x1f0"
    )
    tree_digest = hashlib.sha256(canonical_node.encode()).hexdigest()
    payload = {
        "intent": "tap Save",
        "dry_run": True,
        "snapshot": {
            "generation": {
                "package": "org.example.notes",
                "window_id": 4,
                "seq": 8,
                "tree_sha256": tree_digest,
            },
            "nodes": [node],
        },
    }
    response = client.post("/v1/cua/android/plan", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "planned"
    assert body["matched_node_id"] == "0.1"
    assert body["screen_generation"]["tree_sha256"] == tree_digest
    _assert_dry_run(body)

    node["focused"] = False
    response = client.post("/v1/cua/android/plan", json=payload)
    assert response.status_code == 200
    assert response.json()["blocked_reason"] == "screen_generation_mismatch"
