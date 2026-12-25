import dataclasses

import pytest

from src.api.a2ui_preference_capture import (
    A2UI_ALLOWED_COMPONENTS,
    A2UIFrame,
    A2UIValidationError,
    ActionNonceAuthority,
    NonceError,
    PreferenceCaptureLog,
    PreferenceRejected,
    format_a2ui_sse_event,
    validate_a2ui_frame,
)


@pytest.mark.parametrize("comp", sorted(A2UI_ALLOWED_COMPONENTS))
def test_allowed_components(comp):
    f = validate_a2ui_frame({"component": comp, "component_id": "c1", "props": {"t": "hi"}})
    assert f.component == comp


def test_unknown_component_rejected():
    with pytest.raises(A2UIValidationError):
        validate_a2ui_frame({"component": "iframe", "component_id": "c"})


@pytest.mark.parametrize(
    "bad",
    ["<script>x</script>", "javascript:alert(1)", "<img onerror=x>", "<iframe src=a>", "<svg/onload=1>", "a onload=b"],
)
def test_xss_rejected_nested(bad):
    with pytest.raises(A2UIValidationError):
        validate_a2ui_frame({"component": "card", "component_id": "c", "props": {"a": [{"b": bad}]}})
    with pytest.raises(A2UIValidationError):
        validate_a2ui_frame(
            {"component": "card", "component_id": "c",
             "children": [{"component": "markdown_text", "props": {"t": bad}}]}
        )


def test_nested_child_unknown_component():
    with pytest.raises(A2UIValidationError):
        validate_a2ui_frame(
            {"component": "card", "component_id": "c", "children": [{"component": "script"}]}
        )


def test_sse_format():
    s = format_a2ui_sse_event(A2UIFrame("card", "c1", {"t": "x"}))
    assert s.startswith("event: a2ui\ndata: ") and s.endswith("\n\n")
    with pytest.raises(A2UIValidationError):
        format_a2ui_sse_event({"component": "bogus", "component_id": "c"})


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def _auth():
    c = Clock()
    return ActionNonceAuthority(b"k" * 32, clock=c), c


def test_nonce_valid_single_use_and_replay():
    a, _ = _auth()
    cb = a.issue("s", "act", "c1")
    a.verify_and_consume(cb, "s", "act", "c1")
    with pytest.raises(NonceError, match="replay"):
        a.verify_and_consume(cb, "s", "act", "c1")


def test_nonce_tamper_expiry_mismatch():
    a, c = _auth()
    cb = a.issue("s", "act", "c1", ttl_s=10)
    forged = dataclasses.replace(cb, session_id="evil")
    with pytest.raises(NonceError, match="signature"):
        a.verify_and_consume(forged, "evil", "act")
    with pytest.raises(NonceError, match="signature"):
        a.verify_and_consume(dataclasses.replace(cb, signature="0" * 64), "s", "act")
    with pytest.raises(NonceError, match="binding"):
        a.verify_and_consume(cb, "other", "act")
    with pytest.raises(NonceError, match="binding"):
        a.verify_and_consume(cb, "s", "other")
    c.t += 11
    with pytest.raises(NonceError, match="expired"):
        a.verify_and_consume(cb, "s", "act")


def _log():
    log = PreferenceCaptureLog()
    for i, d in enumerate(["accept", "reject", "revise"]):
        log.append("p1", f"r{i}", d, "human", "s", timestamp=float(i))
    return log


def test_log_chain_ok():
    log = _log()
    assert [e.decision for e in log.events] == ["accept", "reject", "revise"]
    assert log.verify_chain()


def test_log_tamper_detected():
    log = _log()
    log._events[1] = dataclasses.replace(log._events[1], decision="accept")
    assert not log.verify_chain()


def test_system_actor_partitioned():
    log = _log()
    with pytest.raises(PreferenceRejected):
        log.append("p2", "r", "accept", "system", "s")
    assert len(log.events) == 3 and len(log.rejected_system_events) == 1
    with pytest.raises(PreferenceRejected):
        log.append("p2", "r", "escalate", "human", "s")
    assert log.verify_chain()
