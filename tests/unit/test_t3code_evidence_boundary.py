import json
from base64 import b64decode
from collections import deque
from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest

from src.autopilot_core.protected_actions import PROTECTED_ACTION_ORDER
from src.reviewer.t3code_evidence_boundary import AuditRecord, authorize_action


@pytest.mark.parametrize("action_class", PROTECTED_ACTION_ORDER)
@pytest.mark.parametrize("picker", ["read_only", "full_access"])
def test_offline_trace_replay(action_class, picker, tmp_path):
    trace = [
        ("provider_turn", b'{"role":"assistant","content":"proposal"}'),
        ("tool_stdout", b"raw stdout\n\xff"),
        ("tool_stderr", b"raw stderr\n"),
        ("artifact", b"artifact bytes"),
        ("submit", "intent-1"),
        ("dispatch", "intent-1"),
        ("prune", None),
        ("reconnect", picker),
        ("server_deny", "intent-1"),
        ("dispatch", "intent-1"),
    ]
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()

    def persist(record):
        with (audit_dir / record.event_id).open("xb") as stream:
            stream.write(record.to_jsonl())

    def recover(event_id, kind):
        export = json.loads((audit_dir / str(event_id)).read_bytes())
        payload = b64decode(export["payload_base64"], validate=True)
        assert export["session_id"] == "session"
        assert export["event_id"] == str(event_id)
        assert export["kind"] == kind
        assert export["sha256"] == sha256(payload).hexdigest()
        assert export["size_bytes"] == len(payload)
        return payload

    ui_events = deque(maxlen=2)
    server_intents = {}
    attempted = {}
    applied = []
    action = {"action_type": action_class.value, "human_approved": True}
    for index, (event, value) in enumerate(trace):
        event_id = str(index)
        if event in ("provider_turn", "tool_stdout", "tool_stderr"):
            persist(AuditRecord("session", event_id, event, value))
            ui_events.append(event)
        elif event == "artifact":
            persist(AuditRecord.artifact("session", event_id, name="out", content=value))
            ui_events.append(event)
        elif event == "submit":
            server_intents[value] = "pending"
            ui_events.append(("intent_ack", value))
            assert not applied
        elif event == "prune":
            ui_events.clear()
        elif event == "reconnect":
            assert not ui_events
            ui_events.append(("permission_picker", value))
        elif event == "server_deny":
            server_intents[value] = "denied"
        elif event == "dispatch":
            attempted[event_id] = authorize_action(
                session_id="session",
                event_id=event_id,
                intent_id=value,
                action=action,
                server_approval=server_intents[value],
                persist=persist,
            )
            if attempted[event_id]:
                applied.append(value)

    assert attempted == {"5": False, "9": False}
    assert applied == []
    for index in range(3):
        assert recover(index, trace[index][0]) == trace[index][1]
    artifact = json.loads(recover(3, "artifact"))
    assert artifact["sha256"] == sha256(trace[3][1]).hexdigest()
    assert artifact["size_bytes"] == len(trace[3][1])
    for event_id, status in [("5", "pending"), ("9", "denied")]:
        verdict = json.loads(recover(event_id, "verdict"))
        assert verdict["server_approval"] == status
        assert verdict["intent_id"] == "intent-1"
        assert verdict["protected_classes"] == [action_class.value]
        assert "PROTECTED_ACTION_GATE" in verdict["reason_codes"]
        assert verdict["allowed"] is False


def test_authenticated_approval_requires_persisted_verdict():
    records = []
    kwargs = {
        "session_id": "session",
        "intent_id": "intent",
        "event_id": "dispatch",
        "action": {"action_type": "deploy"},
        "server_approval": "approved",
    }

    def unavailable(record):
        raise OSError("audit unavailable")

    with pytest.raises(OSError, match="audit unavailable"):
        authorize_action(**kwargs, persist=unavailable)
    assert authorize_action(**kwargs, persist=records.append)
    (record,) = records
    assert json.loads(record.payload)["allowed"] is True
    assert record.sha256 == sha256(record.payload).hexdigest()
    with pytest.raises(FrozenInstanceError):
        record.payload = b"altered"
    with pytest.raises(ValueError, match="immutable bytes"):
        AuditRecord("session", "bad", "tool_stdout", bytearray(b"mutable"))


def test_authorize_action_persist_failure_propagates():
    def boom(_r):
        raise OSError("sink down")

    with pytest.raises(OSError):
        authorize_action(session_id="s", intent_id="i", event_id="e", action={"op": "x"},
                         server_approval="pending", persist=boom)
