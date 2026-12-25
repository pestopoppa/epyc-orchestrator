"""A2UI declarative frames, host-signed action nonces, human preference log.

Standalone (no live-behavior changes). Fail-closed throughout.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

A2UI_ALLOWED_COMPONENTS = frozenset(
    {
        "card",
        "table",
        "diff_view",
        "status_badge",
        "action_button",
        "markdown_text",
        "metric_row",
        "form_select",
    }
)

_FORBIDDEN = re.compile(
    r"<\s*/?\s*(script|iframe|svg|object|embed|style|img|link|meta|body|html)\b"
    r"|javascript\s*:|data\s*:\s*text/html|vbscript\s*:"
    r"|\bon[a-z]+\s*=",
    re.IGNORECASE,
)
_MAX_DEPTH = 16


class A2UIValidationError(ValueError):
    """Frame rejected (fail-closed)."""


@dataclass(frozen=True)
class A2UIFrame:
    component: str
    component_id: str
    props: dict[str, Any] = field(default_factory=dict)
    children: tuple[Any, ...] = ()


def _scan(value: Any, depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        raise A2UIValidationError("payload too deeply nested")
    if isinstance(value, str):
        if _FORBIDDEN.search(value):
            raise A2UIValidationError("forbidden markup/script payload")
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise A2UIValidationError("non-string key")
            _scan(k, depth + 1)
            _scan(v, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _scan(v, depth + 1)
    elif value is None or isinstance(value, (bool, int, float)):
        return
    else:
        raise A2UIValidationError(f"unsupported value type {type(value).__name__}")


def _validate_node(node: Any, depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        raise A2UIValidationError("payload too deeply nested")
    if isinstance(node, str):
        _scan(node)
        return
    if not isinstance(node, dict):
        raise A2UIValidationError("child must be object or string")
    comp = node.get("component")
    if comp not in A2UI_ALLOWED_COMPONENTS:
        raise A2UIValidationError(f"component not allowed: {comp!r}")
    _scan(node.get("props", {}))
    _scan({k: v for k, v in node.items() if k not in ("children", "props")})
    for ch in node.get("children", ()):
        _validate_node(ch, depth + 1)


def validate_a2ui_frame(frame: A2UIFrame | dict[str, Any]) -> A2UIFrame:
    """Return a validated frame or raise A2UIValidationError."""
    if isinstance(frame, A2UIFrame):
        raw: dict[str, Any] = {
            "component": frame.component,
            "component_id": frame.component_id,
            "props": frame.props,
            "children": list(frame.children),
        }
    elif isinstance(frame, dict):
        raw = frame
    else:
        raise A2UIValidationError("frame must be A2UIFrame or dict")
    cid = raw.get("component_id")
    if not isinstance(cid, str) or not cid:
        raise A2UIValidationError("component_id required")
    props = raw.get("props", {})
    if not isinstance(props, dict):
        raise A2UIValidationError("props must be object")
    children = raw.get("children", ())
    if not isinstance(children, (list, tuple)):
        raise A2UIValidationError("children must be list")
    _validate_node(raw)
    _scan(cid)
    return A2UIFrame(raw["component"], cid, dict(props), tuple(children))


def format_a2ui_sse_event(frame: A2UIFrame | dict[str, Any]) -> str:
    """Validate then format as a raw SSE `a2ui` event string."""
    f = validate_a2ui_frame(frame)
    data = json.dumps(
        {
            "component": f.component,
            "component_id": f.component_id,
            "props": f.props,
            "children": list(f.children),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"event: a2ui\ndata: {data}\n\n"


class NonceError(PermissionError):
    """Callback rejected (fail-closed)."""


@dataclass(frozen=True)
class SignedActionCallback:
    nonce: str
    session_id: str
    action_id: str
    component_id: str
    expires_at: float
    signature: str


class ActionNonceAuthority:
    """Issues and single-use-verifies host-signed action nonces."""

    def __init__(self, secret: bytes, clock=time.time) -> None:
        if not isinstance(secret, (bytes, bytearray)) or len(secret) < 16:
            raise ValueError("secret must be >=16 bytes")
        self._secret = bytes(secret)
        self._clock = clock
        self._consumed: set[str] = set()
        self._lock = threading.Lock()

    def _sign(self, nonce, session_id, action_id, component_id, expires_at) -> str:
        msg = json.dumps(
            [nonce, session_id, action_id, component_id, repr(float(expires_at))],
            separators=(",", ":"),
        ).encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def issue(
        self, session_id: str, action_id: str, component_id: str, ttl_s: float = 300.0
    ) -> SignedActionCallback:
        nonce = secrets.token_hex(16)
        exp = self._clock() + ttl_s
        sig = self._sign(nonce, session_id, action_id, component_id, exp)
        return SignedActionCallback(nonce, session_id, action_id, component_id, exp, sig)

    def verify_and_consume(
        self,
        cb: SignedActionCallback,
        session_id: str,
        action_id: str,
        component_id: str | None = None,
    ) -> None:
        expected = self._sign(
            cb.nonce, cb.session_id, cb.action_id, cb.component_id, cb.expires_at
        )
        if not hmac.compare_digest(expected, cb.signature):
            raise NonceError("bad signature")
        if cb.session_id != session_id or cb.action_id != action_id:
            raise NonceError("binding mismatch")
        if component_id is not None and cb.component_id != component_id:
            raise NonceError("binding mismatch")
        if self._clock() > cb.expires_at:
            raise NonceError("expired")
        with self._lock:
            if cb.nonce in self._consumed:
                raise NonceError("replayed nonce")
            self._consumed.add(cb.nonce)


HUMAN_DECISIONS = frozenset({"accept", "reject", "revise"})
GENESIS_HASH = "0" * 64


class PreferenceRejected(ValueError):
    """Event refused for the human preference dataset."""


@dataclass(frozen=True)
class PreferenceEvent:
    proposal_id: str
    revision_ref: str
    decision: str
    actor: str
    session_id: str
    timestamp: float
    prev_hash: str = GENESIS_HASH
    event_hash: str = ""

    def compute_hash(self) -> str:
        body = json.dumps(
            [
                self.proposal_id,
                self.revision_ref,
                self.decision,
                self.actor,
                self.session_id,
                repr(float(self.timestamp)),
                self.prev_hash,
            ],
            separators=(",", ":"),
        )
        return hashlib.sha256(body.encode()).hexdigest()


class PreferenceCaptureLog:
    """Append-only, hash-chained human preference log; system events partitioned."""

    def __init__(self) -> None:
        self._events: list[PreferenceEvent] = []
        self._system: list[dict[str, Any]] = []

    @property
    def events(self) -> tuple[PreferenceEvent, ...]:
        return tuple(self._events)

    @property
    def rejected_system_events(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._system)

    def append(
        self,
        proposal_id: str,
        revision_ref: str,
        decision: str,
        actor: str,
        session_id: str,
        timestamp: float | None = None,
    ) -> PreferenceEvent:
        if actor != "human":
            self._system.append(
                {"proposal_id": proposal_id, "decision": decision, "actor": actor}
            )
            raise PreferenceRejected(f"non-human actor excluded: {actor!r}")
        if decision not in HUMAN_DECISIONS:
            raise PreferenceRejected(f"invalid decision: {decision!r}")
        prev = self._events[-1].event_hash if self._events else GENESIS_HASH
        ev = PreferenceEvent(
            proposal_id,
            revision_ref,
            decision,
            actor,
            session_id,
            time.time() if timestamp is None else timestamp,
            prev,
        )
        ev = PreferenceEvent(**{**ev.__dict__, "event_hash": ev.compute_hash()})
        self._events.append(ev)
        return ev

    def verify_chain(self) -> bool:
        prev = GENESIS_HASH
        for ev in self._events:
            if ev.actor != "human" or ev.decision not in HUMAN_DECISIONS:
                return False
            if ev.prev_hash != prev or ev.event_hash != ev.compute_hash():
                return False
            prev = ev.event_hash
        return True
