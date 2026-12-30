"""Session-scoped Android CUA planning and duplex interruption."""

from __future__ import annotations

import ipaddress
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AliasChoices, Field, StrictBool, model_validator

from src.cua.android_cua_planner import (
    AndroidAxSnapshot,
    AndroidCuaPlanRequest,
    AndroidCuaPlanResponse,
    ScreenGeneration,
    SensitiveSurfaceDenylist,
    _Contract,
    android_cua_confirmation_service,
    plan_android_cua_action,
)
from src.cua.bounded_events_guards import ReactiveGuardRegistry

_LAN_NETWORKS = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
        "::1/128",
    )
)
_LOCAL_NAME = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:local|ts\.net)")
_Id = Annotated[str, Field(min_length=1, max_length=255)]
_Text = Annotated[str, Field(max_length=4608)]
_InterruptMode = Literal["barge_in", "live_steering", "turn_queue"]


def is_lan_or_tailscale_host(host: str) -> bool:
    host = host.lower().removesuffix(".")
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return len(host) <= 253 and _LOCAL_NAME.fullmatch(host) is not None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr in network for network in _LAN_NETWORKS)


class DuFlexRuleProfile(_Contract):
    """Use canonical modes, with interrupt taking precedence over step-in and wait."""

    interrupt_policy: _InterruptMode | None = None
    step_in_policy: _InterruptMode | None = None
    wait_policy: _InterruptMode | None = None

    @model_validator(mode="after")
    def require_policy(self) -> DuFlexRuleProfile:
        if not (self.interrupt_policy or self.step_in_policy or self.wait_policy):
            raise ValueError("declare at least one DuFlex policy")
        return self

    def resolve(self) -> _InterruptMode:
        return self.interrupt_policy or self.step_in_policy or self.wait_policy or "barge_in"


DuFlexProfile = DuFlexRuleProfile


class AndroidCuaDuplexSessionRequest(_Contract):
    opt_in_enabled: StrictBool = False
    mode: _InterruptMode = "barge_in"
    profile: DuFlexProfile | None = None
    client_host: str | None = None
    allowlisted_packages: tuple[str, ...] = ()
    max_steps: int = Field(default=25, ge=1, le=100)
    idle_timeout_s: float = Field(default=120.0, gt=0, le=600.0)
    wall_timeout_s: float = Field(default=180.0, gt=0, le=900.0)
    stuck_threshold: int = Field(default=3, ge=1)


class AndroidCuaDuplexSessionResponse(_Contract):
    ok: bool
    session_id: str | None = None
    reason: str | None = None


class AndroidCuaDuplexDeltaRequest(_Contract):
    session_id: _Id
    req_id: _Id
    snapshot: AndroidAxSnapshot
    screen_generation: ScreenGeneration
    utterance: _Text | None = None
    changed_only: StrictBool = False
    prev_tree_sha256: str | None = None
    added_node_ids: list[str] = Field(default_factory=list)
    removed_node_ids: list[str] = Field(default_factory=list)
    changed_node_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def unpack_device_snapshot(cls, data: object) -> object:
        if not isinstance(data, dict) or not isinstance(data.get("snapshot"), dict):
            return data
        envelope = {key: data[key] for key in ("snapshot", "screen_generation") if key in data}
        unpacked = AndroidCuaPlanRequest.unpack_device_snapshot(
            {**envelope, "execution_mode": "guarded_exec"}
        )
        return {
            **data,
            **{key: value for key, value in unpacked.items() if key != "execution_mode"},
        }


class AndroidCuaDuplexDeltaResponse(_Contract):
    ok: bool = True
    execute: bool = False
    cancelled: bool = False
    blocked: bool = False
    skipped_unchanged: bool = False
    reason: str | None = None
    actions: list[dict[str, int | str]] = Field(default_factory=list)
    plan: AndroidCuaPlanResponse | None = None
    guard_tick_ms: float | None = None


class AndroidCuaDuplexInterruptRequest(_Contract):
    session_id: _Id
    req_id: _Id
    mode: _InterruptMode | None = None
    transcript: _Text = Field(default="", validation_alias=AliasChoices("transcript", "utterance"))


class AndroidCuaDuplexInterruptResponse(_Contract):
    ok: bool = True
    cancelled: bool = False
    active_touch_released: bool = False
    invalidated_confirmations: int = 0
    reason: str | None = None


class AndroidCuaDuplexCloseRequest(_Contract):
    session_id: _Id


class AndroidCuaDuplexCloseResponse(_Contract):
    ok: bool = True
    reason: str | None = None


class CuaEvent(_Contract):
    event_type: Literal[
        "session_opened",
        "timeout_hit",
        "step_ceiling_hit",
        "sensitive_surface_blocked",
        "dialog_appeared",
        "screen_unchanged",
        "delta_planned",
        "barge_in_cancelled",
        "live_steering_applied",
        "turn_queued",
        "session_closed",
    ]
    session_id: str
    seq: int
    timestamp: float
    req_id: str | None = None
    detail: dict = Field(default_factory=dict)


def format_cua_sse_event(ev: CuaEvent) -> str:
    return f"id: {ev.seq}\nevent: {ev.event_type}\ndata: {ev.model_dump_json()}\n\n"


@dataclass
class _Session:
    session_id: str
    limits: AndroidCuaDuplexSessionRequest
    guards: ReactiveGuardRegistry
    created_ts: float
    last_activity_ts: float
    profile_mode: _InterruptMode | None = None
    lock: Lock = field(default_factory=Lock)
    cancelled_req_ids: set[str] = field(default_factory=set)
    pending_queue: deque[str] = field(default_factory=lambda: deque(maxlen=32))
    events: deque[CuaEvent] = field(default_factory=lambda: deque(maxlen=256))
    step_count: int = 0
    active_req_id: str | None = None
    active_touch_req_id: str | None = None
    planning: bool = False
    steering_utterance: str | None = None
    last_package: str | None = None
    last_window_id: int | None = None
    closed_reason: str | None = None

    @property
    def queued_turns(self) -> deque[str]:
        return self.pending_queue


class AndroidCuaDuplexController:
    def __init__(
        self, *, clock: Callable[[], float] = time.monotonic, bind_host: str = "127.0.0.1"
    ) -> None:
        self._clock = clock
        self._bind_host = bind_host
        self._lock = Lock()
        self._sessions: dict[str, _Session] = {}

    def open_session(self, req: AndroidCuaDuplexSessionRequest) -> AndroidCuaDuplexSessionResponse:
        if not req.opt_in_enabled:
            return AndroidCuaDuplexSessionResponse(ok=False, reason="duplex_not_opted_in")
        if not is_lan_or_tailscale_host(self._bind_host) or (
            req.client_host is not None and not is_lan_or_tailscale_host(req.client_host)
        ):
            return AndroidCuaDuplexSessionResponse(ok=False, reason="duplex_host_not_allowed")
        session_id = uuid4().hex
        now = self._clock()
        session = _Session(
            session_id,
            req,
            ReactiveGuardRegistry.with_builtins(req.stuck_threshold),
            now,
            now,
            profile_mode=req.profile.resolve() if req.profile else None,
        )
        self._emit(session, "session_opened")
        with self._lock:
            self._sessions[session_id] = session
        return AndroidCuaDuplexSessionResponse(ok=True, session_id=session_id)

    def _lookup(self, session_id: str) -> _Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def _emit(
        self, session: _Session, event_type: str, req_id: str | None = None, **detail
    ) -> None:
        seq = session.events[-1].seq + 1 if session.events else 1
        session.events.append(
            CuaEvent(
                event_type=event_type,
                session_id=session.session_id,
                seq=seq,
                timestamp=self._clock(),
                req_id=req_id,
                detail=detail,
            )
        )

    @staticmethod
    def _clear_work(session: _Session) -> int:
        session.pending_queue.clear()
        session.active_req_id = None
        session.active_touch_req_id = None
        session.steering_utterance = None
        return android_cua_confirmation_service.invalidate_session(session.session_id)

    @staticmethod
    def _cancel_active(session: _Session) -> None:
        for req_id in (session.active_req_id, session.active_touch_req_id):
            if req_id is not None:
                session.cancelled_req_ids.add(req_id)

    def _check_limits(
        self, session: _Session, req_id: str | None = None, *, steps=False
    ) -> str | None:
        if session.closed_reason:
            return session.closed_reason
        now = self._clock()
        reason = None
        if now - session.created_ts >= session.limits.wall_timeout_s:
            reason = "wall_timeout"
        elif now - session.last_activity_ts >= session.limits.idle_timeout_s:
            reason = "idle_timeout"
        elif steps and session.step_count >= session.limits.max_steps:
            reason = "step_ceiling_hit"
        if reason:
            session.closed_reason = reason
            self._clear_work(session)
            event_type = "step_ceiling_hit" if reason == "step_ceiling_hit" else "timeout_hit"
            self._emit(session, event_type, req_id, reason=reason)
        return reason

    def _tick_guards(
        self, session: _Session, req: AndroidCuaDuplexDeltaRequest
    ) -> tuple[bool, float]:
        started = time.perf_counter()
        snapshot = req.snapshot
        dialogs = []
        for node in snapshot.nodes:
            role = node.class_name.rsplit(".", 1)[-1].casefold()
            if role in {"dialog", "alert", "alertdialog", "dialogfragment"}:
                dialogs.append({"role": "dialog", "name": node.text or node.content_description})
                break
        events = session.guards.tick(
            {
                "package": snapshot.package_name,
                "window": snapshot.window_id,
                "tree_sha256": req.screen_generation.tree_sha256,
                "children": dialogs,
            }
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        dialog = False
        for event in events:
            is_dialog = event.guard == "unexpected_dialog"
            dialog |= is_dialog
            self._emit(
                session,
                "dialog_appeared" if is_dialog else "screen_unchanged",
                req.req_id,
                message=event.detail,
                guard_tick_ms=elapsed_ms,
            )
        return dialog, elapsed_ms

    def process_delta(self, req: AndroidCuaDuplexDeltaRequest) -> AndroidCuaDuplexDeltaResponse:
        session = self._lookup(req.session_id)
        if session is None:
            return AndroidCuaDuplexDeltaResponse(ok=False, reason="unknown_session")
        with session.lock:
            if req.req_id in session.cancelled_req_ids:
                return AndroidCuaDuplexDeltaResponse(cancelled=True, reason="req_id_cancelled")
            if reason := self._check_limits(session, req.req_id, steps=True):
                return AndroidCuaDuplexDeltaResponse(ok=False, reason=reason)
            if reason := SensitiveSurfaceDenylist.refusal_reason(req.snapshot):
                self._cancel_active(session)
                self._clear_work(session)
                self._emit(session, "sensitive_surface_blocked", req.req_id, reason=reason)
                return AndroidCuaDuplexDeltaResponse(ok=False, blocked=True, reason=reason)
            session.last_activity_ts = self._clock()
            unchanged = (
                req.changed_only
                and req.prev_tree_sha256 == req.screen_generation.tree_sha256
                and req.snapshot.package_name == session.last_package
                and req.snapshot.window_id == session.last_window_id
                and not req.utterance
            )
            session.last_package = req.snapshot.package_name
            session.last_window_id = req.snapshot.window_id
            dialog, guard_ms = self._tick_guards(session, req)
            if dialog:
                self._cancel_active(session)
                self._clear_work(session)
                return AndroidCuaDuplexDeltaResponse(
                    reason="dialog_appeared", guard_tick_ms=guard_ms
                )
            if not req.utterance:
                return AndroidCuaDuplexDeltaResponse(
                    skipped_unchanged=unchanged, guard_tick_ms=guard_ms
                )
            if session.planning:
                return AndroidCuaDuplexDeltaResponse(ok=False, reason="planning_in_progress")
            session.planning = True
            session.active_req_id = req.req_id

        try:
            plan = plan_android_cua_action(
                AndroidCuaPlanRequest(
                    snapshot=req.snapshot,
                    screen_generation=req.screen_generation,
                    utterance=req.utterance,
                    dry_run=False,
                    execution_mode="guarded_exec",
                    allowlisted_packages=list(session.limits.allowlisted_packages),
                    session_id=req.session_id,
                )
            )
            with session.lock:
                if req.req_id in session.cancelled_req_ids:
                    # An interrupted planner may have staged a nonce after the interrupt.
                    android_cua_confirmation_service.invalidate_session(req.session_id)
                    return AndroidCuaDuplexDeltaResponse(cancelled=True, reason="req_id_cancelled")
                if reason := self._check_limits(session, req.req_id):
                    android_cua_confirmation_service.invalidate_session(req.session_id)
                    return AndroidCuaDuplexDeltaResponse(ok=False, reason=reason)
                if plan.status == "planned":
                    session.step_count += 1
                    if plan.execute:
                        gesture = plan.action and plan.action["kind"] in {
                            "tap",
                            "swipe",
                            "long_press",
                        }
                        session.active_touch_req_id = req.req_id if gesture else None
                    self._emit(session, "delta_planned", req.req_id, step_count=session.step_count)
                return AndroidCuaDuplexDeltaResponse(
                    ok=plan.ok,
                    execute=plan.execute,
                    blocked=plan.blocked,
                    reason=plan.reason,
                    actions=[plan.action] if plan.action else [],
                    plan=plan,
                    guard_tick_ms=guard_ms,
                )
        finally:
            with session.lock:
                session.planning = False

    def interrupt(self, req: AndroidCuaDuplexInterruptRequest) -> AndroidCuaDuplexInterruptResponse:
        session = self._lookup(req.session_id)
        if session is None:
            return AndroidCuaDuplexInterruptResponse(ok=False, reason="unknown_session")
        with session.lock:
            if reason := self._check_limits(session, req.req_id):
                return AndroidCuaDuplexInterruptResponse(ok=False, reason=reason)
            session.last_activity_ts = self._clock()
            mode = session.profile_mode or req.mode or session.limits.mode
            if mode == "turn_queue":
                if len(session.queued_turns) == session.queued_turns.maxlen:
                    return AndroidCuaDuplexInterruptResponse(ok=False, reason="turn_queue_full")
                session.queued_turns.append(req.transcript)
                self._emit(
                    session, "turn_queued", req.req_id, queue_depth=len(session.queued_turns)
                )
                return AndroidCuaDuplexInterruptResponse()
            self._cancel_active(session)
            if mode == "barge_in":
                session.cancelled_req_ids.add(req.req_id)
            released = session.active_touch_req_id is not None
            invalidated = self._clear_work(session)
            event_type = "barge_in_cancelled"
            if mode == "live_steering":
                session.steering_utterance = req.transcript
                event_type = "live_steering_applied"
            self._emit(
                session,
                event_type,
                req.req_id,
                active_touch_released=released,
                invalidated_confirmations=invalidated,
            )
            return AndroidCuaDuplexInterruptResponse(
                cancelled=True,
                active_touch_released=released,
                invalidated_confirmations=invalidated,
            )

    def drain_events(self, session_id: str, after_seq: int = 0) -> list[CuaEvent]:
        session = self._lookup(session_id)
        if session is None:
            return []
        with session.lock:
            self._check_limits(session)
            return [
                event.model_copy(deep=True) for event in session.events if event.seq > after_seq
            ]

    def stream_finished(self, session_id: str, after_seq: int) -> bool:
        session = self._lookup(session_id)
        if session is None:
            return True
        with session.lock:
            return session.closed_reason is not None and after_seq >= session.events[-1].seq

    def close_session(self, session_id: str) -> AndroidCuaDuplexCloseResponse:
        session = self._lookup(session_id)
        if session is None:
            return AndroidCuaDuplexCloseResponse(ok=False, reason="unknown_session")
        with session.lock:
            if session.closed_reason != "session_closed":
                session.closed_reason = "session_closed"
                invalidated = self._clear_work(session)
                self._emit(session, "session_closed", invalidated_confirmations=invalidated)
        return AndroidCuaDuplexCloseResponse()


android_cua_duplex_controller = AndroidCuaDuplexController()
