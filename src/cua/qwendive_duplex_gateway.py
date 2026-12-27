"""Loopback TLS gateway for explicitly approved, isolated Linux desktop seats."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import re
import ssl
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from threading import Event, Lock
from typing import Any

from src.cua.linux_sandbox_harness import (
    AtSpiLinuxCuaAdapter,
    ForbiddenCuaToolError,
    FreshnessEnvelope,
    ReconnectEnvelope,
    SeatApprovalError,
    StaleScreenGenerationError,
    validate_cua_tool_call,
    verify_seat_approval,
)

BATCH_SECONDS = 16
MAX_ACTIONS = 32
MODES = frozenset({"barge_in", "live_steering", "turn_queue"})
# Restrict raw keyboard injection to navigation and ordinary printable keys.
_KEYS = [
    *"abcdefghijklmnopqrstuvwxyz0123456789",
    "Space",
    "Tab",
    "Return",
    "Escape",
    "BackSpace",
    "Delete",
    "Left",
    "Right",
    "Up",
    "Down",
    "Shift",
]
_KEY = {"enum": _KEYS}
_BUTTON = {"enum": ["left", "middle", "right"]}


def _integer(low: int, high: int) -> dict:
    return {"type": "integer", "minimum": low, "maximum": high}


def _object(**fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


_COORD = _integer(0, 1000)
_DURATION = _integer(1, 5000)
_POINT = {"x": _COORD, "y": _COORD}
_PARAMS = {
    "click": _object(**_POINT, button=_BUTTON),
    "drag": _object(**_POINT, to_x=_COORD, to_y=_COORD, button=_BUTTON, duration_ms=_DURATION),
    "move_relative": _object(dx=_integer(-5000, 5000), dy=_integer(-5000, 5000)),
    "key_chord": _object(
        keys={"type": "array", "items": _KEY, "minItems": 1, "maxItems": 4, "uniqueItems": True}
    ),
    "key_down": _object(key=_KEY),
    "key_up": _object(key=_KEY),
    "button_down": _object(button=_BUTTON),
    "button_up": _object(button=_BUTTON),
    "wait": _object(ms=_DURATION),
    "release_all": _object(),
}


def build_planner_json_schema() -> dict:
    """Return the raw schema for InferenceRequest.json_schema."""
    from copy import deepcopy

    ledger = {"type": "string", "maxLength": 2048}
    actions = {
        "type": "array",
        "minItems": 0,
        "maxItems": MAX_ACTIONS,
        "items": {
            "anyOf": [
                _object(action={"const": name}, params=params) for name, params in _PARAMS.items()
            ]
        },
    }
    return deepcopy(_object(plan=ledger, completed=ledger, next_step=ledger, actions=actions))


def _validate_actions(actions: list) -> list:
    from jsonschema import Draft202012Validator

    schema = build_planner_json_schema()["properties"]["actions"]
    if not Draft202012Validator(schema).is_valid(actions):
        raise ForbiddenCuaToolError("desktop action outside the allowlist")
    # JSON Schema allows integral floats. Raw input coordinates and times are integers.
    for step in actions:
        if any(isinstance(value, float) for value in step["params"].values()):
            raise ForbiddenCuaToolError("desktop coordinates and times must be integers")
    return actions


class BatchAborted(RuntimeError):
    """The request was cancelled or exceeded its receipt deadline."""


@dataclass
class _Batch:
    req_id: str
    deadline: float
    cancelled: Event = field(default_factory=Event)
    held: list[tuple[str, str]] = field(default_factory=list)

    def check(self) -> None:
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise BatchAborted("request cancelled or receipt deadline exceeded")

    def wait(self, milliseconds: int) -> None:
        remaining = self.deadline - time.monotonic()
        if milliseconds / 1000 >= remaining:
            raise BatchAborted("gesture exceeds receipt deadline")
        self.cancelled.wait(milliseconds / 1000)
        self.check()

    def release(self, adapter: AtSpiLinuxCuaAdapter) -> None:
        errors = []
        while self.held:
            kind, value = self.held.pop()
            try:
                _perform(adapter, f"{kind}_up", {kind: value})
            except Exception as exc:  # noqa: BLE001 - attempt every release
                errors.append(exc)
        if errors:
            raise RuntimeError("sandbox input release failed") from errors[0]

    def edge(self, adapter: AtSpiLinuxCuaAdapter, action: str, params: dict) -> None:
        kind, state = action.split("_")
        entry = (kind, params[kind])
        if state == "down":
            if entry in self.held:
                raise ValueError("input already held")
            # A backend error can occur after injection but before acknowledgement.
            self.held.append(entry)
            _perform(adapter, action, params)
        else:
            if entry not in self.held:
                raise ValueError("input is not owned by this batch")
            _perform(adapter, action, params)
            self.held.remove(entry)

    def execute(self, adapter: AtSpiLinuxCuaAdapter, action: str, params: dict) -> None:
        if action == "wait":
            self.wait(params["ms"])
        elif action == "release_all":
            self.release(adapter)
        elif action == "key_chord":
            for key in params["keys"]:
                self.check()
                self.edge(adapter, "key_down", {"key": key})
            for key in reversed(params["keys"]):
                self.check()
                self.edge(adapter, "key_up", {"key": key})
        elif action == "drag":
            if params["duration_ms"] / 1000 >= self.deadline - time.monotonic():
                raise BatchAborted("drag exceeds receipt deadline")
            _perform(adapter, "move", {"x": params["x"], "y": params["y"]})
            self.check()
            button = {"button": params["button"]}
            self.edge(adapter, "button_down", button)
            duration = params["duration_ms"]
            for elapsed in range(0, duration, 10):
                delay = min(10, duration - elapsed)
                self.wait(delay)
                _perform(
                    adapter,
                    "move",
                    {
                        axis: params[axis]
                        + (params[f"to_{axis}"] - params[axis]) * (elapsed + delay) // duration
                        for axis in ("x", "y")
                    },
                )
            self.edge(adapter, "button_up", button)
        elif action == "click":
            _perform(adapter, "move", {axis: params[axis] for axis in ("x", "y")})
            self.check()
            button = {"button": params["button"]}
            self.edge(adapter, "button_down", button)
            self.edge(adapter, "button_up", button)
        elif action in {"key_down", "key_up", "button_down", "button_up"}:
            self.edge(adapter, action, params)
        else:
            _perform(adapter, action, params)


def _perform(adapter: AtSpiLinuxCuaAdapter, action: str, params: dict) -> None:
    validate_cua_tool_call(action)
    if not adapter._perform_verified(action, params)["verified"]:
        raise RuntimeError(f"sandbox did not verify {action}")


@dataclass
class _Seat:
    adapter: AtSpiLinuxCuaAdapter
    approval_key: bytes
    modes: frozenset[str]
    lock: Any = field(default_factory=Lock)
    active: _Batch | None = None
    nonces: set[str] = field(default_factory=set)
    retired: set[str] = field(default_factory=set)
    steering: deque[str] = field(default_factory=lambda: deque(maxlen=4))
    turns: deque[str] = field(default_factory=lambda: deque(maxlen=32))
    history: deque[str] = field(default_factory=lambda: deque(maxlen=24))
    freshness: FreshnessEnvelope | None = None
    generation: int = 0
    unsafe: bool = False
    observing: bool = False

    def loop_check(self, step: dict) -> None:
        signature = json.dumps(step, sort_keys=True)
        history = [*self.history, signature]
        for width in range(1, len(history) // 3 + 1):
            if history[-width:] == history[-2 * width : -width] == history[-3 * width : -2 * width]:
                raise BatchAborted("repeated desktop gesture cycle")
        self.history.append(signature)


class QwendiveDuplexGateway:
    """Server-owned seat registry and newline-delimited JSON over loopback TLS.

    Each message carries a fresh signed seat approval. A connection is bound to
    the seat and session of its first approved message. Only a batch executes
    sandbox actions. Steering and queued goals are consumed by the local planner.
    """

    def __init__(
        self, *, auth_token: str, certfile: str, keyfile: str, bind_host: str = "127.0.0.1"
    ) -> None:
        self.bind_host = "127.0.0.1" if bind_host == "localhost" else bind_host
        if not ipaddress.ip_address(self.bind_host).is_loopback:
            raise ValueError("gateway bind host must be loopback")
        if (
            not isinstance(auth_token, str)
            or not 1 <= len(auth_token) <= 512
            or not auth_token.isascii()
            or not auth_token.isprintable()
            or any(char.isspace() for char in auth_token)
        ):
            raise ValueError("gateway requires a valid authentication token")
        if not certfile or not keyfile:
            raise ValueError("gateway requires a TLS certificate and private key")
        self._token = auth_token.encode()
        self._tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._tls.minimum_version = ssl.TLSVersion.TLSv1_2
        self._tls.load_cert_chain(certfile, keyfile)
        self._seats: dict[str, _Seat] = {}

    def register_seat(
        self,
        seat_id: str,
        adapter: AtSpiLinuxCuaAdapter,
        *,
        approval_key: bytes,
        modes: frozenset[str] = frozenset(),
    ) -> None:
        modes = frozenset(modes)
        if (
            not _identifier(seat_id)
            or seat_id in self._seats
            or len(approval_key) < 32
            or not modes <= MODES
            or adapter.capture_pair is None
        ):
            raise ValueError("invalid or duplicate gateway seat configuration")
        if any(
            seat.adapter.workspace.workspace_id == adapter.workspace.workspace_id
            for seat in self._seats.values()
        ):
            raise ValueError("sandbox workspace already registered")
        self._seats[seat_id] = _Seat(adapter, approval_key, modes)

    def planner_inputs(self, seat_id: str) -> tuple[list[str], str | None]:
        """Consume steering at a planning boundary and pop a goal when idle."""
        seat = self._seats[seat_id]
        with seat.lock:
            hints = list(seat.steering)
            seat.steering.clear()
            goal = seat.turns.popleft() if seat.turns and seat.active is None else None
            return hints, goal

    def _snapshot(self, seat: _Seat) -> FreshnessEnvelope:
        return seat.adapter.paired_evidence(seat.generation)

    async def _observe(self, seat: _Seat, generation: int) -> dict:
        try:
            frame = await asyncio.to_thread(seat.adapter.paired_evidence, generation)
            with seat.lock:
                if generation != seat.generation:
                    raise StaleScreenGenerationError("observation superseded during capture")
                seat.freshness = frame
                return {"freshness": asdict(frame)}
        finally:
            with seat.lock:
                seat.observing = False

    def _approve(self, seat: _Seat, approval: ReconnectEnvelope) -> None:
        if not all(
            _identifier(value) for value in (approval.seat_id, approval.session_id, approval.nonce)
        ):
            raise SeatApprovalError("invalid seat approval identifiers")
        if type(approval.screen_generation) is not int or not isinstance(approval.mac, str):
            raise SeatApprovalError("invalid seat approval fields")
        verify_seat_approval(approval, seat.approval_key, seat.nonces, seat.generation)

    def _begin(self, seat: _Seat, req_id: str, deadline: float) -> _Batch:
        if not _identifier(req_id) or req_id in seat.retired:
            raise BatchAborted("invalid or retired request ID")
        if seat.active is not None or seat.observing or seat.unsafe:
            raise BatchAborted("seat busy or input cleanup failed")
        batch = _Batch(req_id, deadline)
        seat.retired.add(req_id)
        batch.check()
        seat.active = batch
        return batch

    def _run(self, seat: _Seat, batch: _Batch, frame: FreshnessEnvelope, actions: list) -> int:
        try:
            batch.check()
            if frame != seat.freshness or frame != self._snapshot(seat):
                raise StaleScreenGenerationError("paired screen evidence no longer matches")
            for step in actions:
                batch.check()
                seat.loop_check(step)
                batch.execute(seat.adapter, step["action"], step["params"])
                batch.check()
            return len(actions)
        finally:
            try:
                batch.release(seat.adapter)
            except RuntimeError:
                seat.unsafe = True
                raise
            finally:
                with seat.lock:
                    if batch.cancelled.is_set():
                        seat.history.clear()
                    seat.freshness = None
                    seat.generation += 1
                    seat.active = None

    async def start(self, port: int = 0) -> asyncio.Server:
        """Start the TLS listener. The caller owns the returned server lifetime."""
        return await asyncio.start_server(
            self._connection,
            self.bind_host,
            port,
            ssl=self._tls,
            ssl_handshake_timeout=5,
            limit=65536,
        )

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        batch = None
        worker = None
        identity = None

        async def send(payload: dict) -> None:
            writer.write(json.dumps(payload).encode() + b"\n")
            await writer.drain()

        async def dispatch(
            seat: _Seat, job: _Batch, frame: FreshnessEnvelope, actions: list
        ) -> None:
            try:
                count = await asyncio.to_thread(self._run, seat, job, frame, actions)
                await send(
                    {
                        "req_id": job.req_id,
                        "completed": count,
                        "generation_counter": seat.generation,
                    }
                )
            except Exception:  # noqa: BLE001 - never expose backend or credential details
                await send(
                    {
                        "req_id": job.req_id,
                        "error": "batch refused or aborted",
                        "generation_counter": seat.generation,
                    }
                )

        try:
            if writer.get_extra_info("ssl_object") is None:
                return
            credential = await asyncio.wait_for(reader.readline(), timeout=5)
            if not hmac.compare_digest(credential, self._token + b"\n"):
                return
            while line := await reader.readline():
                deadline = time.monotonic() + BATCH_SECONDS
                try:
                    message = json.loads(line)
                    approval = ReconnectEnvelope(**message["approval"])
                    claimed = (approval.seat_id, approval.session_id)
                    if identity is not None and claimed != identity:
                        raise SeatApprovalError("connection seat or session mismatch")
                    seat = self._seats[approval.seat_id]
                    operation = message["op"]
                    with seat.lock:
                        self._approve(seat, approval)
                        identity = claimed
                        if operation == "batch":
                            if worker is not None and not worker.done():
                                raise BatchAborted("connection busy")
                            actions = _validate_actions(message["actions"])
                            frame = FreshnessEnvelope(**message["freshness"])
                            if type(frame.generation_counter) is not int:
                                raise StaleScreenGenerationError("invalid generation counter")
                            if frame != seat.freshness:
                                raise StaleScreenGenerationError(
                                    "request does not match latest observation"
                                )
                            batch = self._begin(seat, message["req_id"], deadline)
                        elif operation == "observe":
                            if seat.active is not None or seat.observing or seat.unsafe:
                                raise BatchAborted("seat busy or input cleanup failed")
                            seat.freshness = None
                            seat.generation += 1
                            generation = seat.generation
                            seat.observing = True
                        else:
                            reply = self._control(seat, operation, message)
                    if operation == "batch":
                        worker = asyncio.create_task(dispatch(seat, batch, frame, actions))
                    elif operation == "observe":
                        await send(await self._observe(seat, generation))
                    else:
                        await send(reply)
                except Exception:  # noqa: BLE001 - fail closed on malformed or denied messages
                    await send({"error": "request refused"})
        except (ConnectionError, TimeoutError, ValueError):
            pass
        finally:
            if batch is not None:
                batch.cancelled.set()
            writer.close()
            if worker is not None:
                await asyncio.gather(worker, return_exceptions=True)
            await asyncio.gather(writer.wait_closed(), return_exceptions=True)

    @staticmethod
    def _control(seat: _Seat, operation: str, message: dict) -> dict:
        if operation == "cancel_batch":
            req_id = message["req_id"]
            if not _identifier(req_id):
                raise ValueError("invalid request ID")
            seat.retired.add(req_id)
            if seat.active is not None and seat.active.req_id == req_id:
                seat.active.cancelled.set()
        elif operation not in seat.modes:
            raise SeatApprovalError("duplex operation is disabled")
        elif operation == "barge_in":
            if seat.active is not None:
                seat.active.cancelled.set()
            seat.steering.clear()
            seat.turns.clear()
            if seat.active is None:
                seat.history.clear()
            seat.freshness = None
            seat.generation += 1
        else:
            text = message["text"]
            if not isinstance(text, str) or not 1 <= len(text) <= 2048:
                raise ValueError("invalid steering hint or goal")
            queue = seat.steering if operation == "live_steering" else seat.turns
            if len(queue) == queue.maxlen:
                raise BatchAborted("duplex queue full")
            queue.append(text)
        return {"accepted": operation, "generation_counter": seat.generation}


def _identifier(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is not None
