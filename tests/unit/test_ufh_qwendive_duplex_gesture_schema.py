"""Loopback transport and hermetic Wayland/AT-SPI gateway contract tests."""

import asyncio
import json
import ssl
import subprocess
import time
from dataclasses import replace
from threading import Event, Thread

import pytest
from jsonschema import Draft202012Validator

from src.cua.linux_sandbox_harness import (
    AtSpiLinuxCuaAdapter,
    EphemeralLinuxWorkspaceSpec,
    ReconnectEnvelope,
    SeatApprovalError,
    StaleScreenGenerationError,
)
from src.cua.qwendive_duplex_gateway import (
    MODES,
    BatchAborted,
    QwendiveDuplexGateway,
    build_planner_json_schema,
)

KEY = b"k" * 32
TOKEN = "fixture-test-credential"


@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    directory = tmp_path_factory.mktemp("gateway-tls")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
            "-out",
            str(cert),
            "-keyout",
            str(key),
        ],
        check=True,
        capture_output=True,
    )
    return {"certfile": str(cert), "keyfile": str(key)}


@pytest.fixture
def seat_setup(tls):
    gateway = QwendiveDuplexGateway(auth_token=TOKEN, **tls)
    calls = []
    evidence = [b"screen", {"text": "safe"}]

    def perform(action, params):
        calls.append((action, params))
        return {"action": action, "ok": True}

    adapter = AtSpiLinuxCuaAdapter(
        EphemeralLinuxWorkspaceSpec("private-seat"),
        lambda: {},
        perform,
        capture_pair=lambda: tuple(evidence),
    )
    gateway.register_seat("seat-a", adapter, approval_key=KEY, modes=MODES)
    seat = gateway._seats["seat-a"]
    seat.freshness = gateway._snapshot(seat)
    return gateway, seat, calls, evidence


def step(action, **params):
    return {"action": action, "params": params}


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.1", "localhost.example"])
def test_non_loopback_bind_refused(tls, host):
    with pytest.raises(ValueError):
        QwendiveDuplexGateway(auth_token=TOKEN, bind_host=host, **tls)


@pytest.mark.parametrize("token", ["", " ", "token\n", None])
def test_bad_token_configuration_refused(tls, token):
    with pytest.raises(ValueError):
        QwendiveDuplexGateway(auth_token=token, **tls)


def test_missing_tls_refused():
    with pytest.raises(ValueError, match="TLS"):
        QwendiveDuplexGateway(auth_token=TOKEN, certfile="", keyfile="")


def test_schema_closes_every_object_and_bounds_actions():
    schema = build_planner_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    plan = {"plan": "inspect", "completed": "", "next_step": "select"}
    assert validator.is_valid({**plan, "actions": [step("click", x=1, y=1000, button="left")]})
    assert not validator.is_valid({**plan, "actions": [], "extra": True})
    for invalid in (
        step("bg_subtask", command="id"),
        step("host_shortcut", name="terminal"),
        step("click", x=1001, y=0, button="left"),
        step("key_chord", keys=["Super", "t"]),
        step("click", x=1, y=1, button="left", command="id"),
    ):
        assert not validator.is_valid({**plan, "actions": [invalid]})


@pytest.mark.parametrize("changed", ["screenshot", "tree", "counter"])
def test_recapture_refuses_stale_pairs(seat_setup, changed):
    gateway, seat, calls, evidence = seat_setup
    frame = seat.freshness
    if changed == "screenshot":
        evidence[0] = b"new screenshot"
    elif changed == "tree":
        evidence[1] = {"text": "changed"}
    else:
        frame = replace(frame, generation_counter=999)
    batch = gateway._begin(seat, "stale", time.monotonic() + 2)
    with pytest.raises(StaleScreenGenerationError):
        gateway._run(seat, batch, frame, [step("key_down", key="a")])
    assert not calls and seat.active is None


def test_receipt_timeout_releases_reverse_order_and_retires_id(seat_setup):
    gateway, seat, calls, _ = seat_setup
    batch = gateway._begin(seat, "timed", time.monotonic() + 2)
    with pytest.raises(BatchAborted):
        gateway._run(
            seat,
            batch,
            seat.freshness,
            [
                step("key_down", key="Shift"),
                step("button_down", button="left"),
                step("wait", ms=5000),
                step("key_down", key="b"),
            ],
        )
    assert [name for name, _ in calls] == ["key_down", "button_down", "button_up", "key_up"]
    with pytest.raises(BatchAborted):
        gateway._begin(seat, "timed", time.monotonic() + 2)
    with pytest.raises(BatchAborted):
        gateway._begin(seat, "expired-at-receipt", time.monotonic() - 1)


def test_cleanup_attempts_remaining_releases_after_backend_error(seat_setup):
    gateway, seat, calls, _ = seat_setup
    perform = seat.adapter.perform

    def broken(action, params):
        result = perform(action, params)
        if action in {"button_down", "button_up"}:
            raise OSError("injection failure")
        return result

    seat.adapter.perform = broken
    batch = gateway._begin(seat, "error", time.monotonic() + 2)
    with pytest.raises(RuntimeError, match="release failed"):
        gateway._run(
            seat,
            batch,
            seat.freshness,
            [
                step("key_down", key="a"),
                step("button_down", button="left"),
            ],
        )
    assert [name for name, _ in calls] == ["key_down", "button_down", "button_up", "key_up"]
    assert seat.unsafe


def test_barge_in_aborts_active_batch_and_clears_planner_inputs(seat_setup):
    gateway, seat, calls, _ = seat_setup
    entered = Event()
    perform = seat.adapter.perform

    def signal(action, params):
        result = perform(action, params)
        if action == "key_down":
            entered.set()
        return result

    seat.adapter.perform = signal
    batch = gateway._begin(seat, "active", time.monotonic() + 5)
    frame = seat.freshness
    gateway._control(seat, "live_steering", {"text": "move left"})
    gateway._control(seat, "turn_queue", {"text": "inspect"})
    assert gateway.planner_inputs("seat-a") == (["move left"], None)

    def work():
        with pytest.raises(BatchAborted):
            gateway._run(seat, batch, frame, [step("key_down", key="a"), step("wait", ms=4000)])

    worker = Thread(target=work)
    worker.start()
    try:
        assert entered.wait(2)
        with seat.lock:
            gateway._control(seat, "barge_in", {})
            with pytest.raises(BatchAborted):
                gateway._begin(seat, "too-soon", time.monotonic() + 2)
    finally:
        worker.join(5)
    assert not worker.is_alive()
    assert gateway.planner_inputs("seat-a") == ([], None)
    assert calls[-1] == ("key_up", {"key": "a"})


def test_duplex_modes_are_opt_in_and_queues_are_seat_local(seat_setup):
    gateway, seat, _, _ = seat_setup
    other = replace(seat.adapter, workspace=EphemeralLinuxWorkspaceSpec("private-seat-b"))
    gateway.register_seat("seat-b", other, approval_key=KEY)
    for operation in MODES:
        with pytest.raises(SeatApprovalError, match="disabled"):
            gateway._control(gateway._seats["seat-b"], operation, {"text": "inspect"})
    gateway._control(seat, "turn_queue", {"text": "next goal"})
    assert gateway.planner_inputs("seat-b") == ([], None)
    assert gateway.planner_inputs("seat-a") == ([], "next goal")


def test_loop_signature_distinguishes_gestures_and_refuses_cycles(seat_setup):
    _, seat, _, _ = seat_setup
    for target in range(4):
        seat.loop_check(step("drag", x=0, y=0, to_x=target, to_y=1, button="left", duration_ms=20))
        seat.loop_check(step("wait", ms=target + 1))
    click = step("click", x=2, y=3, button="left")
    chord = step("key_chord", keys=["Shift", "a"])
    for gesture in (click, chord, click, chord, click):
        seat.loop_check(gesture)
    with pytest.raises(BatchAborted, match="cycle"):
        seat.loop_check(chord)


def test_tls_auth_approval_dispatch_and_disconnect(tls, seat_setup):
    gateway, seat, calls, _ = seat_setup

    async def scenario():
        server = await gateway.start()
        async with server:
            port = server.sockets[0].getsockname()[1]
            context = ssl.create_default_context(cafile=tls["certfile"])

            async def connect(token):
                reader, writer = await asyncio.open_connection(
                    "127.0.0.1",
                    port,
                    ssl=context,
                    server_hostname="localhost",
                )
                writer.write(token + b"\n")
                await writer.drain()
                return reader, writer

            for token in (b"", b"wrong"):
                reader, writer = await connect(token)
                assert await reader.readline() == b""
                writer.close()
                await writer.wait_closed()

            reader, writer = await connect(TOKEN.encode())
            nonce = 0

            async def send(op, *, read=True, key=KEY, session="session", **fields):
                nonlocal nonce
                nonce += 1
                approval = ReconnectEnvelope.issue(
                    key, "seat-a", session, str(nonce), seat.generation
                )
                writer.write(
                    json.dumps(dict(op=op, approval=vars(approval), **fields)).encode() + b"\n"
                )
                await writer.drain()
                if read:
                    return json.loads(await reader.readline())
                return None

            assert "error" in await send("observe", key=b"z" * 32)
            frame = (await send("observe"))["freshness"]
            assert "error" in await send("observe", session="other")
            for action in ("host_shortcut", "bg_subtask"):
                reply = await send("batch", req_id=action, freshness=frame, actions=[step(action)])
                assert "error" in reply
            assert not calls
            assert "accepted" in await send("cancel_batch", req_id="late")
            reply = await send("batch", req_id="late", freshness=frame, actions=[])
            assert "error" in reply
            approved = await send(
                "batch",
                req_id="approved",
                freshness=frame,
                actions=[step("key_chord", keys=["Shift", "a"])],
            )
            assert approved["completed"] == 1
            assert calls == [
                ("key_down", {"key": "Shift"}),
                ("key_down", {"key": "a"}),
                ("key_up", {"key": "a"}),
                ("key_up", {"key": "Shift"}),
            ]
            calls.clear()
            frame = (await send("observe"))["freshness"]
            await send(
                "batch",
                read=False,
                req_id="disconnect",
                freshness=frame,
                actions=[
                    step("key_down", key="Shift"),
                    step("button_down", button="left"),
                    step("wait", ms=5000),
                ],
            )
            while len(calls) < 2:
                await asyncio.sleep(0.005)
            writer.close()
            await writer.wait_closed()
            while seat.active is not None:
                await asyncio.sleep(0.005)
            assert [name for name, _ in calls] == ["key_down", "button_down", "button_up", "key_up"]

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_harness_entry_point_builds_duplex_gateway(monkeypatch):
    from src.cua import linux_sandbox_harness as harness
    from src.cua import qwendive_duplex_gateway as gw

    seen = {}

    class Fake:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(gw, "QwendiveDuplexGateway", Fake)
    built = harness.build_duplex_gateway(auth_token="t", certfile="c", keyfile="k")
    assert isinstance(built, Fake)
    assert seen == {
        "auth_token": "t",
        "certfile": "c",
        "keyfile": "k",
        "bind_host": "127.0.0.1",
    }
