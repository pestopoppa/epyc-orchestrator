import asyncio
import hashlib
import json
import socket
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, closing
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from src.backends import serving_calls
from src.telemetry import (
    ConformanceError,
    SSERecording,
    TTFTParity,
    emit_if_enabled,
    get_wal_sink,
    reap_older_than,
    verify_disconnect,
    verify_flag_off,
    verify_rollback,
    verify_sse,
    verify_wal_recovery,
)
from src.telemetry import wal_sink

_FLAG = "ORCHESTRATOR_FEATURE_WAL_TELEMETRY"
_PREFACE = b": keepalive\r\n\r\ndata: metadata\r\n\r\n"
_FIRST = b"event: token\r\ndata: token A\r\n\r\n"
_SECOND = b"data: token B\n\n"
_DONE = b"data: [DONE]\n\n"
_BODY = _PREFACE + _FIRST + _SECOND + _DONE


def test_serving_wal_flag_off_and_on(tmp_path, monkeypatch):
    legacy = tmp_path / "calls.jsonl"
    record = {"schema": serving_calls.SCHEMA, "outcome": "ok", "text": "é"}
    canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    expected_record = {
        **record,
        "record_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
    }
    expected = (
        json.dumps(expected_record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()
    log_dir = tmp_path / "wal"
    monkeypatch.setenv(serving_calls.LOG_ENV, str(legacy))
    monkeypatch.setattr(serving_calls, "_feed_serving_params", lambda _: None)
    monkeypatch.setattr(wal_sink, "_sink", None)

    def unexpected_config():
        pytest.fail("disabled WAL looked up configuration")

    with monkeypatch.context() as off:
        off.setattr("src.config.get_config", unexpected_config)
        for flag in (None, "0"):
            if flag is None:
                off.delenv(_FLAG, raising=False)
            else:
                off.setenv(_FLAG, flag)
            assert serving_calls.write_record(record)
            verify_flag_off(expected, legacy.read_bytes())
            assert get_wal_sink() is None
            assert reap_older_than(3600) == 0
            legacy.unlink()
        assert wal_sink._sink is None
        assert not log_dir.exists()

    entered = threading.Event()
    release = threading.Event()
    writer_ids = []

    def config():
        writer_ids.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release WAL configuration lookup")
        return SimpleNamespace(paths=SimpleNamespace(log_dir=log_dir))

    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setattr("src.config.get_config", config)
    try:
        assert serving_calls.write_record(record)
        assert entered.wait(2)
        assert writer_ids != [threading.get_ident()]
        assert not log_dir.exists()
        sink = get_wal_sink()
        assert sink is not None and sink is get_wal_sink()
        verify_flag_off(expected, legacy.read_bytes())
        release.set()
        assert sink.flush(5)
        assert reap_older_than(3600) == 0
        monkeypatch.setenv(_FLAG, "0")
        assert serving_calls.write_record(record)
        emit_if_enabled("unexpected", {})
        assert sink.flush(5)
        verify_flag_off(expected * 2, legacy.read_bytes())
        with closing(sqlite3.connect(log_dir / "telemetry.db")) as conn:
            [(kind, payload)] = conn.execute("SELECT kind, payload FROM events").fetchall()
        assert kind == "serving_call"
        assert json.loads(payload) == expected_record
    finally:
        release.set()
        wal_sink._close_process_sink()


@pytest.mark.parametrize("flag", [None, "0"])
def test_disabled_emit_budget(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, flag)
    payload = {}

    def measure():
        start = time.thread_time_ns()
        for _ in range(20_000):
            emit_if_enabled("serving_call", payload)
        return (time.thread_time_ns() - start) / 20_000

    assert min(measure() for _ in range(3)) < 1000  # ns per disabled call


def test_crash_recovery_and_retention(tmp_path):
    verify_wal_recovery(tmp_path)


def _token(data):
    return data.startswith(b"token ")


def _record(ttft, *, tail=_SECOND + _DONE):
    return SSERecording(((1, _PREFACE), (ttft, _FIRST), (ttft + 1, tail)))


def test_order_and_p95_at_two_percent_budget():
    direct = _record(100)
    split = SSERecording(((1, _PREFACE), (101, _FIRST[:-1]), (102, _FIRST[-1:] + _SECOND + _DONE)))
    corpus = {str(i): (direct, split) for i in range(19)}
    corpus["outlier"] = (direct, _record(300))
    assert verify_sse(corpus, is_token=_token) == TTFTParity(100, 102)


def test_sse_token_spans_multiple_data_lines():
    stream = SSERecording(((100, b"\xef\xbb\xbfdata: token A\rdata: token B\r\r"),))
    assert verify_sse(
        {"request": (stream, stream)}, is_token=lambda data: data == b"token A\ntoken B"
    ) == TTFTParity(100, 100)


@pytest.mark.parametrize(
    ("proxy", "error"),
    [
        (_record(103), "TTFT exceeds 2%"),
        (_record(100, tail=_DONE + _SECOND), "ordering differ"),
        (_record(100, tail=_SECOND), "ordering differ"),
        (_record(100, tail=_DONE[:-1]), "incomplete frame"),
        (SSERecording(((0, _PREFACE + _DONE),)), "no token"),
    ],
)
def test_rejects_nonconforming_streams(proxy, error):
    with pytest.raises(ConformanceError, match=error):
        verify_sse({"request": (_record(100), proxy)}, is_token=_token)


def test_rejects_flag_off_byte_change():
    with pytest.raises(ConformanceError, match="flag-off output differs"):
        verify_flag_off(_BODY, _BODY.replace(b"\r\n", b"\n"))


@pytest.fixture
async def loopback():
    upstream_waiting = asyncio.Event()
    cancelled = asyncio.Event()
    requests = []

    async def direct(request):
        requests.append("direct")

        async def stream():
            yield _PREFACE + _FIRST
            if request.query_params.get("hold"):
                try:
                    upstream_waiting.set()
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            yield _SECOND + _DONE

        return StreamingResponse(stream(), media_type="text/event-stream")

    async def proxy(request):
        requests.append("proxy")

        async def stream():
            async with client.stream("GET", "/direct", params=request.query_params) as upstream:
                async for fragment in upstream.aiter_raw():
                    yield fragment

        return StreamingResponse(stream(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/direct", direct), Route("/proxy", proxy)])
    server = uvicorn.Server(
        uvicorn.Config(app, lifespan="off", ws="none", log_config=None, access_log=False)
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        task.result()
                        raise RuntimeError("loopback Uvicorn exited before startup")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", trust_env=False
            ) as client:
                yield client, upstream_waiting, cancelled, requests
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


async def test_client_disconnect_cancels_loopback_upstream(loopback):
    client, upstream_waiting, cancelled, requests = loopback

    @asynccontextmanager
    async def connect():
        async with client.stream("GET", "/proxy?hold=1") as resp:
            resp.raise_for_status()
            await upstream_waiting.wait()
            yield resp.aiter_raw()

    await verify_disconnect(connect, cancelled, timeout_s=5)
    assert requests == ["proxy", "direct"]


async def test_disconnect_gate_rejects_missing_upstream_cancel():
    @asynccontextmanager
    async def connect():
        async def fragments():
            yield _FIRST

        yield fragments()

    with pytest.raises(ConformanceError, match="upstream cancellation"):
        await verify_disconnect(connect, asyncio.Event(), timeout_s=0.01)


async def test_rollback_routes_replay_to_direct_uvicorn(loopback):
    client, _, _, requests = loopback
    target = "/direct"

    def activate_direct():
        nonlocal target
        target = "/direct"

    async def replay():
        fragments = []
        start = time.monotonic_ns()
        async with client.stream("GET", target) as resp:
            resp.raise_for_status()
            async for fragment in resp.aiter_raw():
                fragments.append((time.monotonic_ns() - start, fragment))
        return SSERecording(tuple(fragments))

    direct = await replay()
    verify_flag_off(_BODY, direct.body)
    assert requests == ["direct"]
    requests.clear()
    target = "/proxy"
    verify_flag_off(direct.body, (await replay()).body)
    assert requests == ["proxy", "direct"]
    requests.clear()
    await verify_rollback(
        active_target=lambda: target,
        activate_direct=activate_direct,
        replay=replay,
        proxy_target="/proxy",
        direct_uvicorn_target="/direct",
        direct=direct,
    )
    assert requests == ["direct"]


async def test_rollback_rejects_noop_route_change():
    async def replay():
        pytest.fail("rollback replay ran before restoring the direct target")

    with pytest.raises(ConformanceError, match="did not restore"):
        await verify_rollback(
            active_target=lambda: "/proxy",
            activate_direct=lambda: None,
            replay=replay,
            proxy_target="/proxy",
            direct_uvicorn_target="/direct",
            direct=_record(100),
        )
