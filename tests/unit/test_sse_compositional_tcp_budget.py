"""Model-free loopback TCP tests: staged 413 shutdown, end-event errors, byte budgets."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from src.api.routes import passthrough as pt
from src.api.streaming_bridge import ByteBoundedChannel, ByteBudgetExceeded

_413 = (b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")


def _refusing_server(use_staged: bool, upload_unread: list):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def run():
        conn, _ = srv.accept()
        conn.settimeout(2)
        conn.recv(4096)  # headers only; the upload body stays unread
        conn.sendall(_413)
        if use_staged:
            upload_unread.append(pt.staged_refusal_shutdown(conn, drain_timeout_s=1.5))
        else:
            conn.close()
        srv.close()

    threading.Thread(target=run, daemon=True).start()
    return srv.getsockname()[1]


def _upload(port: int) -> bytes:
    c = socket.create_connection(("127.0.0.1", port), timeout=3)
    c.sendall(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 3000000\r\n\r\n")
    reply = b""
    try:
        c.settimeout(0.3)
        try:  # client is still streaming the large body when the refusal lands
            for _ in range(40):
                c.sendall(b"x" * 65536)
        except OSError:
            pass
        c.settimeout(3)
        while chunk := c.recv(4096):
            reply += chunk
            if reply.endswith(b"{}"):
                break
    except OSError:
        pass
    finally:
        c.close()
    return reply


def test_staged_shutdown_delivers_413_during_large_upload():
    drained: list = []
    reply = _upload(_refusing_server(True, drained))
    assert reply.startswith(b"HTTP/1.1 413")
    time.sleep(0.1)
    assert drained and drained[0] > 0


def test_staged_shutdown_drain_is_bounded():
    a, b = socket.socketpair()
    b.sendall(b"x" * 100000)
    assert pt.staged_refusal_shutdown(a, drain_cap=4096, drain_timeout_s=0.5) <= 4096
    b.close()


def _call():
    return SimpleNamespace(cancel=threading.Event(), client_disconnected=False)


def test_channel_blocks_slow_consumer_and_releases_on_cancel():
    async def go():
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        ch = ByteBoundedChannel(loop, cancel, max_buffered=10)
        results: list = []

        def producer():
            for _ in range(5):
                results.append(ch.put("data", b"x" * 8, 8, poll_s=0.01))

        t = threading.Thread(target=producer)
        t.start()
        await asyncio.sleep(0.2)
        assert ch.buffered <= 16 and t.is_alive()  # parked, not unbounded
        cancel.set()
        await loop.run_in_executor(None, t.join, 2)
        assert not t.is_alive()
        assert results[-1] is False
    asyncio.run(go())


def test_channel_cumulative_cap_raises_and_cancels():
    async def go():
        cancel = threading.Event()
        ch = ByteBoundedChannel(asyncio.get_running_loop(), cancel, max_buffered=100, max_total=10)
        ch.put("data", b"x" * 8, 8)
        with pytest.raises(ByteBudgetExceeded):
            ch.put("data", b"x" * 8, 8)
        assert cancel.is_set()
    asyncio.run(go())


def test_channel_close_releases_blocked_producer_and_drops_bytes():
    async def go():
        loop = asyncio.get_running_loop()
        ch = ByteBoundedChannel(loop, threading.Event(), max_buffered=4)
        ch.put("data", b"xxxx", 4)
        t = threading.Thread(target=lambda: ch.put("data", b"yy", 2, poll_s=0.01))
        t.start()
        await asyncio.sleep(0.05)
        ch.close()
        await loop.run_in_executor(None, t.join, 2)
        assert not t.is_alive() and ch.buffered == 0
    asyncio.run(go())


def test_channel_control_items_never_block_and_order_preserved():
    async def go():
        ch = ByteBoundedChannel(asyncio.get_running_loop(), threading.Event(), max_buffered=1)
        ch.put("data", b"a", 1)
        ch.put("end", None)
        assert (await ch.get())[0] == "data"
        assert await ch.get() == ("end", None)
    asyncio.run(go())


def test_end_event_exception_not_clean_eof_in_body_iter_source():
    import inspect
    src = inspect.getsource(pt._passthrough)
    assert "raise payload" in src and "queue.close()" in src
