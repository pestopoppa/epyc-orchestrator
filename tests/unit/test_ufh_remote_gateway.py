"""Exercise the gateway with local HTTP upstreams and isolated private files."""

import http.client
import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.server import ufh_remote_gateway as gateway

PASSWORD = "local test password"
IP = "203.0.113.10"
API_PAGE = b"""
const first = location.protocol + "//" + location.hostname + ":8000";
const second = location.protocol + '//' + location.hostname + ':8000';
"""
NAV = b"""window.__EPYC_DASHBOARDS = [{"path": "/", "port": 8100}];
a.href = location.protocol + "//" + location.hostname + ":" + e.port + e.path;
a.href = location.protocol + '//' + location.hostname + ':' + e.port + e.path;
if (!e.path || e.port == null) continue;
var isActive = (String(e.port) === port && normPath(e.path) === here);
"""


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=3)


class Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_request(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.calls.append((self.command, self.path, dict(self.headers.items()), body))
        path = self.path.partition("?")[0]
        if path in gateway.PAGES:
            self.reply("text/html", API_PAGE)
        elif path == "/nav.js":
            self.reply("application/javascript", NAV)
        elif path == "/api/dashboards":
            self.reply(
                "application/json",
                b'{"dashboards":[{"path":"/","port":8100},{"path":"/machine","port":8000}]}',
            )
        elif path == gateway.STT:
            self.reply(
                "application/json",
                b'{"text":"[BLANK_AUDIO] hello (silence) world [SOUND]",'
                b'"segments":[{"text":"[sound] hello"}]}',
            )
        elif path == gateway.TTS:
            self.stream("audio/pcm", (b"\x01\x00", b"\x02\x00"))
        elif path == "/chat/stream":
            self.stream("text/event-stream", (b"data: first\n\n", b"data: last\n\n"))
        else:
            self.reply("application/json", json.dumps({"path": self.path}).encode())

    do_GET = do_POST = handle_request

    def reply(self, content_type, data):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Set-Cookie", "upstream=untrusted")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def stream(self, content_type, blocks):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for index, block in enumerate(blocks):
            self.wfile.write(f"{len(block):x}\r\n".encode() + block + b"\r\n")
            self.wfile.flush()
            if index == 0 and self.server.stream_gate is not None:
                self.server.stream_gate.wait(timeout=5)
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *_args):
        pass


@pytest.fixture
def settings(tmp_path):
    apk = tmp_path / "apk"
    apk.mkdir()
    (apk / "latest.json").write_text('{"version":42}')
    (apk / "app-debug.apk").write_bytes(b"PK\x00\x01")
    return gateway.Settings(
        tmp_path / "private" / "auth.json",
        tmp_path / "private" / "sessions.json",
        apk,
        tmp_path / "missing_shim.py",
    )


@pytest.fixture
def app(settings):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    upstream.calls = []
    upstream.stream_gate = None
    address = upstream.server_address
    settings = replace(settings, orchestrator=address, hub=address, stt=address, tts=address)
    gateway.AuthStore(settings).rotate(PASSWORD.encode())
    with running(upstream), running(gateway.GatewayServer(("127.0.0.1", 0), settings)) as server:
        yield SimpleNamespace(server=server, upstream=upstream, settings=settings)


def request(app, method, path, *, headers=None, body=None):
    connection = http.client.HTTPConnection(*app.server.server_address, timeout=3)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        with connection.getresponse() as response:
            assert response.headers.get_all("X-Robots-Tag") == ["noindex, nofollow"]
            return response.status, response.headers, response.read()
    finally:
        connection.close()


def login(app, password=PASSWORD, *, ip=IP, proto="https"):
    return request(
        app,
        "POST",
        gateway.AUTH + "/login",
        headers={"X-Forwarded-For": f"{ip}, 127.0.0.1", "X-Forwarded-Proto": proto},
        body=json.dumps({"password": password}),
    )


@pytest.fixture
def bearer(app):
    status, _, body = login(app)
    assert status == 200
    return {"Authorization": "Bearer " + json.loads(body)["token"]}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/chat"),
        ("POST", "/chat/stream"),
        ("POST", gateway.VOICE + "/converse"),
        ("GET", gateway.VOICE + "/events/sid"),
        ("GET", gateway.VOICE + "/jobs?session_id=sid"),
        ("POST", gateway.VOICE + "/jobs/jid/cancel"),
        ("POST", gateway.STT),
        ("POST", gateway.TTS),
        ("GET", "/dashboard/api/gpu_window"),
        ("GET", "/autopilot"),
        ("GET", "/api/dashboards"),
        ("GET", "/v1/ufh/apk/latest"),
        ("GET", "/v1/ufh/apk/download"),
        ("GET", "/health"),
        ("GET", "/unknown"),
        ("HEAD", gateway.AUTH + "/ping"),
        ("OPTIONS", gateway.AUTH + "/login"),
        ("TRACE", "/health"),
        ("GET", "//v1/ufh/auth/ping"),
    ],
)
def test_requires_auth_before_routing(app, method, path):
    status, headers, body = request(app, method, path)
    assert status == 401
    assert headers["Cache-Control"] == "no-store"
    if method != "HEAD":
        assert json.loads(body) == {"error": "unauthorized"}
    assert app.upstream.calls == []


def test_ping_login_bearer_and_cookie(app):
    status, _, body = request(app, "GET", gateway.AUTH + "/ping")
    assert status == 200
    assert json.loads(body) == {"ok": True, "auth_required": True}

    status, headers, body = login(app)
    assert status == 200
    payload = json.loads(body)
    assert payload["expires_in_s"] == 2592000
    token = payload["token"]
    cookie = SimpleCookie(headers["Set-Cookie"])[gateway.COOKIE]
    assert cookie.value == token
    assert cookie["path"] == "/"
    assert cookie["httponly"] and cookie["secure"]
    assert cookie["samesite"] == "Strict"
    assert cookie["max-age"] == "2592000"

    status, headers, body = request(
        app,
        "POST",
        "/chat",
        body=b"{}",
        headers={
            "Authorization": f"Bearer {token}",
            "Cookie": f"{gateway.COOKIE}={token}",
            "X-Forwarded-For": IP,
            "X-Original-URL": "/forbidden",
            "Content-Type": "application/json",
        },
    )
    assert (status, json.loads(body)) == (200, {"path": "/chat"})
    assert headers.get("Set-Cookie") is None
    assert headers.get("Access-Control-Allow-Origin") is None
    forwarded = {name.lower() for name in app.upstream.calls[-1][2]}
    assert forwarded.isdisjoint({"authorization", "cookie", "x-forwarded-for", "x-original-url"})
    status, _, _ = request(app, "GET", "/health", headers={"Cookie": f"{gateway.COOKIE}={token}"})
    assert status == 200
    status, headers, _ = login(app, proto="http")
    assert status == 200
    assert "Secure" not in headers["Set-Cookie"]


def test_force_secure_cookie(app):
    app.server.settings = replace(app.settings, force_secure_cookie=True)
    _, headers, _ = login(app, proto="http")
    assert "Secure" in headers["Set-Cookie"]


def test_invalid_sessions_fail_closed(app, bearer):
    app.settings.sessions_file.chmod(0o644)
    assert request(app, "GET", "/health", headers=bearer)[0] == 401
    app.settings.sessions_file.chmod(0o600)
    app.settings.auth_file.unlink()
    assert request(app, "GET", "/health", headers=bearer)[0] == 401
    assert login(app)[0] == 503
    assert app.upstream.calls == []


def test_lockout_escalates_and_isolated_by_first_hop(app, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(gateway.time, "monotonic", lambda: clock[0])
    for delay in (60, 300, 1800, 1800):
        for _ in range(4):
            assert login(app, "wrong")[0] == 401
        status, headers, _ = login(app, "wrong")
        assert status == 429
        assert headers["Retry-After"] == str(delay)
        assert login(app)[0] == 429
        clock[0] += delay
    assert login(app, ip="203.0.113.11")[0] == 200
    assert login(app)[0] == 200
    assert login(app, "wrong")[0] == 401


@pytest.mark.parametrize("use_cookie", [False, True])
def test_logout_revokes(app, bearer, use_cookie):
    token = bearer["Authorization"].split()[1]
    credentials = {"Cookie": f"{gateway.COOKIE}={token}"} if use_cookie else bearer
    status, headers, body = request(app, "POST", gateway.AUTH + "/logout", headers=credentials)
    assert (status, json.loads(body)) == (200, {"ok": True})
    assert "Max-Age=0" in headers["Set-Cookie"]
    assert request(app, "GET", "/health", headers=bearer)[0] == 401
    assert request(app, "POST", gateway.AUTH + "/logout")[0] == 200


def test_session_limit_and_expiry(app, bearer, monkeypatch):
    initial = bearer["Authorization"].split()[1]
    for _ in range(8):
        status, _, body = login(app)
        assert status == 200
    latest = json.loads(body)["token"]
    sessions = json.loads(app.settings.sessions_file.read_bytes())
    assert len(sessions) == 8
    assert gateway.token_digest(initial) not in sessions
    record = sessions[gateway.token_digest(latest)]
    assert set(record) == {"created_at", "expires_at"}
    assert latest not in app.settings.sessions_file.read_text()
    assert record["expires_at"] - record["created_at"] == gateway.TTL
    assert request(app, "GET", "/health", headers=bearer)[0] == 401

    current = {"Authorization": f"Bearer {latest}"}
    assert request(app, "GET", "/health", headers=current)[0] == 200
    monkeypatch.setattr(gateway.time, "time", lambda: record["expires_at"])
    assert request(app, "GET", "/health", headers=current)[0] == 401


def test_cli_rotation_is_private_and_revokes(app, bearer):
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(gateway.__file__).resolve()),
            "--set-password-stdin",
            "--auth-file",
            str(app.settings.auth_file),
            "--sessions-file",
            str(app.settings.sessions_file),
        ],
        input=b"new password\n",
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.stdout == completed.stderr == b""
    record = json.loads(app.settings.auth_file.read_bytes())
    assert set(record) == {"salt", "hash"}
    assert bytes.fromhex(record["hash"]) == gateway.derive(
        b"new password", bytes.fromhex(record["salt"])
    )
    assert app.settings.auth_file.stat().st_mode & 0o777 == 0o600
    assert app.settings.sessions_file.stat().st_mode & 0o777 == 0o600
    assert app.settings.auth_file.parent.stat().st_mode & 0o777 == 0o700
    assert request(app, "GET", "/health", headers=bearer)[0] == 401
    assert login(app)[0] == 401
    assert login(app, "new password")[0] == 200


def test_non_loopback_requires_opt_in(settings):
    with pytest.raises(ValueError, match="allow-non-loopback"):
        gateway.GatewayServer(("0.0.0.0", 0), settings)
    with gateway.GatewayServer(("127.0.0.1", 0), settings) as server:
        assert server.server_address[0] == "127.0.0.1"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/api/internal"),
        ("GET", "/chat"),
        ("DELETE", "/chat"),
        ("POST", "/dashboard/api/arbitrary"),
        ("GET", "/dashboard/api/../health"),
        ("GET", "/dashboard/api/%2e%2e/internal"),
        ("GET", "//handoffs"),
        ("GET", "http://somewhere.test/health"),
        ("POST", "/chat/stream/"),
        ("GET", "/v1/ufh/voice/events/a/b"),
    ],
)
def test_unlisted_routes_are_not_forwarded(app, bearer, method, path):
    status, _, body = request(app, method, path, headers=bearer)
    assert (status, json.loads(body)) == (404, {"error": "not_found"})
    assert app.upstream.calls == []


@pytest.mark.parametrize("path", sorted(gateway.PAGES))
def test_dashboard_api_location_origin(app, bearer, path):
    status, headers, body = request(app, "GET", path, headers=bearer)
    assert status == 200 and headers["Content-Type"] == "text/html"
    assert body.count(b"location.origin") == 2
    assert b":8000" not in body


def test_nav_and_directory_are_same_origin(app, bearer):
    status, _, body = request(app, "GET", "/nav.js", headers=bearer)
    assert status == 200
    assert body.count(b"location.origin + e.path") == 2
    assert b'{"path": "/handoffs", "port": null}' in body
    assert b"e.port == null" not in body
    assert b"String(e.port) === port" not in body
    status, _, body = request(app, "GET", "/api/dashboards", headers=bearer)
    assert status == 200
    assert json.loads(body) == {
        "dashboards": [{"path": "/handoffs", "port": None}, {"path": "/machine", "port": None}]
    }


@pytest.mark.parametrize("path", ["/handoffs", "/handoffs/"])
def test_handoffs_maps_to_hub_root(app, bearer, path):
    status, _, body = request(app, "GET", path + "?q=hello%20world", headers=bearer)
    assert (status, json.loads(body)) == (200, {"path": "/?q=hello%20world"})


def test_authenticated_apk(app, bearer):
    status, _, body = request(app, "GET", "/v1/ufh/apk/latest", headers=bearer)
    assert (status, json.loads(body)) == (200, {"version": 42})
    status, headers, body = request(app, "GET", "/v1/ufh/apk/download", headers=bearer)
    assert (status, body) == (200, b"PK\x00\x01")
    assert headers["Content-Type"] == "application/vnd.android.package-archive"


@pytest.mark.parametrize("sse", [False, True])
def test_stt_cleanup_and_android_final_event(app, bearer, sse):
    headers = {**bearer, "Content-Type": "multipart/form-data; boundary=example"}
    if sse:
        headers["Accept"] = "text/event-stream"
    status, returned_headers, body = request(
        app, "POST", gateway.STT, headers=headers, body=b"audio input"
    )
    assert status == 200
    if sse:
        assert returned_headers["Content-Type"].startswith("text/event-stream")
        assert returned_headers["Transfer-Encoding"] == "chunked"
        assert body.startswith(b"data: ") and body.endswith(b"\n\n")
        body = body.removeprefix(b"data: ")
    result = json.loads(body)
    assert result["text"] == "hello world"
    assert result["segments"] == [{"text": "hello"}]
    if sse:
        assert result["final"] is True
    upstream = app.upstream.calls[-1]
    assert upstream[2]["accept"] == "application/json"
    assert upstream[3] == b"audio input"


def test_tts_stream_and_pins(app, bearer):
    status, headers, body = request(
        app,
        "POST",
        gateway.TTS,
        headers=bearer,
        body=json.dumps({"input": "hello", "voice": "other", "seed": 99, "response_format": "wav"}),
    )
    assert (status, body) == (200, b"\x01\x00\x02\x00")
    assert headers["Content-Type"] == "audio/pcm"
    assert headers["Transfer-Encoding"] == "chunked"
    assert json.loads(app.upstream.calls[-1][3]) == {
        "input": "hello",
        "voice": "beelzebub",
        "seed": 42,
        "response_format": "pcm",
        "stream": True,
    }


@pytest.mark.parametrize(
    ("path", "body", "first", "last"),
    [
        ("/chat/stream", b"{}", b"data: first\n\n", b"data: last\n\n"),
        (gateway.TTS, b'{"input":"hi"}', b"\x01\x00", b"\x02\x00"),
    ],
)
def test_upstream_chunks_arrive_before_stream_finishes(app, bearer, path, body, first, last):
    gate = app.upstream.stream_gate = threading.Event()
    connection = http.client.HTTPConnection(*app.server.server_address, timeout=2)
    try:
        connection.request("POST", path, body=body, headers=bearer)
        with connection.getresponse() as response:
            assert response.status == 200
            assert response.getheader("Transfer-Encoding") == "chunked"
            assert response.read(len(first)) == first
            gate.set()
            assert response.read() == last
    finally:
        gate.set()
        connection.close()


def test_shim_fallback_and_inline_dispatch(app, bearer, tmp_path):
    assert request(app, "GET", gateway.VOICE + "/jobs?session_id=sid", headers=bearer)[0] == 200
    assert app.upstream.calls[-1][1] == gateway.VOICE + "/jobs?session_id=sid"
    app.upstream.calls.clear()

    shim = tmp_path / "shim.py"
    shim.write_text(
        "def handle_chat_stream_native(h, value): h.reply(200, {'chat': value})\n"
        "def handle_voice_converse(h, value): h.reply(200, {'converse': value.decode()})\n"
        "def handle_voice_events(h, sid): h.reply(200, {'events': sid})\n"
        "def handle_voice_jobs_list(h, sid): h.reply(200, {'jobs': sid})\n"
        "def handle_voice_job_cancel(h, jid): h.reply(200, {'cancel': jid})\n"
    )
    app.server.shim = gateway.load_shim(shim)
    assert app.server.shim is not None
    for method, path, content, expected in (
        ("POST", "/chat/stream", b"{}", {"chat": {}}),
        ("POST", gateway.VOICE + "/converse", b"{}", {"converse": "{}"}),
        ("GET", gateway.VOICE + "/events/sid", None, {"events": "sid"}),
        ("GET", gateway.VOICE + "/jobs?session_id=sid", None, {"jobs": "sid"}),
        ("POST", gateway.VOICE + "/jobs/jid/cancel", None, {"cancel": "jid"}),
    ):
        status, _, body = request(app, method, path, headers=bearer, body=content)
        assert (status, json.loads(body)) == (200, expected)
    assert app.upstream.calls == []


def test_cross_origin_posts_cannot_use_browser_session(app, bearer):
    token = bearer["Authorization"].split()[1]
    headers = {
        "Host": "funnel.example",
        "Cookie": f"{gateway.COOKIE}={token}",
        "Origin": "https://other.example",
    }
    assert request(app, "POST", "/dashboard/api/autopilot_control", headers=headers)[0] == 403
    assert request(app, "POST", gateway.AUTH + "/logout", headers=headers)[0] == 403
    assert app.upstream.calls == []
    headers["Origin"] = "https://funnel.example"
    assert request(app, "POST", "/dashboard/api/autopilot_control", headers=headers)[0] == 200


def test_forwarded_client_ip_is_trusted_only_from_loopback():
    handler = object.__new__(gateway.GatewayHandler)
    handler.headers = {"X-Forwarded-For": f"{IP}, 127.0.0.1"}
    handler.client_address = ("192.0.2.1", 1234)
    assert handler.client_ip() == "192.0.2.1"
    handler.client_address = ("::ffff:127.0.0.1", 1234)
    assert handler.client_ip() == IP
    handler.headers = {"X-Forwarded-For": "invalid, 203.0.113.10"}
    assert handler.client_ip() == "127.0.0.1"
