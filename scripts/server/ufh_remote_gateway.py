#!/usr/bin/env python3
"""Authenticated HTTP gateway for a local Tailscale Funnel backend."""

import argparse
import fcntl
import hashlib
import hmac
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import stat
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

TTL = 30 * 24 * 60 * 60
ITERATIONS = 600_000
MAX_SESSIONS = 8
LOCKOUTS = (60, 300, 1800)
AUTH_LIMIT = 8192
BODY_LIMIT = 64 * 1024 * 1024
REWRITE_LIMIT = 8 * 1024 * 1024
COOKIE = "ufh_session"
AUTH = "/v1/ufh/auth"
VOICE = "/v1/ufh/voice"
STT = "/v1/audio/transcriptions"
TTS = "/v1/audio/speech"
PAGES = {"/autopilot", "/machine", "/cockpit", "/gpu-window"}
HUB_APIS = {
    "/api/" + name
    for name in (
        "handoff_board handoff_detail handoff_timeline handoff_graph loop loop/health dashboards "
        "bus queue outcome gpu_window pipeline pipeline/health akflow akflow/health bw_census "
        "bw_census/health accumulator_surfaces accumulator_surfaces/health health"
    ).split()
}
ORCH_POST = {
    "/chat",
    "/v1/ufh/cancel",
    "/v1/ufh/feedback",
    "/v1/ufh/documents",
    "/dashboard/api/autopilot_control",
}
ORCH_GET = {"/health", "/v1/ufh/drawer/status"}
APK = {
    "/v1/ufh/apk/latest": ("latest.json", "application/json"),
    "/v1/ufh/apk/download": ("app-debug.apk", "application/vnd.android.package-archive"),
}
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
DIGEST = re.compile(r"[a-f0-9]{64}")
PATH = re.compile(r"/(?:[A-Za-z0-9_.~-]+/)*[A-Za-z0-9_.~-]*")
VOICE_EVENTS = re.compile(VOICE + r"/events/([A-Za-z0-9_.~-]+)")
VOICE_CANCEL = re.compile(VOICE + r"/jobs/([A-Za-z0-9_.~-]+)/cancel")
JS_HOST = (
    r"""(?:window\.)?location\.protocol\s*\+\s*(["'])//\1\s*\+\s*(?:window\.)?location\.hostname"""
)
API_BASE = re.compile(JS_HOST + r"""\s*\+\s*(["']):8000\2""")
NAV_BASE = re.compile(JS_HOST + r"""\s*\+\s*(["']):\2\s*\+\s*e\.port""")
NAV_REGISTRY = re.compile(r"(?m)^(window\.__EPYC_DASHBOARDS\s*=\s*)(\[.*\]);$")
STT_NOISE = re.compile(r"\s*(?:\[BLANK_AUDIO\]|\(silence\)|\[SOUND\])\s*", re.IGNORECASE)
REQUEST_HEADERS = {"accept", "content-type", "range", "if-range"}
RESPONSE_HEADERS = {
    "content-type",
    "content-encoding",
    "content-disposition",
    "content-range",
    "accept-ranges",
    "x-accel-buffering",
    "x-stream-lane",
}


@dataclass(frozen=True)
class Settings:
    auth_file: Path
    sessions_file: Path
    apk_dir: Path
    shim_path: Path
    force_secure_cookie: bool = False
    orchestrator: tuple[str, int] = ("127.0.0.1", 8000)
    hub: tuple[str, int] = ("127.0.0.1", 8100)
    stt: tuple[str, int] = ("127.0.0.1", 9000)
    tts: tuple[str, int] = ("127.0.0.1", 9002)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False).encode("utf-8")


def read_private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise OSError("invalid private file permissions")
        data = stream.read(16385)
        if len(data) > 16384:
            raise ValueError("private file too large")
        return json.loads(data)


def write_private(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def derive(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password, salt, ITERATIONS)


def token_digest(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def read_password(path):
    record = read_private(path)
    if (
        not isinstance(record, dict)
        or set(record) != {"salt", "hash"}
        or not all(isinstance(value, str) and DIGEST.fullmatch(value) for value in record.values())
    ):
        raise ValueError("invalid password record")
    return bytes.fromhex(record["salt"]), bytes.fromhex(record["hash"])


@dataclass
class LoginAttempts:
    failures: int = 0
    tier: int = 0
    locked_until: float = 0
    last_failure: float = 0


class AuthStore:
    def __init__(self, settings):
        self.settings = settings
        self.login_lock = threading.Lock()
        self.attempts = {}

    @contextmanager
    def transaction(self):
        # The directory inode survives atomic file replacement and lets the CLI
        # and a running gateway serialize password rotation with session writes.
        fd = os.open(self.settings.auth_file.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def rotate(self, password):
        salt = secrets.token_bytes(32)
        record = {"salt": salt.hex(), "hash": derive(password, salt).hex()}
        self.settings.auth_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.transaction():
            write_private(self.settings.sessions_file, {})
            write_private(self.settings.auth_file, record)

    def active_sessions(self, now):
        try:
            sessions = read_private(self.settings.sessions_file)
        except FileNotFoundError:
            return {}
        if not isinstance(sessions, dict) or len(sessions) > MAX_SESSIONS:
            raise ValueError("invalid session store")
        active = {}
        for digest, record in sessions.items():
            if not DIGEST.fullmatch(digest) or not isinstance(record, dict):
                raise ValueError("invalid session record")
            if set(record) != {"created_at", "expires_at"} or any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in record.values()
            ):
                raise ValueError("invalid session dates")
            created, expires = record["created_at"], record["expires_at"]
            if expires != created + TTL:
                raise ValueError("invalid session lifetime")
            if created <= now < expires:
                active[digest] = record
        return active

    def valid(self, token):
        if not token:
            return False
        with self.transaction():
            read_password(self.settings.auth_file)
            return token_digest(token) in self.active_sessions(time.time())

    def revoke(self, token):
        if token:
            with self.transaction():
                sessions = self.active_sessions(time.time())
                if sessions.pop(token_digest(token), None) is not None:
                    write_private(self.settings.sessions_file, sessions)

    def login(self, ip, password):
        with self.login_lock:
            now = time.monotonic()
            if ip not in self.attempts and len(self.attempts) >= 4096:
                self.attempts = {
                    key: value
                    for key, value in self.attempts.items()
                    if now - value.last_failure < 86400
                }
                if len(self.attempts) >= 4096:
                    return None, 60
            attempt = self.attempts.get(ip) or LoginAttempts()
            if now < attempt.locked_until:
                return None, math.ceil(attempt.locked_until - now)
            if now - attempt.last_failure >= 86400:
                attempt = LoginAttempts()
            with self.transaction():
                salt, expected = read_password(self.settings.auth_file)
                if hmac.compare_digest(derive(password, salt), expected):
                    wall_time = time.time()
                    sessions = self.active_sessions(wall_time)
                    if len(sessions) >= MAX_SESSIONS:
                        oldest = min(sessions, key=lambda key: sessions[key]["created_at"])
                        del sessions[oldest]
                    token = secrets.token_urlsafe(32)
                    sessions[token_digest(token)] = {
                        "created_at": wall_time,
                        "expires_at": wall_time + TTL,
                    }
                    write_private(self.settings.sessions_file, sessions)
                    self.attempts.pop(ip, None)
                    return token, 0
            attempt.failures += 1
            attempt.last_failure = time.monotonic()
            self.attempts[ip] = attempt
            if attempt.failures == 5:
                delay = LOCKOUTS[attempt.tier]
                attempt.locked_until = attempt.last_failure + delay
                attempt.tier = min(attempt.tier + 1, len(LOCKOUTS) - 1)
                attempt.failures = 0
                return None, delay
            return None, 0


def load_shim(path):
    spec = importlib.util.spec_from_file_location("_ufh_gateway_voice_shim", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        for name in (
            "handle_chat_stream_native",
            "handle_voice_converse",
            "handle_voice_events",
            "handle_voice_jobs_list",
            "handle_voice_job_cancel",
        ):
            if not callable(getattr(module, name)):
                raise TypeError("invalid voice shim")
    except Exception:
        sys.modules.pop(spec.name, None)
        return None
    return module


def route(method, path):
    if method == "POST":
        if path in ORCH_POST:
            return "orchestrator"
        if path in {"/chat/stream", VOICE + "/converse"} or VOICE_CANCEL.fullmatch(path):
            return "shim"
        if path == STT:
            return "stt"
        if path == TTS:
            return "tts"
    if method == "GET":
        if path in ORCH_GET or (path.startswith("/dashboard/api/") and path != "/dashboard/api/"):
            return "orchestrator"
        if path == VOICE + "/jobs" or VOICE_EVENTS.fullmatch(path):
            return "shim"
        if path in APK:
            return "apk"
        if path in PAGES | HUB_APIS | {
            "/handoffs",
            "/handoffs/",
            "/bus",
            "/nav.js",
        } or path.startswith("/amd-ai-lab/"):
            return "hub"
    return None


def rewrite_dashboard_entries(entries):
    if not isinstance(entries, list):
        raise ValueError("invalid dashboard directory")
    for entry in entries:
        if isinstance(entry, dict) and "path" in entry:
            if entry["path"] == "/":
                entry["path"] = "/handoffs"
            entry["port"] = None


def rewrite_hub(path, data):
    if path == "/api/dashboards":
        payload = json.loads(data)
        rewrite_dashboard_entries(payload["dashboards"] if isinstance(payload, dict) else payload)
        return json_bytes(payload)
    script = data.decode("utf-8")
    if path in PAGES:
        return API_BASE.sub("location.origin", script).encode("utf-8")

    def rewrite_registry(match):
        entries = json.loads(match[2])
        rewrite_dashboard_entries(entries)
        return match[1] + json_bytes(entries).decode("ascii") + ";"

    script = NAV_REGISTRY.sub(rewrite_registry, script)
    script = NAV_BASE.sub("location.origin", script)
    script = script.replace(" || e.port == null", "")
    script = script.replace("String(e.port) === port && ", "")
    return script.encode("utf-8")


def clean_transcript(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise ValueError("invalid transcription")
    payload["text"] = STT_NOISE.sub(" ", payload["text"]).strip()
    for segment in payload.get("segments") or []:
        if isinstance(segment, dict) and isinstance(segment.get("text"), str):
            segment["text"] = STT_NOISE.sub(" ", segment["text"]).strip()
    return json_bytes(payload)


class RequestError(Exception):
    def __init__(self, status, code):
        self.status = status
        self.code = code


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def setup(self):
        super().setup()
        self.response_started = False

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.request_version == "HTTP/0.9":
            self.request_version = "HTTP/1.0"
        return True

    def log_message(self, *_args):
        # The request line and exception details can contain credentials.
        pass

    def send_header(self, keyword, value):
        if keyword.lower() not in {"x-robots-tag", "cache-control"}:
            super().send_header(keyword, value)

    def end_headers(self):
        super().send_header("X-Robots-Tag", "noindex, nofollow")
        super().send_header("Cache-Control", "no-store")
        super().end_headers()
        self.response_started = True

    def handle_expect_100(self):
        # A body is accepted only after dispatch authenticates and allows the route.
        return True

    def __getattr__(self, name):
        if name.startswith("do_"):
            return self.dispatch
        raise AttributeError(name)

    def reply(self, status, payload, headers=()):
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def body(self, limit=BODY_LIMIT):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) > 1:
            raise RequestError(400, "invalid_body")
        if not lengths:
            return b""
        if not re.fullmatch(r"[0-9]{1,12}", lengths[0]):
            raise RequestError(400, "invalid_body")
        length = int(lengths[0])
        if length > limit:
            raise RequestError(413, "body_too_large")
        if self.headers.get("Expect", "").lower() == "100-continue":
            self.send_response_only(100)
            super().send_header("X-Robots-Tag", "noindex, nofollow")
            super().end_headers()
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestError(400, "invalid_body")
        return body

    def json_body(self, limit=BODY_LIMIT):
        try:
            payload = json.loads(self.body(limit))
            if isinstance(payload, dict):
                return payload
        except (ValueError, RecursionError):
            pass
        raise RequestError(400, "invalid_json")

    def client_ip(self):
        peer = ipaddress.ip_address(self.client_address[0])
        mapped = getattr(peer, "ipv4_mapped", None)
        if mapped is not None:
            peer = mapped
        if peer.is_loopback:
            first_hop = self.headers.get("X-Forwarded-For", "").split(",", 1)[0].strip()
            try:
                forwarded = ipaddress.ip_address(first_hop)
                return str(getattr(forwarded, "ipv4_mapped", None) or forwarded)
            except ValueError:
                pass
        return str(peer)

    def token(self):
        headers = self.headers.get_all("Authorization", [])
        if headers:
            if len(headers) == 1:
                parts = headers[0].split()
                if len(parts) == 2 and parts[0].lower() == "bearer" and TOKEN.fullmatch(parts[1]):
                    return parts[1]
            return None
        values = self.headers.get_all("Cookie", [])
        jar = SimpleCookie()
        try:
            jar.load("; ".join(values))
        except CookieError:
            return None
        morsel = jar.get(COOKIE)
        return morsel.value if morsel and TOKEN.fullmatch(morsel.value) else None

    def session_cookie(self, token="", age=0):
        cookie = f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={age}"
        if (
            self.server.settings.force_secure_cookie
            or self.headers.get("X-Forwarded-Proto", "").strip().lower() == "https"
        ):
            cookie += "; Secure"
        return ("Set-Cookie", cookie)

    def dispatch(self):
        self.close_connection = True
        try:
            # BaseHTTPRequestHandler normalizes a leading // in self.path.
            # Route against the original request target and reject ambiguity.
            target = self.requestline.split()[1]
            path, separator, query = target.partition("?")
            public = {
                ("GET", AUTH + "/ping"),
                ("POST", AUTH + "/login"),
                ("POST", AUTH + "/logout"),
            }
            key = self.command, target
            if key not in public:
                try:
                    valid = self.server.auth.valid(self.token())
                except (OSError, ValueError, OverflowError, RecursionError):
                    valid = False
                if not valid:
                    self.reply(401, {"error": "unauthorized"})
                    return
            if self.command == "POST" and key in public:
                self.check_origin()
            if key == ("GET", AUTH + "/ping"):
                self.reply(200, {"ok": True, "auth_required": True})
            elif key == ("POST", AUTH + "/login"):
                self.login()
            elif key == ("POST", AUTH + "/logout"):
                try:
                    self.server.auth.revoke(self.token())
                except FileNotFoundError:
                    pass
                self.reply(200, {"ok": True}, (self.session_cookie(),))
            elif (
                PATH.fullmatch(path)
                and not {".", ".."}.intersection(path.split("/"))
                and not re.search(r"[^!-~]|#", query)
            ):
                self.forward(path, separator + query)
            else:
                raise RequestError(404, "not_found")
        except RequestError as error:
            self.reply(error.status, {"error": error.code})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            # Any failure after headers truncates the stream without a terminal chunk.
            if not self.response_started:
                self.reply(502, {"error": "gateway_unavailable"})

    def check_origin(self):
        origins = self.headers.get_all("Origin", [])
        host = self.headers.get("Host", "").lower()
        if (
            self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}
            or origins
            and (
                len(origins) != 1 or origins[0].lower() not in {f"https://{host}", f"http://{host}"}
            )
        ):
            raise RequestError(403, "cross_origin")

    def login(self):
        password = self.json_body(AUTH_LIMIT).get("password")
        try:
            if not isinstance(password, str) or not password:
                raise ValueError
            encoded = password.encode("utf-8")
        except ValueError:
            raise RequestError(400, "invalid_password") from None
        try:
            token, delay = self.server.auth.login(self.client_ip(), encoded)
        except (OSError, ValueError, OverflowError, RecursionError):
            raise RequestError(503, "auth_unavailable") from None
        if delay:
            self.reply(429, {"error": "rate_limited"}, (("Retry-After", str(delay)),))
        elif token:
            self.reply(
                200, {"token": token, "expires_in_s": TTL}, (self.session_cookie(token, TTL),)
            )
        else:
            self.reply(401, {"error": "unauthorized"})

    def forward(self, path, query):
        destination = route(self.command, path)
        if destination is None:
            raise RequestError(404, "not_found")
        if self.command == "POST":
            self.check_origin()
        if destination == "apk":
            self.serve_apk(path)
            return
        if destination == "shim":
            if self.server.shim is not None:
                self.dispatch_shim(path, query)
                return
            destination = "orchestrator"
        target = "/" if path in {"/handoffs", "/handoffs/"} else path
        self.proxy(destination, path, target + query)

    def dispatch_shim(self, path, query):
        shim = self.server.shim
        if path == "/chat/stream":
            shim.handle_chat_stream_native(self, self.json_body())
        elif path == VOICE + "/converse":
            shim.handle_voice_converse(self, self.body())
        elif path == VOICE + "/jobs":
            params = parse_qs(query.removeprefix("?"), max_num_fields=100)
            session_id = params.get("session_id", [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_.~-]{1,256}", session_id):
                raise RequestError(400, "invalid_session_id")
            shim.handle_voice_jobs_list(self, session_id)
        elif events := VOICE_EVENTS.fullmatch(path):
            shim.handle_voice_events(self, events[1])
        elif cancel := VOICE_CANCEL.fullmatch(path):
            shim.handle_voice_job_cancel(self, cancel[1])

    def serve_apk(self, path):
        name, content_type = APK[path]
        try:
            fd = os.open(self.server.settings.apk_dir / name, os.O_RDONLY | os.O_NONBLOCK)
        except FileNotFoundError:
            raise RequestError(404, "not_found") from None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise RequestError(404, "not_found")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(info.st_size))
            self.send_header("Connection", "close")
            if name.endswith(".apk"):
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            remaining = info.st_size
            while remaining and (block := stream.read(min(remaining, 65536))):
                self.wfile.write(block)
                remaining -= len(block)

    def proxy(self, destination, path, target):
        nominated = {
            field.strip().lower()
            for header in self.headers.get_all("Connection", [])
            for field in header.split(",")
        }
        headers = {
            key: self.headers[key]
            for key in REQUEST_HEADERS - nominated
            if len(self.headers.get_all(key, [])) == 1
        }
        headers["Accept-Encoding"] = "identity"
        headers["Connection"] = "close"
        body = None
        if destination == "tts":
            payload = self.json_body(REWRITE_LIMIT)
            payload.update(voice="beelzebub", seed=42, response_format="pcm", stream=True)
            try:
                body = json_bytes(payload)
            except ValueError:
                raise RequestError(400, "invalid_json") from None
            headers["content-type"] = "application/json"
        elif self.command == "POST":
            body = self.body()
        if destination == "stt":
            headers["accept"] = "application/json"
        rewrite = path in PAGES or path in {"/api/dashboards", "/nav.js", STT}
        if rewrite:
            headers.pop("range", None)
            headers.pop("if-range", None)
        with_upstream = http.client.HTTPConnection(
            *getattr(self.server.settings, destination), timeout=300
        )
        try:
            with_upstream.request(self.command, target, body=body, headers=headers)
            with with_upstream.getresponse() as response:
                if 300 <= response.status < 400 or response.status < 200:
                    raise RequestError(502, "unexpected_upstream_status")
                if 200 <= response.status < 300 and rewrite:
                    self.transformed(path, response)
                else:
                    self.relay(response)
        finally:
            with_upstream.close()

    def transformed(self, path, response):
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise RequestError(502, "unexpected_upstream_encoding")
        data = response.read(REWRITE_LIMIT + 1)
        if len(data) > REWRITE_LIMIT or response.length:
            raise RequestError(502, "invalid_upstream_body")
        content_type = response.getheader("Content-Type", "application/json")
        if path == STT:
            transcript = json.loads(data)
            data = clean_transcript(transcript)
            content_type = "application/json"
            if any(
                item.split(";", 1)[0].strip().lower() == "text/event-stream"
                for item in self.headers.get("Accept", "").split(",")
            ):
                transcript["final"] = True
                event = b"data: " + json_bytes(transcript) + b"\n\n"
                content_type = "text/event-stream; charset=utf-8"
                if self.request_version == "HTTP/1.1":
                    self.proxy_headers(response.status, content_type, chunked=True)
                    self.chunk(event)
                    self.chunk(b"")
                else:
                    self.proxy_headers(response.status, content_type, length=len(event))
                    self.wfile.write(event)
                return
        else:
            data = rewrite_hub(path, data)
        self.proxy_headers(response.status, content_type, length=len(data))
        self.wfile.write(data)

    def proxy_headers(self, status, content_type, *, chunked=False, length=None, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        elif length is not None:
            self.send_header("Content-Length", str(length))
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()

    def chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def relay(self, response):
        nominated = {
            field.strip().lower() for field in response.getheader("Connection", "").split(",")
        }
        headers = [
            (key, value)
            for key, value in response.getheaders()
            if key.lower() in RESPONSE_HEADERS - nominated - {"content-type"}
        ]
        content_type = response.getheader("Content-Type", "application/octet-stream")
        has_body = response.status not in {204, 205}
        chunked = has_body and self.request_version == "HTTP/1.1"
        self.proxy_headers(response.status, content_type, chunked=chunked, headers=headers)
        if has_body:
            while block := response.read1(65536):
                if chunked:
                    self.chunk(block)
                else:
                    self.wfile.write(block)
                    self.wfile.flush()
            if chunked and not response.length:
                self.chunk(b"")


class GatewayServer(ThreadingHTTPServer):
    def __init__(self, address, settings, *, allow_non_loopback=False):
        ip = ipaddress.ip_address(address[0])
        if not ip.is_loopback and not allow_non_loopback:
            raise ValueError("non-loopback binding requires --allow-non-loopback")
        if ip.version == 6:
            self.address_family = socket.AF_INET6
        self.settings = settings
        self.auth = AuthStore(settings)
        self.shim = load_shim(settings.shim_path)
        super().__init__(address, GatewayHandler)

    def handle_error(self, request, client_address):
        # Avoid dumping request or shim exception details to the service journal.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1", help="IP address to listen on")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--force-secure-cookie", action="store_true")
    parser.add_argument("--set-password-stdin", action="store_true")
    for flag, env, default in (
        ("auth-file", "UFH_REMOTE_AUTH_FILE", "/mnt/raid0/llm/secrets/ufh_remote_auth.json"),
        (
            "sessions-file",
            "UFH_REMOTE_SESSIONS_FILE",
            "/mnt/raid0/llm/secrets/ufh_remote_sessions.json",
        ),
        ("apk-dir", "UFH_REMOTE_APK_DIR", "/mnt/raid0/llm/artifacts/ufh"),
        ("voice-shim", "UFH_REMOTE_VOICE_SHIM", "/mnt/raid0/llm/tmp/ufh_voice_proxy_shim.py"),
    ):
        parser.add_argument("--" + flag, type=Path, default=os.environ.get(env, default))
    args = parser.parse_args()
    settings = Settings(
        args.auth_file,
        args.sessions_file,
        args.apk_dir,
        args.voice_shim,
        args.force_secure_cookie,
    )
    if settings.auth_file.resolve() == settings.sessions_file.resolve():
        parser.error("password and session files must be distinct")
    if args.set_password_stdin:
        password = sys.stdin.buffer.readline(AUTH_LIMIT + 1).removesuffix(b"\n").removesuffix(b"\r")
        if not password or len(password) > AUTH_LIMIT - 32:
            parser.error("password is empty or too long")
        try:
            decoded = password.decode("utf-8")
            if len(json_bytes({"password": decoded})) > AUTH_LIMIT:
                parser.error("password is too long")
            AuthStore(settings).rotate(password)
        except (OSError, ValueError):
            parser.exit(1, "Could not initialize authentication files.\n")
        return
    try:
        with GatewayServer(
            (args.bind, args.port), settings, allow_non_loopback=args.allow_non_loopback
        ) as server:
            server.serve_forever()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not start gateway: {error}\n")


if __name__ == "__main__":
    main()
