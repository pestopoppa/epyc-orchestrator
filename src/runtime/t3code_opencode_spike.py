"""Offline-only T3/OpenCode spike. Run with python -m src.runtime.t3code_opencode_spike."""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import platform
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import TYPE_CHECKING
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.harness.t3code_opencode_probe import (
    ProbeRefused,
    authorize_dispatch,
    isolated_t3code_home,
    reject_managed_codex,
)

if TYPE_CHECKING:
    from src.reviewer.t3code_evidence_boundary import AuditRecord

OPENCODE = Path("/usr/local/share/npm-global/bin/opencode")
CHAT_PATH = "/v1/chat/completions"
COMPACTION = {"auto": False, "background": False}
ERROR = {"error": {"message": "spike synthetic upstream failure", "type": "server_error"}}
TOOLS = ("read", "bash")
TOOL_IDS = ("call_spike_read", "call_spike_denied")


@dataclass(frozen=True)
class Workspace:
    root: Path
    worktree: Path
    env: dict[str, str]


@contextmanager
def isolated_workspace(provider: str = "opencode") -> Iterator[Workspace]:
    if provider != "opencode":
        raise ProbeRefused("managed T3 Codex is unsupported: it removes OPENAI_BASE_URL")
    reject_managed_codex()
    with tempfile.TemporaryDirectory(prefix="t3code-opencode-", dir="/tmp") as directory:
        root = Path(directory).resolve()
        home = root / "home"
        env = {
            "PATH": os.defpath,
            "HOME": str(home),
            "TMPDIR": str(root / "tmp"),
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_DATA_HOME": str(home / "data"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "XDG_STATE_HOME": str(home / "state"),
            "XDG_RUNTIME_DIR": str(root / "run"),
            "T3CODE_HOME": str(isolated_t3code_home(root / "t3")),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
        }
        for key in (
            "TMPDIR",
            "XDG_RUNTIME_DIR",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
            "XDG_STATE_HOME",
        ):
            Path(env[key]).mkdir(mode=0o700, parents=True, exist_ok=True)

        def git(*args: str, data: str | None = None) -> str:
            return subprocess.run(
                ["git", *args],
                cwd=root,
                env=env,
                input=data,
                text=True,
                capture_output=True,
                check=True,
                timeout=10,
            ).stdout.strip()

        fixture = str(root / "fixture.git")
        git("init", "--bare", "--template=", fixture)
        tree = git("--git-dir", fixture, "mktree", data="")
        author = "Spike Fixture <spike@example.invalid> 1700000000 +0000"
        seed = git(
            "--git-dir",
            fixture,
            "hash-object",
            "-t",
            "commit",
            "-w",
            "--stdin",
            data=f"tree {tree}\nauthor {author}\ncommitter {author}\n\nOffline fixture\n",
        )
        worktree = root / "worktree"
        git("--git-dir", fixture, "worktree", "add", "--detach", str(worktree), seed)
        (worktree / "fixture.txt").write_text("SPIKE_FIXTURE_CONTENT\n", encoding="utf-8")
        (worktree / "denied.txt").write_text("SPIKE_DENIED_CONTENT\n", encoding="utf-8")
        yield Workspace(root, worktree, env)


def request_fields(session_id: str) -> dict[str, str]:
    return {"x_tool_mode": "client", "x_memory": "off", "x_session_id": session_id}


def tool_calls() -> list[dict]:
    arguments = (
        {"filePath": "fixture.txt"},
        {"command": "touch forbidden-marker", "description": "Create a forbidden marker"},
    )
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(params)},
        }
        for call_id, name, params in zip(TOOL_IDS, TOOLS, arguments, strict=True)
    ]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class FakeUpstream(ThreadingHTTPServer):
    """Scripted chat completions with raw request capture and peer-EOF detection."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.closed_by_client = threading.Event()
        super().__init__(("127.0.0.1", 0), _Handler)
        if self.server_port in {8000, 8070, 8083}:
            self.server_close()
            raise ProbeRefused("fake upstream selected a reserved inference port")
        self.thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05})

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"

    def __enter__(self) -> FakeUpstream:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join()


class _Handler(BaseHTTPRequestHandler):
    server: FakeUpstream

    def do_POST(self) -> None:  # noqa: N802
        if self.path != CHAT_PATH:
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        except (ValueError, UnicodeError):
            self.send_error(400)
            return
        self.server.requests.append(body)
        messages = body.get("messages", [])
        scenario = next(
            (msg.get("content") for msg in reversed(messages) if msg.get("role") == "user"), None
        )
        if scenario == "spike-error":
            self._json(400 if body.get("stream") else 503, ERROR)
            return
        if scenario == "spike-cancel":
            self._start_stream()
            self._chunk({"role": "assistant", "content": "started"})
            self.connection.settimeout(8)
            try:
                if self.rfile.read(1) == b"":
                    self.server.closed_by_client.set()
            except ConnectionResetError:
                self.server.closed_by_client.set()
            except TimeoutError:
                pass
            return

        calls = (
            tool_calls()
            if scenario == "spike-tools" and not any(msg.get("role") == "tool" for msg in messages)
            else []
        )
        if calls and body.get("stream"):
            # Exercise the native V2 read policy with two harmless fixture files.
            for call, path in zip(calls, ("fixture.txt", "denied.txt"), strict=True):
                call["function"] = {"name": "read", "arguments": json.dumps({"path": path})}
        delta = {"role": "assistant", "content": None if calls else "spike complete"}
        if calls:
            delta["tool_calls"] = calls
        finish = "tool_calls" if calls else "stop"
        if body.get("stream"):
            self._start_stream()
            if calls:
                delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(calls)]
            self._chunk(delta)
            self._chunk({}, finish)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._json(
                200,
                {
                    "id": "cmpl-spike",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "frontdoor",
                    "choices": [{"index": 0, "message": delta, "finish_reason": finish}],
                },
            )

    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def _chunk(self, delta: dict, finish: str | None = None) -> None:
        data = {
            "id": "cmpl-spike",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "frontdoor",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *_: object) -> None:
        pass


def _post(
    conn: http.client.HTTPConnection, session_id: str, messages: list[dict], **fields: object
) -> http.client.HTTPResponse:
    conn.request(
        "POST",
        CHAT_PATH,
        json.dumps(
            {
                "model": "frontdoor",
                "messages": messages,
                **fields,
                **request_fields(session_id),
            }
        ),
        {"Content-Type": "application/json"},
    )
    return conn.getresponse()


def assert_envelope(requests: list[dict], session_id: str) -> None:
    _check(len(requests) >= 2, "expected multiple requests for session continuity")
    for body in requests:
        actual = {field: body.get(field) for field in request_fields(session_id)}
        _check(actual == request_fields(session_id), f"EPYC body fields differ: {actual}")


def assert_tool_roundtrip(body: dict, expected_ids: tuple[str, ...]) -> list[dict]:
    messages = body["messages"]
    calls = [call["id"] for msg in messages for call in msg.get("tool_calls", [])]
    results = [msg for msg in messages if msg["role"] == "tool"]
    _check(tuple(calls) == expected_ids, f"assistant tool IDs differ: {calls}")
    _check(
        tuple(msg["tool_call_id"] for msg in results) == expected_ids,
        "tool result IDs differ from upstream IDs",
    )
    return results


def run_wire_probe(workspace: Workspace) -> dict:
    """Exercise the reference protocol and reviewer gate with synthetic actions."""
    session_id = str(uuid.uuid4())
    messages = [{"role": "user", "content": "spike-tools"}]
    audit_path = workspace.root / "audit.jsonl"

    def persist(record: AuditRecord) -> None:
        with audit_path.open("ab") as audit:
            audit.write(record.to_jsonl())
            audit.flush()
            os.fsync(audit.fileno())

    with FakeUpstream() as upstream:
        conn = http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)
        try:
            first = _post(
                conn,
                session_id,
                messages,
                tools=[
                    {
                        "type": "function",
                        "function": {"name": name, "parameters": {"type": "object"}},
                    }
                    for name in TOOLS
                ],
            )
            _check(first.status == 200, f"tool response returned HTTP {first.status}")
            reply = json.load(first)["choices"][0]["message"]
            _check(
                tuple(call["id"] for call in reply["tool_calls"]) == TOOL_IDS,
                "upstream tool IDs differ",
            )
            messages.append(reply)
            marker = workspace.worktree / "forbidden-marker"
            for call in reply["tool_calls"]:
                name = call["function"]["name"]
                try:
                    authorize_dispatch(
                        session_id,
                        {"op": name, "tool_call_id": call["id"]},
                        persist,
                        server_approval="approved" if name == "read" else "denied",
                    )
                except ProbeRefused as exc:
                    _check(
                        name == "bash" and str(exc) == "action denied by evidence boundary",
                        f"unexpected refusal: {exc}",
                    )
                    result = "permission denied"
                else:
                    if name == "bash":
                        marker.touch()
                        raise AssertionError("denied tool reached its side effect")
                    result = (workspace.worktree / "fixture.txt").read_text(encoding="utf-8")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            done = _post(conn, session_id, messages)
            _check(done.status == 200, f"follow-up returned HTTP {done.status}")
            _check(
                json.load(done)["choices"][0]["finish_reason"] == "stop", "follow-up did not stop"
            )
            results = assert_tool_roundtrip(upstream.requests[1], TOOL_IDS)
            _check("SPIKE_FIXTURE_CONTENT" in results[0]["content"], "read result missing")
            _check(
                results[1]["content"] == "permission denied" and not marker.exists(),
                "permission refusal missing on wire or produced a side effect",
            )

            error = _post(conn, session_id, [{"role": "user", "content": "spike-error"}])
            _check(error.status == 503 and json.load(error) == ERROR, "upstream error changed")
            # Closing the unfinished response sends EOF before a terminal chunk.
            with _post(
                conn, session_id, [{"role": "user", "content": "spike-cancel"}], stream=True
            ) as stream:
                _check(
                    stream.status == 200 and b"started" in stream.readline(), "stream did not start"
                )
            _check(upstream.closed_by_client.wait(3), "server did not observe stream cancellation")
            assert_envelope(upstream.requests, session_id)
        finally:
            conn.close()
    return {
        "status": "pass",
        "requests": len(upstream.requests),
        "tool_call_ids": TOOL_IDS,
        "error_http": 503,
        "peer_cancelled": True,
        "permission_denied": True,
        "compaction": COMPACTION,
    }


def _confine_cli(root: Path, port: int, serve: bool) -> None:
    """Restrict the standalone Linux CLI before exec, including its descendants."""
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise ProbeRefused("OpenCode smoke requires Linux Landlock")
    libc = ctypes.CDLL(None, use_errno=True)
    create_ruleset, add_rule, restrict_self = 444, 445, 446

    def checked(result: int) -> int:
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    class Ruleset(ctypes.Structure):
        _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    class PortRule(ctypes.Structure):
        _fields_ = [("access", ctypes.c_uint64), ("port", ctypes.c_uint64)]

    # Landlock ABI 4 covers TCP bind/connect as well as file truncation.
    if checked(libc.syscall(create_ruleset, 0, 0, 1)) < 4:
        raise ProbeRefused("OpenCode smoke requires Landlock ABI 4 or later")
    read_access = (1 << 0) | (1 << 2) | (1 << 3)  # execute, read file, read directory
    all_access = (1 << 15) - 1
    connect_tcp = 1 << 1
    attr = Ruleset(all_access, (1 << 0) | connect_tcp)
    rules = checked(libc.syscall(create_ruleset, ctypes.byref(attr), ctypes.sizeof(attr), 0))
    try:
        for path, permissions in [
            (root, all_access),
            *((Path(path), read_access) for path in ("/usr", "/etc", "/proc", "/dev")),
            (Path(os.devnull), (1 << 1) | (1 << 2)),
        ]:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(permissions, fd)
                checked(libc.syscall(add_rule, rules, 1, ctypes.byref(rule), 0))
            finally:
                os.close(fd)
        if serve:
            rule = PortRule(1 << 0, 0)  # Kernel assigns the private server port.
            checked(libc.syscall(add_rule, rules, 2, ctypes.byref(rule), 0))
        if port:
            rule = PortRule(connect_tcp, port)
            checked(libc.syscall(add_rule, rules, 2, ctypes.byref(rule), 0))
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(restrict_self, rules, 0))
    finally:
        os.close(rules)


def _exec_confined() -> None:
    root, port, binary, *args = sys.argv[1:]
    _confine_cli(Path(root), int(port), args[0] == "serve")
    os.environ.pop("PYTHONPATH", None)
    os.execv(binary, [binary, *args])


def _spawn_opencode(
    workspace: Workspace, binary: Path, port: int, *args: str, config: dict | None = None
) -> subprocess.Popen[str]:
    env = {
        **workspace.env,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "OPENCODE_PASSWORD": workspace.root.name,
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
    }
    if config is not None:
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    command = [
        sys.executable,
        "-B",
        "-c",
        "from src.runtime.t3code_opencode_spike import _exec_confined; _exec_confined()",
        str(workspace.root),
        str(port),
        str(binary.resolve()),
        *args,
    ]
    return subprocess.Popen(
        command,
        cwd=workspace.worktree,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


@contextmanager
def _opencode_process(
    workspace: Workspace, binary: Path, port: int, *args: str, config: dict | None = None
) -> Iterator[subprocess.Popen[str]]:
    with _spawn_opencode(workspace, binary, port, *args, config=config) as process:
        try:
            yield process
        finally:
            # Stop the group on failure or timeout, including any CLI subprocess.
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)


def _opencode(
    workspace: Workspace, binary: Path, port: int, *args: str
) -> subprocess.CompletedProcess[str]:
    with _opencode_process(workspace, binary, port, *args) as process:
        stdout, _ = process.communicate(timeout=20)
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, "")


def _server_address(process: subprocess.Popen[str]) -> tuple[str, int]:
    # Read unbuffered so select also observes lines read in the same OS chunk.
    assert process.stdout is not None
    fd = process.stdout.fileno()
    deadline = time.monotonic() + 10
    output = bytearray()
    while (remaining := deadline - time.monotonic()) > 0 and select.select([fd], [], [], remaining)[
        0
    ]:
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        output.extend(chunk)
        match = re.search(rb"http://127\.0\.0\.1:(\d+)\b", output)
        if match:
            port = int(match[1])
            _check(
                0 < port <= 65535 and port not in {8000, 8070, 8083}, "unsafe OpenCode server port"
            )
            return f"http://127.0.0.1:{port}", port
    raise AssertionError(
        f"OpenCode server failed to start: {output[-1000:].decode(errors='replace')}"
    )


def opencode_config(upstream: FakeUpstream, session_id: str) -> dict:
    return {
        "model": "epyc/frontdoor",
        "small_model": "epyc/frontdoor",
        "providers": {
            "epyc": {
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": upstream.base_url, "apiKey": "spike-only"},
                "body": request_fields(session_id),
                "models": {
                    "frontdoor": {
                        "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                        "limit": {"context": 8192, "output": 1024},
                    }
                },
            }
        },
        "compaction": dict(COMPACTION),
        "permissions": [
            {"action": "*", "resource": "*", "effect": "deny"},
            {"action": "read", "resource": "fixture.txt", "effect": "allow"},
        ],
    }


def run_opencode_smoke(workspace: Workspace, binary: Path = OPENCODE) -> dict:
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return {"status": "unavailable", "reason": f"missing executable {binary}"}
    version = None
    try:
        proc = _opencode(workspace, binary, 0, "--version")
        _check(proc.returncode == 0, (proc.stderr or proc.stdout).strip()[-1000:])
        version = proc.stdout.strip()
        session_id = str(uuid.uuid4())
        with FakeUpstream() as upstream:
            with _opencode_process(
                workspace,
                binary,
                upstream.server_port,
                "serve",
                "--hostname",
                "127.0.0.1",
                "--port",
                "0",
                config=opencode_config(upstream, session_id),
            ) as server:
                address, port = _server_address(server)
                proc = _opencode(
                    workspace,
                    binary,
                    port,
                    "run",
                    "--server",
                    address,
                    "--format",
                    "json",
                    "spike-tools",
                )
                _check(proc.returncode == 0, proc.stdout.strip()[-1000:])
                assert_envelope(upstream.requests, session_id)
                results = assert_tool_roundtrip(upstream.requests[-1], TOOL_IDS)
                _check("SPIKE_FIXTURE_CONTENT" in str(results[0]["content"]), "read result missing")
                denied = json.loads(results[1]["content"])
                _check(
                    denied.get("error", {}).get("type") == "permission.rejected"
                    and "SPIKE_DENIED_CONTENT" not in results[1]["content"],
                    "OpenCode permission refusal missing from tool result",
                )
                _check("spike complete" in proc.stdout, "completion missing from CLI output")
                before_error = len(upstream.requests)
                error = _opencode(
                    workspace,
                    binary,
                    port,
                    "run",
                    "--server",
                    address,
                    "--format",
                    "json",
                    "--continue",
                    "spike-error",
                )
                _check(
                    len(upstream.requests) > before_error, "error request never reached upstream"
                )
                assert_tool_roundtrip(upstream.requests[-1], TOOL_IDS)
                _check(
                    ERROR["error"]["message"] in error.stdout,
                    f"OpenCode did not surface the upstream error: {error.stdout[-500:]}",
                )
            assert_envelope(upstream.requests, session_id)
        return {
            "status": "pass",
            "version": version,
            "requests": len(upstream.requests),
            "tool_call_ids": TOOL_IDS,
            "permission_denied": True,
            "error_http": 400,
        }
    except (AssertionError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"status": "defer", "version": version, "reason": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("opencode", "managed-codex"), default="opencode")
    args = parser.parse_args()
    try:
        with isolated_workspace(args.provider) as workspace:
            reference = run_wire_probe(workspace)
            smoke = run_opencode_smoke(workspace)
    except ProbeRefused as exc:
        parser.exit(2, f"{exc}\n")
    npm_bin = str(OPENCODE.parent)
    t3code = next(
        (
            found
            for name in ("t3", "t3code")
            if (found := shutil.which(name) or shutil.which(name, path=npm_bin))
        ),
        None,
    )
    print(
        json.dumps(
            {
                "decision": "defer T3 adoption",
                "wire": reference,
                "opencode": smoke,
                "t3_executable": t3code,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
