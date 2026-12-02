"""Shared helpers for the AutoKernel `orchestrator` actor CLI tests (INF-78 OAB-2).

No inference: every HTTP call goes to an in-process mock `/chat` server on an
ephemeral 127.0.0.1 port. The CLI module is loaded by FILE PATH, because `scripts`
is a namespace package that also resolves through the venv's editable `.pth` (the
shared clone), and the tests must exercise THIS worktree's copy.
"""
from __future__ import annotations

import importlib.util
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CLI_PATH = Path(__file__).resolve().parents[2] / "scripts" / "autokernel_actor_cli.py"
_spec = importlib.util.spec_from_file_location("autokernel_actor_cli_under_test", CLI_PATH)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

OK_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}},
             "required": ["ok"], "additionalProperties": False}


def chat_response(answer: str, **extra) -> dict:
    body = {"answer": answer, "turns": 7, "tokens_used": 900, "elapsed_seconds": 12.5,
            "mock_mode": False, "real_mode": True, "routed_to": "architect_general",
            "role_history": ["frontdoor", "architect_general"], "routing_strategy": "rules",
            "mode": "repl", "tokens_generated": 4321, "tools_used": 5,
            "tools_called": ["read_file", "grep", "grep", "list_dir", "read_file"],
            "tool_output_tokens": 1200, "compaction_triggered": False,
            "error_code": None, "error_detail": None}
    body.update(extra)
    return body


class MockChat:
    """A `/chat` endpoint returning one scripted (status, body, delay) per request."""

    def __init__(self, status: int = 200, body: dict | str | None = None, delay_s: float = 0.0):
        self.status, self.body, self.delay_s = status, body, delay_s
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 -- http.server API
                length = int(self.headers.get("Content-Length") or 0)
                outer.requests.append({"path": self.path,
                                       "body": json.loads(self.rfile.read(length))})
                if outer.delay_s:
                    time.sleep(outer.delay_s)
                payload = outer.body if isinstance(outer.body, str) else json.dumps(outer.body)
                data = payload.encode("utf-8")
                try:
                    self.send_response(outer.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):  # silence
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def run_main(args: list[str], prompt: str = "PROMPT") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(args, stdin=io.StringIO(prompt), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _schema_file(tmp_path: Path, schema: dict) -> Path:
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema))
    return path
