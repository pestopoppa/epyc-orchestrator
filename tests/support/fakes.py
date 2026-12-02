"""Shared fake servers (A6-14)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TIMINGS = {
    "cache_n": 12, "prompt_n": 40, "prompt_ms": 61.5, "prompt_per_second": 650.4,
    "predicted_n": 3, "predicted_ms": 90.0, "predicted_per_second": 33.3,
}
TOOL_CALL = {
    "id": "call_1", "type": "function",
    "function": {"name": "read", "arguments": "{\"path\": \"README.md\"}"},
}


def _sse(obj) -> bytes:
    return b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"


class FakeLlamaServer:
    """Minimal llama-server stand-in. ``hold`` pauses a stream after its first event."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, bytes]] = []
        self.hold = threading.Event()
        self.hold.set()
        self.error_status: int | None = None
        self.client_gone = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):  # quiet
                pass

            def do_GET(self):
                payload = json.dumps({"object": "list", "data": [{"id": "fake.gguf"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                outer.requests.append((self.path, raw))
                body = json.loads(raw)
                if outer.error_status:
                    err = {"error": {"code": 400, "type": "exceed_context_size_error",
                                     "message": "request (9 tokens) exceeds the available "
                                                "context size (8 tokens)"}}
                    self.send_response(outer.error_status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(err).encode())
                    return
                if not body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "id": "chatcmpl-x", "object": "chat.completion",
                        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                            "role": "assistant", "content": None,
                            "tool_calls": [TOOL_CALL]}}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 3,
                                  "total_tokens": 43},
                        "timings": TIMINGS,
                    }).encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if self.path == "/v1/responses":
                    events = [
                        b"event: response.created\n" + _sse({"type": "response.created"}),
                        b"event: response.output_text.delta\n"
                        + _sse({"type": "response.output_text.delta", "delta": "hi"}),
                        b"event: response.completed\n" + _sse({
                            "type": "response.completed",
                            "response": {"object": "response", "usage": {
                                "input_tokens": 40, "output_tokens": 3, "total_tokens": 43}},
                            "timings": TIMINGS,
                        }),
                    ]
                else:
                    events = [
                        _sse({"choices": [{"index": 0, "delta": {"role": "assistant",
                                                                 "content": "he"}}]}),
                        _sse({"choices": [{"index": 0, "delta": {"content": "llo"}}]}),
                        _sse({"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
                              "timings": TIMINGS}),
                        _sse(b"[DONE]"),
                    ]
                try:
                    for i, event in enumerate(events):
                        self.wfile.write(event)
                        self.wfile.flush()
                        if i == 0:
                            outer.hold.wait(timeout=10)
                except (BrokenPipeError, ConnectionResetError):
                    outer.client_gone = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.hold.set()
        self.httpd.shutdown()
        self.httpd.server_close()
