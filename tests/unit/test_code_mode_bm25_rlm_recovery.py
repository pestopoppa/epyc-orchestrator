"""Offline tests: BM25 selector, REPL checkpoint, recoverable compaction, router-replay trace, PTC mock."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen

import pytest

from src.graph.compaction import (
    RouterReplayTraceEntry,
    compact_with_recoverable_pointers,
    recover_compacted_turn,
    verify_token_roundtrip_and_kv_slot_trace,
)
from src.repl_environment.code_mode_bm25_recovery import (
    CheckpointError,
    FieldWeightedBM25ToolSelector,
    resume_repl_state,
    suspend_repl_state,
)

TOOLS = [
    {"name": "grep_files", "description": "search text", "parameters": {"p": "pattern"}},
    {"name": "fetch", "description": "grep it", "parameters": {"p": "u"}},
    {"name": "other", "description": "nothing at all", "parameters": {"grep": "x"}},
]


def test_bm25_field_precedence_and_determinism():
    s = FieldWeightedBM25ToolSelector(TOOLS)
    assert s.rank("grep") == ["grep_files", "fetch", "other"]
    assert s.rank("grep") == s.rank("grep")
    with pytest.raises(ValueError):
        FieldWeightedBM25ToolSelector(TOOLS, name_weight=1.0)


def test_suspend_resume_roundtrip_and_tamper():
    p = suspend_repl_state({"x": 1, "f": lambda: 1}, 3, [{"tool": "a"}], [{"k": "v"}])
    env = resume_repl_state(p)
    assert env.locals["x"] == 1 and env.locals["_skipped"] == ["f"]
    assert env.step_cursor == 3 and env.tool_call_history == [{"tool": "a"}]
    d = json.loads(p)
    d["step_cursor"] = 99
    with pytest.raises(CheckpointError):
        resume_repl_state(json.dumps(d))
    with pytest.raises(CheckpointError):
        resume_repl_state("{not json")


def test_compaction_lossless_recovery():
    msgs = [{"role": "user", "content": "A" * 400}, {"role": "user", "content": "B" * 400},
            {"role": "user", "content": "short"}]
    out, ptrs = compact_with_recoverable_pointers(msgs, 120)
    assert 0 in ptrs and out[0]["content"].startswith("[evicted turn 0")
    assert recover_compacted_turn(ptrs[0], msgs) == "A" * 400
    assert out[2]["content"] == "short"
    same, none = compact_with_recoverable_pointers(msgs, 10_000)
    assert same == msgs and not none


def _enc(t):
    return [ord(c) for c in t]


def _dec(ids):
    return "".join(chr(i) for i in ids)


def test_kv_slot_trace_pass_fail():
    ok = [RouterReplayTraceEntry(0, 1, tuple(_enc("ab")), "ab", 0),
          RouterReplayTraceEntry(1, 1, tuple(_enc("c")), "c", 2)]
    assert verify_token_roundtrip_and_kv_slot_trace(ok, _enc, _dec) == []
    bad = [ok[0], RouterReplayTraceEntry(1, 1, (1,), "c", 9), RouterReplayTraceEntry(1, 1, (99,), "c", 2)]
    v = verify_token_roundtrip_and_kv_slot_trace(bad, _enc, _dec)
    assert any("roundtrip" in x for x in v) and any("non-monotonic" in x for x in v)
    assert any("prefix_len" in x for x in v)


class _H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        calls = [{"id": f"c{i}", "type": "function",
                  "function": {"name": "grep_files", "arguments": json.dumps({"p": f"q{i}"})}} for i in range(3)]
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": calls}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


def test_ptc_batch_via_mock_openai_server():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = Request(f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
                      data=b'{"messages":[]}', headers={"Content-Type": "application/json"})
        msg = json.loads(urlopen(req, timeout=5).read())["choices"][0]["message"]
    finally:
        srv.shutdown()
    registry = {"grep_files": lambda p: f"hit:{p}"}
    results = [registry[c["function"]["name"]](**json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]]
    assert results == ["hit:q0", "hit:q1", "hit:q2"]
    sel = FieldWeightedBM25ToolSelector(TOOLS)
    assert all(c["function"]["name"] in sel.names for c in msg["tool_calls"])
