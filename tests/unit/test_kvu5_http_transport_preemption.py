"""Exercise KVU-5 over real HTTP sockets without starting a model server."""

import asyncio
import contextlib
import json
import select
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.backends import llama_server
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.config import reset_config
from src.features import Features
from src.inference.prefix_cache import CachingBackend
from src.llm_primitives import LLMPrimitives
from src.llm_primitives.inference import InferenceMixin
from src.scheduling.kv_pool_admission import SharedKVPoolAdmission


def _sse(data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


class _LlamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def _reply(self, body, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def _wait_for_peer(self, release):
        deadline = time.monotonic() + 8
        while not release.is_set() and time.monotonic() < deadline:
            if select.select([self.connection], [], [], 0.02)[0]:
                return self.connection.recv(1) == b""
        return False

    def do_GET(self):
        if self.path != "/slots":
            self.send_error(404)
            return
        state = self.server.state
        drained = state.disconnected.is_set() and state.allow_drain.is_set()
        self._reply(json.dumps([
            {"id": 7, "id_task": 1, "is_processing": not drained},
            {"id": 8, "id_task": 0, "is_processing": False},
        ]).encode())
        state.probed.set()

    def do_POST(self):
        state = self.server.state
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/slots/7?action=save":
            state.saves.append(raw)
            if state.save_mode == "timeout":
                if self._wait_for_peer(state.finish):
                    state.save_disconnected.set()
                return
            self._reply(b'{"n_saved":20}', 500 if state.save_mode == "error" else 200)
            return
        if self.path != "/completion":
            self.send_error(404)
            return

        payload = json.loads(raw)
        name = payload["prompt"].split(":")[0]
        with state.lock:
            state.requests.append((name, raw))
            task_id = len(state.requests)
        result = {
            "content": f"answer-{name}", "stop": True, "id_slot": 7,
            "tokens_predicted": 1, "tokens_evaluated": 20,
        }
        if not payload.get("stream"):
            self._reply(json.dumps(result).encode())
            return
        if name == "plain" or name == "high":
            self._reply(_sse(result), content_type="text/event-stream")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        progress = {
            "content": "", "stop": False, "id_slot": 7,
            "prompt_progress": {"processed": 1},
        }
        if name != "unidentified":
            progress["timings"] = {"id_slot": 7, "id_task": task_id}
        self._chunk(_sse(progress))
        state.progress_sent.set()
        if name == "committed":
            self._chunk(_sse({"content": result["content"], "stop": False}))
            result["content"] = ""

        if self._wait_for_peer(state.finish):
            state.disconnected.set()
            return
        try:
            self._chunk(_sse(result))
            self._chunk(b"")
        except OSError:
            pass


@pytest.fixture
def harness(monkeypatch, tmp_path):
    state = SimpleNamespace(
        requests=[], saves=[], save_mode="none", lock=threading.Lock(),
        disconnected=threading.Event(), save_disconnected=threading.Event(),
        probed=threading.Event(), allow_drain=threading.Event(), finish=threading.Event(),
        progress_sent=threading.Event(),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LlamaHandler)
    server.state = state
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_LONG_PREFILL_TOKENS", "0")
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_WAIT_S", "4")
    monkeypatch.delenv("ORCHESTRATOR_KV_PREEMPTION_SLOT_SAVE", raising=False)
    monkeypatch.setattr("src.inference_tap._read_sentinel", lambda: "")
    monkeypatch.setattr("src.inference_tap._sentinel_cache", ("", 0.0))
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr("src.llm_primitives.inference._prefill_allowance", lambda *a: None)
    monkeypatch.setattr("src.backends.context_limits.estimate_tokens_conservative", lambda _: 20)
    limit = SimpleNamespace(shared_pool=True, pool_tokens=50, per_request_n_ctx=10000)
    resolver = SimpleNamespace(limit_for_url=lambda _: limit)
    monkeypatch.setattr("src.backends.context_limits.get_context_limit_resolver", lambda: resolver)
    reset_config()
    pool = SharedKVPoolAdmission(
        occupancy=lambda _: None, fork_caps=lambda _: None,
        cross_process=False, cross_process_reserve=False,
    )
    monkeypatch.setattr("src.scheduling.kv_pool_admission.get_shared_pool_admission", lambda: pool)
    flags = Features(kv_pool_preemption=True)
    monkeypatch.setattr("src.features.features", lambda: flags)
    prims = LLMPrimitives(mock_mode=False, server_urls={"coder": url}, health_tracker=Mock())
    prims.admission_controller = None
    native = LlamaServerBackend(ServerConfig(base_url=url, timeout=8, retry_count=0))
    backend = CachingBackend(native)
    # Force the wrapper to copy the dataclass and drop the dynamic bind attributes.
    monkeypatch.setattr(backend, "_prefix_index_pin", lambda _: 7)
    executor = ThreadPoolExecutor(max_workers=3)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def call(name, priority="background", sink=None, *, unwrapped=False, batch=False):
        entry = InferenceMixin._call_caching_backend
        if unwrapped:
            entry = entry.__wrapped__
        with prims.request_context(priority=priority, on_chunk=sink):
            return entry(prims, backend, name + ":prompt", "coder", n_tokens=10,
                         n_probs=1 if batch else None)

    yield SimpleNamespace(
        state=state, pool=pool, url=url, flags=flags, call=call, executor=executor,
    )
    state.allow_drain.set()
    state.finish.set()
    executor.shutdown()
    native.close()
    if pool._caller_preemption_runtime is not None:
        pool._caller_preemption_runtime.close()
    server.shutdown()
    thread.join()
    server.server_close()
    reset_config()


def _attempt(harness, preemptions=0):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        runtime = harness.pool._caller_preemption_runtime
        if runtime is not None:
            with harness.pool._cond:
                bound = set(harness.pool._preemption_tickets)
            with runtime._lock:
                for attempt_id, owner in runtime._owners.items():
                    attempt = owner.attempt
                    if attempt_id in bound and attempt and attempt.preemptions == preemptions:
                        return attempt
        time.sleep(0.01)
    pytest.fail("native HTTP attempt did not register")


@pytest.mark.parametrize("save_mode", ["none", "success", "error", "timeout"])
def test_http_cancel_waits_for_matching_native_drain_and_retries_once(harness, monkeypatch, save_mode):
    h = harness
    h.state.save_mode = save_mode
    if save_mode != "none":
        monkeypatch.setenv("ORCHESTRATOR_KV_PREEMPTION_SLOT_SAVE", "1")
    chunks = []
    victim = h.executor.submit(h.call, "victim", sink=chunks.append)
    original = _attempt(h)
    high = h.executor.submit(h.call, "high", "interactive")
    assert h.state.disconnected.wait(3)
    assert h.state.probed.wait(2)
    assert h.pool.in_flight_tokens(h.url) == 30
    assert [name for name, _ in h.state.requests] == ["victim"]
    assert not victim.done() and not high.done()
    assert chunks == []
    if save_mode == "timeout":
        assert h.state.save_disconnected.wait(2)
    expected_saves = [] if save_mode == "none" else [
        {"filename": f"kvu5-{original.request_id}-1.bin"},
    ]
    assert [json.loads(body) for body in h.state.saves] == expected_saves

    h.state.allow_drain.set()
    assert high.result(4) == "answer-high"
    retry = _attempt(h, 1)
    assert retry.request_id == original.request_id
    assert retry.queue_sequence == original.queue_sequence
    assert retry.server_task_id != original.server_task_id
    runtime = h.pool._caller_preemption_runtime
    assert asyncio.run_coroutine_threadsafe(
        runtime.coordinator.pop_requeue(original.request_id), runtime.loop,
    ).result(2) is None
    assert h.pool.acquire(h.url, 30, 50, timeout_s=0, request_id="later", priority=99) is None
    assert not victim.done()
    assert chunks == []

    h.state.finish.set()
    assert victim.result(3) == "answer-victim"
    assert chunks == ["answer-victim"]
    victim_bodies = [raw for name, raw in h.state.requests if name == "victim"]
    assert len(victim_bodies) == 2 and victim_bodies[0] == victim_bodies[1]
    assert json.loads(victim_bodies[0])["id_slot"] == 7
    assert h.pool.in_flight_tokens(h.url) == 0


def test_http_output_is_committed_before_sink(harness):
    h = harness
    check = []

    def sink(content):
        assert _attempt(h).server_task_id == "1"
        check.append((content, h.pool.acquire(
            h.url, 30, 50, timeout_s=0, request_id="urgent", priority=99,
        )))
        h.state.finish.set()

    assert h.call("committed", sink=sink) == "answer-committed"
    assert check == [("answer-committed", None)]
    assert not h.state.disconnected.is_set()
    assert not h.state.probed.is_set()


def test_http_slot_without_task_identity_is_ineligible(harness):
    h = harness
    pending = h.executor.submit(h.call, "unidentified")
    assert h.state.progress_sent.wait(3)
    assert h.pool.acquire(h.url, 30, 50, timeout_s=0, request_id="urgent", priority=99) is None
    assert not h.state.probed.is_set()
    assert not h.state.disconnected.is_set()
    h.state.finish.set()
    assert pending.result(3) == "answer-unidentified"


@pytest.mark.parametrize("batch", [False, True])
def test_flag_off_has_no_transport_allocations_and_preserves_wire_bytes(harness, monkeypatch, batch):
    h = harness
    h.flags.kv_pool_preemption = False

    def unexpected(*args, **kwargs):
        pytest.fail("disabled request allocated a preemption transport")

    monkeypatch.setattr(llama_server, "_NativeCompletionAttempt", unexpected)
    actual = h.call("plain", batch=batch)
    baseline = h.call("plain", unwrapped=True, batch=batch)
    assert actual.encode() == baseline.encode() == b"answer-plain"
    assert len(h.state.requests) == 2
    assert h.state.requests[0] == h.state.requests[1]
    payload = json.loads(h.state.requests[0][1])
    assert bool(payload.get("stream")) is not batch
    assert "return_progress" not in payload and "timings_per_token" not in payload
    assert h.pool._caller_preemption_runtime is None
    assert not h.state.probed.is_set()
    assert h.state.saves == []
