"""AEI-TOKEN-SPAN-RATIO: nested-span & cross-path token accounting invariants.

Verifies `sum(per_call_tokens) / root_request_tokens == 1.0` across:
  1. CPU llama-server roles (frontdoor / worker_general), including nested
     llm_call -> llm_batch -> child llm_call and content-cache replay.
  2. MI210 GPU roles (coder_escalation / architect_critic / ingest_long_context),
     including cross-device CPU -> MI210 escalation and nested request_context.
  3. Streaming paths:
     - Unified `/chat/stream` (`stream_adapter.generate_stream`) on shared primitives
     - Legacy `/chat/stream` (`chat.chat_stream` with `unified_streaming=False`)
     - OpenAI-compatible `/v1/chat/completions` (`stream=True`, `include_usage=True`)
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from src.api import app
from src.api.models import ChatRequest
from src.api.routes.chat import chat, chat_stream
from src.api.routes.chat_pipeline import stream_adapter
from src.api.state import get_state, reset_state
from src.backends import serving_calls
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.features import features, reset_features
from src.llm_cache import ContentAddressableCache
from src.llm_primitives import LLMPrimitives, usage_root
from src.registry_loader import (
    AccelerationConfig,
    MemoryConfig,
    ModelConfig,
    PerformanceMetrics,
    RoleConfig,
)

_TSR_SPEC = importlib.util.spec_from_file_location(
    "token_span_ratio",
    Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "token_span_ratio.py",
)
tsr = importlib.util.module_from_spec(_TSR_SPEC)
assert _TSR_SPEC.loader is not None
_TSR_SPEC.loader.exec_module(tsr)


def _role_cfg(name: str) -> RoleConfig:
    return RoleConfig(
        name=name,
        tier="B",
        description=f"test role {name}",
        model=ModelConfig(name=f"fake-{name}", path=f"{name}.gguf", quant="Q4_K_M", size_gb=1.0),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )


def _mock_backend(handler, *, use_chat_completions: bool = False) -> LlamaServerBackend:
    backend = LlamaServerBackend(
        config=ServerConfig(
            base_url="http://usage.invalid",
            use_chat_completions=use_chat_completions,
        )
    )
    backend.client.close()
    backend.client = httpx.Client(
        base_url="http://usage.invalid",
        transport=httpx.MockTransport(handler),
    )
    return backend


def _completion_sse(content: str, *, prompt_n: int, cache_n: int, predicted_n: int) -> str:
    events = [
        {"content": content, "stop": False},
        {
            "content": "",
            "stop": True,
            "stop_type": "eos",
            "tokens_evaluated": prompt_n + cache_n,
            "tokens_predicted": predicted_n,
            "timings": {
                "prompt_n": prompt_n,
                "cache_n": cache_n,
                "predicted_n": predicted_n,
                "prompt_ms": 2.0,
                "predicted_ms": 5.0,
                "predicted_per_second": 100.0,
            },
        },
    ]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _chat_sse(content: str, *, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> str:
    events = [
        {"choices": [{"delta": {"role": "assistant", "content": content}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    ]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _enable_logs(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    serving_path = tmp_path / "serving_calls.jsonl"
    monkeypatch.setenv(serving_calls.LOG_ENV, str(serving_path))
    return tmp_path / "usage_provenance.jsonl", tmp_path / "usage_roots.jsonl"


def _assert_ratios_one(
    ledger_path: Path,
    roots_path: Path,
    request_id: str,
    *,
    expected_path: str,
    expected_calls: int,
    expected_prompt: int,
    expected_completion: int,
) -> None:
    rows = _read_jsonl(ledger_path)
    roots = tsr.load_roots(str(roots_path))
    assert roots[request_id]["path"] == expected_path
    assert roots[request_id]["prompt_tokens"] == expected_prompt
    assert roots[request_id]["output_tokens_reported"] == expected_completion

    reports = tsr.check_all_fields(rows, roots)
    for field, exp in (
        ("prompt_tokens", expected_prompt),
        ("completion_tokens", expected_completion),
        ("total_tokens", expected_prompt + expected_completion),
    ):
        req_report = reports[field]["requests"][request_id]
        assert req_report["status"] == "ok", f"{field}: {req_report}"
        assert req_report["ratio"] == 1.0, f"{field}: {req_report}"
        assert req_report["n_calls"] == expected_calls
        assert req_report["n_calls_counted"] == expected_calls
        assert req_report["all_span_tokens"] == exp
        assert req_report["root_tokens"] == exp


class _FakeRegistry:
    """Minimal RegistryLoader stand-in with concrete RoleConfig objects."""

    def __init__(self, roles: dict[str, RoleConfig]) -> None:
        self.roles = roles

    def get_role(self, role: str) -> RoleConfig | None:
        return self.roles.get(role)

    def get_role_defaults(self, role: str) -> tuple[int, float, None]:
        return (128, 0.0, None)

    def get_corpus_config(self) -> dict:
        return {}

    def get_timeout(self, role: str, default: float = 30.0) -> float:
        return default


def _make_primitives_for_backends(
    monkeypatch,
    backends: dict[str, LlamaServerBackend],
) -> LLMPrimitives:
    primitives = LLMPrimitives(mock_mode=False)
    primitives._backends = backends
    primitives.server_urls = {role: "http://usage.invalid" for role in backends}
    primitives._role_limits = {role: 4 for role in backends}
    monkeypatch.setattr(primitives, "_should_rag", lambda role: False)
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *a, **kw: contextlib.nullcontext())
    primitives.registry = _FakeRegistry({role: _role_cfg(role) for role in backends})
    return primitives


def test_cpu_nested_spans_batch_and_cache_replay_ratio_is_one(monkeypatch, tmp_path):
    ledger_path, roots_path = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "src.features.features",
        lambda: replace(features(), content_cache=True, usage_root_capture=True, model_fallback=False),
    )

    http_count = 0

    def handler(req):
        nonlocal http_count
        http_count += 1
        payload = json.loads(req.content.decode("utf-8"))
        prompt_text = payload["prompt"]
        if prompt_text == "outer prompt":
            prompt_n, cache_n, predicted_n, text = (20, 5, 4, "outer-reply")
        elif prompt_text == "b1":
            prompt_n, cache_n, predicted_n, text = (30, 0, 6, "batch-item-1")
        elif prompt_text == "b2":
            prompt_n, cache_n, predicted_n, text = (40, 10, 8, "batch-item-2")
        else:
            raise AssertionError(f"Unexpected HTTP call #{http_count} for prompt={prompt_text!r}")
        return httpx.Response(200, text=_completion_sse(text, prompt_n=prompt_n, cache_n=cache_n, predicted_n=predicted_n))

    backend = _mock_backend(handler, use_chat_completions=False)
    try:
        primitives = _make_primitives_for_backends(monkeypatch, {"frontdoor": backend, "worker_general": backend})
        primitives._content_cache = ContentAddressableCache(tmp_path / "cache")

        with primitives.request_context(request_id="req-cpu-nested", task_id="task-cpu-1"):
            primitives.start_query("task-cpu-1")
            # Outer parent call + nested batch + cache replay of outer prompt
            out1 = primitives.llm_call("outer prompt", role="frontdoor", skip_suffix=True)
            batch_out = primitives.llm_batch(["b1", "b2"], role="worker_general")
            # Repeat outer prompt without streaming sink to exercise cache replay
            cached_out = primitives.llm_call("outer prompt", role="frontdoor", skip_suffix=True)
            assert out1 == "outer-reply"
            assert batch_out == ["batch-item-1", "batch-item-2"]
            assert cached_out == "outer-reply"
            assert http_count == 3

            qcost = primitives.end_query()
            assert qcost is not None

            root_prompt = primitives.get_request_prompt_tokens()
            root_output, status, _ = primitives.get_request_output_usage()
            assert status == "reported"
            assert usage_root.record_root(
                "req-cpu-nested",
                root_prompt,
                root_output,
                usage_root.path_tag("frontdoor"),
                enabled=True,
            )

        # Leaf counts: (20+5)=25, (30+0)=30, (40+10)=50, plus cache replay 25 => 130 prompt
        # Completion: 4 + 6 + 8 + 4 => 22
        assert qcost.prompt_tokens == 130
        assert qcost.completion_tokens == 22
        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-cpu-nested",
            expected_path="cpu",
            expected_calls=4,
            expected_prompt=130,
            expected_completion=22,
        )
    finally:
        backend.close()


def test_mi210_role_and_nested_cross_device_escalation_ratio_is_one(monkeypatch, tmp_path):
    ledger_path, roots_path = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "src.features.features",
        lambda: replace(features(), usage_root_capture=True, model_fallback=False),
    )

    assert usage_root.path_tag("coder_escalation") == "gpu"
    assert usage_root.path_tag("architect_critic") == "gpu"
    assert usage_root.path_tag("ingest_long_context") == "gpu"

    cpu_backend = _mock_backend(
        lambda _req: httpx.Response(
            200, text=_completion_sse("draft", prompt_n=50, cache_n=10, predicted_n=7)
        ),
        use_chat_completions=False,
    )
    gpu_backend = _mock_backend(
        lambda _req: httpx.Response(
            200, text=_chat_sse("verified gpu answer", prompt_tokens=120, completion_tokens=19, cached_tokens=40)
        ),
        use_chat_completions=True,
    )
    try:
        primitives = _make_primitives_for_backends(
            monkeypatch,
            {
                "frontdoor": cpu_backend,
                "coder_escalation": gpu_backend,
                "architect_critic": gpu_backend,
            },
        )

        with primitives.request_context(request_id="req-mi210-esc", task_id="task-gpu-1"):
            primitives.llm_call("initial cpu attempt", role="frontdoor", skip_suffix=True)
            # Nested request_context mirrors chat_delegation.py:1072
            with primitives.request_context(request_id="req-mi210-esc", task_id="task-gpu-1"):
                primitives.llm_call("escalate to coder", role="coder_escalation", skip_suffix=True)
                primitives.llm_call("critic review", role="architect_critic", skip_suffix=True)

            root_prompt = primitives.get_request_prompt_tokens()
            root_output, status, _ = primitives.get_request_output_usage()
            assert status == "reported"
            assert usage_root.record_root(
                "req-mi210-esc",
                root_prompt,
                root_output,
                usage_root.path_tag("coder_escalation"),
                enabled=True,
            )

        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-mi210-esc",
            expected_path="gpu",
            expected_calls=3,
            expected_prompt=60 + 120 + 120,
            expected_completion=7 + 19 + 19,
        )
    finally:
        cpu_backend.close()
        gpu_backend.close()


def test_unified_stream_adapter_isolates_requests_and_records_ratio_one(monkeypatch, tmp_path):
    ledger_path, roots_path = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "src.features.features",
        lambda: replace(features(), unified_streaming=True, usage_root_capture=True),
    )

    # Turn 1 calls worker via nested llm_call inside REPL, Turn 2 emits FINAL("done")
    responses = iter([
        _completion_sse("result = llm_call('sub', role='worker_general')", prompt_n=100, cache_n=0, predicted_n=12),
        _completion_sse("sub-ok", prompt_n=25, cache_n=5, predicted_n=4),
        _completion_sse('FINAL("done-1")', prompt_n=140, cache_n=20, predicted_n=8),
        _completion_sse('FINAL("done-2")', prompt_n=60, cache_n=10, predicted_n=5),
    ])

    backend = _mock_backend(lambda _req: httpx.Response(200, text=next(responses)), use_chat_completions=False)
    try:
        primitives = _make_primitives_for_backends(
            monkeypatch, {"frontdoor": backend, "worker_general": backend}
        )
        state = SimpleNamespace(
            progress_logger=None,
            tool_registry=None,
            script_registry=None,
            hybrid_router=None,
            registry=primitives.registry,
            _real_primitives=primitives,
        )

        async def _run_two_streams() -> None:
            for req_id, prompt in (("req-stream-a", "Solve A"), ("req-stream-b", "Solve B")):
                req = ChatRequest(
                    prompt=prompt,
                    mock_mode=False,
                    real_mode=True,
                    request_id=req_id,
                    max_turns=3,
                )
                routing = SimpleNamespace(
                    task_id=f"task-{req_id}",
                    task_ir={"task_type": "chat"},
                    use_mock=False,
                    routing_decision=["frontdoor"],
                    routing_strategy="rules",
                    formalization_applied=False,
                    timeout_s=30.0,
                    reasoning_budget=None,
                    generation_max_tokens=None,
                )
                with (
                    patch.object(stream_adapter, "_route_request", return_value=routing),
                    patch.object(stream_adapter, "_preprocess"),
                    patch.object(stream_adapter, "_init_primitives", return_value=primitives),
                    patch.object(stream_adapter, "_plan_review_gate", return_value=None),
                    patch.object(stream_adapter, "build_root_lm_prompt", return_value="rp"),
                    patch.object(stream_adapter, "build_corpus_context", return_value=""),
                ):
                    events = [ev async for ev in stream_adapter.generate_stream(req, state)]
                assert any(e.get("event") == "final" for e in events)
                assert events[-1].get("event") == "done"

        asyncio.run(_run_two_streams())

        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-stream-a",
            expected_path="stream",
            expected_calls=3,
            expected_prompt=100 + 30 + 160,
            expected_completion=12 + 4 + 8,
        )
        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-stream-b",
            expected_path="stream",
            expected_calls=1,
            expected_prompt=70,
            expected_completion=5,
        )
    finally:
        backend.close()


def test_legacy_chat_stream_records_stream_root_and_ratio_one(monkeypatch, tmp_path):
    ledger_path, roots_path = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "src.features.features",
        lambda: replace(features(), unified_streaming=False, usage_root_capture=True),
    )

    backend = _mock_backend(
        lambda _req: httpx.Response(200, text=_completion_sse('FINAL("legacy-ok")', prompt_n=45, cache_n=5, predicted_n=9)),
        use_chat_completions=False,
    )
    try:
        primitives = _make_primitives_for_backends(monkeypatch, {"frontdoor": backend})
        state = SimpleNamespace(
            progress_logger=None,
            tool_registry=None,
            script_registry=None,
            hybrid_router=None,
            registry=primitives.registry,
            health_tracker=None,
            admission=None,
        )
        req = ChatRequest(
            prompt="Legacy stream test",
            mock_mode=False,
            real_mode=True,
            request_id="req-legacy-stream",
            max_turns=2,
        )

        async def _consume() -> list[bytes]:
            with (
                patch("src.api.routes.chat.ensure_memrl_initialized"),
                patch("src.api.routes.chat.LLMPrimitives", return_value=primitives),
                patch("src.api.routes.chat.build_root_lm_prompt", return_value="rp"),
                patch("src.api.routes.chat.build_corpus_context", return_value=""),
            ):
                resp = await chat_stream(req, state)
                chunks = []
                async for chunk in resp.body_iterator:
                    chunks.append(chunk if isinstance(chunk, bytes) else str(chunk).encode())
                return chunks

        chunks = asyncio.run(_consume())
        body = b"".join(chunks).decode("utf-8")
        assert "legacy-ok" in body
        assert "[DONE]" in body

        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-legacy-stream",
            expected_path="stream",
            expected_calls=1,
            expected_prompt=50,
            expected_completion=9,
        )
    finally:
        backend.close()


def test_openai_compat_streaming_repl_nested_calls_ratio_is_one(monkeypatch, tmp_path):
    ledger_path, _ = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    reset_features()
    reset_state()
    get_state()

    responses = iter([
        _completion_sse("mid = llm_call('helper', role='worker_general')", prompt_n=80, cache_n=10, predicted_n=11),
        _completion_sse("helper-val", prompt_n=22, cache_n=3, predicted_n=6),
        _completion_sse('FINAL("v1-stream-answer")', prompt_n=110, cache_n=15, predicted_n=7),
    ])
    backend = _mock_backend(lambda _req: httpx.Response(200, text=next(responses)), use_chat_completions=False)

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            state = get_state()
            prims = _make_primitives_for_backends(
                monkeypatch, {"frontdoor": backend, "worker_general": backend}
            )
            state.registry = prims.registry

            with (
                patch("src.llm_primitives.LLMPrimitives", return_value=prims),
                patch("src.api.routes.openai_compat.build_root_lm_prompt", return_value="rp"),
            ):
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "orchestrator",
                        "messages": [{"role": "user", "content": "Compute via REPL"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
            assert resp.status_code == 200
            usage_events = []
            req_id = None
            for line in resp.text.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                payload = json.loads(line[6:])
                req_id = req_id or payload.get("id")
                if "usage" in payload and payload["usage"] is not None:
                    usage_events.append(payload["usage"])

            assert req_id is not None
            assert len(usage_events) == 1
            root_usage = usage_events[0]
            assert root_usage["prompt_tokens"] == 90 + 25 + 125
            assert root_usage["completion_tokens"] == 11 + 6 + 7
            assert root_usage["total_tokens"] == root_usage["prompt_tokens"] + root_usage["completion_tokens"]

            ledger_rows = [r for r in _read_jsonl(ledger_path) if r.get("request_id") == req_id]
            reports = tsr.check_all_fields(
                ledger_rows,
                {
                    req_id: {
                        "prompt_tokens": root_usage["prompt_tokens"],
                        "output_tokens_reported": root_usage["completion_tokens"],
                    }
                },
            )
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                assert reports[field]["requests"][req_id]["ratio"] == 1.0
                assert reports[field]["requests"][req_id]["status"] == "ok"
    finally:
        backend.close()
        reset_state()
        reset_features()


def test_chat_endpoint_cpu_role_ratio_is_one(monkeypatch, tmp_path):
    ledger_path, roots_path = _enable_logs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "src.features.features",
        lambda: replace(features(), usage_root_capture=True, script_interception=False, model_fallback=False),
    )

    backend = _mock_backend(
        lambda _req: httpx.Response(200, text=_completion_sse("42", prompt_n=77, cache_n=13, predicted_n=3)),
        use_chat_completions=False,
    )
    try:
        primitives = _make_primitives_for_backends(monkeypatch, {"frontdoor": backend})
        state = SimpleNamespace(
            progress_logger=None,
            tool_registry=None,
            script_registry=None,
            hybrid_router=None,
            registry=primitives.registry,
            active_requests=0,
            increment_active=lambda: None,
            decrement_active=lambda: None,
            increment_request=lambda **kw: None,
        )
        req = ChatRequest(
            prompt="What is 6*7?",
            mock_mode=False,
            real_mode=True,
            force_mode="direct",
            force_role="frontdoor",
            request_id="req-chat-cpu-1",
        )
        routing = SimpleNamespace(
            task_id="task-chat-cpu-1",
            task_ir={"task_type": "chat"},
            use_mock=False,
            routing_decision=["frontdoor"],
            routing_strategy="forced",
            formalization_applied=False,
            formalization_attempted=False,
            document_result=None,
            skill_context="",
            skill_ids=[],
            timeout_s=30.0,
            reasoning_budget=None,
            generation_max_tokens=None,
            factual_risk_score=0.0,
            factual_risk_band="low",
            difficulty_score=0.1,
            difficulty_band="easy",
            xmas_meta=None,
        )

        async def _run_chat():
            with (
                patch("src.api.routes.chat._route_request", return_value=routing),
                patch("src.api.routes.chat._preprocess"),
                patch("src.api.routes.chat._init_primitives", return_value=primitives),
                patch("src.api.routes.chat._plan_review_gate", return_value=None),
                patch("src.api.routes.chat.routing_stage_timing.telemetry_for", return_value=None),
            ):
                http_req = SimpleNamespace(headers={})
                return await chat(req, http_req, state)

        resp = asyncio.run(_run_chat())
        assert resp.prompt_tokens == 90
        assert resp.output_tokens_reported == 3
        _assert_ratios_one(
            ledger_path,
            roots_path,
            "req-chat-cpu-1",
            expected_path="cpu",
            expected_calls=1,
            expected_prompt=90,
            expected_completion=3,
        )
    finally:
        backend.close()


def test_token_span_ratio_total_tokens_and_double_count_detection(tmp_path):
    rows = [
        {
            "event": "settled",
            "request_id": "req-ok",
            "call": {
                "call_id": "c1",
                "parent_call_id": "span-parent",
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "censored": False,
                "pending": False,
            },
        },
        {
            "event": "settled",
            "request_id": "req-ok",
            "call": {
                "call_id": "c2",
                "parent_call_id": "span-parent",
                "prompt_tokens": 20,
                "completion_tokens": 5,
                "censored": False,
                "pending": False,
            },
        },
        {
            "event": "settled",
            "request_id": "req-dup",
            "call": {
                "call_id": "child",
                "parent_call_id": "parent",
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "censored": False,
                "pending": False,
            },
        },
        {
            "event": "settled",
            "request_id": "req-dup",
            "call": {
                "call_id": "parent",
                "parent_call_id": None,
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "censored": False,
                "pending": False,
            },
        },
    ]
    roots = {
        "req-ok": {"prompt_tokens": 50, "output_tokens_reported": 15, "path": "cpu"},
        "req-dup": {"prompt_tokens": 30, "output_tokens_reported": 10, "path": "gpu"},
    }
    reports = tsr.check_all_fields(rows, roots)
    assert reports["prompt_tokens"]["requests"]["req-ok"]["ratio"] == 1.0
    assert reports["completion_tokens"]["requests"]["req-ok"]["ratio"] == 1.0
    assert reports["total_tokens"]["requests"]["req-ok"]["ratio"] == 1.0
    assert reports["total_tokens"]["requests"]["req-dup"]["ratio"] == 2.0
    assert reports["total_tokens"]["requests"]["req-dup"]["status"] == "DEFECT_ratio_not_1"

    ledger_file = tmp_path / "ledger.jsonl"
    roots_file = tmp_path / "roots.json"
    ledger_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    roots_file.write_text(json.dumps(roots), encoding="utf-8")
    assert tsr.main(["--ledger", str(ledger_file), "--root", str(roots_file), "--field", "total_tokens"]) == 1
