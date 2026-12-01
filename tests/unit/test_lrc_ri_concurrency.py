"""LRC-RI-CONCURRENCY: Zero-inference async conformance probe & repair verification.

Drives the real `/chat` and unified-stream routing seams (`_handle_chat`,
`_route_request_async`, `_route_request`, `_select_mode`, `generate_stream`,
and `HybridRouter._build_classifier_features`) with a controllably delayed
fake embedder and an independent asyncio event-loop sentinel ticking every 8 ms.

Note: pytest-asyncio is not installed in the orchestrator venv, so every test
uses synchronous ``def test_*(): asyncio.run(...)`` execution.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import MemoryEntry
from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.progress_logger import ProgressLogger
from orchestration.repl_memory.retriever import (
    RetrievalConfig,
    RuleBasedRouter,
    TwoPhaseRetriever,
)
from src.api.models import ChatRequest, ChatResponse
from src.api.routes.chat import _handle_chat
from src.api.routes.chat_pipeline import stream_adapter
from src.api.routes.chat_pipeline.routing import _route_request, _route_request_async
from src.api.routes.chat_routing import _select_mode
from src.api.services import memrl as memrl_service


class _ControllablyDelayedEmbedder:
    """Zero-inference fake embedder simulating blocking sync HTTP/socket latency."""

    def __init__(self, delay_s: float = 0.15, *, fail_on_substring: str | None = None):
        self.delay_s = delay_s
        self.fail_on_substring = fail_on_substring
        self._lock = threading.Lock()
        self.calls: list[str] = []

    def embed_task_ir(self, task_ir: dict, side: str | None = None) -> np.ndarray:
        objective = str(task_ir.get("objective", ""))
        if self.fail_on_substring and self.fail_on_substring in objective:
            time.sleep(self.delay_s * 0.25)
            raise RuntimeError(f"embedder failure on {objective}")
        time.sleep(self.delay_s)
        with self._lock:
            self.calls.append(objective)
        if "beta" in objective:
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def embed_classification_prompt(
        self, prompt: str, classification_type: str = "routing", side: str | None = None
    ) -> np.ndarray:
        time.sleep(self.delay_s)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class _DeterministicFakeStore:
    """In-memory episodic store returning distinct role/Q candidates by vector."""

    def retrieve_by_similarity(
        self,
        query_embedding: np.ndarray,
        k: int = 20,
        action_type: str | None = None,
        min_q_value: float = 0.0,
    ) -> list[MemoryEntry]:
        now = datetime.now(timezone.utc)
        is_beta = float(query_embedding[1]) > float(query_embedding[0])
        if is_beta:
            vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            action = "coder_escalation:repl"
            role = "coder_escalation"
            q_val = 0.88
        else:
            vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            action = "frontdoor:direct"
            role = "frontdoor"
            q_val = 0.91
        return [
            MemoryEntry(
                id=f"{role}-{i}",
                embedding=vec,
                action=action,
                action_type="routing",
                context={"role": role},
                outcome="success",
                q_value=q_val,
                created_at=now,
                updated_at=now,
                update_count=4,
                similarity_score=0.96,
            )
            for i in range(4)
        ]

    def count(self) -> int:
        return 4


def _make_state(
    *,
    delay_s: float = 0.15,
    routing_classifier=None,
    progress_logger: ProgressLogger | None = None,
    fail_on_substring: str | None = None,
):
    embedder = _ControllablyDelayedEmbedder(delay_s=delay_s, fail_on_substring=fail_on_substring)
    retriever = TwoPhaseRetriever(
        store=_DeterministicFakeStore(),
        embedder=embedder,
        config=RetrievalConfig(min_similarity=0.1, confidence_threshold=0.1),
    )
    router = HybridRouter(
        retriever=retriever,
        rule_based_router=RuleBasedRouter(routing_hints={}),
        routing_classifier=routing_classifier,
    )
    state = SimpleNamespace(
        _memrl_initialized=True,
        q_scorer=MagicMock(),
        hybrid_router=router,
        failure_graph=None,
        progress_logger=progress_logger,
        registry=None,
        llm_primitives=None,
        active_requests=0,
        tool_registry=None,
        script_registry=None,
        binding_router=None,
        increment_request=lambda **kw: None,
    )
    return state, embedder, router


def _mock_primitives() -> MagicMock:
    prims = MagicMock()
    prims._backends = {"frontdoor": MagicMock(), "coder_escalation": MagicMock()}
    prims.total_tokens_generated = 1
    prims.total_generation_ms = 1.0
    prims.get_request_prompt_tokens = lambda: 0
    prims.get_request_output_usage = lambda: (1, "reported", ["mock"])
    return prims


def _fast_routing_patches():
    """Keep routing seam pure and fast without waiting on disk/YAML cold loads."""
    return (
        patch(
            "src.api.routes.chat_routing._live_heuristic_prior_roles",
            return_value=("frontdoor", "coder_escalation"),
        ),
        patch(
            "src.api.routes.chat_pipeline.routing_decision._vision_only_roles",
            return_value=frozenset({"worker_vision", "vision_escalation"}),
        ),
        patch(
            "src.registry.stack_priors.live_stack_role_ids",
            return_value={"frontdoor", "coder_escalation"},
        ),
        patch(
            "src.api.routes.chat_pipeline.routing_decision._needs_long_context",
            return_value=(False, "fits"),
        ),
    )


async def _run_with_sentinel(coro_fn, *, tick_interval_s: float = 0.008):
    """Run ``coro_fn()`` alongside an independent asyncio loop sentinel."""
    ticks: list[float] = []
    stop = False

    async def sentinel() -> None:
        while not stop:
            ticks.append(time.perf_counter())
            await asyncio.sleep(tick_interval_s)

    sentinel_task = asyncio.create_task(sentinel())
    await asyncio.sleep(tick_interval_s * 3)
    t0 = time.perf_counter()
    try:
        result = await coro_fn()
    finally:
        t1 = time.perf_counter()
        stop = True
        await sentinel_task

    during = [t for t in ticks if t0 <= t <= t1]
    window_points = [t0, *during, t1]
    gaps_ms = [(b - a) * 1000.0 for a, b in zip(window_points, window_points[1:])]
    return {
        "result": result,
        "wall_s": t1 - t0,
        "ticks_during": len(during),
        "max_gap_ms": max(gaps_ms) if gaps_ms else 0.0,
    }


def test_probe_negative_control_detects_blocking_sync_routing():
    """Negative control: calling sync `_route_request` directly on the event loop starves sentinel."""
    state, embedder, _ = _make_state(delay_s=0.15)
    requests = [
        ChatRequest(prompt=f"alpha negative control {i}", mock_mode=False, real_mode=True)
        for i in range(4)
    ]

    async def blocking_incumbent_call(req: ChatRequest):
        # Intentionally reproduce the un-offloaded incumbent call pattern.
        return _route_request(req, state)

    async def scenario():
        return await asyncio.gather(*(blocking_incumbent_call(req) for req in requests))

    p1, p2, p3, p4 = _fast_routing_patches()
    with p1, p2, p3, p4:
        probe = asyncio.run(_run_with_sentinel(scenario))

    assert len(probe["result"]) == 4
    assert len(embedder.calls) == 4
    # Direct sync calls block the event loop for the full 4 * 0.15s = 0.60s window.
    assert probe["ticks_during"] <= 1
    assert probe["max_gap_ms"] >= 450.0
    assert probe["wall_s"] >= 0.55


def test_repaired_handle_chat_routing_permits_sentinel_progress_and_concurrent_requests():
    """Repaired `/chat` seam offloads routing + mode selection so sentinel ticks freely."""
    state, embedder, _ = _make_state(delay_s=0.15)
    requests = [
        ChatRequest(
            prompt=f"alpha analyze concurrent request {i} carefully",
            mock_mode=False,
            real_mode=True,
        )
        for i in range(4)
    ]
    prims = _mock_primitives()

    def make_resp(*_args, **_kwargs) -> ChatResponse:
        return ChatResponse(answer="ok", turns=1, elapsed_seconds=0.01, mock_mode=False)

    async def scenario():
        return await asyncio.gather(*(_handle_chat(req, state) for req in requests))

    p1, p2, p3, p4 = _fast_routing_patches()
    with (
        p1,
        p2,
        p3,
        p4,
        patch("src.api.routes.chat._init_primitives", return_value=prims),
        patch("src.api.routes.chat._try_cheap_first", AsyncMock(return_value=None)),
        patch("src.api.routes.chat._execute_direct", side_effect=make_resp),
        patch("src.api.routes.chat._execute_repl", AsyncMock(side_effect=make_resp)),
        patch("src.api.routes.chat._vision_roles", return_value=frozenset({"worker_vision"})),
        patch("src.chat_completions_roles.chat_completions_roles", return_value=frozenset()),
    ):
        probe = asyncio.run(_run_with_sentinel(scenario))

    responses = probe["result"]
    assert len(responses) == 4
    # 4 requests x (1 route embed + 1 mode embed) = 8 embedder calls.
    assert len(embedder.calls) == 8
    # Sentinel ticked repeatedly while embeddings were pending (vs <= 1 in blocking control).
    assert probe["ticks_during"] >= 15
    assert probe["max_gap_ms"] < 550.0  # well below 8x150ms=1200ms blocking floor under taskset -c 1
    # Concurrent execution finishes faster than 8 * 0.15s = 1.20s serial even under single-core contention.
    assert probe["wall_s"] < 1.05


def test_classifier_feature_construction_offloaded_through_chat_seam():
    """Classifier fast-path `_build_classifier_features` embedding never blocks event loop."""

    class _FakeRoutingClassifier:
        def predict_action(self, features: np.ndarray) -> tuple[str, float]:
            assert features.shape == (11,)  # 4-dim fake embedding + 5 task_type + 2 scalars
            return "coder_escalation:repl", 0.95

    state, embedder, _ = _make_state(delay_s=0.15, routing_classifier=_FakeRoutingClassifier())
    requests = [
        ChatRequest(
            prompt=f"alpha classifier feature request {i} step by step",
            mock_mode=False,
            real_mode=True,
        )
        for i in range(4)
    ]
    prims = _mock_primitives()

    async def fake_repl(request, routing, primitives, _state, start_time, initial_role):
        return ChatResponse(
            answer="done",
            turns=1,
            elapsed_seconds=0.01,
            mock_mode=False,
            routed_to=str(initial_role),
            routing_strategy=routing.routing_strategy,
        )

    async def scenario():
        return await asyncio.gather(*(_handle_chat(req, state) for req in requests))

    p1, p2, p3, p4 = _fast_routing_patches()
    with (
        p1,
        p2,
        p3,
        p4,
        patch("src.api.routes.chat._init_primitives", return_value=prims),
        patch("src.api.routes.chat._try_cheap_first", AsyncMock(return_value=None)),
        patch("src.api.routes.chat._execute_repl", side_effect=fake_repl),
        patch("src.api.routes.chat._vision_roles", return_value=frozenset({"worker_vision"})),
    ):
        probe = asyncio.run(_run_with_sentinel(scenario))

    responses = probe["result"]
    assert len(responses) == 4
    assert all(r.routed_to == "coder_escalation" for r in responses)
    assert all(r.routing_strategy == "classifier" for r in responses)
    assert len(embedder.calls) == 8
    assert probe["ticks_during"] >= 15
    assert probe["max_gap_ms"] < 550.0  # well below 8x150ms=1200ms blocking floor under taskset -c 1


def test_unified_stream_routing_is_non_blocking():
    """Unified streaming adapter (`generate_stream`) offloads routing without blocking loop."""
    state, embedder, _ = _make_state(delay_s=0.15)
    requests = [
        ChatRequest(prompt=f"alpha stream {i}", mock_mode=False, real_mode=True)
        for i in range(4)
    ]
    prims = _mock_primitives()

    async def fake_stream_repl(request, routing, primitives, _state, start_time):
        yield {"event": "final", "data": json.dumps({"answer": routing.task_id})}
        yield {"event": "done", "data": "[DONE]"}

    async def collect_one(req: ChatRequest):
        return [ev async for ev in stream_adapter.generate_stream(req, state)]

    async def scenario():
        return await asyncio.gather(*(collect_one(req) for req in requests))

    p1, p2, p3, p4 = _fast_routing_patches()
    with (
        p1,
        p2,
        p3,
        p4,
        patch.object(stream_adapter, "_init_primitives", return_value=prims),
        patch.object(stream_adapter, "_plan_review_gate", return_value=None),
        patch.object(stream_adapter, "_stream_repl", side_effect=fake_stream_repl),
    ):
        probe = asyncio.run(_run_with_sentinel(scenario))

    streams = probe["result"]
    assert len(streams) == 4
    assert all(evs[-1]["event"] == "done" for evs in streams)
    assert len(embedder.calls) == 4
    assert probe["ticks_during"] >= 10
    assert probe["max_gap_ms"] < 400.0  # well below 4x150ms=600ms blocking floor under taskset -c 1


def test_concurrent_shared_router_isolates_request_metadata_and_stage_timing(tmp_path: Path):
    """Concurrent requests sharing one HybridRouter never cross-contaminate metadata or ContextVars."""
    progress_logger = ProgressLogger(log_dir=tmp_path)
    state, _, router = _make_state(delay_s=0.05, progress_logger=progress_logger)

    # Stagger beta slightly faster than alpha so threads interleave between route() and log_routing_start().
    orig_embed = router.retriever.embedder.embed_task_ir

    def staggered_embed(task_ir: dict, side: str | None = None) -> np.ndarray:
        obj = str(task_ir.get("objective", ""))
        if "alpha" in obj:
            time.sleep(0.08)
        else:
            time.sleep(0.02)
        return orig_embed(task_ir, side=side)

    router.retriever.embedder.embed_task_ir = staggered_embed

    reqs = [
        ChatRequest(
            prompt=f"alpha task {i} analyze",
            request_id=f"req-alpha-{i}",
            mock_mode=False,
            real_mode=True,
        )
        for i in range(3)
    ] + [
        ChatRequest(
            prompt=f"beta task {i} analyze",
            request_id=f"req-beta-{i}",
            mock_mode=False,
            real_mode=True,
        )
        for i in range(3)
    ]
    prims = _mock_primitives()

    async def fake_repl(request, routing, primitives, _state, start_time, initial_role):
        return ChatResponse(
            answer=request.request_id or "",
            turns=1,
            elapsed_seconds=0.01,
            mock_mode=False,
            routed_to=str(initial_role),
            routing_strategy=routing.routing_strategy,
        )

    def make_direct(request, routing, primitives, _state, start_time, initial_role):
        return ChatResponse(
            answer=request.request_id or "",
            turns=1,
            elapsed_seconds=0.01,
            mock_mode=False,
            routed_to=str(initial_role),
            routing_strategy=routing.routing_strategy,
        )

    async def scenario():
        return await asyncio.gather(*(_handle_chat(r, state) for r in reqs))

    p1, p2, p3, p4 = _fast_routing_patches()
    with (
        p1,
        p2,
        p3,
        p4,
        patch("src.api.routes.chat._init_primitives", return_value=prims),
        patch("src.api.routes.chat._try_cheap_first", AsyncMock(return_value=None)),
        patch("src.api.routes.chat._execute_direct", side_effect=make_direct),
        patch("src.api.routes.chat._execute_repl", side_effect=fake_repl),
        patch("src.api.routes.chat._vision_roles", return_value=frozenset({"worker_vision"})),
        patch("src.chat_completions_roles.chat_completions_roles", return_value=frozenset()),
    ):
        responses = asyncio.run(scenario())

    assert len(responses) == 6
    by_id = {resp.answer: resp for resp in responses}
    for i in range(3):
        assert by_id[f"req-alpha-{i}"].routed_to == "frontdoor"
        assert by_id[f"req-beta-{i}"].routed_to == "coder_escalation"
        # ContextVar `RoutingStageTiming` survived asyncio.to_thread for every request.
        assert isinstance(by_id[f"req-alpha-{i}"].routing_stage_ms["route"], float)
        assert isinstance(by_id[f"req-alpha-{i}"].routing_stage_ms["mode"], float)
        assert isinstance(by_id[f"req-beta-{i}"].routing_stage_ms["route"], float)

    progress_logger.flush()
    log_files = sorted(tmp_path.glob("*.jsonl"))
    assert log_files
    events = [
        json.loads(line)
        for path in log_files
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    decisions = [ev for ev in events if ev.get("event_type") == "routing_decision"]
    assert len(decisions) == 6
    meta_by_req = {ev["data"]["request_id"]: ev["data"] for ev in decisions}
    for i in range(3):
        assert meta_by_req[f"req-alpha-{i}"]["chosen_action"] == "frontdoor:direct"
        assert meta_by_req[f"req-alpha-{i}"]["q_topk"] == [0.91, 0.91, 0.91, 0.91]
        assert meta_by_req[f"req-beta-{i}"]["chosen_action"] == "coder_escalation:repl"
        assert meta_by_req[f"req-beta-{i}"]["q_topk"] == [0.88, 0.88, 0.88, 0.88]


def test_concurrent_async_routing_is_identical_to_sync_execution():
    """Concurrent `_route_request_async` + `_select_mode` matches synchronous execution."""
    reqs = [
        ChatRequest(prompt="alpha plan analysis carefully", mock_mode=False, real_mode=True),
        ChatRequest(prompt="beta implement parser step by step", mock_mode=False, real_mode=True),
        ChatRequest(prompt="What is 2+2?", mock_mode=False, real_mode=True),
        ChatRequest(prompt="forced check", mock_mode=False, real_mode=True, force_role="coder_escalation"),
    ]

    p1, p2, p3, p4 = _fast_routing_patches()
    with p1, p2, p3, p4:
        sync_state, _, _ = _make_state(delay_s=0.01)
        sync_results = []
        for req in reqs:
            r = _route_request(req, sync_state)
            m = _select_mode(req.prompt, req.context or "", sync_state)
            sync_results.append((r.routing_decision, r.routing_strategy, m))

        async_state, _, _ = _make_state(delay_s=0.03)

        async def run_all():
            async def one(req: ChatRequest):
                r = await _route_request_async(req, async_state)
                m = await asyncio.to_thread(_select_mode, req.prompt, req.context or "", async_state)
                return (r.routing_decision, r.routing_strategy, m)

            return await asyncio.gather(*(one(req) for req in reqs))

        async_results = asyncio.run(run_all())

    assert async_results == sync_results


def test_concurrent_ensure_memrl_initialized_is_thread_safe():
    """Cold-start `ensure_memrl_initialized` initializes once without concurrent False races."""
    init_calls = 0

    class _SlowFakeStore:
        def __init__(self):
            nonlocal init_calls
            time.sleep(0.05)
            init_calls += 1

    state = SimpleNamespace(
        _memrl_initialized=False,
        q_scorer=None,
        q_scorer_enabled=True,
        episodic_store=None,
        hybrid_router=None,
        progress_logger=None,
        registry=SimpleNamespace(routing_hints={}),
    )

    async def scenario():
        return await asyncio.gather(
            *(asyncio.to_thread(memrl_service.ensure_memrl_initialized, state) for _ in range(6))
        )

    fake_features = SimpleNamespace(
        memrl=True,
        specialist_routing=False,
        skillbank=False,
        graph_router=False,
        routing_classifier=False,
        dar4_bilinear_predictor=False,
    )
    with (
        patch.object(memrl_service, "features", return_value=fake_features),
        patch.object(memrl_service, "_require_live_q_scorer_priors"),
        patch.object(memrl_service, "EpisodicStore", _SlowFakeStore),
        patch.object(memrl_service, "TaskEmbedder", MagicMock),
        patch.object(memrl_service, "ProgressReader", MagicMock),
        patch.object(memrl_service, "QScorer", MagicMock),
        patch.object(memrl_service, "ScoringConfig", MagicMock),
        patch.object(memrl_service, "TwoPhaseRetriever", MagicMock),
        patch.object(memrl_service, "RetrievalConfig", MagicMock),
        patch.object(memrl_service, "RuleBasedRouter", MagicMock),
        patch.object(memrl_service, "HybridRouter", MagicMock),
        patch.object(
            memrl_service,
            "build_routing_model_bundle",
            return_value=SimpleNamespace(routing_graph=None, hybrid_router_kwargs=lambda: {}),
        ),
    ):
        results = asyncio.run(scenario())

    assert results == [True] * 6
    assert init_calls == 1
    assert state.hybrid_router is not None
    assert state.q_scorer is not None


def test_cancellation_and_exception_propagation_are_clean():
    """CancelledError and embedder exceptions propagate cleanly without stalling siblings."""
    state, _, _ = _make_state(delay_s=0.18, fail_on_substring="boom")

    async def scenario():
        # 1. Cancellation while in-flight
        slow_req = ChatRequest(prompt="alpha cancel me", mock_mode=False, real_mode=True)
        ok_req = ChatRequest(prompt="alpha survivor", mock_mode=False, real_mode=True)
        cancel_task = asyncio.create_task(_route_request_async(slow_req, state))
        ok_task = asyncio.create_task(_route_request_async(ok_req, state))
        await asyncio.sleep(0.03)
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task
        ok_res = await ok_task
        assert ok_res.routing_decision == ["frontdoor"]

        # 2. Exception propagation from router/embedder
        def failing_route(req, _state):
            time.sleep(0.02)
            raise RuntimeError("injected routing boom")

        with pytest.raises(RuntimeError, match="injected routing boom"):
            await _route_request_async(ok_req, state, route_fn=failing_route)

        # 3. Subsequent request still succeeds cleanly on the same shared router
        after_res = await _route_request_async(ok_req, state)
        assert after_res.routing_decision == ["frontdoor"]

    p1, p2, p3, p4 = _fast_routing_patches()
    with p1, p2, p3, p4:
        probe = asyncio.run(_run_with_sentinel(scenario))

    assert probe["ticks_during"] >= 10
