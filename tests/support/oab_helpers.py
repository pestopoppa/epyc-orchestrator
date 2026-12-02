"""Shared OAB-7 (context bundle) / OAB-8 (scouts) test helpers.

Extracted from ``tests/unit/test_oab7_context_bundle.py`` and ``tests/unit/test_oab8_scouts.py``
so the INF-78 composition, OAB-17 review-fix and REPL-schema tests no longer import one test
module from another. The ``@pytest.fixture`` functions live here and are imported by name into
the test modules that use them (pytest registers them from the importing module's namespace).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.models import ChatResponse
from src.api.routes.chat_pipeline import scout_stage as S
from src.repl_environment import task_root as TR
from src.repl_environment.context_bundle import BUNDLE_SCHEMA

# ── OAB-7: context bundle ────────────────────────────────────────────────────────────────

SENTINEL = "ZQX-SENTINEL-7f3a"
#: The fixed instruction line every REPL root prompt ends its task with
#: (PromptBuilder.build_root_lm_prompt).
ROOT_MARK = "Answer or write code. End with FINAL()."


def _payload(**over):
    target = {"recipe": {"template": {"model": "Qwen3.8-27B-Q8_0.gguf", "threads": 96},
                         "build_dir": "/mnt/raid0/llm/build"},
              "requests": ["a", "b"], "note": "héllo ✓"}
    sections = [
        {"name": "preamble", "text": "## Task\nPropose ONE kernel change.\n", "inline": True},
        {"name": "target", "kind": "json",
         "text": "## Selected target\n```json\n" + json.dumps(target, indent=2, sort_keys=True)
                 + "\n```\n",
         "description": "the target JSON"},
        {"name": "big", "text": "\n".join(f"row {i}: filler {'x' * 60}" for i in range(400))
                                + f"\nneedle: {SENTINEL}\n"},
        {"name": "unicode", "text": "ünïcödé — 三 lines\nsecond\nthird"},
    ]
    payload = {"schema": BUNDLE_SCHEMA, "sections": sections,
               "manifest": {"prompt_sha256": "0" * 64, "source": "test"}}
    payload.update(over)
    return payload


class _RecordingPrimitives:
    """Stands in for LLMPrimitives: records EVERY prompt any role is sent, and plays a
    scripted model for the root role."""

    def __init__(self, script: list[str]):
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []
        self.total_tokens_generated = 0
        self.total_prompt_eval_ms = 0.0
        self.total_generation_ms = 0.0
        self.total_http_overhead_ms = 0.0
        self._last_predicted_tps = 0.0
        self._backends = {}
        self._early_stop_check = None
        self.mock_mode = False

    def llm_call(self, prompt, role=None, **kwargs):
        self.calls.append((str(role), prompt))
        # Only a REPL root prompt gets the scripted model; repair/summary/compaction
        # calls (any role) get a reply that parses as nothing.
        if ROOT_MARK in prompt and self.script:
            return self.script.pop(0)
        return "summary"

    def root_prompts(self) -> list[str]:
        return [p for _, p in self.calls if ROOT_MARK in p]

    def get_cache_stats(self):
        return {}

    def __getattr__(self, name):          # anything else the pipeline probes
        return MagicMock()


def _state():
    state = MagicMock()
    state.tool_registry = None
    state.script_registry = None
    state.hybrid_router = None
    state.session_store = None
    return state


async def _run(request, primitives):
    from src.api.routes.chat_pipeline.repl_executor import _execute_repl
    from src.api.routes.chat_utils import RoutingResult
    from src.roles import Role

    routing = RoutingResult(task_id="oab7-test", task_ir={}, use_mock=False,
                            routing_strategy="forced", formalization_applied=False,
                            document_result=None)
    return await _execute_repl(request=request, routing=routing, primitives=primitives,
                               state=_state(), start_time=time.perf_counter(),
                               initial_role=Role.FRONTDOOR)


# ── OAB-8: scouts ────────────────────────────────────────────────────────────────────────

SCRATCH_BASE = Path("/mnt/raid0/llm/tmp")

KERNEL_C = """#include "quants.h"

// the hot dot product
static inline float helper(int x) { return x * 0.5f; }

void ggml_vec_dot_q4_K_q8_K(int n, float * s, const void * vx, const void * vy) {
    const block_q4_K * x = vx;
    float sumf = 0;
    for (int i = 0; i < n; ++i) {
        sumf += helper(x[i].d);
    }
    *s = sumf;
}
"""


@pytest.fixture(autouse=True)
def _no_leaked_scope(monkeypatch):
    monkeypatch.delenv(TR.ENV_VAR, raising=False)
    TR.clear_request_scope()
    yield
    TR.clear_request_scope()


@pytest.fixture()
def lane():
    base = SCRATCH_BASE / f"test_oab8_{uuid.uuid4().hex[:10]}"
    root, outside = base / "lane", base / "outside"
    (root / "ggml" / "src").mkdir(parents=True)
    outside.mkdir(parents=True)
    (root / "ggml" / "src" / "quants.c").write_text(KERNEL_C)
    (root / "ggml" / "src" / "quants.h").write_text(
        "void ggml_vec_dot_q4_K_q8_K(int n, float * s, const void * vx, const void * vy);\n")
    (root / "ggml" / "src" / "ops.cpp").write_text(
        "void ggml_compute_forward_mul_mat(void) {\n    // matmul driver\n}\n")
    (outside / "secret.txt").write_text("SECRET\n")
    scope = TR.TaskScope(root=str(root.resolve()), edit_mode=TR.EDIT_MODE_NONE)
    yield SimpleNamespace(base=base, root=root, outside=outside, scope=scope)
    shutil.rmtree(base, ignore_errors=True)


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


class FakeResolver:
    """`ContextLimitResolver.pool_occupancy` stand-in: `busy` of `total` slots processing."""

    def __init__(self, total: int | None = 4, busy: int = 0):
        self.total, self.busy, self.calls = total, busy, 0

    def pool_occupancy(self, url):
        self.calls += 1
        if self.total is None:
            return None
        from src.backends.context_limits import PoolOccupancy, SlotState

        slots = tuple(SlotState(slot_id=i, n_ctx=196608, is_processing=i < self.busy,
                                n_prompt_tokens=100 if i < self.busy else 0, n_remain=None)
                      for i in range(self.total))
        return PoolOccupancy(url=url, slots=slots)


class ScriptedTransport:
    """Per-scout scripted replies keyed by the target's label (from the first user message).

    Tracks live concurrency; optional barrier makes the FIRST call of each scout wait until
    `barrier.parties` scouts are inside `complete` at the same time."""

    name = "fake"

    def __init__(self, scripts: dict[str, list], *, barrier: threading.Barrier | None = None,
                 delay_s: float = 0.0):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.barrier = barrier
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.calls: list[tuple[str, list[dict]]] = []
        self.seen_first: set[str] = set()

    def _label(self, messages):
        first_user = messages[1]["content"]
        for key in self.scripts:
            if key in first_user:
                return key
        raise AssertionError(f"no script for {first_user[:80]!r}")

    def complete(self, messages, *, max_tokens, should_stop, timeout_s):
        label = self._label(messages)
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            first = label not in self.seen_first
            self.seen_first.add(label)
            self.calls.append((label, [dict(m) for m in messages]))
        try:
            if first and self.barrier is not None:
                self.barrier.wait()
            if self.delay_s:
                time.sleep(self.delay_s)
            step = self.scripts[label].pop(0)
            if isinstance(step, Exception):
                raise step
            if callable(step):
                return step(should_stop)
            return S.CompletionResult(step, prompt_tokens=1000, completion_tokens=50)
        finally:
            with self.lock:
                self.active -= 1


def _spec(targets, **extra):
    spec = {"enabled": True, "targets": targets, "max": 4, "max_turns": 4,
            "summary_tokens": 400, "budget_s": 20.0, "reserve_slots": 1}
    spec.update(extra)
    return spec


def _summary(tag: str) -> str:
    return f"SUMMARY\n{tag}: the loop at ggml/src/quants.c:9 dominates; lead: unroll x4."


def _pipeline_patches(mock_primitives, routing, executed, captured):
    def fake_repl(request, *_a, **_k):
        captured["prompt"] = request.prompt
        return executed

    return (
        patch("src.api.routes.chat._route_request", return_value=routing),
        patch("src.api.routes.chat._preprocess", return_value=None),
        patch("src.api.routes.chat._init_primitives", return_value=mock_primitives),
        patch("src.api.routes.chat._plan_review_gate", return_value=None),
        patch("src.api.routes.chat._execute_vision", new=AsyncMock(return_value=None)),
        patch("src.api.routes.chat._execute_proactive", new=AsyncMock(return_value=None)),
        patch("src.api.routes.chat._try_cheap_first", new=AsyncMock(return_value=None)),
        patch("src.api.routes.chat._execute_repl", new=AsyncMock(side_effect=fake_repl)),
    )


@pytest.fixture()
def pipeline():
    from src.api.routes.chat_utils import RoutingResult
    from src.api.state import AppState

    state = MagicMock(spec=AppState)
    for attr in ("progress_logger", "hybrid_router", "tool_registry", "script_registry", "registry"):
        setattr(state, attr, None)
    primitives = MagicMock()
    primitives.request_context = MagicMock(return_value=nullcontext())
    primitives.server_urls = {"frontdoor": "full:http://127.0.0.1:8070,http://127.0.0.1:8080",
                              "architect_general": "http://127.0.0.1:8083"}
    routing = RoutingResult(task_id="t-oab8", task_ir={"task_type": "chat", "objective": "x"},
                            use_mock=False, routing_decision=["frontdoor"],
                            routing_strategy="rules", skill_ids=[])
    executed = ChatResponse(answer='{"abstain": "x"}', turns=3, elapsed_seconds=0.1,
                            mock_mode=False, real_mode=True, routed_to="frontdoor", mode="repl")
    return SimpleNamespace(state=state, primitives=primitives, routing=routing, executed=executed)


def _run_handle_chat(pipeline, req, captured, transport=None, resolver=None):
    from src.api.routes.chat import _handle_chat
    from src.backends import context_limits as CL

    patches = _pipeline_patches(pipeline.primitives, pipeline.routing, pipeline.executed, captured)
    CL.set_context_limit_resolver(resolver or FakeResolver())
    TR.begin_request_scope(req.task_root, req.edit_mode, req.read_roots)
    try:
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], \
                patches[6], patches[7], \
                patch.object(S, "ChatCompletionsTransport",
                             side_effect=lambda url, **kw: (captured.setdefault("url", url),
                                                            transport)[1]):
            return asyncio.run(_handle_chat(req, pipeline.state))
    finally:
        CL.set_context_limit_resolver(None)
        TR.clear_request_scope()
