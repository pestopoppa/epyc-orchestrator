"""Pin overnight promotions and hermetic fail-open behavior; no serving processes.

UFH-21 structured role serialization lives in /mnt/raid0/llm/harness/opencode.
Orchestrator has no corresponding serializer promotion flag: its existing
compaction_failed_action_ledger and control_token_neutraliser are already ON.
Role-aware compaction is a separate, unpromoted experiment and stays OFF.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pytest

from src.feature_waves import production_feature_env
from src.features import _FEATURE_REGISTRY, get_features
from src.prompt_builders import tool_picker as tp
from src.prompt_builders import tool_selector as ts
from src.repl_environment.context_search import DenseResult, OutcomeEmbedder
from src.runtime_flag_spec import baseline_posture, compute_drift, load_spec
from tests.unit.test_feature_waves_bucket_a1 import BUCKET_A1, BUCKET_B, BUCKET_C_SAMPLE
from tests.unit.test_feature_waves_bucket_a2 import BUCKET_A2, HELD_A2

PROMOTED = set(BUCKET_A1) | (set(BUCKET_A2) - HELD_A2) | {
    "tool_selector", "repl_embedding_pool",
}
NEGATIVE = set(BUCKET_B + BUCKET_C_SAMPLE) | {
    "provisional_answer", "prefix_stable_order", "autopilot_speed_physical_bound",
    "role_aware_compaction",
}
TOOLS = [
    {"name": f"tool_{i}", "description": f"handle topic{i}", "parameters": {}}
    for i in range(12)
]


def test_production_roundtrip_and_negative_ab(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    for spec in _FEATURE_REGISTRY:
        monkeypatch.delenv(spec.env_name or f"ORCHESTRATOR_{spec.env_var}", raising=False)
    env = production_feature_env()
    assert env[ts.ENV_FLAG] == "embed"
    assert env["ORCHESTRATOR_TOOL_SELECTOR_SHADOW"] == "off"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    resolved = get_features(production=True)
    baseline, _ = baseline_posture()
    assert len(set(BUCKET_A1) | (set(BUCKET_A2) - HELD_A2)) == 32
    for name in PROMOTED:
        assert baseline[name] is True
        assert getattr(resolved, name) is True
        assert load_spec().expected_posture()[name] is True
    for name in NEGATIVE:
        assert baseline[name] is False
        assert getattr(resolved, name) is False
    for name, enabled in baseline.items():
        assert getattr(resolved, name) is enabled, name
    assert ts.selector_variant() == "embed"


@pytest.mark.parametrize("phase", ["documents", "query"])
@pytest.mark.parametrize("error", [ConnectionRefusedError, TimeoutError, httpx.ConnectError])
def test_selector_transport_exceptions_fail_open(phase, error):
    class Embedder:
        model_id = "bge-large-en-v1.5"

        def embed(self, texts, *, timeout_s, admission_wait_s):
            assert 0 < timeout_s <= 0.5
            assert admission_wait_s == 0
            if phase == "documents" or len(texts) == 1:
                raise error("http://127.0.0.1:8090 unavailable")
            return DenseResult(np.ones((len(texts), 2)), self.model_id)

    result = ts.EmbeddingToolSelector(Embedder(), TOOLS).select("topic7", k=1)
    assert result.selected == ["tool_7"]
    assert result.fallback.startswith("lexical:")


@pytest.fixture
def isolated_picker(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setenv(ts.ENV_FLAG, "embed")
    monkeypatch.setenv(tp.ENV_LOG, "")
    monkeypatch.setattr(tp, "BREAKER", tp.Breaker())
    monkeypatch.setattr(ts, "_NATIVE_PROVIDER", None)
    monkeypatch.setattr(ts, "_PROVIDER", None)
    monkeypatch.setattr(ts, "_TOOLS_SOURCE", None)
    tp.clear_selectors()
    tp.clear_frozen()
    yield
    tp.clear_selectors()
    tp.clear_frozen()


@pytest.mark.parametrize("failure", ["refused", "timeout", "healthy"])
def test_real_pool_8090_native_and_repl_fail_open(isolated_picker, monkeypatch, failure):
    from src.embedding_pool.client import SyncPooledEmbedder
    from src.embedding_pool.policy import EmbeddingPoolPolicy
    from src.embedding_pool.scheduler import EmbeddingScheduler
    from tests.support.topology import make_topology

    calls = []

    async def transport(request):
        assert request.url.port == 8090
        calls.append(request)
        if failure == "refused":
            raise httpx.ConnectError("connection refused", request=request)
        if failure == "timeout":
            # A stalled transport is cancelled by the pool's call deadline.
            import asyncio

            await asyncio.sleep(10)
        texts = json.loads(request.content)["content"]
        return httpx.Response(200, json=[{"embedding": [1.0, 0.5]} for _ in texts])

    policy = EmbeddingPoolPolicy().with_client(embedding_dim=2).with_cap(enabled=False)
    scheduler = EmbeddingScheduler(make_topology(ports=(8090,), slots=32), policy)
    with (
        SyncPooledEmbedder(scheduler, transport=httpx.MockTransport(transport)) as sync,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        # Join picker work before closing the pool loop after a budget timeout.
        monkeypatch.setattr(tp, "_EXEC", executor)
        embedder = OutcomeEmbedder(sync.try_embed_many, "bge-large-en-v1.5")
        assert ts.wire_default_providers(embedder=embedder, tools_source=lambda: TOOLS)["wired"]
        native = [{"type": "function", "function": {"name": t["name"],
                   "description": t["description"], "parameters": {}}} for t in TOOLS]
        start = time.monotonic()
        selected = ts.select_native_tools(native, [{"role": "user", "content": "topic7"}])
        block = ts.maybe_selected_tools_block("topic7")
        assert time.monotonic() - start < 2.0
        assert selected and all(t in native or t["function"]["name"] in
                                {"list_tools", "search_tools", "describe_tool"} for t in selected)
        assert block is None or "FINAL(" in block
        assert calls
        if failure == "healthy":
            result = ts.EmbeddingToolSelector(embedder, TOOLS).select("topic7")
            assert result.fallback is None
        else:
            # Either lexical A_pick or the untouched full list is safe.
            assert selected == native or "tool_7" in [t["function"]["name"] for t in selected]
    assert scheduler.total_in_flight() == 0


def test_hermetic_strict_drift_cli(tmp_path):
    spec = load_spec()
    live = tmp_path / "runtime_flags.json"
    live.write_text(json.dumps({"flags": {
        name: {"value": entry.expected, "set_by": "unit-test"}
        for name, entry in spec.flags.items() if not entry.follows_baseline
    }}))
    assert compute_drift(spec, live) == []
    env = dict(os.environ, ORCHESTRATOR_RUNTIME_FLAGS_PATH=str(live))
    result = subprocess.run(
        [sys.executable, "scripts/validate/runtime_flags_drift.py", "--strict"],
        cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True,
        text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No drift:" in result.stdout
