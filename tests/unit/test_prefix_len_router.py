"""Unit tests & offline mixed-length replay for RTG-W27-PREFIX-LEN-ROUTER.

Verifies:
1. Default-False feature flag ``prefix_len_router`` in ``src/features.py`` and
   ``orchestration/runtime_flags.spec.yaml``, plus byte-identical legacy
   behavior when off.
2. Exact LiteLLM-style pre-call fit check
   (``prompt_tokens + max_tokens + safety_margin <= slot.n_ctx`` and
   ``prompt_tokens < slot.n_ctx``) with exact, tokenizer, and conservative
   fallback estimation, plus chat-payload extraction.
3. Ordered fallback across heterogeneous slots (``:8070`` 16k -> ``:8080``/``:8180``
   64k -> ``ingest_long_context`` 128k-256k) and structured pre-call refusal
   when no slot can fit (0 HTTP 400s).
4. Deterministic SMG/SGLang-Router chunked prefix-hash radix/LRU cache-affinity
   scoring on tie-breaks, bounded LRU eviction, multi-turn boundary upgrades,
   and overload anti-starvation diversion.
5. Real integration across ``ConcurrencyAwareBackend``, ``RoundRobinBackend``,
   ``LLMPrimitives``, ``routing_decision``, and ``Dispatcher`` (both flag=False
   and flag=True).
6. Offline replay over a realistic 240-request mixed-length stream proving
   **0 HTTP 400 context overflows** and high prefix-cache hit rate versus the
   legacy baseline.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from src.backends.concurrency_aware import ConcurrencyAwareBackend
from src.backends.context_limits import (
    ContextLimitResolver,
    set_context_limit_resolver,
)
from src.backends.prefix_len_router import (
    DEFAULT_SAFETY_MARGIN_TOKENS,
    PrefixHashRadixCache,
    PrefixLenRouter,
    SlotCandidate,
    check_slot_fit,
    chunk_prefix_hashes,
    effective_decode_budget,
    estimate_prompt_tokens,
    extract_request_prompt_text,
    prefix_len_router_enabled,
    reset_prefix_len_router,
)
from src.backends.round_robin import RoundRobinBackend
from src.dispatcher import Dispatcher
from src.exceptions import ContextOverflowError
from src.features import (
    _FEATURE_REGISTRY,
    Features,
    get_features,
    reset_features,
)
from src.model_server import InferenceRequest, InferenceResult
from src.registry_loader import (
    AccelerationConfig,
    MemoryConfig,
    ModelConfig,
    PerformanceMetrics,
    RegistryLoader,
    RoleConfig,
)

FLAG_ENV = "ORCHESTRATOR_PREFIX_LEN_ROUTER"
FEATURE_FLAG_ENV = "ORCHESTRATOR_FEATURE_PREFIX_LEN_ROUTER"
SPEC_PATH = Path(__file__).resolve().parents[2] / "orchestration" / "runtime_flags.spec.yaml"


@pytest.fixture(autouse=True)
def _isolate_flag_and_router(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.delenv(FLAG_ENV, raising=False)
    monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_PREFIX_LEN_ROUTER_SAFETY_MARGIN", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_PER_REGION_LOCKS", raising=False)
    reset_features()
    reset_prefix_len_router()
    set_context_limit_resolver(None)
    yield
    reset_features()
    reset_prefix_len_router()
    set_context_limit_resolver(None)


def _enable_flag(monkeypatch) -> None:
    monkeypatch.setenv(FLAG_ENV, "1")
    reset_features()


def _make_role_config(name: str = "frontdoor") -> RoleConfig:
    return RoleConfig(
        name=name,
        tier="A",
        description=f"Test role {name}",
        model=ModelConfig(name="test-model", path="", quant="Q8_0", size_gb=1.0),
        acceleration=AccelerationConfig(type="none"),
        performance=PerformanceMetrics(baseline_tps=20.0),
        memory=MemoryConfig(residency="hot"),
    )


class _StrictSlotMockBackend:
    """Fake LlamaServerBackend that enforces exact slot n_ctx with HTTP 400 on overflow."""

    def __init__(self, base_url: str, n_ctx: int) -> None:
        self.config = type("_Cfg", (), {"base_url": base_url})()
        self.base_url = base_url
        self.n_ctx = n_ctx
        self.calls: list[dict[str, Any]] = []
        self.http_400_count: int = 0

    def _run(self, role_config: Any, request: Any) -> InferenceResult:
        prompt = extract_request_prompt_text(request)
        exact = getattr(request, "exact_prompt_tokens", None)
        p_tokens = int(exact) if isinstance(exact, int) else max(1, (len(prompt) + 2) // 3)
        n_tokens = getattr(request, "n_tokens", -1)
        decode = int(n_tokens) if isinstance(n_tokens, int) and n_tokens > 0 else 0
        self.calls.append(
            {
                "role": getattr(role_config, "name", ""),
                "prompt_len": len(prompt),
                "prompt_tokens": p_tokens,
                "decode": decode,
                "url": self.base_url,
            }
        )
        if p_tokens >= self.n_ctx or p_tokens + decode > self.n_ctx:
            self.http_400_count += 1
            return InferenceResult(
                role=getattr(role_config, "name", "frontdoor"),
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=0.01,
                success=False,
                failure_reason="context_overflow",
                context_overflow={
                    "kind": ContextOverflowError.REQUEST_TOO_LARGE,
                    "http_status": 400,
                    "n_prompt_tokens": p_tokens,
                    "n_ctx": self.n_ctx,
                    "error_type": "exceed_context_size_error",
                    "message": (
                        f"request ({p_tokens} tokens) exceeds the available context size "
                        f"({self.n_ctx} tokens), try increasing it"
                    ),
                },
            )
        return InferenceResult(
            role=getattr(role_config, "name", "frontdoor"),
            output=f"ok@{self.base_url}",
            tokens_generated=4,
            generation_speed=25.0,
            elapsed_time=0.01,
            success=True,
        )

    def infer(self, role_config: Any, request: Any) -> InferenceResult:
        return self._run(role_config, request)

    def infer_stream_text(self, role_config: Any, request: Any, on_chunk: Any = None) -> InferenceResult:
        res = self._run(role_config, request)
        if on_chunk is not None and res.success:
            on_chunk(res.output)
        return res

    def infer_streaming(self, role_config: Any, request: Any) -> InferenceResult:
        return self._run(role_config, request)

    def health_check(self, pid: int = 0) -> bool:
        return True


def _heterogeneous_resolver() -> ContextLimitResolver:
    """Standard W-27 heterogeneous topology:
    - frontdoor: :8070 (16,384/req via 65536/4), :8080 (65,536/req), :8180 (65,536/req)
    - ingest_long_context: :8085 (131,072/req), :8083 (262,144/req unified)
    """
    facts = {
        8070: {"context_tokens": 65536, "slots": 4, "kv_unified": False},
        8080: {"context_tokens": 65536, "slots": 1, "kv_unified": False},
        8180: {"context_tokens": 65536, "slots": 1, "kv_unified": False},
        8085: {"context_tokens": 131072, "slots": 1, "kv_unified": False},
        8083: {"context_tokens": 262144, "slots": 4, "kv_unified": True},
    }
    urls = {
        "frontdoor": [
            "http://localhost:8070",
            "http://localhost:8080",
            "http://localhost:8180",
        ],
        "ingest_long_context": [
            "http://localhost:8085",
            "http://localhost:8083",
        ],
    }
    return ContextLimitResolver(
        live=False,
        registry_facts=lambda: facts,
        role_urls=lambda: urls,
    )


# =============================================================================
# 1. Feature Flag Registration & Default-Off Parity
# =============================================================================


class TestFeatureFlagAndDefaults:
    def test_flag_defaults_false_in_test_and_prod(self):
        spec = next(s for s in _FEATURE_REGISTRY if s.name == "prefix_len_router")
        assert spec.default_test is False
        assert spec.default_prod is False
        assert spec.env_var == "PREFIX_LEN_ROUTER"
        assert Features().prefix_len_router is False
        assert get_features(production=False).prefix_len_router is False
        assert get_features(production=True).prefix_len_router is False
        assert prefix_len_router_enabled() is False

    def test_flag_declared_in_runtime_flags_spec(self):
        spec_text = SPEC_PATH.read_text(encoding="utf-8")
        assert "  prefix_len_router: baseline" in spec_text

    @pytest.mark.parametrize("env_key", [FLAG_ENV, FEATURE_FLAG_ENV])
    def test_flag_enables_via_env(self, monkeypatch, env_key):
        monkeypatch.setenv(env_key, "1")
        reset_features()
        assert get_features(production=False).prefix_len_router is True
        assert get_features(production=True).prefix_len_router is True
        assert prefix_len_router_enabled() is True


# =============================================================================
# 2. Fit Check Math, Token Estimation, and Chat Payload Extraction
# =============================================================================


class TestFitCheckAndEstimation:
    def test_exact_boundary_fit_and_margin(self):
        # Exactly at boundary: 12224 + 4096 + 64 == 16384 -> fits
        ok = check_slot_fit(12224, 4096, 16384, safety_margin=64)
        assert ok.fits is True
        assert ok.required_tokens == 16384
        assert ok.headroom == 0

        # Exceeds by 1 token -> fails
        bad = check_slot_fit(12225, 4096, 16384, safety_margin=64)
        assert bad.fits is False
        assert bad.required_tokens == 16385
        assert bad.headroom == -1
        assert bad.reason == "budget_exceeds_n_ctx"

    def test_prompt_equal_to_n_ctx_rejected_even_with_zero_margin(self):
        # llama-server rejects n_prompt >= n_ctx even when max_tokens == 0.
        res = check_slot_fit(16384, 0, 16384, safety_margin=0)
        assert res.fits is False
        assert res.reason == "prompt_exceeds_n_ctx"

        res_ok = check_slot_fit(16383, 0, 16384, safety_margin=0)
        assert res_ok.fits is True

    def test_token_estimation_precedence(self):
        assert estimate_prompt_tokens("x" * 900, exact_prompt_tokens=150) == (150, "exact")
        assert estimate_prompt_tokens("hello world", tokenizer=lambda s: len(s.split())) == (
            2,
            "tokenizer",
        )
        # Conservative 3 chars/token ceil fallback
        assert estimate_prompt_tokens("a" * 301) == (101, "conservative_estimate")
        assert estimate_prompt_tokens("") == (0, "conservative_estimate")

    def test_effective_decode_budget(self):
        assert effective_decode_budget(None) == 4096
        assert effective_decode_budget(-1) == 4096
        assert effective_decode_budget(0) == 0
        assert effective_decode_budget(512) == 512

    def test_chat_payload_extraction_for_length_and_prefix(self):
        req = InferenceRequest(role="frontdoor", prompt="", n_tokens=512)
        req.chat_payload = {
            "messages": [
                {"role": "system", "content": "SYSTEM_BLOCK_" * 500},
                {"role": "user", "content": "Answer the question."},
            ]
        }
        extracted = extract_request_prompt_text(req)
        assert "SYSTEM_BLOCK_" in extracted
        assert len(extracted) > 6000


# =============================================================================
# 3. SMG / SGLang-Router Radix/LRU Prefix Cache
# =============================================================================


class TestPrefixHashRadixCache:
    def test_shared_prefix_matches_longest_common_chunks(self):
        cache = PrefixHashRadixCache(chunk_chars=64, max_entries_per_instance=16)
        shared = "S" * 256  # 4 exact chunks
        p1 = shared + "A" * 128  # 6 chunks total
        p2 = shared + "B" * 128  # shares first 4 of 6 chunks

        cache.record("inst-0", p1)
        m_hit = cache.match("inst-0", p2)
        assert m_hit.matched_chunks == 4
        assert m_hit.total_chunks == 6
        assert m_hit.affinity_score == pytest.approx(4 / 6)
        assert m_hit.matched_chars == 256

        m_miss = cache.match("inst-1", p2)
        assert m_miss.matched_chunks == 0
        assert m_miss.affinity_score == 0.0

    def test_short_prompt_domain_separation(self):
        h_short = chunk_prefix_hashes("short prompt", chunk_chars=256)
        h_full = chunk_prefix_hashes("short prompt" + "x" * 300, chunk_chars=256)
        assert len(h_short) == 1 and h_short[0].startswith("s:")
        assert len(h_full) == 1 and not h_full[0].startswith("s:")
        assert h_short[0] != h_full[0]

    def test_lru_eviction_bounds_nodes_and_preserves_shared_ancestors(self):
        cache = PrefixHashRadixCache(chunk_chars=32, max_entries_per_instance=2)
        shared = "P" * 64  # 2 chunks
        p_a = shared + "A" * 32
        p_b = shared + "B" * 32
        p_c = "C" * 96  # completely disjoint

        cache.record("i0", p_a)
        cache.record("i0", p_b)
        # Touch p_a so p_b becomes LRU
        cache.record("i0", p_a)
        # Inserting p_c evicts p_b, keeping p_a and shared prefix intact
        cache.record("i0", p_c)

        assert cache.match("i0", p_a).matched_chunks == 3
        assert cache.match("i0", p_c).matched_chunks == 3
        # p_b's unique suffix was pruned; only the 2-chunk shared ancestor remains!
        assert cache.match("i0", p_b).matched_chunks == 2
        stats = cache.stats()
        assert stats["evictions"] == 1
        assert stats["per_instance"]["i0"]["entries"] == 2
        assert stats["per_instance"]["i0"]["nodes"] == 6  # 3 for p_a + 3 for p_c


# =============================================================================
# 4. PrefixLenRouter Core: Ordered Fallback, Cache Affinity, Overload Guard
# =============================================================================


class TestPrefixLenRouterCore:
    def _candidates(
        self,
        *,
        load_8070: int = 0,
        load_8080: int = 0,
        load_8180: int = 0,
        cap_8070: int = 4,
        cap_8080: int = 4,
        cap_8180: int = 4,
        healthy_8080: bool = True,
    ) -> list[SlotCandidate]:
        return [
            SlotCandidate("http://localhost:8070", "frontdoor", 16384, "http://localhost:8070", tier=0, priority=0, in_flight=load_8070, max_concurrency=cap_8070),
            SlotCandidate("http://localhost:8080", "frontdoor", 65536, "http://localhost:8080", tier=0, priority=1, in_flight=load_8080, max_concurrency=cap_8080, healthy=healthy_8080),
            SlotCandidate("http://localhost:8180", "frontdoor", 65536, "http://localhost:8180", tier=0, priority=2, in_flight=load_8180, max_concurrency=cap_8180),
            SlotCandidate("http://localhost:8085", "ingest_long_context", 131072, "http://localhost:8085", tier=1, priority=0, in_flight=0, max_concurrency=2),
            SlotCandidate("http://localhost:8083", "ingest_long_context", 262144, "http://localhost:8083", tier=1, priority=1, in_flight=0, max_concurrency=2),
        ]

    def test_heterogeneous_fit_and_ordered_fallback(self):
        router = PrefixLenRouter(safety_margin=64)
        cands = self._candidates()

        # Short (8k + 2k + 64 = 10,064 <= 16,384) -> best-fit narrowest :8070
        d_short = router.route(cands, prompt="short", exact_prompt_tokens=8000, max_tokens=2000, primary_role="frontdoor")
        assert d_short.admitted and d_short.selected.instance_id == "http://localhost:8070"
        assert d_short.fallback_used is False

        # Medium (24k + 4k + 64 = 28,064 > 16k, <= 64k) -> skips :8070, lands on :8080
        d_med = router.route(cands, prompt="med", exact_prompt_tokens=24000, max_tokens=4000, primary_role="frontdoor")
        assert d_med.admitted and d_med.selected.instance_id == "http://localhost:8080"
        assert d_med.fallback_used is True and d_med.cross_role_fallback is False

        # Long (70k + 4k + 64 = 74,064 > 64k, <= 131k) -> Tier 1 ingest_long_context :8085
        d_long = router.route(cands, prompt="long", exact_prompt_tokens=70000, max_tokens=4000, primary_role="frontdoor")
        assert d_long.admitted and d_long.selected.instance_id == "http://localhost:8085"
        assert d_long.tier_used == 1 and d_long.cross_role_fallback is True

        # Ultra-long (150k + 4k + 64 = 154,064 > 131k, <= 262k) -> Tier 1 wide :8083
        d_ultra = router.route(cands, prompt="ultra", exact_prompt_tokens=150000, max_tokens=4000, primary_role="frontdoor")
        assert d_ultra.admitted and d_ultra.selected.instance_id == "http://localhost:8083"
        assert d_ultra.tier_used == 1 and d_ultra.cross_role_fallback is True

        # Unfittable (300k > 262k) -> structured refusal, 0 HTTP 400
        d_refuse = router.route(cands, prompt="huge", exact_prompt_tokens=300000, max_tokens=4000, primary_role="frontdoor")
        assert d_refuse.admitted is False
        assert d_refuse.selected is None
        assert d_refuse.refusal_reason == "context_overflow_no_fitting_slot"
        assert d_refuse.max_available_n_ctx == 262144
        err = router.to_overflow_error(d_refuse, role="frontdoor")
        assert isinstance(err, ContextOverflowError)
        assert err.source == "prefix_len_router"
        assert err.n_ctx == 262144
        assert err.n_prompt_tokens == 300000

    def test_unhealthy_slot_skipped_for_healthy_sibling(self):
        router = PrefixLenRouter()
        cands = self._candidates(healthy_8080=False)
        d = router.route(cands, prompt="med", exact_prompt_tokens=24000, max_tokens=4000, primary_role="frontdoor")
        assert d.admitted and d.selected.instance_id == "http://localhost:8180"

    def test_cache_affinity_tie_break_and_cold_dispersion(self):
        router = PrefixLenRouter(chunk_chars=64)
        cands = self._candidates()

        prefix_a = "DOC_ALPHA_" * 80  # 800 chars -> 12 chunks
        prefix_b = "DOC_BETA__" * 80

        # Cold medium A -> :8080; cold medium B -> balanced to :8180
        d1 = router.route(cands, prompt=prefix_a + "Q1", exact_prompt_tokens=20000, max_tokens=1024, primary_role="frontdoor")
        d2 = router.route(cands, prompt=prefix_b + "Q1", exact_prompt_tokens=20000, max_tokens=1024, primary_role="frontdoor")
        assert {d1.selected.instance_id, d2.selected.instance_id} == {
            "http://localhost:8080",
            "http://localhost:8180",
        }
        host_a = d1.selected.instance_id
        host_b = d2.selected.instance_id

        # Repeat queries with shared prefix stick deterministically to their warm instance!
        for turn in range(2, 6):
            da = router.route(cands, prompt=prefix_a + f"Q{turn}", exact_prompt_tokens=20500, max_tokens=1024, primary_role="frontdoor")
            db = router.route(cands, prompt=prefix_b + f"Q{turn}", exact_prompt_tokens=20500, max_tokens=1024, primary_role="frontdoor")
            assert da.selected.instance_id == host_a and da.cache_affinity > 0.8
            assert db.selected.instance_id == host_b and db.cache_affinity > 0.8

    def test_overload_guard_prevents_starvation_of_hot_prefix(self):
        router = PrefixLenRouter(
            chunk_chars=64,
            balance_abs_threshold=2,
            balance_rel_threshold=1.5,
        )
        prefix_hot = "HOT_SYSTEM_PROMPT_" * 50

        # Seed prefix on :8080
        d_seed = router.route(
            self._candidates(load_8080=0, load_8180=0),
            prompt=prefix_hot + "turn1",
            exact_prompt_tokens=20000,
            max_tokens=1024,
            primary_role="frontdoor",
        )
        assert d_seed.selected.instance_id == "http://localhost:8080"

        # Mild load (1 vs 0, delta=1 < 2): locality preserved on :8080
        d_mild = router.route(
            self._candidates(load_8080=1, load_8180=0),
            prompt=prefix_hot + "turn2",
            exact_prompt_tokens=20000,
            max_tokens=1024,
            primary_role="frontdoor",
        )
        assert d_mild.selected.instance_id == "http://localhost:8080"
        assert d_mild.cache_affinity > 0.8

        # Overloaded (2 vs 0, delta=2 >= 2 and 2 >= 1.5*1): diverts to idle :8180!
        d_ov = router.route(
            self._candidates(load_8080=2, load_8180=0),
            prompt=prefix_hot + "turn3",
            exact_prompt_tokens=20000,
            max_tokens=1024,
            primary_role="frontdoor",
        )
        assert d_ov.selected.instance_id == "http://localhost:8180"
        assert d_ov.overloaded_avoided is True

    def test_multiturn_conversation_growth_upgrades_across_boundaries(self):
        """A warm prefix on :8070 (16k) MUST NOT trap a grown turn-2 prompt into a 400."""
        router = PrefixLenRouter(chunk_chars=64)
        cands = self._candidates()
        trunk = "CONVO_TRUNK_" * 100

        # Turn 1 (10k): fits :8070, cached there
        t1 = router.route(cands, prompt=trunk + "t1", exact_prompt_tokens=10000, max_tokens=2048, primary_role="frontdoor")
        assert t1.selected.instance_id == "http://localhost:8070"

        # Turn 2 grows to 22k with same trunk: MUST bypass :8070 despite warm cache!
        t2 = router.route(cands, prompt=trunk + "t1" + "t2", exact_prompt_tokens=22000, max_tokens=2048, primary_role="frontdoor")
        assert t2.selected.instance_id in {"http://localhost:8080", "http://localhost:8180"}

        # Turn 3 (24k, same prefix): sticks to Turn 2's 64k instance!
        t3 = router.route(cands, prompt=trunk + "t1" + "t2" + "t3", exact_prompt_tokens=24000, max_tokens=2048, primary_role="frontdoor")
        assert t3.selected.instance_id == t2.selected.instance_id
        assert t3.cache_affinity > 0.8

        # Turn 4 grows to 80k: upgrades to ingest_long_context (:8085 131k)
        t4 = router.route(cands, prompt=trunk + "t1" + "t2" + "t3" + "t4", exact_prompt_tokens=80000, max_tokens=2048, primary_role="frontdoor")
        assert t4.selected.role == "ingest_long_context"
        assert t4.selected.instance_id == "http://localhost:8085"

        # Turn 5 (85k, same prefix): cache-hits :8085!
        t5 = router.route(cands, prompt=trunk + "t1" + "t2" + "t3" + "t4" + "t5", exact_prompt_tokens=85000, max_tokens=2048, primary_role="frontdoor")
        assert t5.selected.instance_id == "http://localhost:8085"
        assert t5.cache_affinity > 0.8


# =============================================================================
# 5. Orchestrator Component Integration (flag=False vs flag=True)
# =============================================================================


class TestBackendAndPipelineIntegration:
    def test_concurrency_aware_backend_flag_off_vs_on(self, monkeypatch):
        resolver = _heterogeneous_resolver()
        set_context_limit_resolver(resolver)
        role_cfg = _make_role_config("frontdoor")

        b8070 = _StrictSlotMockBackend("http://localhost:8070", 16384)
        b8080 = _StrictSlotMockBackend("http://localhost:8080", 65536)
        b8180 = _StrictSlotMockBackend("http://localhost:8180", 65536)
        cab = ConcurrencyAwareBackend(
            b8070,
            [b8080, b8180],
            role="frontdoor",
            full_port=8070,
            context_limit_resolver=resolver,
        )

        # Flag OFF: legacy _select routes idle request to full (:8070 16k) -> HTTP 400!
        med_req = InferenceRequest(role="frontdoor", prompt="A" * 60_000, n_tokens=2048)
        med_req.exact_prompt_tokens = 24000
        res_off = cab.infer(role_cfg, med_req)
        assert res_off.success is False
        assert b8070.http_400_count == 1

        # Flag ON: pre-call fit check skips :8070 and routes to 64k quarter -> 0 HTTP 400!
        _enable_flag(monkeypatch)
        b8070.http_400_count = 0
        res_on = cab.infer(role_cfg, med_req)
        assert res_on.success is True
        assert res_on.output in {"ok@http://localhost:8080", "ok@http://localhost:8180"}
        assert b8070.http_400_count == 0
        assert b8080.http_400_count == 0
        assert b8180.http_400_count == 0

        # Same prefix follow-up sticks to the same 64k quarter
        med_req2 = InferenceRequest(role="frontdoor", prompt="A" * 60_000 + "followup", n_tokens=2048)
        med_req2.exact_prompt_tokens = 24100
        res_on2 = cab.infer(role_cfg, med_req2)
        assert res_on2.output == res_on.output

        # Prompt exceeding all frontdoor slots (70k > 64k) raises structured ContextOverflowError
        # WITHOUT dispatching an HTTP 400 to any backend!
        long_req = InferenceRequest(role="frontdoor", prompt="L" * 210_000, n_tokens=2048)
        long_req.exact_prompt_tokens = 70000
        with pytest.raises(ContextOverflowError) as ei:
            cab.infer(role_cfg, long_req)
        assert ei.value.source == "prefix_len_router"
        assert b8070.http_400_count == 0 and b8080.http_400_count == 0 and b8180.http_400_count == 0

    def test_concurrency_aware_per_region_dispatch_filters_narrow_full(self, monkeypatch):
        """With ORCHESTRATOR_PER_REGION_LOCKS=1 + prefix_len_router=True, _dispatch skips :8070."""
        import contextlib

        resolver = _heterogeneous_resolver()
        set_context_limit_resolver(resolver)
        _enable_flag(monkeypatch)
        monkeypatch.setenv("ORCHESTRATOR_PER_REGION_LOCKS", "1")
        monkeypatch.setenv("ORCHESTRATOR_PLACEMENT_STATE_MACHINE", "0")

        acquired_indices: list[tuple[str, int]] = []

        @contextlib.contextmanager
        def _fake_lock(role, instance_idx, **_kwargs):
            acquired_indices.append((role, instance_idx))
            yield []

        monkeypatch.setattr(
            "src.runtime.cpu_region_lock.cpu_region_lock_for_instance",
            _fake_lock,
        )

        role_cfg = _make_role_config("frontdoor")
        b8070 = _StrictSlotMockBackend("http://localhost:8070", 16384)
        b8080 = _StrictSlotMockBackend("http://localhost:8080", 65536)
        b8180 = _StrictSlotMockBackend("http://localhost:8180", 65536)
        cab = ConcurrencyAwareBackend(
            b8070,
            [b8080, b8180],
            role="frontdoor",
            full_port=8070,
            quarter_topology_idxs=[1, 2],
            context_limit_resolver=resolver,
        )

        med_req = InferenceRequest(role="frontdoor", prompt="PER_REGION_DOC_" * 4000, n_tokens=2048)
        med_req.exact_prompt_tokens = 24000
        res1 = cab.infer(role_cfg, med_req)
        res2 = cab.infer(role_cfg, med_req)
        assert res1.success is True and res2.output == res1.output
        assert b8070.http_400_count == 0 and len(b8070.calls) == 0
        # Never attempted full topology idx 0 for a 24k prompt!
        assert all(topo_idx != 0 for _r, topo_idx in acquired_indices)

        # Oversized prompt refused BEFORE taking any region lock!
        locks_before = len(acquired_indices)
        huge_req = InferenceRequest(role="frontdoor", prompt="HUGE_" * 50000, n_tokens=2048)
        huge_req.exact_prompt_tokens = 80000
        with pytest.raises(ContextOverflowError) as ei:
            cab.infer(role_cfg, huge_req)
        assert ei.value.source == "prefix_len_router"
        assert len(acquired_indices) == locks_before

    def test_round_robin_backend_flag_off_vs_on(self, monkeypatch):
        resolver = _heterogeneous_resolver()
        set_context_limit_resolver(resolver)
        role_cfg = _make_role_config("frontdoor")

        b8070 = _StrictSlotMockBackend("http://localhost:8070", 16384)
        b8080 = _StrictSlotMockBackend("http://localhost:8080", 65536)
        b8180 = _StrictSlotMockBackend("http://localhost:8180", 65536)
        rr = RoundRobinBackend(
            [b8070, b8080, b8180],
            role="frontdoor",
            context_limit_resolver=resolver,
        )

        # Flag OFF: blind modulo hits idx 0 (:8070 16k) -> HTTP 400!
        med = InferenceRequest(role="frontdoor", prompt="M" * 60_000, n_tokens=2048)
        med.exact_prompt_tokens = 24000
        res_off = rr.infer(role_cfg, med)
        assert res_off.success is False and b8070.http_400_count == 1

        # Flag ON: skips :8070, routes to 64k instance with cache affinity -> 0 HTTP 400!
        _enable_flag(monkeypatch)
        b8070.http_400_count = 0
        res1 = rr.infer(role_cfg, med)
        res2 = rr.infer(role_cfg, med)
        assert res1.success is True and res2.output == res1.output
        assert b8070.http_400_count == 0 and b8080.http_400_count == 0 and b8180.http_400_count == 0

        # Prompt > 64k refused cleanly pre-call
        huge = InferenceRequest(role="frontdoor", prompt="H" * 240_000, n_tokens=2048)
        huge.exact_prompt_tokens = 80000
        with pytest.raises(ContextOverflowError) as ei:
            rr.infer(role_cfg, huge)
        assert ei.value.source == "prefix_len_router"
        assert b8070.http_400_count == 0

    def test_llm_primitives_preflight_fallback_and_refusal(self, monkeypatch):
        from src.llm_primitives import LLMPrimitives

        resolver = _heterogeneous_resolver()
        set_context_limit_resolver(resolver)
        _enable_flag(monkeypatch)
        monkeypatch.setenv("ORCHESTRATOR_CONTEXT_OVERFLOW_ROLES", "ingest_long_context")

        tracker = MagicMock()
        tracker.is_available.return_value = True

        prims = LLMPrimitives(
            mock_mode=False,
            server_urls={
                "frontdoor": "full:http://localhost:8070,http://localhost:8080,http://localhost:8180",
                "ingest_long_context": "http://localhost:8085,http://localhost:8083",
            },
            health_tracker=tracker,
        )
        b8070 = _StrictSlotMockBackend("http://localhost:8070", 16384)
        b8080 = _StrictSlotMockBackend("http://localhost:8080", 65536)
        b8180 = _StrictSlotMockBackend("http://localhost:8180", 65536)
        b8085 = _StrictSlotMockBackend("http://localhost:8085", 131072)
        b8083 = _StrictSlotMockBackend("http://localhost:8083", 262144)

        prims._backends["frontdoor"] = ConcurrencyAwareBackend(
            b8070, [b8080, b8180], role="frontdoor", full_port=8070, context_limit_resolver=resolver
        )
        prims._backends["ingest_long_context"] = RoundRobinBackend(
            [b8085, b8083], role="ingest_long_context", context_limit_resolver=resolver
        )

        # 1) Short (~4k tokens) -> :8070
        out_short = prims._real_call("s" * 12_000, "frontdoor", n_tokens=1024)
        assert out_short == "ok@http://localhost:8070"

        # 2) Medium (~24k tokens = 72k chars) -> :8080/:8180 (never touches :8070, not clamped to 16k!)
        out_med = prims._real_call("m" * 72_000, "frontdoor", n_tokens=2048)
        assert out_med in {"ok@http://localhost:8080", "ok@http://localhost:8180"}

        # 3) Long (~80k tokens = 240k chars) -> preflight reroutes to ingest_long_context :8085!
        fd_calls_before = len(b8070.calls) + len(b8080.calls) + len(b8180.calls)
        out_long = prims._real_call("l" * 240_000, "frontdoor", n_tokens=2048)
        assert out_long == "ok@http://localhost:8085"
        assert (len(b8070.calls) + len(b8080.calls) + len(b8180.calls)) == fd_calls_before

        # 4) Ultra-long (~160k tokens = 480k chars) -> ingest_long_context :8083 (262k)!
        out_ultra = prims._real_call("u" * 480_000, "frontdoor", n_tokens=2048)
        assert out_ultra == "ok@http://localhost:8083"

        # 5) Unfittable (~300k tokens = 900k chars) -> structured refusal BEFORE any backend call!
        total_calls_before = sum(len(b.calls) for b in (b8070, b8080, b8180, b8085, b8083))
        with pytest.raises(ContextOverflowError) as ei:
            prims._real_call("z" * 900_000, "frontdoor", n_tokens=2048)
        assert ei.value.source == "prefix_len_router"
        assert sum(len(b.calls) for b in (b8070, b8080, b8180, b8085, b8083)) == total_calls_before
        assert sum(b.http_400_count for b in (b8070, b8080, b8180, b8085, b8083)) == 0

    def test_routing_decision_uses_widest_frontdoor_when_flag_on(self, monkeypatch):
        from src.api.models import ChatRequest
        from src.api.routes.chat_pipeline.routing_decision import select_initial_route

        set_context_limit_resolver(_heterogeneous_resolver())
        state = MagicMock()
        state.hybrid_router = None

        # 72,000 chars ≈ 24,000 conservative tokens + 4096 reserve = 28,096 tokens
        # > :8070 (16k) but <= :8080/:8180 (64k)
        med_req = ChatRequest(prompt="x" * 72_000, real_mode=True)
        long_req = ChatRequest(prompt="x" * 210_000, real_mode=True)  # ~70k + 4k > 64k

        # Flag OFF: conservative min limit (16k) kicks 24k prompt out to ingest_long_context
        roles_off, strat_off, _, _ = select_initial_route(med_req, state, {}, False, {})
        assert (roles_off, strat_off) == (["ingest_long_context"], "long_context_guard")

        # Flag ON: widest frontdoor limit (64k) keeps 24k on frontdoor, routes 70k to ingest
        _enable_flag(monkeypatch)
        _roles_on_med, strat_on_med, _, _ = select_initial_route(med_req, state, {}, False, {})
        assert strat_on_med != "long_context_guard"

        roles_on_long, strat_on_long, _, _ = select_initial_route(long_req, state, {}, False, {})
        assert (roles_on_long, strat_on_long) == (["ingest_long_context"], "long_context_guard")

    def test_orchestration_dispatcher_flag_off_vs_on(self, monkeypatch, tmp_path):
        registry_data = {
            "runtime_defaults": {
                "model_base_path": str(tmp_path),
                "threads": 48,
                "context_length": 65536,
            },
            "roles": {
                "frontdoor": {
                    "tier": "A",
                    "description": "Frontdoor",
                    "model": {"name": "fd", "path": "fd.gguf", "quant": "Q8_0", "size_gb": 1.0},
                    "acceleration": {"type": "none"},
                    "performance": {"baseline_tps": 20.0},
                    "memory": {"residency": "hot"},
                },
                "ingest_long_context": {
                    "tier": "B",
                    "description": "Ingest",
                    "model": {"name": "ing", "path": "ing.gguf", "quant": "Q8_0", "size_gb": 2.0},
                    "acceleration": {"type": "none"},
                    "performance": {"baseline_tps": 12.0},
                    "memory": {"residency": "hot"},
                },
            },
            "routing_hints": [{"if": "task_type == 'chat'", "use": ["frontdoor"]}],
            "command_templates": {"baseline": "llama-cli -m {model_path}"},
        }
        (tmp_path / "fd.gguf").touch()
        (tmp_path / "ing.gguf").touch()
        reg_path = tmp_path / "reg.yaml"
        reg_path.write_text(yaml.safe_dump(registry_data), encoding="utf-8")

        resolver = _heterogeneous_resolver()
        dispatcher = Dispatcher(
            registry=RegistryLoader(reg_path),
            context_limit_resolver=resolver,
        )

        base_ir = {
            "task_id": "t-w27",
            "task_type": "chat",
            "agents": [{"role": "frontdoor"}],
            "plan": {"steps": [{"id": "S1", "actor": "frontdoor", "action": "analyze"}]},
        }

        # Flag OFF: legacy behavior untouched, no context_route in to_dict()
        res_off = dispatcher.dispatch({**base_ir, "prompt_tokens": 80000, "max_tokens": 2048})
        assert res_off.roles_used == ["frontdoor"]
        assert res_off.context_route is None
        assert "context_route" not in res_off.to_dict()

        # Flag ON: medium selects :8080/:8180 on frontdoor; long upgrades to ingest; huge refuses
        _enable_flag(monkeypatch)
        res_med = dispatcher.dispatch(
            {**base_ir, "prompt": "P" * 1024, "prompt_tokens": 24000, "max_tokens": 2048}
        )
        assert res_med.roles_used == ["frontdoor"]
        assert res_med.context_route["selected_instance"] in {
            "http://localhost:8080",
            "http://localhost:8180",
        }
        assert res_med.errors == []

        res_long = dispatcher.dispatch(
            {**base_ir, "prompt": "L" * 1024, "prompt_tokens": 80000, "max_tokens": 2048}
        )
        assert res_long.roles_used[0] == "ingest_long_context"
        assert res_long.context_route["cross_role_fallback"] is True
        assert res_long.steps and res_long.steps[0].role_config.name == "ingest_long_context"

        res_huge = dispatcher.dispatch(
            {**base_ir, "prompt": "Z" * 1024, "prompt_tokens": 300000, "max_tokens": 2048}
        )
        assert res_huge.context_route["admitted"] is False
        assert len(res_huge.errors) == 1
        assert res_huge.steps == []


# =============================================================================
# 6. Offline Replay Harness (240-Request Mixed-Length Stream)
# =============================================================================


@dataclass(frozen=True)
class ReplayRequest:
    req_id: int
    prefix_family: str
    prompt: str
    prompt_tokens: int
    max_tokens: int
    band: str  # short_le_16k | med_16k_64k | long_64k_128k | ultra_128k_256k | overflow_gt_256k
    concurrent_loads: dict[str, int]


def build_offline_replay_stream(seed: int = 20261201, count: int = 240) -> list[ReplayRequest]:
    """Deterministic mixed-length workload with shared-prefix bursts & heterogeneous bands."""
    rng = random.Random(seed)
    # Distinct prefix trunks per band so cache locality is testable and verifiable.
    short_trunks = {f"short_sys_{i}": f"[SHORT_SYSTEM_{i}]" + (f" rule_{i}_" * 80) for i in range(4)}
    med_trunks = {f"med_doc_{i}": f"[MEDIUM_DOC_{i}]" + (f" clause_{i}_" * 120) for i in range(4)}
    long_trunks = {f"long_repo_{i}": f"[LONG_REPO_{i}]" + (f" module_{i}_" * 140) for i in range(3)}
    ultra_trunks = {f"ultra_book_{i}": f"[ULTRA_BOOK_{i}]" + (f" chapter_{i}_" * 160) for i in range(2)}

    stream: list[ReplayRequest] = []
    for req_id in range(count):
        # Periodic shared-prefix bursts and occasional single-slot overload spikes.
        r = rng.random()
        spike = (req_id % 19 == 0)
        loads = {
            "http://localhost:8070": 0,
            "http://localhost:8080": 2 if spike else 0,
            "http://localhost:8180": 0,
            "http://localhost:8085": 0,
            "http://localhost:8083": 0,
        }
        if r < 0.44:
            fam = f"short_sys_{req_id % 4}"
            p_tok = rng.randint(1200, 12000)
            m_tok = rng.choice([512, 1024, 2048])
            prompt = short_trunks[fam] + f"\nuser_turn_{req_id}"
            band = "short_le_16k"
        elif r < 0.76:
            fam = f"med_doc_{(req_id // 2) % 4}"
            p_tok = rng.randint(17000, 56000)
            m_tok = rng.choice([1024, 2048, 4096])
            prompt = med_trunks[fam] + f"\nquestion_{req_id}"
            band = "med_16k_64k"
        elif r < 0.90:
            fam = f"long_repo_{(req_id // 2) % 3}"
            p_tok = rng.randint(66000, 118000)
            m_tok = rng.choice([2048, 4096])
            prompt = long_trunks[fam] + f"\naudit_{req_id}"
            band = "long_64k_128k"
        elif r < 0.96:
            fam = f"ultra_book_{req_id % 2}"
            p_tok = rng.randint(132000, 240000)
            m_tok = 4096
            prompt = ultra_trunks[fam] + f"\nsummary_{req_id}"
            band = "ultra_128k_256k"
        else:
            fam = f"overflow_{req_id}"
            p_tok = rng.randint(268000, 320000)
            m_tok = 4096
            prompt = f"[UNFITTABLE_{req_id}]" + (" overflow_payload_" * 80)
            band = "overflow_gt_256k"

        stream.append(
            ReplayRequest(
                req_id=req_id,
                prefix_family=fam,
                prompt=prompt,
                prompt_tokens=p_tok,
                max_tokens=m_tok,
                band=band,
                concurrent_loads=loads,
            )
        )
    return stream


def run_offline_replay(
    stream: list[ReplayRequest],
    *,
    use_prefix_len_router: bool,
) -> dict[str, Any]:
    """Replay ``stream`` against heterogeneous frontdoor + ingest_long_context slots."""
    slot_specs = [
        ("http://localhost:8070", "frontdoor", 16384, 0, 0, 4),
        ("http://localhost:8080", "frontdoor", 65536, 0, 1, 4),
        ("http://localhost:8180", "frontdoor", 65536, 0, 2, 4),
        ("http://localhost:8085", "ingest_long_context", 131072, 1, 0, 2),
        ("http://localhost:8083", "ingest_long_context", 262144, 1, 1, 2),
    ]
    n_ctx_by_url = {u: ctx for u, _r, ctx, _t, _p, _c in slot_specs}
    # Realistic per-instance KV slot cache capacities (matches production
    # frontdoor full -np 4 / half -np 1-2 slot budgets: 4 warm slots on :8070,
    # 2 on :8080/:8180, 3 on :8085, 2 on :8083).
    kv_slot_cap_by_url = {
        "http://localhost:8070": 4,
        "http://localhost:8080": 2,
        "http://localhost:8180": 2,
        "http://localhost:8085": 3,
        "http://localhost:8083": 2,
    }

    # Ground-truth server-side prefix residency per instance (bounded per-instance LRU)
    server_kv_cache: dict[str, list[str]] = {u: [] for u in n_ctx_by_url}
    seen_families: set[str] = set()

    router = PrefixLenRouter(
        safety_margin=DEFAULT_SAFETY_MARGIN_TOKENS,
        chunk_chars=128,
        balance_abs_threshold=2,
        balance_rel_threshold=1.5,
    )

    http_400_overflows = 0
    admitted_ok = 0
    preflight_refusals = 0
    repeat_eligible = 0
    repeat_cache_hits = 0
    overload_diversions = 0
    routed_by_url: dict[str, int] = {u: 0 for u in n_ctx_by_url}
    routed_by_band_and_role: dict[str, dict[str, int]] = {}
    rr_cursor = 0

    for item in stream:
        is_repeat = item.prefix_family in seen_families
        if use_prefix_len_router:
            candidates = [
                SlotCandidate(
                    instance_id=url,
                    role=role,
                    n_ctx=n_ctx,
                    url=url,
                    tier=tier,
                    priority=prio,
                    in_flight=item.concurrent_loads.get(url, 0),
                    max_concurrency=max_conc,
                    healthy=True,
                )
                for url, role, n_ctx, tier, prio, max_conc in slot_specs
            ]
            decision = router.route(
                candidates,
                prompt=item.prompt,
                exact_prompt_tokens=item.prompt_tokens,
                max_tokens=item.max_tokens,
                primary_role="frontdoor",
                record_prefix=True,
            )
            if not decision.admitted or decision.selected is None:
                preflight_refusals += 1
                continue
            chosen_url = decision.selected.url
            chosen_role = decision.selected.role
            if decision.overloaded_avoided:
                overload_diversions += 1
        else:
            # Legacy baseline: round-robin across frontdoor instances (:8070/:8080/:8180)
            # with zero pre-call fit check or prefix affinity (the W-27 failure mode).
            fd_urls = ["http://localhost:8070", "http://localhost:8080", "http://localhost:8180"]
            chosen_url = fd_urls[rr_cursor % len(fd_urls)]
            chosen_role = "frontdoor"
            rr_cursor += 1

        routed_by_url[chosen_url] += 1
        routed_by_band_and_role.setdefault(item.band, {})
        routed_by_band_and_role[item.band][chosen_role] = (
            routed_by_band_and_role[item.band].get(chosen_role, 0) + 1
        )

        # Strict llama-server context check
        slot_n_ctx = n_ctx_by_url[chosen_url]
        if item.prompt_tokens >= slot_n_ctx or (item.prompt_tokens + item.max_tokens) > slot_n_ctx:
            http_400_overflows += 1
            continue

        admitted_ok += 1
        if is_repeat:
            repeat_eligible += 1
            if item.prefix_family in server_kv_cache[chosen_url]:
                repeat_cache_hits += 1
        seen_families.add(item.prefix_family)

        # Update ground-truth server KV LRU for chosen instance
        lru = server_kv_cache[chosen_url]
        if item.prefix_family in lru:
            lru.remove(item.prefix_family)
        lru.append(item.prefix_family)
        cap = kv_slot_cap_by_url[chosen_url]
        if len(lru) > cap:
            lru.pop(0)

    repeat_hit_rate = repeat_cache_hits / repeat_eligible if repeat_eligible > 0 else 0.0
    return {
        "total_requests": len(stream),
        "admitted_ok": admitted_ok,
        "http_400_overflows": http_400_overflows,
        "preflight_refusals": preflight_refusals,
        "repeat_eligible": repeat_eligible,
        "repeat_cache_hits": repeat_cache_hits,
        "repeat_cache_hit_rate": round(repeat_hit_rate, 4),
        "overload_diversions": overload_diversions,
        "routed_by_url": routed_by_url,
        "routed_by_band_and_role": routed_by_band_and_role,
    }


class TestOfflineReplay:
    def test_offline_replay_zero_http_400_and_high_cache_affinity(self):
        stream = build_offline_replay_stream(seed=20261201, count=240)
        baseline = run_offline_replay(stream, use_prefix_len_router=False)
        armed = run_offline_replay(stream, use_prefix_len_router=True)

        # Legacy baseline suffers substantial W-27 HTTP 400 overflows
        assert baseline["http_400_overflows"] >= 50

        # Armed PrefixLenRouter eliminates ALL HTTP 400 overflows!
        assert armed["http_400_overflows"] == 0
        expected_unfittable = sum(1 for r in stream if r.band == "overflow_gt_256k")
        assert expected_unfittable > 0
        assert armed["preflight_refusals"] == expected_unfittable
        assert armed["admitted_ok"] == len(stream) - expected_unfittable

        # Band routing correctness:
        # - short_le_16k & med_16k_64k stay on frontdoor
        # - long_64k_128k & ultra_128k_256k escalate to ingest_long_context
        assert set(armed["routed_by_band_and_role"]["short_le_16k"]) == {"frontdoor"}
        assert set(armed["routed_by_band_and_role"]["med_16k_64k"]) == {"frontdoor"}
        assert set(armed["routed_by_band_and_role"]["long_64k_128k"]) == {"ingest_long_context"}
        assert set(armed["routed_by_band_and_role"]["ultra_128k_256k"]) == {"ingest_long_context"}

        # High prefix-cache hit rate (substantially beats legacy round-robin)
        assert armed["repeat_cache_hit_rate"] >= 0.85
        assert armed["repeat_cache_hit_rate"] > baseline["repeat_cache_hit_rate"] + 0.25
        # Overload guard fires on injected spikes without stalling
        assert armed["overload_diversions"] >= 1
