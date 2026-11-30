"""Unit tests & offline tool-interleaved trace replay for ORCH-BARTER-SLOT-VAL-1.

Verifies:
1. Default-False feature flag ``barter_slot_valuation`` in ``src/features.py``
   and identical legacy LRU routing when off.
2. Scheduler decision latency ``<= 50 us`` on a realistic full-contention slot table.
3. ``< 1 s`` short-wait TTL hold strictly respected during joint admission.
4. Arbitrary GDN suffix truncation strictly forbidden (whole recovery-unit eviction only).
5. Offline discrete-event tool-interleaved trace replay comparing Barter whole-slot
   valuation against LRU and fixed-TTL baselines on P90 JCT and short-wait mean JCT.
"""

from __future__ import annotations

import heapq
import math
import random
import statistics
import time
from dataclasses import dataclass

import pytest

from src.features import (
    _FEATURE_REGISTRY,
    Features,
    get_features,
    reset_features,
)
from src.inference.barter_slot_valuation import (
    SHORT_WAIT_TTL_S,
    GDNSuffixTruncationError,
    PrefillCostProfile,
    ReadyWorkflow,
    ReclamationPlan,
    SlotRecoveryUnit,
    ToolWaitHistogram,
    evaluate_joint_slot_valuation,
    validate_reclamation_plan,
)
from src.prefix_cache import PrefixRouter, barter_slot_valuation_enabled

FLAG_ENV = "ORCHESTRATOR_BARTER_SLOT_VALUATION"
FEATURE_FLAG_ENV = "ORCHESTRATOR_FEATURE_BARTER_SLOT_VALUATION"

# Realistic hybrid-GDN recovery-unit size (Qwen3.8-27B FP32 state = 154.5 MB).
GDN_27B_STATE_BYTES = 154_500_000


@pytest.fixture(autouse=True)
def _isolate_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.delenv(FLAG_ENV, raising=False)
    monkeypatch.delenv(FEATURE_FLAG_ENV, raising=False)
    reset_features()
    yield
    reset_features()


def _enable_barter(monkeypatch) -> None:
    monkeypatch.setenv(FLAG_ENV, "1")
    reset_features()


# =============================================================================
# 1. Feature Flag Defaults & Flag-Off Parity
# =============================================================================


class TestFeatureFlagAndParity:
    def test_flag_defaults_false_in_test_and_prod(self):
        spec = next(s for s in _FEATURE_REGISTRY if s.name == "barter_slot_valuation")
        assert spec.default_test is False
        assert spec.default_prod is False
        assert spec.env_var == "BARTER_SLOT_VALUATION"
        assert Features().barter_slot_valuation is False
        assert get_features(production=False).barter_slot_valuation is False
        assert get_features(production=True).barter_slot_valuation is False
        assert barter_slot_valuation_enabled() is False

    @pytest.mark.parametrize("env_key", [FLAG_ENV, FEATURE_FLAG_ENV])
    def test_flag_enables_via_env(self, monkeypatch, env_key):
        monkeypatch.setenv(env_key, "1")
        reset_features()
        assert get_features(production=False).barter_slot_valuation is True
        assert get_features(production=True).barter_slot_valuation is True
        assert barter_slot_valuation_enabled() is True

    def test_flag_off_produces_identical_legacy_lru_routing(self):
        """With flag off, PrefixRouter follows pure LRU even if Barter metadata is present."""
        r_plain = PrefixRouter(num_slots=3, prefix_length=16)
        r_meta = PrefixRouter(num_slots=3, prefix_length=16)

        prompts = [
            "PREFIX_A_00000000 turn 1",
            "PREFIX_B_00000000 turn 1",
            "PREFIX_C_00000000 turn 1",
            "PREFIX_A_00000000 turn 2",
            "PREFIX_D_00000000 turn 1",
            "PREFIX_E_00000000 turn 1",
            "PREFIX_D_00000000 turn 2",
        ]

        out_plain = []
        out_meta = []
        for idx, p in enumerate(prompts):
            s1 = r_plain.get_slot_for_prompt(p)
            s2 = r_meta.get_slot_for_prompt(
                p,
                workflow_id=f"wf-{idx}",
                prompt_tokens=4096,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
                now=100.0 + 0.1 * idx,
            )
            # Mark slot tool-pending with < 1 s wait — MUST be ignored while flag is off.
            r_meta.mark_slot_tool_pending(s2, "lookup", now=100.0 + 0.1 * idx, cached_tokens=8192)
            out_plain.append(s1)
            out_meta.append(s2)

        assert out_meta == out_plain
        assert r_meta.get_stats() == r_plain.get_stats()

    def test_flag_off_joint_admission_uses_fcfs_lru(self):
        router = PrefixRouter(num_slots=2)
        s0 = router.get_slot_for_prompt("AAA_prefix_0000")
        s1 = router.get_slot_for_prompt("BBB_prefix_0000")
        router.mark_slot_tool_pending(s0, "lookup", now=10.0, cached_tokens=8192)
        router.mark_slot_tool_pending(s1, "pytest", now=0.0, cached_tokens=512)

        ready = [
            ReadyWorkflow(workflow_id="w_first", prefix_hash="h_first", prompt_tokens=2048),
            ReadyWorkflow(
                workflow_id="w_urgent",
                prefix_hash="h_urgent",
                prompt_tokens=256,
                eligible_wait_s=50.0,
            ),
        ]
        # Flag OFF: must pick first ready (FCFS) and LRU slot (s0) regardless of TTL/wait.
        decision = router.select_joint_admission(ready, now=10.2)
        assert decision.action == "admit_evict"
        assert decision.workflow_id == "w_first"
        assert decision.slot_id == s0
        assert decision.plan.eviction_granularity == "whole_slot"


# =============================================================================
# 2. Short-Wait < 1 s TTL Hold & Forbidden GDN Suffix Truncation
# =============================================================================


class TestInvariantsTTLAndGDN:
    def test_short_wait_ttl_hold_defers_when_all_slots_under_1s(self, monkeypatch):
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=4, short_wait_ttl_s=SHORT_WAIT_TTL_S)
        now = 100.0
        for i, elapsed in enumerate((0.15, 0.40, 0.70, 0.95)):
            sid = router.get_slot_for_prompt(
                f"WORKFLOW_{i:02d}_" + "x" * 64,
                workflow_id=f"wf-{i}",
                prompt_tokens=4096,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
                now=now - elapsed,
            )
            router.mark_slot_tool_pending(
                sid,
                "lookup",
                now=now - elapsed,
                workflow_id=f"wf-{i}",
                cached_tokens=4096,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
            )

        incoming = [
            ReadyWorkflow(
                workflow_id="wf-new",
                prefix_hash="brand_new_hash",
                prompt_tokens=1024,
                eligible_wait_s=20.0,
            )
        ]
        decision = router.select_joint_admission(incoming, now=now)
        assert decision.action == "defer"
        assert decision.slot_id is None
        assert set(decision.ttl_protected_slots) == {0, 1, 2, 3}

    def test_short_wait_ttl_protects_subsecond_slot_even_when_lru(self, monkeypatch):
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=3, short_wait_ttl_s=1.0)
        now = 50.0
        # Slot 0 is oldest in LRU, BUT entered a short <1 s tool wait 0.3 s ago.
        s0 = router.get_slot_for_prompt("SLOT_0_" + "a" * 64, workflow_id="w0", now=40.0)
        s1 = router.get_slot_for_prompt("SLOT_1_" + "b" * 64, workflow_id="w1", now=45.0)
        s2 = router.get_slot_for_prompt("SLOT_2_" + "c" * 64, workflow_id="w2", now=46.0)
        router.mark_slot_tool_pending(s0, "lookup", now=now - 0.30, cached_tokens=2048)
        router.mark_slot_tool_pending(s1, "lookup", now=now - 0.50, cached_tokens=2048)
        # Slot 2 has been waiting 5.0 s (> 1 s TTL) on a slow bash test.
        router.mark_slot_tool_pending(s2, "pytest", now=now - 5.0, cached_tokens=2048)

        decision = router.select_joint_admission(
            [ReadyWorkflow(workflow_id="w_in", prefix_hash="new_p", prompt_tokens=2048, eligible_wait_s=4.0)],
            now=now,
        )
        assert decision.action == "admit_evict"
        assert decision.slot_id == s2
        assert set(decision.ttl_protected_slots) == {s0, s1}

        # Single-request get_slot_for_prompt also skips <1 s TTL-held slots.
        chosen = router.get_slot_for_prompt(
            "NEW_PROMPT_" + "z" * 64,
            workflow_id="w_in",
            prompt_tokens=2048,
            now=now,
        )
        assert chosen == s2

    def test_returning_workflow_hits_its_own_ttl_held_slot(self, monkeypatch):
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=2)
        now = 20.0
        p0 = "RETURNING_WF_0_" + "a" * 64
        s0 = router.get_slot_for_prompt(p0, workflow_id="w0", prompt_tokens=4096, now=19.0)
        s1 = router.get_slot_for_prompt("OTHER_WF_1_" + "b" * 64, workflow_id="w1", prompt_tokens=4096, now=19.5)
        router.mark_slot_tool_pending(s0, "lookup", now=now - 0.25, cached_tokens=4096)
        router.mark_slot_tool_pending(s1, "lookup", now=now - 0.20, cached_tokens=4096)

        h0 = router.slots[s0].prefix_hash
        decision = router.select_joint_admission(
            [ReadyWorkflow(workflow_id="w0", prefix_hash=h0, prompt_tokens=4300)],
            now=now,
        )
        assert decision.action == "admit_hit"
        assert decision.slot_id == s0
        assert decision.reclamation_cost == 0.0
        assert decision.plan.eviction_granularity == "none"

    def test_gdn_suffix_truncation_is_strictly_forbidden(self, monkeypatch):
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=2)
        s0 = router.get_slot_for_prompt(
            "HYBRID_GDN_PROMPT_" + "g" * 64,
            workflow_id="w_gdn",
            prompt_tokens=4096,
            recovery_unit_bytes=GDN_27B_STATE_BYTES,
            is_hybrid_gdn=True,
        )
        # Any partial suffix cut (0 < keep < cached) MUST raise GDNSuffixTruncationError.
        with pytest.raises(GDNSuffixTruncationError):
            router.truncate_slot_suffix(s0, keep_tokens=2048)
        with pytest.raises(GDNSuffixTruncationError):
            router.truncate_slot_suffix(s0, keep_tokens=1)
        with pytest.raises(GDNSuffixTruncationError):
            validate_reclamation_plan(
                ReclamationPlan(
                    victim_slot_id=s0,
                    eviction_granularity="suffix_cut",
                    evicted_tokens=1024,
                    retained_tokens_after_cut=3072,
                    is_hybrid_gdn=True,
                )
            )
        with pytest.raises(GDNSuffixTruncationError):
            validate_reclamation_plan(
                ReclamationPlan(
                    victim_slot_id=s0,
                    eviction_granularity="whole_slot",
                    evicted_tokens=1024,
                    retained_tokens_after_cut=3072,
                    is_hybrid_gdn=True,
                )
            )

        # Whole recovery-unit eviction (keep_tokens=0) is legal and clears the slot completely.
        router.truncate_slot_suffix(s0, keep_tokens=0)
        assert router.slots[s0].prefix_hash == ""
        assert router.slots[s0].cached_tokens == 0
        assert router.slots[s0].recovery_unit_bytes == 0

    def test_joint_valuation_picks_cheap_long_wait_victim_over_expensive_returning_victim(self, monkeypatch):
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=2)
        for _ in range(15):
            router.observe_tool_return("edit", 1.5, returned=True)
            router.observe_tool_return("pytest", 25.0, returned=True)
            router.observe_tool_return("pytest", 30.0, returned=False)

        now = 200.0
        # Slot 0 (oldest LRU!): huge 8192-tok GDN recovery unit returning soon (edit).
        s0 = router.get_slot_for_prompt("EXPENSIVE_" + "a" * 64, workflow_id="w_big", prompt_tokens=8192, now=190.0)
        # Slot 1 (newer LRU!): small 1024-tok slot stuck in long pytest wait.
        s1 = router.get_slot_for_prompt("CHEAP_" + "b" * 64, workflow_id="w_small", prompt_tokens=1024, now=195.0)
        router.mark_slot_tool_pending(
            s0,
            "edit",
            now=now - 1.1,
            workflow_id="w_big",
            cached_tokens=8192,
            recovery_unit_bytes=GDN_27B_STATE_BYTES,
        )
        router.mark_slot_tool_pending(
            s1,
            "pytest",
            now=now - 4.0,
            workflow_id="w_small",
            cached_tokens=1024,
            recovery_unit_bytes=GDN_27B_STATE_BYTES // 4,
        )
        router.record_workflow_progress("w_big", eligible_wait_delta_s=8.0, useful_service_delta_s=2.0)

        decision = router.select_joint_admission(
            [
                ReadyWorkflow(
                    workflow_id="w_ready",
                    prefix_hash="fresh_hash",
                    prompt_tokens=2048,
                    eligible_wait_s=5.0,
                )
            ],
            now=now,
        )
        assert decision.action == "admit_evict"
        assert decision.slot_id == s1  # Evicts cheap long-wait victim, NOT older LRU expensive slot!
        assert decision.plan.eviction_granularity == "whole_slot"
        assert decision.plan.retained_tokens_after_cut == 0

    def test_cross_turn_wait_persists_and_reprefill_not_credited_as_useful_service(self):
        router = PrefixRouter(num_slots=2)
        wf = router.record_workflow_progress("wf-1", eligible_wait_delta_s=3.0, useful_service_delta_s=1.0, completed_turn=True)
        w1 = wf.weight(tau_s=1.0)
        # Re-prefill on turn 2 must NOT increase useful_service_s (so weight stays high).
        wf = router.record_workflow_progress("wf-1", eligible_wait_delta_s=2.0, reprefill_delta_s=4.0)
        assert wf.eligible_wait_s == pytest.approx(5.0)
        assert wf.useful_service_s == pytest.approx(1.0)
        assert wf.reprefill_s == pytest.approx(4.0)
        assert wf.weight(tau_s=1.0) > w1


# =============================================================================
# 3. Decision Latency <= 50 us Benchmark
# =============================================================================


class TestDecisionLatencyBudget:
    def test_joint_valuation_latency_under_50us_on_realistic_np4_slot_table(self, monkeypatch):
        """Assert both direct evaluator and PrefixRouter.select_joint_admission stay <= 50 us."""
        _enable_barter(monkeypatch)
        router = PrefixRouter(num_slots=4)
        hist = router._barter_histogram
        profile = router._barter_profile
        for w in (0.2, 0.4, 0.7):
            hist.observe("lookup", w, returned=True)
        for w in (1.5, 2.2, 3.0, 4.5):
            hist.observe("edit", w, returned=True)
        for w in (8.0, 15.0, 25.0, 40.0):
            hist.observe("pytest", w, returned=True)
        hist.observe("pytest", 35.0, returned=False)

        now = 1000.0
        for i, (tool, elapsed, toks) in enumerate(
            [
                ("edit", 1.4, 6144),
                ("pytest", 8.5, 2048),
                ("bash", 4.2, 4096),
                ("pytest", 18.0, 3072),
            ]
        ):
            sid = router.get_slot_for_prompt(
                f"SLOT_BENCH_{i}_" + "x" * 64,
                workflow_id=f"wf-slot-{i}",
                prompt_tokens=toks,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
                now=now - elapsed,
            )
            router.mark_slot_tool_pending(
                sid,
                tool,
                now=now - elapsed,
                workflow_id=f"wf-slot-{i}",
                cached_tokens=toks,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
            )
            router.record_workflow_progress(f"wf-slot-{i}", eligible_wait_delta_s=1.5 * i, useful_service_delta_s=2.0)

        ready = [
            ReadyWorkflow(
                workflow_id=f"wf-ready-{k}",
                prefix_hash=f"ready_hash_{k}",
                prompt_tokens=1536 + 1024 * k,
                eligible_wait_s=0.5 + 2.0 * k,
                useful_service_s=1.0 + 0.5 * k,
                recovery_unit_bytes=GDN_27B_STATE_BYTES,
                is_hybrid_gdn=True,
            )
            for k in range(4)
        ]

        # Warmup
        for _ in range(100):
            dec = router.select_joint_admission(ready, now=now, commit=False)
            assert dec.evaluated_pairs == 16

        # Measure PrefixRouter.select_joint_admission (includes snapshot build + 4x4 valuation)
        iters = 1500
        samples_us: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            dec = router.select_joint_admission(ready, now=now, commit=False)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            samples_us.append(dt_us)
            assert dec.evaluated_pairs == 16

        samples_us.sort()
        mean_us = statistics.fmean(samples_us)
        p50_us = samples_us[iters // 2]
        p95_us = samples_us[int(iters * 0.95)]

        # Also measure pure evaluate_joint_slot_valuation hot path directly
        snapshots = router._slot_snapshots()
        direct_us: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            evaluate_joint_slot_valuation(
                ready, snapshots, now=now, histogram=hist, cost_profile=profile
            )
            direct_us.append((time.perf_counter_ns() - t0) / 1000.0)
        direct_us.sort()
        direct_mean_us = statistics.fmean(direct_us)
        direct_p95_us = direct_us[int(iters * 0.95)]

        print(
            f"\n[ORCH-BARTER-SLOT-VAL-1 latency np=4, 4x4=16 pairs] "
            f"router mean={mean_us:.2f} us p50={p50_us:.2f} us p95={p95_us:.2f} us | "
            f"evaluator mean={direct_mean_us:.2f} us p95={direct_p95_us:.2f} us"
        )
        assert mean_us <= 50.0, f"Router decision mean {mean_us:.2f} us exceeded 50 us budget"
        assert p95_us <= 50.0, f"Router decision P95 {p95_us:.2f} us exceeded 50 us budget"
        assert direct_mean_us <= 50.0
        assert direct_p95_us <= 50.0


# =============================================================================
# 4. Offline Tool-Interleaved Trace Replay (P90 JCT & Short-Wait Mean JCT)
# =============================================================================


@dataclass(frozen=True)
class _TraceTurn:
    new_prompt_tokens: int
    decode_s: float
    tool_name: str
    tool_wait_s: float  # 0.0 on terminal turn


@dataclass(frozen=True)
class _TraceWorkflow:
    workflow_id: str
    arrival_s: float
    turns: tuple[_TraceTurn, ...]
    recovery_unit_bytes: int = GDN_27B_STATE_BYTES


@dataclass(frozen=True)
class _ReplayReport:
    policy: str
    mean_jct_s: float
    p90_jct_s: float
    total_reprefill_s: float
    cache_hits: int
    cache_misses: int
    whole_slot_evictions: int
    partial_suffix_cuts: int


def _p90(values: list[float]) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    pos = 0.9 * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _simulate_tool_interleaved_trace(
    workflows: list[_TraceWorkflow],
    *,
    policy: str,  # "lru" | "ttl" | "barter"
    num_slots: int = 4,
    ttl_hold_s: float = 5.0,
    cost_profile: PrefillCostProfile | None = None,
) -> _ReplayReport:
    """Deterministic discrete-event replay of multi-turn tool-interleaved workflows.

    Models a hybrid-GDN ``llama-server`` with ``num_slots`` whole slots:
    - Whole-slot eviction ONLY (``partial_suffix_cuts`` is always verified == 0).
    - Prefill time follows ``PrefillCostProfile.prepare_time(reusable, prompt_len)``.
    - ``lru``: FCFS ready queue + immediate LRU slot eviction (no TTL hold).
    - ``ttl``: Continuum-style FCFS + fixed TTL hold on tool-pending slots
      (returning cached workflows prioritized on hit).
    - ``barter``: Real ``PrefixRouter`` with ``barter_slot_valuation=True``
      joint ``(ready, victim)`` whole-slot valuation + ``< 1 s`` short-wait TTL hold.
    """
    profile = cost_profile or PrefillCostProfile(
        base_overhead_s=0.02,
        linear_s_per_tok=3.0e-4,
        quad_s_per_tok2=2.0e-8,
        state_restore_bw_bps=2.2e10,
    )
    router = PrefixRouter(num_slots=num_slots, short_wait_ttl_s=SHORT_WAIT_TTL_S, cost_profile=profile)
    # Seed Barter's empirical tool survival table with realistic prior observations
    # (strictly from distribution priors, never peeking at future test workflow durations).
    if policy == "barter":
        for w in (0.15, 0.25, 0.35, 0.45, 0.60, 0.75):
            router.observe_tool_return("lookup", w, returned=True)
        for w in (1.5, 2.0, 2.5, 3.0, 3.5):
            router.observe_tool_return("edit", w, returned=True)
        for w in (10.0, 14.0, 18.0, 24.0, 30.0, 35.0):
            router.observe_tool_return("pytest", w, returned=True)

    # Per-workflow mutable execution state
    wf_by_id = {w.workflow_id: w for w in workflows}
    wf_turn_idx = {w.workflow_id: 0 for w in workflows}
    wf_ctx_tokens = {w.workflow_id: 0 for w in workflows}
    wf_ready_since: dict[str, float] = {}
    wf_eligible_wait = {w.workflow_id: 0.0 for w in workflows}
    wf_useful_svc = {w.workflow_id: 0.0 for w in workflows}
    wf_jct: dict[str, float] = {}

    # Event min-heap: (time, seq, kind, payload)
    # kind: "arrive" | "turn_done" | "tool_return" | "ttl_expire"
    events: list[tuple[float, int, str, object]] = []
    seq = 0
    for w in workflows:
        heapq.heappush(events, (w.arrival_s, seq, "arrive", w.workflow_id))
        seq += 1

    ready_queue: list[str] = []
    total_reprefill_s = 0.0
    cache_hits = 0
    cache_misses = 0
    whole_slot_evictions = 0
    partial_suffix_cuts = 0

    # Slot table for LRU/TTL baselines (mirrors PrefixRouter.slots structure)
    @dataclass
    class _BaseSlot:
        slot_id: int
        workflow_id: str | None = None
        prefix_hash: str = ""
        cached_tokens: int = 0
        in_flight: bool = False
        tool_pending: bool = False
        tool_wait_start: float | None = None
        last_access: float = 0.0

    base_slots = [_BaseSlot(slot_id=i) for i in range(num_slots)]

    def _dispatch(now: float) -> None:
        nonlocal seq, total_reprefill_s, cache_hits, cache_misses, whole_slot_evictions, partial_suffix_cuts

        while ready_queue:
            if policy == "barter":
                ready_objs = []
                for wid in ready_queue:
                    w = wf_by_id[wid]
                    t_idx = wf_turn_idx[wid]
                    turn = w.turns[t_idx]
                    prompt_toks = wf_ctx_tokens[wid] + turn.new_prompt_tokens
                    cur_wait = wf_eligible_wait[wid] + (now - wf_ready_since[wid])
                    ready_objs.append(
                        ReadyWorkflow(
                            workflow_id=wid,
                            prefix_hash=f"wf:{wid}",
                            prompt_tokens=prompt_toks,
                            reusable_prefix_tokens=0,
                            eligible_wait_s=cur_wait,
                            useful_service_s=wf_useful_svc[wid],
                            recovery_unit_bytes=w.recovery_unit_bytes,
                            is_hybrid_gdn=True,
                        )
                    )
                dec = router.select_joint_admission(ready_objs, now=now, allow_defer=True, commit=False)
                if dec.action == "defer" or dec.slot_id is None or dec.workflow_id is None:
                    break
                if dec.action == "admit_evict":
                    validate_reclamation_plan(dec.plan)
                    assert dec.plan.eviction_granularity == "whole_slot"
                    if dec.plan.retained_tokens_after_cut != 0:
                        partial_suffix_cuts += 1
                    whole_slot_evictions += 1

                wid = dec.workflow_id
                sid = dec.slot_id
                is_hit = dec.action == "admit_hit"
                ready_queue.remove(wid)
                w = wf_by_id[wid]
                t_idx = wf_turn_idx[wid]
                turn = w.turns[t_idx]
                prev_ctx = wf_ctx_tokens[wid]
                prompt_toks = prev_ctx + turn.new_prompt_tokens

                wait_delta = now - wf_ready_since.pop(wid)
                wf_eligible_wait[wid] += wait_delta

                if is_hit:
                    cache_hits += 1
                    reusable = router.slots[sid].cached_tokens
                    prefill_s = profile.prepare_time(reusable, prompt_toks, 0)
                    reprefill_s = 0.0
                else:
                    cache_misses += 1
                    prefill_s = profile.prepare_time(0, prompt_toks, w.recovery_unit_bytes)
                    useful_prefill_s = profile.prepare_time(prev_ctx, prompt_toks, 0) if prev_ctx > 0 else prefill_s
                    reprefill_s = max(0.0, prefill_s - useful_prefill_s)
                    total_reprefill_s += reprefill_s

                router._commit_whole_slot(
                    sid,
                    f"wf:{wid}",
                    workflow_id=wid,
                    cached_tokens=prompt_toks,
                    recovery_unit_bytes=w.recovery_unit_bytes,
                    is_hybrid_gdn=True,
                    now=now,
                    is_hit=is_hit,
                )
                router.mark_slot_in_flight(
                    sid,
                    True,
                    workflow_id=wid,
                    cached_tokens=prompt_toks,
                    recovery_unit_bytes=w.recovery_unit_bytes,
                )
                useful_svc_turn = max(0.0, prefill_s - reprefill_s) + turn.decode_s
                router.record_workflow_progress(
                    wid,
                    eligible_wait_delta_s=wait_delta,
                    reprefill_delta_s=reprefill_s,
                )
                done_t = now + prefill_s + turn.decode_s
                heapq.heappush(events, (done_t, seq, "turn_done", (wid, sid, prompt_toks, useful_svc_turn)))
                seq += 1
            else:
                # Baseline LRU or Continuum-style fixed TTL
                chosen_wid: str | None = None
                chosen_sid: int | None = None
                is_hit = False

                # Check returning prefix hit on an idle slot first
                for wid in ready_queue:
                    for sl in base_slots:
                        if not sl.in_flight and sl.prefix_hash == f"wf:{wid}":
                            chosen_wid = wid
                            chosen_sid = sl.slot_id
                            is_hit = True
                            break
                    if chosen_wid is not None:
                        break

                if chosen_wid is None:
                    # Free empty slot
                    free_sl = [sl for sl in base_slots if not sl.in_flight and not sl.prefix_hash]
                    if free_sl:
                        chosen_wid = ready_queue[0]
                        chosen_sid = free_sl[0].slot_id
                    else:
                        # Evictable idle slots
                        evictable = []
                        for sl in base_slots:
                            if sl.in_flight:
                                continue
                            if (
                                policy == "ttl"
                                and sl.tool_pending
                                and sl.tool_wait_start is not None
                                and (now - sl.tool_wait_start) < ttl_hold_s
                            ):
                                continue
                            evictable.append(sl)
                        if not evictable:
                            break
                        # Prefer completed (non-tool-pending) idle slots, then LRU
                        evictable.sort(key=lambda sl: (1 if sl.tool_pending else 0, sl.last_access))
                        victim = evictable[0]
                        chosen_wid = ready_queue[0]
                        chosen_sid = victim.slot_id
                        whole_slot_evictions += 1

                ready_queue.remove(chosen_wid)
                w = wf_by_id[chosen_wid]
                t_idx = wf_turn_idx[chosen_wid]
                turn = w.turns[t_idx]
                prev_ctx = wf_ctx_tokens[chosen_wid]
                prompt_toks = prev_ctx + turn.new_prompt_tokens
                sl = base_slots[chosen_sid]

                wf_eligible_wait[chosen_wid] += now - wf_ready_since.pop(chosen_wid)
                if is_hit:
                    cache_hits += 1
                    prefill_s = profile.prepare_time(sl.cached_tokens, prompt_toks, 0)
                    reprefill_s = 0.0
                else:
                    cache_misses += 1
                    prefill_s = profile.prepare_time(0, prompt_toks, w.recovery_unit_bytes)
                    useful_prefill_s = profile.prepare_time(prev_ctx, prompt_toks, 0) if prev_ctx > 0 else prefill_s
                    reprefill_s = max(0.0, prefill_s - useful_prefill_s)
                    total_reprefill_s += reprefill_s

                sl.workflow_id = chosen_wid
                sl.prefix_hash = f"wf:{chosen_wid}"
                sl.cached_tokens = prompt_toks
                sl.in_flight = True
                sl.tool_pending = False
                sl.tool_wait_start = None
                sl.last_access = now
                useful_svc_turn = max(0.0, prefill_s - reprefill_s) + turn.decode_s
                done_t = now + prefill_s + turn.decode_s
                heapq.heappush(events, (done_t, seq, "turn_done", (chosen_wid, chosen_sid, prompt_toks, useful_svc_turn)))
                seq += 1

    while events:
        now, _, kind, payload = heapq.heappop(events)
        if kind == "arrive":
            wid = str(payload)
            ready_queue.append(wid)
            wf_ready_since[wid] = now
        elif kind == "tool_return":
            wid, tool_name, wait_s = payload  # type: ignore[misc]
            if policy == "barter":
                router.observe_tool_return(tool_name, wait_s, returned=True)
            ready_queue.append(wid)
            wf_ready_since[wid] = now
        elif kind == "turn_done":
            wid, sid, prompt_toks, useful_svc_turn = payload  # type: ignore[misc]
            wf_ctx_tokens[wid] = prompt_toks
            wf_useful_svc[wid] += useful_svc_turn
            if policy == "barter":
                router.record_workflow_progress(wid, useful_service_delta_s=useful_svc_turn, completed_turn=True)

            w = wf_by_id[wid]
            t_idx = wf_turn_idx[wid]
            turn = w.turns[t_idx]
            next_idx = t_idx + 1
            if next_idx >= len(w.turns):
                # Workflow finished: slot becomes completed idle (zero eviction cost).
                wf_jct[wid] = now - w.arrival_s
                if policy == "barter":
                    router.mark_slot_in_flight(sid, False)
                    router.slots[sid].tool_pending = False
                else:
                    base_slots[sid].in_flight = False
                    base_slots[sid].tool_pending = False
                    base_slots[sid].last_access = now
            else:
                wf_turn_idx[wid] = next_idx
                if policy == "barter":
                    router.mark_slot_tool_pending(
                        sid,
                        turn.tool_name,
                        now=now,
                        workflow_id=wid,
                        cached_tokens=prompt_toks,
                        recovery_unit_bytes=w.recovery_unit_bytes,
                    )
                    # Wake scheduler at <1 s TTL boundary so deferred work can re-evaluate.
                    heapq.heappush(events, (now + SHORT_WAIT_TTL_S + 1e-6, seq, "ttl_expire", sid))
                    seq += 1
                else:
                    base_slots[sid].in_flight = False
                    base_slots[sid].tool_pending = True
                    base_slots[sid].tool_wait_start = now
                    base_slots[sid].last_access = now
                    if policy == "ttl":
                        heapq.heappush(events, (now + ttl_hold_s + 1e-6, seq, "ttl_expire", sid))
                        seq += 1
                heapq.heappush(
                    events,
                    (now + turn.tool_wait_s, seq, "tool_return", (wid, turn.tool_name, turn.tool_wait_s)),
                )
                seq += 1
        elif kind == "ttl_expire":
            pass

        _dispatch(now)

    assert len(wf_jct) == len(workflows), f"Replay stalled: {len(wf_jct)}/{len(workflows)} completed"
    jcts = list(wf_jct.values())
    return _ReplayReport(
        policy=policy,
        mean_jct_s=statistics.fmean(jcts),
        p90_jct_s=_p90(jcts),
        total_reprefill_s=total_reprefill_s,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        whole_slot_evictions=whole_slot_evictions,
        partial_suffix_cuts=partial_suffix_cuts,
    )


def _build_short_wait_trace(seed: int = 20261130) -> list[_TraceWorkflow]:
    """Sub-second local lookup trace (< 1 s tool waits) testing short-wait TTL hold."""
    rng = random.Random(seed)
    workflows: list[_TraceWorkflow] = []
    t = 0.0
    for i in range(24):
        t += rng.uniform(0.35, 0.85)
        turns = []
        n_turns = 4
        for k in range(n_turns):
            new_toks = rng.randint(2500, 4500) if k == 0 else rng.randint(250, 600)
            decode_s = rng.uniform(0.35, 0.70)
            wait_s = 0.0 if k == n_turns - 1 else rng.uniform(0.15, 0.70)
            turns.append(_TraceTurn(new_toks, decode_s, "lookup", wait_s))
        workflows.append(_TraceWorkflow(f"short-{i:02d}", t, tuple(turns)))
    return workflows


def _build_variable_catraces_like_trace(seed: int = 20261130) -> list[_TraceWorkflow]:
    """Heterogeneous tool-wait trace (fast <0.5 s lookups, 2-4 s edits, 12-35 s pytest/bash)."""
    rng = random.Random(seed)
    workflows: list[_TraceWorkflow] = []
    t = 0.0
    for i in range(36):
        t += rng.uniform(1.1, 2.6)
        n_turns = rng.choice([3, 4, 5])
        turns = []
        # Alternate heavy-context interactive workflows and lighter long-test workflows
        heavy_context = (i % 3 != 0)
        for k in range(n_turns):
            if k == 0:
                new_toks = rng.randint(4500, 7500) if heavy_context else rng.randint(1000, 2000)
            else:
                new_toks = rng.randint(400, 900) if heavy_context else rng.randint(200, 450)
            decode_s = rng.uniform(0.4, 0.9)
            if k == n_turns - 1:
                tool_name, wait_s = "done", 0.0
            else:
                r = rng.random()
                if heavy_context:
                    if r < 0.45:
                        tool_name, wait_s = "lookup", rng.uniform(0.15, 0.65)
                    elif r < 0.85:
                        tool_name, wait_s = "edit", rng.uniform(1.4, 3.2)
                    else:
                        tool_name, wait_s = "pytest", rng.uniform(14.0, 28.0)
                else:
                    if r < 0.15:
                        tool_name, wait_s = "lookup", rng.uniform(0.2, 0.5)
                    else:
                        tool_name, wait_s = "pytest", rng.uniform(16.0, 36.0)
            turns.append(_TraceTurn(new_toks, decode_s, tool_name, wait_s))
        workflows.append(_TraceWorkflow(f"catrace-{i:02d}", t, tuple(turns)))
    return workflows


class TestOfflineToolInterleavedReplay:
    def test_short_wait_trace_preserves_subsecond_mean_jct_vs_lru_and_ttl(self, monkeypatch):
        _enable_barter(monkeypatch)
        trace = _build_short_wait_trace()
        r_lru = _simulate_tool_interleaved_trace(trace, policy="lru", num_slots=4)
        r_ttl = _simulate_tool_interleaved_trace(trace, policy="ttl", num_slots=4, ttl_hold_s=2.0)
        r_barter = _simulate_tool_interleaved_trace(trace, policy="barter", num_slots=4)

        print(
            f"\n[Short-Wait Replay (24 wfs, <0.7s waits, np=4)] "
            f"LRU mean={r_lru.mean_jct_s:.2f}s P90={r_lru.p90_jct_s:.2f}s reprefill={r_lru.total_reprefill_s:.1f}s | "
            f"TTL-2s mean={r_ttl.mean_jct_s:.2f}s P90={r_ttl.p90_jct_s:.2f}s reprefill={r_ttl.total_reprefill_s:.1f}s | "
            f"Barter mean={r_barter.mean_jct_s:.2f}s P90={r_barter.p90_jct_s:.2f}s reprefill={r_barter.total_reprefill_s:.1f}s"
        )
        assert r_barter.partial_suffix_cuts == 0
        # Preserving <1 s TTL hold avoids blind LRU re-prefill thrashing AND prevents
        # paper Barter's short-wait mean-JCT regression vs Continuum TTL.
        assert r_barter.mean_jct_s < r_lru.mean_jct_s
        assert r_barter.mean_jct_s <= r_ttl.mean_jct_s * 1.02
        assert r_barter.total_reprefill_s < r_lru.total_reprefill_s

    def test_variable_catraces_replay_improves_p90_jct_vs_lru_and_ttl(self, monkeypatch):
        _enable_barter(monkeypatch)
        trace = _build_variable_catraces_like_trace()
        r_lru = _simulate_tool_interleaved_trace(trace, policy="lru", num_slots=4)
        r_ttl = _simulate_tool_interleaved_trace(trace, policy="ttl", num_slots=4, ttl_hold_s=10.0)
        r_barter = _simulate_tool_interleaved_trace(trace, policy="barter", num_slots=4)

        p90_vs_lru_pct = (1.0 - r_barter.p90_jct_s / r_lru.p90_jct_s) * 100.0
        p90_vs_ttl_pct = (1.0 - r_barter.p90_jct_s / r_ttl.p90_jct_s) * 100.0
        print(
            f"\n[Variable CATraces-like Replay (36 wfs, 0.15-36s waits, np=4)] "
            f"LRU mean={r_lru.mean_jct_s:.2f}s P90={r_lru.p90_jct_s:.2f}s hits={r_lru.cache_hits} | "
            f"TTL-10s mean={r_ttl.mean_jct_s:.2f}s P90={r_ttl.p90_jct_s:.2f}s hits={r_ttl.cache_hits} | "
            f"Barter mean={r_barter.mean_jct_s:.2f}s P90={r_barter.p90_jct_s:.2f}s hits={r_barter.cache_hits} "
            f"(P90 {p90_vs_lru_pct:+.1f}% vs LRU, {p90_vs_ttl_pct:+.1f}% vs TTL-10s)"
        )
        assert r_barter.partial_suffix_cuts == 0
        assert r_barter.p90_jct_s < r_lru.p90_jct_s
        assert r_barter.p90_jct_s < r_ttl.p90_jct_s
