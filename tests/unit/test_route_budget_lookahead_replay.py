"""Unit tests and strict zero-future-leakage causality proofs for ROUTE-BUDGET-LOOKAHEAD."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis import route_budget_lookahead_replay as rbl


def _make_estimates(
    *,
    cheap_q: float = 0.70,
    cheap_d: float = 12.0,
    gpu_q: float = 0.85,
    gpu_d: float = 18.0,
    repl_q: float = 0.80,
    repl_d: float = 40.0,
    full_q: float = 0.90,
    full_d: float = 30.0,
) -> dict[str, rbl.ArmEstimate]:
    return {
        "frontdoor:direct": rbl.ArmEstimate(
            role="frontdoor:direct",
            pool="cpu_half",
            cost_weight=rbl.POOL_WEIGHTS["cpu_half"],
            pred_pass_prob=cheap_q,
            pred_duration_s=cheap_d,
            pred_duration_std_s=0.3 * cheap_d,
            pred_cost=rbl.POOL_WEIGHTS["cpu_half"] * cheap_d,
            pred_cost_std=rbl.POOL_WEIGHTS["cpu_half"] * 0.3 * cheap_d,
        ),
        "frontdoor:repl": rbl.ArmEstimate(
            role="frontdoor:repl",
            pool="cpu_half",
            cost_weight=rbl.POOL_WEIGHTS["cpu_half"],
            pred_pass_prob=repl_q,
            pred_duration_s=repl_d,
            pred_duration_std_s=0.3 * repl_d,
            pred_cost=rbl.POOL_WEIGHTS["cpu_half"] * repl_d,
            pred_cost_std=rbl.POOL_WEIGHTS["cpu_half"] * 0.3 * repl_d,
        ),
        "architect_general:delegated": rbl.ArmEstimate(
            role="architect_general:delegated",
            pool="gpu_mi210",
            cost_weight=rbl.POOL_WEIGHTS["gpu_mi210"],
            pred_pass_prob=gpu_q,
            pred_duration_s=gpu_d,
            pred_duration_std_s=0.3 * gpu_d,
            pred_cost=rbl.POOL_WEIGHTS["gpu_mi210"] * gpu_d,
            pred_cost_std=rbl.POOL_WEIGHTS["gpu_mi210"] * 0.3 * gpu_d,
        ),
        "architect_coding:delegated": rbl.ArmEstimate(
            role="architect_coding:delegated",
            pool="cpu_full",
            cost_weight=rbl.POOL_WEIGHTS["cpu_full"],
            pred_pass_prob=full_q,
            pred_duration_s=full_d,
            pred_duration_std_s=0.3 * full_d,
            pred_cost=rbl.POOL_WEIGHTS["cpu_full"] * full_d,
            pred_cost_std=rbl.POOL_WEIGHTS["cpu_full"] * 0.3 * full_d,
        ),
    }


def _make_realizations(
    *,
    cheap_ok: bool = True,
    cheap_s: float = 12.0,
    cheap_esc: bool = False,
    gpu_ok: bool = True,
    gpu_s: float = 18.0,
    repl_ok: bool = True,
    repl_s: float = 40.0,
    full_ok: bool = True,
    full_s: float = 30.0,
) -> dict[str, rbl.ArmRealization]:
    return {
        "frontdoor:direct": rbl.ArmRealization(
            role="frontdoor:direct",
            passed=cheap_ok,
            service_s=cheap_s,
            tokens_generated=100,
            triggers_escalation=cheap_esc,
        ),
        "frontdoor:repl": rbl.ArmRealization(
            role="frontdoor:repl",
            passed=repl_ok,
            service_s=repl_s,
            tokens_generated=120,
        ),
        "architect_general:delegated": rbl.ArmRealization(
            role="architect_general:delegated",
            passed=gpu_ok,
            service_s=gpu_s,
            tokens_generated=80,
        ),
        "architect_coding:delegated": rbl.ArmRealization(
            role="architect_coding:delegated",
            passed=full_ok,
            service_s=full_s,
            tokens_generated=90,
        ),
    }


def _make_stream(n: int = 80, t0: float = 1_700_000_000.0) -> list[rbl.ArrivalEvent]:
    """Deterministic mixed-value arrival stream with an embedded burst."""
    events: list[rbl.ArrivalEvent] = []
    t = t0
    for i in range(n):
        # Burst in arrivals 20..45 (2s inter-arrival) vs quiet 15s inter-arrival
        dt = 2.0 if 20 <= i < 45 else 15.0
        t += dt
        if i % 3 == 0:
            # High-yield cheap request
            ests = _make_estimates(cheap_q=0.90, cheap_d=6.0, gpu_q=0.92, gpu_d=25.0)
            reals = _make_realizations(cheap_ok=True, cheap_s=6.0, gpu_ok=True, gpu_s=25.0)
            suite = "general"
            inc = "architect_general:delegated"
        elif i % 3 == 1:
            # Budget sink (low quality, very slow)
            ests = _make_estimates(cheap_q=0.06, cheap_d=95.0, gpu_q=0.08, gpu_d=60.0)
            reals = _make_realizations(cheap_ok=False, cheap_s=110.0, gpu_ok=False, gpu_s=70.0)
            suite = "simpleqa"
            inc = "frontdoor:direct"
        else:
            # Medium-hard request where GPU beats CPU direct
            ests = _make_estimates(cheap_q=0.45, cheap_d=35.0, gpu_q=0.80, gpu_d=22.0)
            reals = _make_realizations(
                cheap_ok=False, cheap_s=38.0, gpu_ok=True, gpu_s=24.0, cheap_esc=(i % 6 == 2)
            )
            suite = "coder"
            inc = "architect_general:delegated"
        events.append(
            rbl.ArrivalEvent(
                seq_idx=i,
                task_id=f"task-{i:04d}",
                t_arr=t,
                suite=suite,
                domain="knowledge",
                incumbent_role=inc,
                prompt_chars=150,
                estimates=ests,
                realizations=reals,
            )
        )
    return events


def _all_allocators(cal_events: list[rbl.ArrivalEvent], budget: float) -> list[rbl.BaseAllocator]:
    cal_ests = [e.estimates for e in cal_events]
    stats = rbl.compute_calibration_window_stats(cal_events)
    return [
        rbl.IncumbentAllocator(),
        rbl.CheapestFixedAllocator(),
        rbl.PercentilePacingAllocator(
            cal_ests,
            cal_mean_window_demand=stats["mean_window_demand"],
            window_budget=budget,
        ),
        rbl.PilotKnapsackAllocator(
            cal_ests,
            cal_mean_arrivals_per_window=stats["mean_arrivals_per_window"],
        ),
        rbl.LookaheadBudgetAllocator(
            cal_ests,
            cal_mean_rate_per_s=stats["mean_rate_per_s"],
            online_correction=False,
        ),
        rbl.LookaheadBudgetAllocator(
            cal_ests,
            cal_mean_rate_per_s=stats["mean_rate_per_s"],
            online_correction=True,
        ),
    ]


# ── 1. Strict Future-Arrival Causality Proof ──────────────────────────────


@pytest.mark.parametrize("cutpoint", [15, 32, 55])
def test_strict_causality_perturbing_future_arrivals_bit_identical(cutpoint: int) -> None:
    """Perturbing, re-timing, or injecting bursts into arrivals >= K must leave 0..K-1 bit-identical."""
    base_stream = _make_stream(n=80)
    budget = 140.0

    # Construct adversarially perturbed stream for i >= cutpoint:
    # 10x durations, flipped pass labels, extreme 100-request burst injected immediately after t[K-1]
    perturbed_prefix = list(base_stream[:cutpoint])
    t_cut = base_stream[cutpoint - 1].t_arr
    perturbed_suffix: list[rbl.ArrivalEvent] = []
    for j in range(120):
        orig = base_stream[min(cutpoint + (j % (len(base_stream) - cutpoint)), len(base_stream) - 1)]
        bad_ests = _make_estimates(cheap_q=0.01, cheap_d=500.0, gpu_q=0.99, gpu_d=1.0)
        bad_reals = _make_realizations(
            cheap_ok=False, cheap_s=500.0, gpu_ok=False, gpu_s=400.0, cheap_esc=True
        )
        perturbed_suffix.append(
            rbl.ArrivalEvent(
                seq_idx=cutpoint + j,
                task_id=f"adversarial-{j:04d}",
                t_arr=t_cut + 0.01 * (j + 1),
                suite="adversarial",
                domain="code",
                incumbent_role=orig.incumbent_role,
                prompt_chars=9999,
                estimates=bad_ests,
                realizations=bad_reals,
            )
        )
    perturbed_stream = perturbed_prefix + perturbed_suffix
    truncated_stream = list(base_stream[:cutpoint])

    cal_events = _make_stream(n=40, t0=1_699_000_000.0)

    for alloc_a, alloc_b, alloc_c in zip(
        _all_allocators(cal_events, budget),
        _all_allocators(cal_events, budget),
        _all_allocators(cal_events, budget),
        strict=True,
    ):
        assert alloc_a.name == alloc_b.name == alloc_c.name
        res_base = rbl.simulate_replay(
            base_stream, alloc_a, window_budget=budget, measure_solver_time=False, keep_per_request=True
        )
        res_pert = rbl.simulate_replay(
            perturbed_stream, alloc_b, window_budget=budget, measure_solver_time=False, keep_per_request=True
        )
        res_trunc = rbl.simulate_replay(
            truncated_stream, alloc_c, window_budget=budget, measure_solver_time=False, keep_per_request=True
        )

        # Decisions (route + admission) for 0..cutpoint-1 MUST be bit-identical
        dec_base = [(r["i"], r["route"], r["adm"]) for r in res_base["per_request_routes"][:cutpoint]]
        dec_pert = [(r["i"], r["route"], r["adm"]) for r in res_pert["per_request_routes"][:cutpoint]]
        dec_trunc = [(r["i"], r["route"], r["adm"]) for r in res_trunc["per_request_routes"][:cutpoint]]
        assert dec_base == dec_pert, f"{alloc_a.name} leaked future perturbed arrivals at K={cutpoint}"
        assert dec_base == dec_trunc, f"{alloc_a.name} leaked future truncated arrivals at K={cutpoint}"


# ── 2. Strict In-Flight Completion Causality Proof ────────────────────────


def test_strict_inflight_completion_causality() -> None:
    """Changing realized duration/pass of an in-flight job j finishing AFTER t_k must NOT alter decision k."""
    t0 = 1_700_000_000.0
    ests = _make_estimates(cheap_q=0.80, cheap_d=25.0, gpu_q=0.85, gpu_d=25.0)
    # Job 0 arrives at t=0; in trace A it finishes at t=40s, in trace B at t=130s.
    # Job 1 arrives at t=10s (while Job 0 is STILL IN-FLIGHT in BOTH traces!).
    stream_a = [
        rbl.ArrivalEvent(
            seq_idx=0,
            task_id="j0",
            t_arr=t0,
            suite="coder",
            domain="code",
            incumbent_role="frontdoor:direct",
            prompt_chars=150,
            estimates=ests,
            realizations=_make_realizations(cheap_ok=True, cheap_s=40.0, gpu_ok=True, gpu_s=40.0),
        ),
        rbl.ArrivalEvent(
            seq_idx=1,
            task_id="j1",
            t_arr=t0 + 10.0,
            suite="coder",
            domain="code",
            incumbent_role="frontdoor:direct",
            prompt_chars=150,
            estimates=ests,
            realizations=_make_realizations(cheap_ok=True, cheap_s=15.0, gpu_ok=True, gpu_s=15.0),
        ),
    ]
    stream_b = [
        rbl.ArrivalEvent(
            seq_idx=0,
            task_id="j0",
            t_arr=t0,
            suite="coder",
            domain="code",
            incumbent_role="frontdoor:direct",
            prompt_chars=150,
            estimates=ests,
            realizations=_make_realizations(cheap_ok=False, cheap_s=130.0, gpu_ok=False, gpu_s=130.0),
        ),
        stream_a[1],
    ]

    cal_events = _make_stream(n=30, t0=1_699_000_000.0)
    budget = 200.0
    for alloc_a, alloc_b in zip(
        _all_allocators(cal_events, budget),
        _all_allocators(cal_events, budget),
        strict=True,
    ):
        res_a = rbl.simulate_replay(
            stream_a, alloc_a, window_budget=budget, measure_solver_time=False, keep_per_request=True
        )
        res_b = rbl.simulate_replay(
            stream_b, alloc_b, window_budget=budget, measure_solver_time=False, keep_per_request=True
        )
        assert res_a["per_request_routes"][1]["route"] == res_b["per_request_routes"][1]["route"], (
            f"{alloc_a.name} peeked at in-flight realized finish time of j0!"
        )
        assert res_a["per_request_routes"][1]["adm"] == res_b["per_request_routes"][1]["adm"]


# ── 3. Physical EPYC CPU/GPU Occupancy & Contention Invariants ────────────


class _FixedSequenceAllocator(rbl.BaseAllocator):
    name = "fixed_seq"

    def __init__(self, actions: list[str]) -> None:
        self._actions = list(actions)

    def select_action(self, req: rbl.CausalRequestView, obs: rbl.CausalObservation) -> str:
        return self._actions[req.seq_idx]


def test_physical_cpu_half_full_lock_and_gpu_disjointness() -> None:
    """Verify: 2x cpu_half run parallel; cpu_full blocks cpu_half; gpu_mi210 is CPU-disjoint with batching."""
    t0 = 1_700_000_000.0
    ests = _make_estimates(cheap_d=20.0, gpu_d=20.0, full_d=30.0)
    reals = _make_realizations(cheap_s=20.0, gpu_s=20.0, full_s=30.0)

    # 5 simultaneous arrivals at t=0,1,2,3,4:
    #   0: cpu_half (0..20) -> wait=0
    #   1: cpu_half (1..21) -> wait=0 (2nd disjoint half!)
    #   2: cpu_full -> must wait for BOTH halves -> starts at 21, finishes at 51 (wait=19)
    #   3: cpu_half -> blocked by cpu_full -> starts at 51, finishes at 71 (wait=48)
    #   4: gpu_mi210 -> CPU-disjoint -> starts immediately at 4 (wait=0)!
    events = [
        rbl.ArrivalEvent(
            seq_idx=i,
            task_id=f"p{i}",
            t_arr=t0 + float(i),
            suite="general",
            domain="knowledge",
            incumbent_role="frontdoor:direct",
            prompt_chars=100,
            estimates=ests,
            realizations=reals,
        )
        for i in range(5)
    ]
    alloc = _FixedSequenceAllocator(
        [
            "frontdoor:direct",
            "frontdoor:direct",
            "architect_coding:delegated",
            "frontdoor:direct",
            "architect_general:delegated",
        ]
    )
    res = rbl.simulate_replay(
        events, alloc, window_budget=500.0, measure_solver_time=False, keep_per_request=True
    )
    rows = res["per_request_routes"]
    assert rows[0]["wait_s"] == pytest.approx(0.0, abs=1e-3)
    assert rows[1]["wait_s"] == pytest.approx(0.0, abs=1e-3)
    assert rows[2]["wait_s"] == pytest.approx(19.0, abs=1e-3)  # 21 - 2
    assert rows[3]["wait_s"] == pytest.approx(48.0, abs=1e-3)  # 51 - 3
    assert rows[4]["wait_s"] == pytest.approx(0.0, abs=1e-3)  # GPU disjoint from CPU!


def test_gpu_batch_contention_slowdown_and_slot_queuing() -> None:
    """2nd concurrent GPU request experiences 1 + 0.18x batching slowdown; 5th queues behind 4 slots."""
    t0 = 1_700_000_000.0
    ests = _make_estimates(gpu_d=10.0)
    reals = _make_realizations(gpu_s=10.0)
    events = [
        rbl.ArrivalEvent(
            seq_idx=i,
            task_id=f"g{i}",
            t_arr=t0,
            suite="coder",
            domain="code",
            incumbent_role="architect_general:delegated",
            prompt_chars=100,
            estimates=ests,
            realizations=reals,
        )
        for i in range(5)
    ]
    alloc = _FixedSequenceAllocator(["architect_general:delegated"] * 5)
    res = rbl.simulate_replay(
        events, alloc, window_budget=500.0, measure_solver_time=False, keep_per_request=True
    )
    rows = res["per_request_routes"]
    assert rows[0]["el_s"] == pytest.approx(10.0, abs=1e-2)
    assert rows[1]["el_s"] == pytest.approx(11.8, abs=1e-2)
    assert rows[2]["el_s"] == pytest.approx(13.6, abs=1e-2)
    assert rows[3]["el_s"] == pytest.approx(15.4, abs=1e-2)
    # 5th request waits for slot 0 to free at t=10.0
    assert rows[4]["wait_s"] == pytest.approx(10.0, abs=1e-2)


# ── 4. Escalation, Late Completion, Truncation & Budget Breach Accounting ─


def test_escalation_charges_both_hops_and_recovers_pass() -> None:
    """Observable failure on frontdoor:direct escalates to architect_general:delegated and bills both."""
    t0 = 1_700_000_000.0
    ests = _make_estimates(cheap_d=10.0, gpu_d=20.0)
    reals = _make_realizations(cheap_ok=False, cheap_s=10.0, cheap_esc=True, gpu_ok=True, gpu_s=20.0)
    ev = rbl.ArrivalEvent(
        seq_idx=0,
        task_id="esc-0",
        t_arr=t0,
        suite="coder",
        domain="code",
        incumbent_role="frontdoor:direct",
        prompt_chars=100,
        estimates=ests,
        realizations=reals,
    )
    alloc = _FixedSequenceAllocator(["frontdoor:direct"])
    res = rbl.simulate_replay(
        [ev], alloc, window_budget=200.0, measure_solver_time=False, keep_per_request=True
    )
    row = res["per_request_routes"][0]
    assert row["route"] == "frontdoor:direct"
    assert row["final_route"] == "architect_general:delegated"
    assert row["esc"] == 1
    assert row["sat"] == 1
    # Cost = 0.5*10 (cpu_half) + 0.75*20 (gpu_mi210) = 5 + 15 = 20.0
    assert row["cost"] == pytest.approx(20.0, abs=1e-2)
    assert res["escalation_cost_machine_s"] == pytest.approx(15.0, abs=1e-2)


def test_late_completion_and_budget_truncation_score_zero() -> None:
    """Late completions (> SLO) and mid-execution budget overruns both score satisfaction 0."""
    t0 = 1_700_000_000.0
    ests = _make_estimates(cheap_d=20.0)
    events = [
        # Request 0: completes in 200s > 180s SLO -> late, sat=0
        rbl.ArrivalEvent(
            seq_idx=0,
            task_id="late-0",
            t_arr=t0,
            suite="general",
            domain="knowledge",
            incumbent_role="frontdoor:direct",
            prompt_chars=100,
            estimates=ests,
            realizations=_make_realizations(cheap_ok=True, cheap_s=200.0),
        ),
        # Request 1 (next window): realized cost 0.5*100 = 50 > window_budget 30 -> truncated & breach!
        rbl.ArrivalEvent(
            seq_idx=1,
            task_id="trunc-1",
            t_arr=t0 + 400.0,
            suite="general",
            domain="knowledge",
            incumbent_role="frontdoor:direct",
            prompt_chars=100,
            estimates=ests,
            realizations=_make_realizations(cheap_ok=True, cheap_s=100.0),
        ),
    ]
    alloc = _FixedSequenceAllocator(["frontdoor:direct", "frontdoor:direct"])
    # Budget 120 in window 0 (cost 100 fits, but 200s > 180s SLO -> late); wait both windows share same budget!
    # Use budget = 110 so req 0 (cost 100) fits budget but is late; test truncation separately with budget=30.
    res_late = rbl.simulate_replay(
        [events[0]], alloc, window_budget=150.0, slo_s=180.0, measure_solver_time=False, keep_per_request=True
    )
    assert res_late["late_completions"] == 1
    assert res_late["mean_satisfaction"] == 0.0

    alloc2 = _FixedSequenceAllocator(["frontdoor:direct"])
    ev1 = rbl.ArrivalEvent(
        seq_idx=0,
        task_id="trunc-0",
        t_arr=t0,
        suite="general",
        domain="knowledge",
        incumbent_role="frontdoor:direct",
        prompt_chars=100,
        estimates=ests,
        realizations=_make_realizations(cheap_ok=True, cheap_s=100.0),
    )
    res_trunc = rbl.simulate_replay(
        [ev1], alloc2, window_budget=30.0, slo_s=180.0, measure_solver_time=False, keep_per_request=True
    )
    assert res_trunc["truncated_requests"] == 1
    assert res_trunc["mean_satisfaction"] == 0.0
    assert res_trunc["budget_breaches"]["realized_breach_windows"] == 1
    assert res_trunc["budget_breaches"]["total_overshoot_machine_s"] == pytest.approx(20.0, abs=1e-2)
    assert res_trunc["budget_breaches"]["budget_compliant"] is False


def test_causal_fifo_queue_wait_accumulates_without_peeking_true_end() -> None:
    """When 4 jobs of est_dur=40s are in-flight on 2 cpu_half slots, causal wait must be ~80s, not 40s."""
    t0 = 1_700_000_000.0
    observed_waits: list[float] = []

    class _SpyAllocator(rbl.BaseAllocator):
        name = "spy"

        def select_action(self, req: rbl.CausalRequestView, obs: rbl.CausalObservation) -> str:
            observed_waits.append(obs.pool.est_queue_wait_s("cpu_half"))
            return "frontdoor:direct"

    ests = _make_estimates(cheap_d=40.0)
    reals = _make_realizations(cheap_s=90.0)  # true dur differs from est_dur=40s!
    events = [
        rbl.ArrivalEvent(
            seq_idx=i,
            task_id=f"q{i}",
            t_arr=t0 + float(i),
            suite="general",
            domain="knowledge",
            incumbent_role="frontdoor:direct",
            prompt_chars=100,
            estimates=ests,
            realizations=reals,
        )
        for i in range(5)
    ]
    rbl.simulate_replay(events, _SpyAllocator(), window_budget=500.0, measure_solver_time=False)
    # Job 0 & 1 find free halves (wait=0); Job 2 & 3 see 1 job per half (~38s wait);
    # Job 4 sees 2 jobs stacked per half (~76s wait), strictly from est_dur=40s (NOT true 90s!).
    assert observed_waits[0] == pytest.approx(0.0, abs=1e-3)
    assert observed_waits[1] == pytest.approx(0.0, abs=1e-3)
    assert 35.0 <= observed_waits[2] <= 40.0
    assert 70.0 <= observed_waits[4] <= 80.0


# ── 5. Empirical Concave Value Curve & Paired Binding Invariants ──────────


def test_empirical_value_curve_monotone_and_concave() -> None:
    curve = rbl.EmpiricalValueCurve(max_history=16)
    curve.add_request(_make_estimates(cheap_q=0.70, cheap_d=10.0, gpu_q=0.90, gpu_d=20.0))
    curve.add_request(_make_estimates(cheap_q=0.20, cheap_d=40.0, gpu_q=0.50, gpu_d=30.0))

    grid = [0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 50.0]
    vals = [curve.value(b) for b in grid]
    assert vals[0] == 0.0
    for i in range(len(vals) - 1):
        assert vals[i + 1] >= vals[i] - 1e-12
    # Check concavity (non-increasing finite-difference slopes)
    slopes = [(vals[i + 1] - vals[i]) / (grid[i + 1] - grid[i]) for i in range(len(grid) - 1)]
    for i in range(len(slopes) - 1):
        assert slopes[i + 1] <= slopes[i] + 1e-9


def test_paired_arrival_binding_has_zero_future_leakage() -> None:
    """Adding or altering future RawProgressArrival rows must not change earlier paired tasks."""
    tasks = [
        rbl.PairedTaskRecord(
            question_id=f"q-{k}",
            suite="general" if k % 2 == 0 else "coder",
            prompt_chars=120,
            source_file="f.jsonl",
            arms=_make_realizations(),
        )
        for k in range(10)
    ]
    predictor = rbl.ThreeWayDemandPredictor(tasks)
    raw = [
        rbl.RawProgressArrival(
            source_file="d.jsonl",
            task_id=f"t-{i}",
            t_arr=1_700_000_000.0 + i * 5.0,
            incumbent_role="frontdoor",
            strategy="learned",
            domain="code" if i % 2 else "knowledge",
            cell="knowledge:solve",
            difficulty=0.2,
            factual_risk=0.1,
            prompt_chars=100,
            xmas_candidate_metrics={},
            outcome_ok=True,
            wall_s=10.0,
            escalated_in_log=False,
            qv_reward=None,
        )
        for i in range(12)
    ]
    full = rbl.build_paired_arrival_stream(raw, tasks, predictor)
    prefix = rbl.build_paired_arrival_stream(raw[:6], tasks, predictor)
    assert [(e.task_id, e.suite, e.incumbent_role) for e in full[:6]] == [
        (e.task_id, e.suite, e.incumbent_role) for e in prefix
    ]


def test_end_to_end_sweep_determinism_and_solver_cost_charging() -> None:
    cal = _make_stream(n=40, t0=1_699_000_000.0)
    ho = _make_stream(n=60, t0=1_700_000_000.0)
    out = rbl.run_budget_sweep(
        cal_events=cal,
        heldout_events=ho,
        budget_fractions=(0.40, 0.70),
        primary_budget_fraction=0.40,
        emit_per_request_at_primary=True,
    )
    assert len(out["budget_grid"]) == 2
    assert "primary_budget_per_request_routes" in out
    g0 = out["budget_grid"][0]
    for arm_name in (
        "incumbent",
        "incumbent_cheapest",
        "percentile_pacing",
        "pilot_knapsack",
        "lookahead_no_correction",
        "lookahead_corrected",
    ):
        arm = g0["arms"][arm_name]
        assert arm["n_requests"] == 60
        assert arm["solver_overhead"]["total_ms"] > 0.0
        assert arm["net_utility_after_solver"] <= arm["mean_satisfaction"]
