#!/usr/bin/env python3
"""ROUTE-BUDGET-LOOKAHEAD (RTG-09): Zero-future-leakage routing & budget replay harness.

Compares fixed incumbent routing, causal percentile pacing, allocator-only PILOT
threshold (intake-3023), and demand-ranked lookahead with online budget correction
(intake-3016 / CoordRoute adapted to EPYC CPU+GPU topology) under identical:
  - real ordered timestamped arrival traces (with held-out burst traces),
  - shared causal demand scores (fit strictly on an earlier calibration split),
  - physical EPYC CPU/GPU service occupancy (2x CPU half-NUMA, 1x CPU full-96T
    all-region lock, MI210 GPU batched pool),
  - non-rollover 5-minute window compute budgets,
  - misses, mid-execution budget truncations, late completions (SLO deadline),
    escalations, and measured wall-clock solver overhead.

ZERO INFERENCE, OFFLINE, DETERMINISTIC. Reads retained logs/benchmarks read-only
and never fabricates traces.

Usage:
    python3 scripts/analysis/route_budget_lookahead_replay.py \\
        --out /workspace/repos/epyc-inference-research/data/c26-campaign-20261130/ROUTE-BUDGET-LOOKAHEAD.json
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# ── Default paths on Beelzebub / workspace ─────────────────────────────────

ORCH_REPO = Path(__file__).resolve().parents[2]
RESEARCH_REPO = ORCH_REPO.parent / "epyc-inference-research"
DEFAULT_PROGRESS_DIR = ORCH_REPO / "logs" / "progress"
DEFAULT_EVAL_DIR = RESEARCH_REPO / "benchmarks" / "results" / "eval"
DEFAULT_OUT_PATH = (
    RESEARCH_REPO / "data" / "c26-campaign-20261130" / "ROUTE-BUDGET-LOOKAHEAD.json"
)

# Retained real arrival traces (chronological split: earlier calibration -> later bursts)
AUG_CAL_PROGRESS_FILES: tuple[str, ...] = (
    "2026-08-03.jsonl",
    "2026-08-04.jsonl",
    "2026-08-05.jsonl",
    "2026-08-06.jsonl",
    "2026-08-07.jsonl",
    "2026-08-08.jsonl",
)
AUG_HELDOUT_BURST_FILES: tuple[str, ...] = (
    "2026-08-09.jsonl",
    "2026-08-10.jsonl",
)

# Second independent cross-era extreme-burst trace (July 2026)
JUL_CAL_PROGRESS_FILES: tuple[str, ...] = ("2026-07-04.jsonl",)
JUL_HELDOUT_BURST_FILES: tuple[str, ...] = ("2026-07-05.jsonl",)

# Retained real paired 4-arm multi-role evaluations (healthy chronological split;
# 2026-04-09 files excluded due to documented architect_coding backend outage).
THREEWAY_CAL_FILES: tuple[str, ...] = (
    "3way_20260329_182428.jsonl",
    "3way_20260330_031353.jsonl",
    "3way_20260331_030747.jsonl",
    "3way_20260405_113330.jsonl",
    "3way_20260405_142710.jsonl",
)
THREEWAY_HELDOUT_FILES: tuple[str, ...] = (
    "3way_20260406_093702.jsonl",
    "3way_20260406_154147.jsonl",
    "3way_20260410_080518.jsonl",
)
THREEWAY_EXCLUDED_OUTAGE_FILES: tuple[str, ...] = (
    "3way_20260409_081746.jsonl",
    "3way_20260409_121416.jsonl",
    "3way_20260409_183618.jsonl",
)

THREEWAY_ROLES: tuple[str, ...] = (
    "frontdoor:direct",
    "frontdoor:repl",
    "architect_general:delegated",
    "architect_coding:delegated",
)

NATIVE_ROLES: tuple[str, ...] = (
    "worker_general",
    "frontdoor",
    "coder_escalation",
    "architect_general",
    "ingest_long_context",
    "architect_critic",
)

DROP_ACTION = "DROP"

# ── Physical EPYC hardware topology & cost weights ─────────────────────────
# Grounded in orchestration/stack_topology.yaml, stack_priors.yaml, contention_matrix.yaml:
#   cpu_half  : 2 disjoint 48-core NPS4 halves (nodes 0-1 and nodes 2-3); cost = 0.5 machine-s/s
#   gpu_mi210 : MI210 ROCm0 batched pool (slots=4, host lane 184-191, CPU-disjoint); cost = 0.75 machine-s/s
#   cpu_full  : 96-core all-4-NUMA-regions lock (blocks both CPU halves); cost = 1.0 machine-s/s

POOL_WEIGHTS: dict[str, float] = {
    "cpu_half": 0.50,
    "gpu_mi210": 0.75,
    "cpu_full": 1.00,
}

GPU_SLOTS = 4
GPU_BATCH_CONTENTION_SLOPE = 0.18  # per additional concurrent GPU slot (np=1..4)
CPU_HALVES = 2

# Conservative solver compute charge: 1.0 machine-s per solver wall-clock sec
# (upper bound vs 1/96 single-thread share so solver cost is never understated).
SOLVER_BUDGET_WEIGHT = 1.0

DEFAULT_WINDOW_SECONDS = 300.0  # 5-minute non-rollover windows (intake-3016)
DEFAULT_SLO_SECONDS = 180.0  # EPYC frontdoor timeout (src/api/admission.py)
DEFAULT_BUDGET_FRACTIONS: tuple[float, ...] = (0.25, 0.40, 0.55, 0.70, 0.85, 1.00)
PRIMARY_BUDGET_FRACTION = 0.55

# Strict budget compliance thresholds
# Under hard-cap enforcement (billed spend <= B_w with mid-execution truncation scoring sat=0),
# an allocator is budget-compliant iff it makes zero admission-time breaches, keeps billed spend
# strictly within B_w, limits mid-execution truncations to <= 3% of arrivals, and bounds total
# uncapped (non-preemptive) overshoot across active windows to <= 5%.
MAX_ALLOWED_TRUNCATION_RATE = 0.03
MAX_ALLOWED_OVERSHOOT_PCT = 0.05

THREEWAY_ROLE_POOL: dict[str, str] = {
    "frontdoor:direct": "cpu_half",
    "frontdoor:repl": "cpu_half",
    "architect_general:delegated": "gpu_mi210",
    "architect_coding:delegated": "cpu_full",
}

THREEWAY_ESCALATION_NEXT: dict[str, str | None] = {
    "frontdoor:direct": "architect_general:delegated",
    "frontdoor:repl": "architect_general:delegated",
    "architect_general:delegated": "architect_coding:delegated",
    "architect_coding:delegated": None,
}

NATIVE_ROLE_POOL: dict[str, str] = {
    "worker_general": "cpu_half",
    "frontdoor": "cpu_half",
    "toolrunner": "cpu_half",
    "coder_escalation": "gpu_mi210",
    "architect_general": "gpu_mi210",
    "ingest_long_context": "gpu_mi210",
    "worker_vision": "gpu_mi210",
    "architect_critic": "cpu_full",
    "plan_review": "cpu_full",
}

NATIVE_ESCALATION_NEXT: dict[str, str | None] = {
    "worker_general": "frontdoor",
    "frontdoor": "coder_escalation",
    "coder_escalation": "architect_general",
    "ingest_long_context": "architect_general",
    "architect_general": "architect_critic",
    "architect_critic": None,
}

# Domain -> 3way suite buckets for deterministic domain-matched pairing
DOMAIN_TO_SUITES: dict[str, tuple[str, ...]] = {
    "code": ("coder", "debugbench", "livecodebench", "usaco"),
    "math": ("math",),
    "knowledge": ("general", "hotpotqa", "simpleqa"),
    "reasoning": ("gpqa", "thinking", "mode_advantage_hard", "mode_advantage"),
    "long_context": ("long_context", "instruction_precision", "agentic"),
}

# ── Data structures ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ArmEstimate:
    """Strictly causal arrival-time demand & cost estimate for one candidate route."""

    role: str
    pool: str
    cost_weight: float
    pred_pass_prob: float
    pred_duration_s: float
    pred_duration_std_s: float
    pred_cost: float
    pred_cost_std: float
    pred_escalation_prob: float = 0.0


@dataclass(frozen=True)
class ArmRealization:
    """True post-execution outcome of an arm (HIDDEN from allocators until completion)."""

    role: str
    passed: bool
    service_s: float
    tokens_generated: int = 0
    error: str | None = None
    triggers_escalation: bool = False


@dataclass(frozen=True)
class ArrivalEvent:
    """One ordered timestamped request with strictly separated causal vs realized data."""

    seq_idx: int
    task_id: str
    t_arr: float
    suite: str
    domain: str
    incumbent_role: str
    prompt_chars: int
    # Strictly causal arrival-time scores (IDENTICAL across all allocators)
    estimates: Mapping[str, ArmEstimate]
    # True post-execution outcomes (NEVER passed into allocator.select_action)
    realizations: Mapping[str, ArmRealization]


@dataclass(frozen=True)
class CausalRequestView:
    """The ONLY per-request object an allocator is permitted to inspect at decision time."""

    seq_idx: int
    task_id: str
    t_arr: float
    window_id: int
    suite: str
    domain: str
    incumbent_role: str
    prompt_chars: int
    estimates: Mapping[str, ArmEstimate]


@dataclass(frozen=True)
class InFlightCausalView:
    """Strictly causal view of an in-flight dispatch (NO future t_real_end leaked)."""

    seq_idx: int
    window_id: int
    role: str
    pool: str
    cost_weight: float
    t_decision: float
    est_start: float
    est_duration_s: float
    est_cost: float
    est_cost_std: float
    elapsed_so_far_s: float
    est_remaining_s: float


@dataclass(frozen=True)
class CompletedFeedback:
    """Strictly causal completion record delivered ONLY once t_real_end <= now."""

    seq_idx: int
    window_id: int
    role: str
    t_complete: float
    est_cost: float
    realized_cost: float
    est_duration_s: float
    realized_duration_s: float
    escalated: bool
    truncated: bool
    late: bool
    satisfaction: float


@dataclass(frozen=True)
class CausalPoolSnapshot:
    """Causal estimated earliest free time of physical CPU/GPU pools at `now`."""

    now: float
    cpu_half_est_free: tuple[float, float]
    gpu_slot_est_free: tuple[float, ...]
    cpu_full_busy: bool
    cpu_halves_busy: int
    gpu_slots_busy: int

    def est_queue_wait_s(self, pool: str) -> float:
        if pool == "cpu_half":
            return max(0.0, min(self.cpu_half_est_free) - self.now)
        if pool == "cpu_full":
            return max(0.0, max(self.cpu_half_est_free) - self.now)
        if pool == "gpu_mi210":
            return max(0.0, min(self.gpu_slot_est_free) - self.now)
        return 0.0

    def est_gpu_contention_factor(self) -> float:
        concurrent = min(self.gpu_slots_busy, GPU_SLOTS - 1)
        return 1.0 + GPU_BATCH_CONTENTION_SLOPE * concurrent


@dataclass(frozen=True)
class CausalObservation:
    """Complete strictly-causal state visible to an allocator at arrival `now`."""

    now: float
    window_id: int
    window_start: float
    window_end: float
    window_budget: float
    realized_spend_window: float  # completed + solver spend in current window
    solver_spend_window: float
    inflight_window: tuple[InFlightCausalView, ...]
    completed_since_last: tuple[CompletedFeedback, ...]
    pool: CausalPoolSnapshot
    slo_seconds: float

    @property
    def inflight_reserved_cost(self) -> float:
        total = 0.0
        for item in self.inflight_window:
            accrued = item.cost_weight * item.elapsed_so_far_s
            total += max(item.est_cost, accrued + item.cost_weight * item.est_remaining_s)
        return total

    @property
    def causal_available_budget(self) -> float:
        return max(0.0, self.window_budget - self.realized_spend_window - self.inflight_reserved_cost)


@dataclass
class DispatchRecord:
    """Internal simulator record for a dispatched request (holds true end time)."""

    seq_idx: int
    task_id: str
    window_id: int
    suite: str
    domain: str
    t_arr: float
    t_decision: float
    solver_ms: float
    solver_cost: float
    chosen_role: str
    final_role: str
    pool: str
    cost_weight: float
    admitted: bool
    drop_reason: str | None
    est_start: float
    est_duration_s: float
    est_cost: float
    est_cost_std: float
    t_real_start: float
    t_real_end: float
    queue_wait_s: float
    service_s: float
    escalated: bool
    escalation_cost: float
    raw_exec_cost: float
    passed_raw: bool
    # Populated upon completion
    completed: bool = False
    truncated: bool = False
    late: bool = False
    satisfaction: float = 0.0
    billed_exec_cost: float = 0.0
    elapsed_total_s: float = 0.0


# ── Utility helpers ────────────────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_provenance(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        "path": str(path),
        "bytes": st.st_size,
        "sha256": sha256_file(path),
    }


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def _stable_hash_int(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# ── Loading real retained traces & paired 4-arm datasets ───────────────────


@dataclass(frozen=True)
class RawProgressArrival:
    """One real non-mock timestamped request from epyc-orchestrator/logs/progress."""

    source_file: str
    task_id: str
    t_arr: float
    incumbent_role: str
    strategy: str
    domain: str
    cell: str
    difficulty: float
    factual_risk: float
    prompt_chars: int
    xmas_candidate_metrics: Mapping[str, Mapping[str, Any]]
    outcome_ok: bool | None
    wall_s: float | None
    escalated_in_log: bool
    qv_reward: float | None


def load_progress_arrivals(
    progress_dir: Path,
    filenames: Sequence[str],
    *,
    require_completed: bool = False,
) -> tuple[list[RawProgressArrival], list[dict[str, Any]]]:
    """Load real ordered non-mock timestamped arrivals from daily progress JSONL logs."""
    arrivals: list[RawProgressArrival] = []
    provenance: list[dict[str, Any]] = []

    for fn in filenames:
        path = progress_dir / fn
        if not path.exists():
            raise FileNotFoundError(f"Missing retained progress trace: {path}")
        provenance.append(file_provenance(path))

        tasks: dict[str, dict[str, Any]] = defaultdict(dict)
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = ev.get("task_id")
                if not tid:
                    continue
                et = ev.get("event_type")
                data = ev.get("data") or {}
                if et == "task_started":
                    tasks[tid]["start"] = ev
                elif et == "routing_decision":
                    tasks[tid]["rd"] = ev
                elif et in ("task_completed", "task_failed"):
                    tasks[tid]["comp"] = ev
                elif et == "escalation_triggered":
                    tasks[tid].setdefault("esc", []).append(data)
                elif et == "q_value_updated" and data.get("reward") is not None:
                    tasks[tid]["qv"] = float(data["reward"])

        for tid, rec in tasks.items():
            rd_ev = rec.get("rd")
            if not rd_ev:
                continue
            rd = rd_ev.get("data") or {}
            strategy = str(rd.get("strategy") or rd.get("decision_source") or "unknown")
            if strategy == "mock":
                continue
            comp = rec.get("comp")
            cd = (comp or {}).get("data") or {}
            if cd.get("producer_role") == "mock" or cd.get("routing_strategy") == "mock":
                continue
            if require_completed and comp is None:
                continue
            start_ev = rec.get("start") or rd_ev
            ts_str = start_ev.get("timestamp") or rd_ev.get("timestamp")
            if not ts_str:
                continue
            try:
                t_arr = datetime.fromisoformat(ts_str).timestamp()
            except ValueError:
                continue

            routing = rd.get("routing") or ["frontdoor"]
            incumbent_role = str(routing[0]) if routing else "frontdoor"
            xmas = rd.get("xmas") or {}
            domain = str(xmas.get("domain") or "knowledge")
            cell = str(xmas.get("cell") or f"{domain}:solve")
            cm = xmas.get("candidate_metrics") or {}
            obj_text = str(((rec.get("start") or {}).get("data") or {}).get("objective") or "")
            tr = cd.get("task_record_v1") or {}
            wall = tr.get("wall_s")
            if wall is None and comp and comp.get("timestamp"):
                try:
                    wall = max(0.1, datetime.fromisoformat(comp["timestamp"]).timestamp() - t_arr)
                except ValueError:
                    wall = None
            outcome_ok = None if comp is None else (comp.get("outcome") == "success")
            arrivals.append(
                RawProgressArrival(
                    source_file=fn,
                    task_id=tid,
                    t_arr=t_arr,
                    incumbent_role=incumbent_role,
                    strategy=strategy,
                    domain=domain,
                    cell=cell,
                    difficulty=float(rd.get("difficulty_score") or 0.0),
                    factual_risk=float(rd.get("factual_risk_score") or 0.0),
                    prompt_chars=int(tr.get("prompt_chars") or len(obj_text)),
                    xmas_candidate_metrics=cm if isinstance(cm, dict) else {},
                    outcome_ok=outcome_ok,
                    wall_s=float(wall) if wall is not None else None,
                    escalated_in_log=bool(rec.get("esc")),
                    qv_reward=rec.get("qv"),
                )
            )

    arrivals.sort(key=lambda a: (a.t_arr, a.task_id))
    return arrivals, provenance


def summarize_arrival_burstiness(
    arrivals: Sequence[RawProgressArrival],
    window_s: float = DEFAULT_WINDOW_SECONDS,
) -> dict[str, Any]:
    if not arrivals:
        return {"n_arrivals": 0}
    t0 = arrivals[0].t_arr
    t1 = arrivals[-1].t_arr
    bins = Counter(int((a.t_arr - t0) // window_s) for a in arrivals)
    counts = sorted(bins.values())
    mean_c = sum(counts) / len(counts)
    var_c = sum((c - mean_c) ** 2 for c in counts) / len(counts)
    iats = [arrivals[i + 1].t_arr - arrivals[i].t_arr for i in range(len(arrivals) - 1)]
    return {
        "n_arrivals": len(arrivals),
        "span_hours": round((t1 - t0) / 3600.0, 3),
        "active_5min_windows": len(counts),
        "arrivals_per_5min_mean": round(mean_c, 2),
        "arrivals_per_5min_p50": counts[len(counts) // 2],
        "arrivals_per_5min_p95": counts[int(0.95 * (len(counts) - 1))],
        "arrivals_per_5min_max": counts[-1],
        "burst_peak_to_mean_ratio": round(counts[-1] / mean_c, 3) if mean_c > 0 else 0.0,
        "fano_factor_var_over_mean": round(var_c / mean_c, 3) if mean_c > 0 else 0.0,
        "sub_1s_inter_arrivals": sum(1 for x in iats if x < 1.0),
        "sub_5s_inter_arrivals": sum(1 for x in iats if x < 5.0),
        "t_start_utc": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "t_end_utc": datetime.fromtimestamp(t1, tz=timezone.utc).isoformat(),
    }


@dataclass(frozen=True)
class PairedTaskRecord:
    """One real 4-arm graded task from benchmarks/results/eval/3way_*.jsonl."""

    question_id: str
    suite: str
    prompt_chars: int
    source_file: str
    arms: Mapping[str, ArmRealization]


def load_threeway_tasks(
    eval_dir: Path,
    filenames: Sequence[str],
    *,
    exclude_qids: set[str] | None = None,
) -> tuple[list[PairedTaskRecord], list[dict[str, Any]]]:
    """Load unique 4-arm paired real task records from retained 3way JSONL files."""
    seen: set[str] = set(exclude_qids or ())
    records: list[PairedTaskRecord] = []
    provenance: list[dict[str, Any]] = []

    for fn in filenames:
        path = eval_dir / fn
        if not path.exists():
            raise FileNotFoundError(f"Missing retained 3way eval file: {path}")
        provenance.append(file_provenance(path))
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = str(row.get("question_id") or "")
                if not qid or qid in seen:
                    continue
                rr = row.get("role_results") or {}
                if not all(rk in rr for rk in THREEWAY_ROLES):
                    continue
                seen.add(qid)
                arms: dict[str, ArmRealization] = {}
                for rk in THREEWAY_ROLES:
                    res = rr[rk]
                    err = res.get("error")
                    toks = int(res.get("tokens_generated") or 0)
                    el = max(0.25, float(res.get("elapsed_seconds") or 0.5))
                    # Strictly observable execution escalation trigger (no oracle peeking):
                    # explicit runtime error or degenerate <=2-token output on frontdoor arms.
                    trig_esc = bool(err) or (rk.startswith("frontdoor:") and toks <= 2)
                    arms[rk] = ArmRealization(
                        role=rk,
                        passed=bool(res.get("passed")) and not bool(err),
                        service_s=el,
                        tokens_generated=toks,
                        error=str(err) if err else None,
                        triggers_escalation=trig_esc,
                    )
                records.append(
                    PairedTaskRecord(
                        question_id=qid,
                        suite=str(row.get("suite") or "unknown"),
                        prompt_chars=len(str(row.get("prompt") or "")),
                        source_file=fn,
                        arms=arms,
                    )
                )

    records.sort(key=lambda r: r.question_id)
    return records, provenance


# ── Shared causal demand predictor (fit strictly on earlier calibration split) ──


class ThreeWayDemandPredictor:
    """Empirical-Bayes causal demand & cost predictor fit strictly on calibration tasks.

    Predicts per-arm (pass probability, service duration, cost, escalation probability)
    using ONLY observable arrival features (`suite`, `prompt_chars` bucket).
    """

    def __init__(
        self,
        cal_tasks: Sequence[PairedTaskRecord],
        role_pool: Mapping[str, str] = THREEWAY_ROLE_POOL,
        esc_next: Mapping[str, str | None] = THREEWAY_ESCALATION_NEXT,
        prior_strength: float = 5.0,
    ) -> None:
        self.role_pool = dict(role_pool)
        self.esc_next = dict(esc_next)
        self.roles = tuple(role_pool.keys())
        self.prior_strength = prior_strength

        # Global calibration stats per role
        self._g_pass: dict[str, float] = {}
        self._g_dur: dict[str, float] = {}
        self._g_std: dict[str, float] = {}
        self._g_esc: dict[str, float] = {}

        for rk in self.roles:
            ps = [1.0 if t.arms[rk].passed else 0.0 for t in cal_tasks]
            ds = [t.arms[rk].service_s for t in cal_tasks]
            es = [1.0 if t.arms[rk].triggers_escalation else 0.0 for t in cal_tasks]
            self._g_pass[rk] = sum(ps) / max(len(ps), 1)
            self._g_dur[rk] = sum(ds) / max(len(ds), 1)
            self._g_std[rk] = statistics.pstdev(ds) if len(ds) > 1 else 0.5 * self._g_dur[rk]
            self._g_esc[rk] = sum(es) / max(len(es), 1)

        # Per-(suite, role) stats
        by_suite: dict[str, list[PairedTaskRecord]] = defaultdict(list)
        by_suite_len: dict[tuple[str, str], list[PairedTaskRecord]] = defaultdict(list)
        for t in cal_tasks:
            by_suite[t.suite].append(t)
            by_suite_len[(t.suite, self._len_bucket(t.prompt_chars))].append(t)

        self._s_pass: dict[tuple[str, str], float] = {}
        self._s_dur: dict[tuple[str, str], float] = {}
        self._s_std: dict[tuple[str, str], float] = {}
        self._s_esc: dict[tuple[str, str], float] = {}
        self._suite_best_role: dict[str, str] = {}

        for suite, items in by_suite.items():
            n = len(items)
            for rk in self.roles:
                sp = sum(1.0 if x.arms[rk].passed else 0.0 for x in items)
                sd = [x.arms[rk].service_s for x in items]
                se = sum(1.0 if x.arms[rk].triggers_escalation else 0.0 for x in items)
                alpha = self.prior_strength
                self._s_pass[(suite, rk)] = (sp + alpha * self._g_pass[rk]) / (n + alpha)
                self._s_dur[(suite, rk)] = (sum(sd) + alpha * self._g_dur[rk]) / (n + alpha)
                raw_std = statistics.pstdev(sd) if len(sd) > 1 else self._g_std[rk]
                self._s_std[(suite, rk)] = (n * raw_std + alpha * self._g_std[rk]) / (n + alpha)
                self._s_esc[(suite, rk)] = (se + alpha * self._g_esc[rk]) / (n + alpha)
            self._suite_best_role[suite] = max(
                self.roles,
                key=lambda rk: (self._s_pass[(suite, rk)], -self._s_dur[(suite, rk)]),
            )

        # Prompt-length sub-bucket adjustment (shrunk strongly toward suite mean)
        self._sl_pass: dict[tuple[str, str, str], float] = {}
        self._sl_dur: dict[tuple[str, str, str], float] = {}
        for (suite, lb), items in by_suite_len.items():
            n = len(items)
            beta = 8.0
            for rk in self.roles:
                sp = sum(1.0 if x.arms[rk].passed else 0.0 for x in items)
                sd = sum(x.arms[rk].service_s for x in items)
                self._sl_pass[(suite, lb, rk)] = (sp + beta * self._s_pass[(suite, rk)]) / (
                    n + beta
                )
                self._sl_dur[(suite, lb, rk)] = (sd + beta * self._s_dur[(suite, rk)]) / (n + beta)

        self.global_best_role = max(
            self.roles, key=lambda rk: (self._g_pass[rk], -self._g_dur[rk])
        )

    @staticmethod
    def _len_bucket(prompt_chars: int) -> str:
        if prompt_chars < 140:
            return "short"
        if prompt_chars < 200:
            return "medium"
        return "long"

    def predict(self, suite: str, prompt_chars: int) -> dict[str, ArmEstimate]:
        lb = self._len_bucket(prompt_chars)
        out: dict[str, ArmEstimate] = {}
        # First pass: base estimates
        base_dur: dict[str, float] = {}
        base_std: dict[str, float] = {}
        base_pass: dict[str, float] = {}
        base_esc: dict[str, float] = {}
        for rk in self.roles:
            p = self._sl_pass.get(
                (suite, lb, rk), self._s_pass.get((suite, rk), self._g_pass[rk])
            )
            d = self._sl_dur.get((suite, lb, rk), self._s_dur.get((suite, rk), self._g_dur[rk]))
            std = self._s_std.get((suite, rk), self._g_std[rk])
            esc = self._s_esc.get((suite, rk), self._g_esc[rk])
            base_pass[rk] = p
            base_dur[rk] = max(0.5, d)
            base_std[rk] = max(0.5, std)
            base_esc[rk] = esc

        for rk in self.roles:
            pool = self.role_pool[rk]
            w = POOL_WEIGHTS[pool]
            d = base_dur[rk]
            std = base_std[rk]
            esc_p = base_esc[rk]
            nxt = self.esc_next.get(rk)
            esc_cost = 0.0
            esc_dur = 0.0
            if nxt is not None and esc_p > 0.0:
                nxt_w = POOL_WEIGHTS[self.role_pool[nxt]]
                esc_dur = esc_p * base_dur[nxt]
                esc_cost = esc_p * nxt_w * base_dur[nxt]
            out[rk] = ArmEstimate(
                role=rk,
                pool=pool,
                cost_weight=w,
                pred_pass_prob=min(0.995, max(0.005, base_pass[rk])),
                pred_duration_s=d + esc_dur,
                pred_duration_std_s=std,
                pred_cost=w * d + esc_cost,
                pred_cost_std=w * std,
                pred_escalation_prob=esc_p,
            )
        return out

    def incumbent_role_for(self, suite: str) -> str:
        """Uncoordinated quality-first incumbent policy fit strictly on calibration."""
        return self._suite_best_role.get(suite, self.global_best_role)


def build_paired_arrival_stream(
    raw_arrivals: Sequence[RawProgressArrival],
    task_pool: Sequence[PairedTaskRecord],
    predictor: ThreeWayDemandPredictor,
    *,
    pair_seed: str = "rtg09-v1",
) -> list[ArrivalEvent]:
    """Deterministically bind real ordered burst timestamps to real held-out 4-arm tasks.

    Strictly zero future leakage: each arrival i maps independently via
    SHA-256(pair_seed : task_id : t_arr_us) into the matching domain bucket of
    `task_pool`, never inspecting any other arrival j != i.
    """
    by_domain: dict[str, list[PairedTaskRecord]] = defaultdict(list)
    suite_to_domain: dict[str, str] = {}
    for dom, suites in DOMAIN_TO_SUITES.items():
        for s in suites:
            suite_to_domain[s] = dom
    for rec in task_pool:
        dom = suite_to_domain.get(rec.suite, "knowledge")
        by_domain[dom].append(rec)

    events: list[ArrivalEvent] = []
    for idx, arr in enumerate(raw_arrivals):
        bucket = by_domain.get(arr.domain) or list(task_pool)
        t_us = int(round(arr.t_arr * 1_000_000))
        pick = _stable_hash_int(f"{pair_seed}:{arr.task_id}:{t_us}") % len(bucket)
        task = bucket[pick]
        estimates = predictor.predict(task.suite, task.prompt_chars)
        inc_role = predictor.incumbent_role_for(task.suite)
        events.append(
            ArrivalEvent(
                seq_idx=idx,
                task_id=arr.task_id,
                t_arr=arr.t_arr,
                suite=task.suite,
                domain=arr.domain,
                incumbent_role=inc_role,
                prompt_chars=task.prompt_chars,
                estimates=estimates,
                realizations=task.arms,
            )
        )
    return events


# ── Native progress-log stream builder (Regime 2: verbatim progress trace) ─


def build_native_progress_stream(
    cal_arrivals: Sequence[RawProgressArrival],
    eval_arrivals: Sequence[RawProgressArrival],
) -> list[ArrivalEvent]:
    """Build native progress-log replay stream using calibration-split counterfactuals.

    Caveat (explicitly recorded in receipt): single-arm logs observe ONLY the
    executed incumbent role per request; counterfactual non-incumbent duration and
    success probability are derived strictly from the earlier calibration split
    (2026-08-03..2026-08-08) plus arrival-time `xmas.candidate_metrics`.
    """
    roles = NATIVE_ROLES
    # Fit calibration-split per-role and per-(cell, role) duration & success rate
    role_durs: dict[str, list[float]] = defaultdict(list)
    role_ok: dict[str, list[float]] = defaultdict(list)
    cell_role_durs: dict[tuple[str, str], list[float]] = defaultdict(list)
    cell_role_ok: dict[tuple[str, str], list[float]] = defaultdict(list)

    for a in cal_arrivals:
        if a.incumbent_role not in roles or a.wall_s is None:
            continue
        w = max(0.5, min(600.0, a.wall_s))
        role_durs[a.incumbent_role].append(w)
        # Prefer post-fix qv_reward > 0 when present; otherwise completion ok
        ok = (a.qv_reward > 0.0) if a.qv_reward is not None else bool(a.outcome_ok)
        role_ok[a.incumbent_role].append(1.0 if ok else 0.0)
        cell_role_durs[(a.cell, a.incumbent_role)].append(w)
        cell_role_ok[(a.cell, a.incumbent_role)].append(1.0 if ok else 0.0)

    g_dur = {
        r: (sum(role_durs[r]) / len(role_durs[r]) if role_durs[r] else 20.0) for r in roles
    }
    g_std = {
        r: (statistics.pstdev(role_durs[r]) if len(role_durs[r]) > 1 else 0.5 * g_dur[r])
        for r in roles
    }
    g_ok = {r: (sum(role_ok[r]) / len(role_ok[r]) if role_ok[r] else 0.75) for r in roles}

    events: list[ArrivalEvent] = []
    for idx, a in enumerate(eval_arrivals):
        inc = a.incumbent_role if a.incumbent_role in roles else "frontdoor"
        estimates: dict[str, ArmEstimate] = {}
        realizations: dict[str, ArmRealization] = {}
        for r in roles:
            pool = NATIVE_ROLE_POOL[r]
            w_pool = POOL_WEIGHTS[pool]
            # Combine calibration empirical cell/role rate with causal xmas table
            cr_d = cell_role_durs.get((a.cell, r), [])
            cr_o = cell_role_ok.get((a.cell, r), [])
            alpha = 5.0
            d_est = (sum(cr_d) + alpha * g_dur[r]) / (len(cr_d) + alpha)
            p_cal = (sum(cr_o) + alpha * g_ok[r]) / (len(cr_o) + alpha)
            cm_r = a.xmas_candidate_metrics.get(r)
            if isinstance(cm_r, Mapping) and cm_r.get("accuracy") is not None:
                # Blend 50/50 with measured xmas cell accuracy (available causally at arrival)
                p_est = 0.5 * p_cal + 0.5 * float(cm_r["accuracy"])
            else:
                p_est = p_cal
            # Difficulty adjustment (harder tasks need stronger roles)
            if r == "worker_general" and a.difficulty > 0.4:
                p_est *= max(0.35, 1.0 - 0.6 * (a.difficulty - 0.4))
            p_est = min(0.99, max(0.05, p_est))
            std_est = max(1.0, g_std[r])
            estimates[r] = ArmEstimate(
                role=r,
                pool=pool,
                cost_weight=w_pool,
                pred_pass_prob=p_est,
                pred_duration_s=max(0.5, d_est),
                pred_duration_std_s=std_est,
                pred_cost=w_pool * max(0.5, d_est),
                pred_cost_std=w_pool * std_est,
                pred_escalation_prob=0.05 if r in ("worker_general", "frontdoor") else 0.01,
            )

            # Realization: verbatim observed data for incumbent role; deterministic
            # Bernoulli/duration draw seeded strictly by (task_id, role) from cal priors
            # for unexecuted counterfactual roles.
            if r == inc and a.wall_s is not None:
                obs_ok = (a.qv_reward > 0.0) if a.qv_reward is not None else bool(a.outcome_ok)
                realizations[r] = ArmRealization(
                    role=r,
                    passed=obs_ok,
                    service_s=max(0.25, min(600.0, a.wall_s)),
                    triggers_escalation=a.escalated_in_log,
                )
            else:
                u = (_stable_hash_int(f"native-cf:{a.task_id}:{r}") % 10000) / 10000.0
                # Scale duration by request's observed relative length ratio when available
                scale = 1.0
                if a.wall_s is not None and g_dur.get(inc, 0.0) > 0:
                    scale = min(3.0, max(0.35, a.wall_s / g_dur[inc]))
                realizations[r] = ArmRealization(
                    role=r,
                    passed=(u < p_est),
                    service_s=max(0.5, min(600.0, d_est * scale)),
                    triggers_escalation=(u > 0.96 and r in ("worker_general", "frontdoor")),
                )

        events.append(
            ArrivalEvent(
                seq_idx=idx,
                task_id=a.task_id,
                t_arr=a.t_arr,
                suite=a.cell,
                domain=a.domain,
                incumbent_role=inc,
                prompt_chars=a.prompt_chars,
                estimates=estimates,
                realizations=realizations,
            )
        )
    return events


# ── Causal Concave Cost-Benefit Curve (CoordRoute W=128 empirical solver) ──


def _upper_concave_segments(
    estimates: Mapping[str, ArmEstimate],
    cost_multipliers: Mapping[str, float] | None = None,
) -> list[tuple[float, float, float]]:
    """Compute Pareto-optimal concave upgrade segments `(slope, delta_c, delta_q)` from (0,0)."""
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for rk, est in estimates.items():
        mult = cost_multipliers.get(rk, 1.0) if cost_multipliers else 1.0
        c = max(1e-6, est.pred_cost * mult)
        q = max(0.0, est.pred_pass_prob)
        pts.append((c, q))
    pts.sort(key=lambda p: (p[0], -p[1]))

    # Keep strictly increasing quality frontier
    monotone: list[tuple[float, float]] = []
    best_q = -1.0
    for c, q in pts:
        if q > best_q + 1e-12:
            monotone.append((c, q))
            best_q = q

    # Upper convex hull so slopes are strictly decreasing
    hull: list[tuple[float, float]] = []
    for pt in monotone:
        while len(hull) >= 2:
            c0, q0 = hull[-2]
            c1, q1 = hull[-1]
            c2, q2 = pt
            # Pop middle point if slope(0->1) <= slope(1->2)
            if (q1 - q0) * (c2 - c1) <= (q2 - q1) * (c1 - c0) + 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)

    segs: list[tuple[float, float, float]] = []
    for i in range(len(hull) - 1):
        dc = hull[i + 1][0] - hull[i][0]
        dq = hull[i + 1][1] - hull[i][1]
        if dc > 1e-9 and dq > 1e-9:
            segs.append((dq / dc, dc, dq))
    return segs


class EmpiricalValueCurve:
    """Piecewise-linear concave value-of-budget curve V(b) over W recent causal requests."""

    def __init__(self, max_history: int = 128) -> None:
        self.max_history = max_history
        self._history: deque[list[tuple[float, float, float]]] = deque(maxlen=max_history)
        self._dirty = True
        self._cum_c: list[float] = [0.0]
        self._cum_q: list[float] = [0.0]
        self._slopes: list[float] = []

    def add_request(
        self,
        estimates: Mapping[str, ArmEstimate],
        cost_multipliers: Mapping[str, float] | None = None,
    ) -> None:
        self._history.append(_upper_concave_segments(estimates, cost_multipliers))
        self._dirty = True

    def _rebuild(self) -> None:
        n = len(self._history)
        if n == 0:
            self._cum_c = [0.0]
            self._cum_q = [0.0]
            self._slopes = []
            self._dirty = False
            return
        all_segs: list[tuple[float, float, float]] = []
        for segs in self._history:
            all_segs.extend(segs)
        all_segs.sort(key=lambda s: s[0], reverse=True)
        inv_n = 1.0 / n
        cum_c = [0.0]
        cum_q = [0.0]
        slopes: list[float] = []
        cc = 0.0
        cq = 0.0
        for slope, dc, dq in all_segs:
            cc += dc * inv_n
            cq += dq * inv_n
            cum_c.append(cc)
            cum_q.append(cq)
            slopes.append(slope)
        self._cum_c = cum_c
        self._cum_q = cum_q
        self._slopes = slopes
        self._dirty = False

    def value(self, avg_budget_per_req: float) -> float:
        """Expected per-request utility V(b) achievable at average budget `b`."""
        if avg_budget_per_req <= 0.0:
            return 0.0
        if self._dirty:
            self._rebuild()
        if len(self._cum_c) <= 1:
            return 0.0
        if avg_budget_per_req >= self._cum_c[-1]:
            return self._cum_q[-1]
        idx = bisect.bisect_right(self._cum_c, avg_budget_per_req) - 1
        idx = max(0, min(idx, len(self._slopes) - 1))
        rem_b = avg_budget_per_req - self._cum_c[idx]
        return self._cum_q[idx] + rem_b * self._slopes[idx]


# ── Allocator Policies (ALL strictly causal, shared demand scores) ─────────


class BaseAllocator:
    name: str = "base"

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        raise NotImplementedError

    def _slo_feasible(
        self,
        est: ArmEstimate,
        obs: CausalObservation,
        dur_mult: float = 1.0,
    ) -> bool:
        wait = obs.pool.est_queue_wait_s(est.pool)
        dur = est.pred_duration_s * dur_mult
        if est.pool == "gpu_mi210":
            dur *= obs.pool.est_gpu_contention_factor()
        return (wait + dur) <= obs.slo_seconds


class IncumbentAllocator(BaseAllocator):
    """Uncoordinated incumbent router: picks incumbent role whenever any window budget remains."""

    name = "incumbent"

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        # Uncoordinated incumbent only stops once causal window budget is depleted.
        if obs.causal_available_budget <= 1e-9:
            return DROP_ACTION
        role = req.incumbent_role
        if role not in req.estimates:
            role = sorted(req.estimates.keys())[0]
        return role


class CheapestFixedAllocator(BaseAllocator):
    """Fixed low-cost reference anchor: always routes to lowest-cost SLO-feasible arm."""

    name = "incumbent_cheapest"

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        avail = obs.causal_available_budget
        candidates = [
            est
            for est in req.estimates.values()
            if est.pred_cost <= avail and self._slo_feasible(est, obs)
        ]
        if not candidates:
            return DROP_ACTION
        best = min(candidates, key=lambda e: (e.pred_cost, -e.pred_pass_prob, e.role))
        return best.role


class PercentilePacingAllocator(BaseAllocator):
    """Strictly causal percentile pacing over the exact same shared demand scores.

    Maintains a causal sliding window of the last 128 past arrivals' best value densities
    (q / c) and a causal EWMA of observed per-window demand (initialized strictly from the
    calibration split). Sets marginal price lambda to the empirical percentile driven by
    budget spend vs elapsed window fraction, choosing argmax_m (q_m - lambda * c_m) > 0
    among budget- and SLO-feasible arms.
    """

    name = "percentile_pacing"

    def __init__(
        self,
        cal_estimates: Sequence[Mapping[str, ArmEstimate]],
        cal_mean_window_demand: float,
        window_budget: float,
        *,
        history_size: int = 128,
        kp: float = 0.85,
    ) -> None:
        self._kp = kp
        self._densities: deque[float] = deque(maxlen=history_size)
        for ests in cal_estimates[-history_size:]:
            self._densities.append(self._best_density(ests))
        self._ewma_window_demand = max(1e-6, cal_mean_window_demand)
        self._window_budget = max(1e-6, window_budget)
        self._cur_window: int | None = None
        self._cur_window_demand = 0.0

    @staticmethod
    def _best_density(ests: Mapping[str, ArmEstimate]) -> float:
        return max(
            (e.pred_pass_prob / max(e.pred_cost, 1e-6) for e in ests.values()),
            default=0.0,
        )

    def _update_window_demand_tracker(self, window_id: int) -> None:
        if self._cur_window is None:
            self._cur_window = window_id
            self._cur_window_demand = 0.0
        elif window_id != self._cur_window:
            self._ewma_window_demand = (
                0.70 * self._ewma_window_demand + 0.30 * max(1.0, self._cur_window_demand)
            )
            self._cur_window = window_id
            self._cur_window_demand = 0.0

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        self._update_window_demand_tracker(obs.window_id)
        avail = obs.causal_available_budget
        tau = min(
            1.0, max(0.0, (obs.now - obs.window_start) / max(obs.window_end - obs.window_start, 1e-6))
        )
        spent_frac = 1.0 - (avail / max(obs.window_budget, 1e-6))
        base_pct = min(0.92, max(0.0, 1.0 - (obs.window_budget / max(self._ewma_window_demand, 1e-6))))
        pct = min(0.99, max(0.0, base_pct + self._kp * (spent_frac - tau)))
        lam = quantile(list(self._densities), pct) if self._densities else 0.0

        best_role = DROP_ACTION
        best_val = 0.0  # DROP gives 0
        for rk in sorted(req.estimates.keys()):
            est = req.estimates[rk]
            if est.pred_cost > avail:
                continue
            if not self._slo_feasible(est, obs):
                continue
            val = est.pred_pass_prob - lam * est.pred_cost
            if val > best_val + 1e-12:
                best_val = val
                best_role = rk

        # Causal update strictly AFTER decision
        self._densities.append(self._best_density(req.estimates))
        inc_est = req.estimates.get(req.incumbent_role)
        if inc_est is not None:
            self._cur_window_demand += inc_est.pred_cost
        return best_role


class PilotKnapsackAllocator(BaseAllocator):
    """Allocator-only PILOT online multi-choice knapsack control (intake-3023 §2.2.3 & App C.2).

    Uses count-based bins within each window (using causal EMA forecast arrival count;
    unused bin budget carries forward within the window, non-rollover across windows),
    exponentially increasing value/cost gate psi(u) = L * (U / L)^u, and Appendix C.2
    free-budget-per-remaining-query fallback when no arm clears the threshold.
    """

    name = "pilot_knapsack"

    def __init__(
        self,
        cal_estimates: Sequence[Mapping[str, ArmEstimate]],
        cal_mean_arrivals_per_window: float,
        *,
        n_bins: int = 5,
    ) -> None:
        dens = sorted(
            e.pred_pass_prob / max(e.pred_cost, 1e-6)
            for ests in cal_estimates
            for e in ests.values()
            if e.pred_pass_prob > 0.0
        )
        self._L = max(1e-5, quantile(dens, 0.10)) if dens else 1e-4
        self._U = max(self._L * 2.0, quantile(dens, 0.95)) if dens else 0.1
        self._n_bins = max(1, n_bins)
        self._ewma_window_n = max(1.0, cal_mean_arrivals_per_window)
        self._cur_window: int | None = None
        self._cur_window_arrivals = 0

    def _update_window_tracker(self, window_id: int) -> None:
        if self._cur_window is None:
            self._cur_window = window_id
            self._cur_window_arrivals = 0
        elif window_id != self._cur_window:
            # Causal update from completed previous window count
            self._ewma_window_n = 0.7 * self._ewma_window_n + 0.3 * max(1.0, self._cur_window_arrivals)
            self._cur_window = window_id
            self._cur_window_arrivals = 0
        self._cur_window_arrivals += 1

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        self._update_window_tracker(obs.window_id)
        avail = obs.causal_available_budget
        if avail <= 1e-9:
            return DROP_ACTION

        # Forecast total arrivals in this window (never below arrivals seen so far)
        est_total_n = max(self._ewma_window_n, float(self._cur_window_arrivals))
        bin_size = max(1.0, est_total_n / self._n_bins)
        bin_idx = min(self._n_bins - 1, int((self._cur_window_arrivals - 1) // bin_size))
        # Cumulative budget released through current bin (unused earlier bin budget carries forward)
        released_budget = obs.window_budget * ((bin_idx + 1) / self._n_bins)
        spent = obs.window_budget - avail
        bin_avail = max(0.0, released_budget - spent)

        spent_frac = min(1.0, max(0.0, spent / max(obs.window_budget, 1e-6)))
        psi = self._L * ((self._U / self._L) ** spent_frac)

        feasible: list[ArmEstimate] = [
            est
            for est in req.estimates.values()
            if est.pred_cost <= min(avail, bin_avail) and self._slo_feasible(est, obs)
        ]

        # Primary PILOT rule: highest-scoring admissible arm clearing value/cost >= psi
        clearing = [
            e for e in feasible if (e.pred_pass_prob / max(e.pred_cost, 1e-6)) >= psi
        ]
        if clearing:
            chosen = max(clearing, key=lambda e: (e.pred_pass_prob, -e.pred_cost, e.role))
            return chosen.role

        # Appendix C.2 fallback: free budget per remaining forecast query
        rem_q = max(1.0, est_total_n - self._cur_window_arrivals + 1.0)
        free_per_q = avail / rem_q
        fallback = [
            est
            for est in req.estimates.values()
            if est.pred_cost <= min(avail, free_per_q) and self._slo_feasible(est, obs)
        ]
        if fallback:
            chosen = max(fallback, key=lambda e: (e.pred_pass_prob, -e.pred_cost, e.role))
            return chosen.role

        return DROP_ACTION


class LookaheadBudgetAllocator(BaseAllocator):
    """Demand-ranked lookahead allocator with causal burst forecaster & online budget correction.

    Adapts CoordRoute (intake-3016) to EPYC's heterogeneous CPU half-NUMA / full-96T /
    MI210 GPU pools:
      1. Builds an empirical concave cost-benefit curve V(b) from the last 128 past
         causal requests (seeded strictly from calibration split).
      2. Forecasts remaining arrivals N_rem(t) in the current 5-min window strictly
         from past arrival timestamps (short 60s burst detector + completed-window EWMA).
      3. Evaluates each feasible action a in {DROP} U M by SLO-weighted expected utility
         plus finite-horizon opportunity value N_rem * V((B_avail - c_a) / N_rem)
         minus physical full-CPU lock contention penalty during active bursts.
      4. With `online_correction=True`: tracks causal ratio-of-means realized/estimated
         cost (never discounting below 0.95x) and AIMD truncation-feedback safety cushion
         strictly from completed past dispatches (t_real_end <= now) to prevent
         mid-execution budget breaches and heavy-tail truncations.
    """

    def __init__(
        self,
        cal_estimates: Sequence[Mapping[str, ArmEstimate]],
        cal_mean_rate_per_s: float,
        *,
        online_correction: bool = True,
        history_size: int = 128,
        burst_window_s: float = 60.0,
        risk_kappa: float = 0.90,
        full_lock_penalty: float = 0.04,
    ) -> None:
        self.online_correction = online_correction
        self.name = "lookahead_corrected" if online_correction else "lookahead_no_correction"
        self._burst_window_s = burst_window_s
        self._risk_kappa = risk_kappa
        self._full_lock_penalty = full_lock_penalty

        # Causal ratio-of-means trackers (EWMA of realized and estimated sums separately,
        # avoiding small-denominator bias from short queries).
        self._ewma_real_cost: dict[str, float] = {}
        self._ewma_est_cost: dict[str, float] = {}
        self._ewma_real_dur: dict[str, float] = {}
        self._ewma_est_dur: dict[str, float] = {}
        self._overrun_var: dict[str, float] = defaultdict(lambda: 0.0)
        self._aimd_cushion_mult: float = 1.0

        # Causal empirical value curve V(b) over last 128 requests
        self._curve = EmpiricalValueCurve(max_history=history_size)
        for ests in cal_estimates[-history_size:]:
            self._curve.add_request(ests)

        # Causal arrival-rate forecaster (ONLY past timestamps t < now)
        self._ewma_rate = max(1e-4, cal_mean_rate_per_s)
        self._recent_arrivals: deque[float] = deque()
        self._cur_window: int | None = None
        self._cur_window_start: float = 0.0
        self._cur_window_count: int = 0
        self._window_len_s: float = DEFAULT_WINDOW_SECONDS

    def _role_cost_mult(self, role: str) -> float:
        if not self.online_correction:
            return 1.0
        ec = self._ewma_est_cost.get(role, 0.0)
        if ec <= 1e-6:
            return 1.0
        ratio = self._ewma_real_cost[role] / ec
        # Protect against systematic under-estimation; never recklessly discount below 0.95x
        return min(2.0, max(0.95, ratio))

    def _role_dur_mult(self, role: str) -> float:
        if not self.online_correction:
            return 1.0
        ed = self._ewma_est_dur.get(role, 0.0)
        if ed <= 1e-6:
            return 1.0
        ratio = self._ewma_real_dur[role] / ed
        return min(2.0, max(0.95, ratio))

    def _ingest_completed_feedback(self, obs: CausalObservation) -> None:
        if not self.online_correction:
            return
        alpha = 0.10
        for fb in obs.completed_since_last:
            r = fb.role
            if r not in self._ewma_est_cost:
                self._ewma_est_cost[r] = max(1.0, fb.est_cost)
                self._ewma_real_cost[r] = max(1.0, fb.realized_cost)
                self._ewma_est_dur[r] = max(1.0, fb.est_duration_s)
                self._ewma_real_dur[r] = max(1.0, fb.realized_duration_s)
            else:
                self._ewma_est_cost[r] = (1.0 - alpha) * self._ewma_est_cost[r] + alpha * fb.est_cost
                self._ewma_real_cost[r] = (
                    (1.0 - alpha) * self._ewma_real_cost[r] + alpha * fb.realized_cost
                )
                self._ewma_est_dur[r] = (
                    (1.0 - alpha) * self._ewma_est_dur[r] + alpha * fb.est_duration_s
                )
                self._ewma_real_dur[r] = (
                    (1.0 - alpha) * self._ewma_real_dur[r] + alpha * fb.realized_duration_s
                )
            corr = fb.est_cost * self._role_cost_mult(r)
            pos_err = max(0.0, fb.realized_cost - corr)
            self._overrun_var[r] = (1.0 - alpha) * self._overrun_var[r] + alpha * (pos_err * pos_err)
            # AIMD truncation feedback: tighten cushion when a truncation occurs, relax slowly when clean
            if fb.truncated:
                self._aimd_cushion_mult = min(2.5, self._aimd_cushion_mult * 1.18)
            else:
                self._aimd_cushion_mult = max(0.75, self._aimd_cushion_mult - 0.008)

    def _forecast_remaining_arrivals(self, obs: CausalObservation) -> tuple[float, float]:
        """Return (forecast_remaining_arrivals_in_window, effective_rate_per_s), strictly causal."""
        now = obs.now
        w_len = max(1.0, obs.window_end - obs.window_start)
        self._window_len_s = w_len

        if self._cur_window is None:
            self._cur_window = obs.window_id
            self._cur_window_start = obs.window_start
            self._cur_window_count = 0
        elif obs.window_id != self._cur_window:
            prev_rate = self._cur_window_count / w_len
            self._ewma_rate = 0.75 * self._ewma_rate + 0.25 * max(1e-4, prev_rate)
            self._cur_window = obs.window_id
            self._cur_window_start = obs.window_start
            self._cur_window_count = 0

        cutoff = now - self._burst_window_s
        while self._recent_arrivals and self._recent_arrivals[0] < cutoff:
            self._recent_arrivals.popleft()

        if len(self._recent_arrivals) >= 2:
            span = max(5.0, min(self._burst_window_s, now - self._recent_arrivals[0]))
            short_rate = len(self._recent_arrivals) / span
        else:
            short_rate = self._ewma_rate

        if short_rate > self._ewma_rate:
            eff_rate = 0.70 * short_rate + 0.30 * self._ewma_rate
        else:
            eff_rate = 0.40 * short_rate + 0.60 * self._ewma_rate

        rem_s = max(0.0, obs.window_end - now)
        return max(0.0, eff_rate * rem_s), eff_rate

    def _corrected_available_budget(self, obs: CausalObservation) -> tuple[float, float]:
        """Compute corrected available budget and in-flight overrun variance."""
        if not self.online_correction:
            return obs.causal_available_budget, 0.0

        inflight_cost = 0.0
        inflight_var = 0.0
        for item in obs.inflight_window:
            rho = self._role_cost_mult(item.role)
            dur_rho = self._role_dur_mult(item.role)
            accrued = item.cost_weight * item.elapsed_so_far_s
            rem_corr = item.cost_weight * max(1.0, item.est_remaining_s * dur_rho)
            inflight_cost += max(item.est_cost * rho, accrued + rem_corr)
            var_r = self._overrun_var[item.role]
            if var_r <= 0.0:
                var_r = (0.40 * item.est_cost_std) ** 2
            inflight_var += var_r

        avail = max(0.0, obs.window_budget - obs.realized_spend_window - inflight_cost)
        return avail, inflight_var

    @staticmethod
    def _on_time_probability(wait_s: float, dur_s: float, std_s: float, slo_s: float) -> float:
        """Smooth causal probability that wait + duration finishes before SLO deadline."""
        slack = slo_s - (wait_s + dur_s)
        scale = max(8.0, 0.65 * std_s)
        z = max(-12.0, min(12.0, slack / scale))
        return 1.0 / (1.0 + math.exp(-z))

    def select_action(self, req: CausalRequestView, obs: CausalObservation) -> str:
        # 1. Process strictly causal completions with t_real_end <= now
        self._ingest_completed_feedback(obs)

        # 2. Forecast remaining arrivals strictly from past timestamps
        n_rem, eff_rate = self._forecast_remaining_arrivals(obs)
        avail, inflight_var = self._corrected_available_budget(obs)

        # Baseline score of DROP: 0 immediate utility + full remaining budget saved for future
        denom = max(n_rem, 1.0)
        best_action = DROP_ACTION
        best_score = n_rem * self._curve.value(avail / denom) if n_rem > 0.0 else 0.0
        best_cost = 0.0

        for rk in sorted(req.estimates.keys()):
            est = req.estimates[rk]
            rho = self._role_cost_mult(rk)
            dur_rho = self._role_dur_mult(rk)
            corr_cost = est.pred_cost * rho
            if est.pool == "gpu_mi210":
                # Account causally for current GPU batch contention in both cost and duration
                gpu_f = obs.pool.est_gpu_contention_factor()
                corr_cost = max(corr_cost, est.pred_cost * gpu_f)
                eff_dur = est.pred_duration_s * max(dur_rho, gpu_f)
            else:
                eff_dur = est.pred_duration_s * dur_rho

            # Causal variance + AIMD safety cushion against mid-execution budget breaches
            cushion = 0.0
            if self.online_correction:
                var_c = self._overrun_var[rk]
                if var_c <= 0.0:
                    var_c = (0.40 * est.pred_cost_std) ** 2
                cushion = (
                    self._risk_kappa * self._aimd_cushion_mult * math.sqrt(max(0.0, inflight_var + var_c))
                )

            if corr_cost + cushion > avail + 1e-9:
                continue
            wait_s = obs.pool.est_queue_wait_s(est.pool)
            if (wait_s + eff_dur) > obs.slo_seconds:
                continue

            # Price SLO-tail risk under queue wait so bursts offload CPU -> free MI210 GPU
            p_on_time = self._on_time_probability(
                wait_s, eff_dur, est.pred_duration_std_s, obs.slo_seconds
            )
            eff_q = est.pred_pass_prob * p_on_time

            rem_after = max(0.0, avail - corr_cost)
            future_val = n_rem * self._curve.value(rem_after / denom) if n_rem > 0.0 else 0.0

            lock_pen = 0.0
            if est.pool == "cpu_full":
                expected_blocked = min(2.0, eff_rate * eff_dur)
                lock_pen = self._full_lock_penalty * expected_blocked * (
                    1.0 if obs.pool.cpu_halves_busy > 0 else 0.5
                )

            score = eff_q + future_val - lock_pen
            if (score > best_score + 1e-12) or (
                abs(score - best_score) <= 1e-12 and corr_cost < best_cost
            ):
                best_score = score
                best_action = rk
                best_cost = corr_cost

        # 3. Causal state updates strictly AFTER decision is finalized
        self._recent_arrivals.append(obs.now)
        self._cur_window_count += 1
        mult_map = (
            {rk: self._role_cost_mult(rk) for rk in req.estimates}
            if self.online_correction
            else None
        )
        self._curve.add_request(req.estimates, mult_map)
        return best_action


# ── Discrete-Event Occupancy & Budget Replay Simulator ─────────────────────


def simulate_replay(
    events: Sequence[ArrivalEvent],
    allocator: BaseAllocator,
    *,
    window_budget: float,
    window_s: float = DEFAULT_WINDOW_SECONDS,
    slo_s: float = DEFAULT_SLO_SECONDS,
    escalation_map: Mapping[str, str | None] = THREEWAY_ESCALATION_NEXT,
    measure_solver_time: bool = True,
    keep_per_request: bool = False,
) -> dict[str, Any]:
    """Replay ordered arrival stream with strict zero-future-leakage causal separation."""
    if not events:
        raise ValueError("Cannot replay empty arrival stream")

    t0 = events[0].t_arr
    # True physical pool free times (NEVER exposed directly to allocators)
    true_cpu_half_free = [0.0] * CPU_HALVES
    true_gpu_slot_free = [0.0] * GPU_SLOTS

    # Active in-flight dispatches (sorted/managed by true completion time)
    in_flight: list[DispatchRecord] = []
    all_records: list[DispatchRecord] = []

    # Per-window accounting
    window_realized_completed_spend: dict[int, float] = defaultdict(float)
    window_solver_spend: dict[int, float] = defaultdict(float)
    window_billed_spend: dict[int, float] = defaultdict(float)
    window_raw_uncapped_spend: dict[int, float] = defaultdict(float)
    active_windows: set[int] = set()

    admission_breaches = 0
    pending_feedback: list[CompletedFeedback] = []

    def _complete_record(rec: DispatchRecord) -> None:
        if rec.completed:
            return
        rec.completed = True
        w = rec.window_id
        window_raw_uncapped_spend[w] += rec.raw_exec_cost
        rem_phys = max(0.0, window_budget - window_billed_spend[w])
        if rec.raw_exec_cost <= rem_phys + 1e-9:
            rec.truncated = False
            rec.billed_exec_cost = rec.raw_exec_cost
            window_billed_spend[w] += rec.raw_exec_cost
        else:
            # Mid-execution window budget exhaustion -> truncated, satisfaction = 0
            rec.truncated = True
            rec.billed_exec_cost = rem_phys
            window_billed_spend[w] = window_budget

        rec.elapsed_total_s = rec.t_real_end - rec.t_arr
        rec.late = rec.elapsed_total_s > slo_s
        rec.satisfaction = (
            1.0
            if (rec.admitted and not rec.truncated and not rec.late and rec.passed_raw)
            else 0.0
        )
        window_realized_completed_spend[w] += rec.billed_exec_cost
        pending_feedback.append(
            CompletedFeedback(
                seq_idx=rec.seq_idx,
                window_id=w,
                role=rec.chosen_role,
                t_complete=rec.t_real_end,
                est_cost=rec.est_cost,
                realized_cost=rec.raw_exec_cost,
                est_duration_s=rec.est_duration_s,
                realized_duration_s=rec.service_s,
                escalated=rec.escalated,
                truncated=rec.truncated,
                late=rec.late,
                satisfaction=rec.satisfaction,
            )
        )

    def _advance_clock(now: float) -> None:
        # Complete all in-flight dispatches with t_real_end <= now in chronological order
        ready = [r for r in in_flight if r.t_real_end <= now]
        if not ready:
            return
        ready.sort(key=lambda r: (r.t_real_end, r.seq_idx))
        for rec in ready:
            _complete_record(rec)
        in_flight[:] = [r for r in in_flight if not r.completed]

    def _build_causal_pool_view(now: float) -> CausalPoolSnapshot:
        """Estimate physical FIFO pool occupancy strictly from currently running causal tasks.

        Never peeks at `t_real_start` or `t_real_end`. Tasks assigned to an idle slot at
        `now` have causal remaining time `max(1.0, est_duration_s - elapsed_so_far)`;
        tasks queued behind earlier in-flight jobs accumulate their full `est_duration_s`
        onto that slot's estimated finish time.
        """
        cpu_free = [now] * CPU_HALVES
        gpu_free = [now] * GPU_SLOTS
        cpu_full_busy = False
        cpu_halves_busy = 0
        gpu_busy = 0

        running = sorted(in_flight, key=lambda r: (r.t_decision, r.seq_idx))
        for r in running:
            elapsed = max(0.0, now - r.est_start)
            active_rem = max(1.0, r.est_duration_s - elapsed)
            if r.pool == "cpu_full":
                slot_avail = max(cpu_free[0], cpu_free[1])
                rem = active_rem if slot_avail <= now + 1e-9 else r.est_duration_s
                est_end = slot_avail + rem
                cpu_full_busy = True
                cpu_halves_busy = CPU_HALVES
                cpu_free[0] = est_end
                cpu_free[1] = est_end
            elif r.pool == "cpu_half":
                idx = 0 if cpu_free[0] <= cpu_free[1] else 1
                slot_avail = cpu_free[idx]
                rem = active_rem if slot_avail <= now + 1e-9 else r.est_duration_s
                cpu_free[idx] = slot_avail + rem
                cpu_halves_busy = min(CPU_HALVES, cpu_halves_busy + 1)
            elif r.pool == "gpu_mi210":
                idx = min(range(GPU_SLOTS), key=lambda k: gpu_free[k])
                slot_avail = gpu_free[idx]
                other_busy = sum(1 for k, ft in enumerate(gpu_free) if k != idx and ft > slot_avail)
                cont = 1.0 + GPU_BATCH_CONTENTION_SLOPE * other_busy
                rem = active_rem if slot_avail <= now + 1e-9 else (r.est_duration_s * cont)
                gpu_free[idx] = slot_avail + rem
                gpu_busy = min(GPU_SLOTS, gpu_busy + 1)

        return CausalPoolSnapshot(
            now=now,
            cpu_half_est_free=(cpu_free[0], cpu_free[1]),
            gpu_slot_est_free=tuple(gpu_free),
            cpu_full_busy=cpu_full_busy,
            cpu_halves_busy=cpu_halves_busy,
            gpu_slots_busy=gpu_busy,
        )

    def _schedule_physical(pool: str, t_ready: float, base_service_s: float) -> tuple[float, float, float]:
        """Schedule onto true physical CPU/GPU pools; returns (t_start, t_end, eff_service_s)."""
        if pool == "cpu_half":
            idx = 0 if true_cpu_half_free[0] <= true_cpu_half_free[1] else 1
            t_start = max(t_ready, true_cpu_half_free[idx])
            t_end = t_start + base_service_s
            true_cpu_half_free[idx] = t_end
            return t_start, t_end, base_service_s
        if pool == "cpu_full":
            t_start = max(t_ready, true_cpu_half_free[0], true_cpu_half_free[1])
            t_end = t_start + base_service_s
            true_cpu_half_free[0] = t_end
            true_cpu_half_free[1] = t_end
            return t_start, t_end, base_service_s
        if pool == "gpu_mi210":
            idx = min(range(GPU_SLOTS), key=lambda k: true_gpu_slot_free[k])
            t_start = max(t_ready, true_gpu_slot_free[idx])
            other_active = sum(
                1 for k, ft in enumerate(true_gpu_slot_free) if k != idx and ft > t_start
            )
            eff_s = base_service_s * (1.0 + GPU_BATCH_CONTENTION_SLOPE * other_active)
            t_end = t_start + eff_s
            true_gpu_slot_free[idx] = t_end
            return t_start, t_end, eff_s
        return t_ready, t_ready + base_service_s, base_service_s

    for ev in events:
        now = ev.t_arr
        _advance_clock(now)

        w = int((now - t0) // window_s)
        active_windows.add(w)
        w_start = t0 + w * window_s
        w_end = w_start + window_s

        causal_pool = _build_causal_pool_view(now)
        inflight_w = tuple(
            InFlightCausalView(
                seq_idx=r.seq_idx,
                window_id=r.window_id,
                role=r.chosen_role,
                pool=r.pool,
                cost_weight=r.cost_weight,
                t_decision=r.t_decision,
                est_start=r.est_start,
                est_duration_s=r.est_duration_s,
                est_cost=r.est_cost,
                est_cost_std=r.est_cost_std,
                elapsed_so_far_s=max(0.0, now - r.est_start),
                est_remaining_s=max(1.0, r.est_duration_s - max(0.0, now - r.est_start)),
            )
            for r in in_flight
            if r.window_id == w
        )

        delivered_fb = tuple(pending_feedback)
        pending_feedback.clear()

        obs = CausalObservation(
            now=now,
            window_id=w,
            window_start=w_start,
            window_end=w_end,
            window_budget=window_budget,
            realized_spend_window=window_realized_completed_spend[w] + window_solver_spend[w],
            solver_spend_window=window_solver_spend[w],
            inflight_window=inflight_w,
            completed_since_last=delivered_fb,
            pool=causal_pool,
            slo_seconds=slo_s,
        )

        req_view = CausalRequestView(
            seq_idx=ev.seq_idx,
            task_id=ev.task_id,
            t_arr=ev.t_arr,
            window_id=w,
            suite=ev.suite,
            domain=ev.domain,
            incumbent_role=ev.incumbent_role,
            prompt_chars=ev.prompt_chars,
            estimates=ev.estimates,
        )

        t_solve_0 = time.perf_counter_ns()
        action = allocator.select_action(req_view, obs)
        t_solve_1 = time.perf_counter_ns()
        solver_s = (t_solve_1 - t_solve_0) / 1e9 if measure_solver_time else 0.0
        solver_ms = solver_s * 1000.0
        solver_cost = solver_s * SOLVER_BUDGET_WEIGHT

        # Charge solver cost directly to window budget (even on DROP)
        window_solver_spend[w] += solver_cost
        window_raw_uncapped_spend[w] += solver_cost
        window_billed_spend[w] = min(window_budget, window_billed_spend[w] + solver_cost)
        t_decision = now + solver_s

        if action == DROP_ACTION or action not in ev.estimates:
            drop_reason = "budget_exhausted" if obs.causal_available_budget <= 1e-9 else "policy_drop"
            rec = DispatchRecord(
                seq_idx=ev.seq_idx,
                task_id=ev.task_id,
                window_id=w,
                suite=ev.suite,
                domain=ev.domain,
                t_arr=now,
                t_decision=t_decision,
                solver_ms=solver_ms,
                solver_cost=solver_cost,
                chosen_role=DROP_ACTION,
                final_role=DROP_ACTION,
                pool="none",
                cost_weight=0.0,
                admitted=False,
                drop_reason=drop_reason,
                est_start=t_decision,
                est_duration_s=0.0,
                est_cost=0.0,
                est_cost_std=0.0,
                t_real_start=t_decision,
                t_real_end=t_decision,
                queue_wait_s=0.0,
                service_s=0.0,
                escalated=False,
                escalation_cost=0.0,
                raw_exec_cost=0.0,
                passed_raw=False,
                completed=True,
                truncated=False,
                late=False,
                satisfaction=0.0,
                billed_exec_cost=0.0,
                elapsed_total_s=solver_s,
            )
            all_records.append(rec)
            continue

        est = ev.estimates[action]
        if est.pred_cost > obs.causal_available_budget + 1e-9:
            admission_breaches += 1

        real = ev.realizations[action]
        t_start, t_end, eff_service_s = _schedule_physical(est.pool, t_decision, real.service_s)
        queue_wait_s = t_start - t_decision
        raw_cost = est.cost_weight * eff_service_s
        final_role = action
        passed_raw = real.passed
        escalated = False
        esc_cost = 0.0
        total_service_s = eff_service_s

        # Charge escalation hop identically across all allocators when observable failure fires
        nxt = escalation_map.get(action)
        if real.triggers_escalation and nxt is not None and nxt in ev.realizations:
            if (t_end - now) < slo_s and window_billed_spend[w] < window_budget:
                esc_est = ev.estimates[nxt]
                esc_real = ev.realizations[nxt]
                e_start, e_end, e_eff_s = _schedule_physical(esc_est.pool, t_end, esc_real.service_s)
                escalated = True
                final_role = nxt
                queue_wait_s += e_start - t_end
                t_end = e_end
                total_service_s += e_eff_s
                esc_cost = esc_est.cost_weight * e_eff_s
                raw_cost += esc_cost
                passed_raw = esc_real.passed

        est_start = t_decision + causal_pool.est_queue_wait_s(est.pool)
        rec = DispatchRecord(
            seq_idx=ev.seq_idx,
            task_id=ev.task_id,
            window_id=w,
            suite=ev.suite,
            domain=ev.domain,
            t_arr=now,
            t_decision=t_decision,
            solver_ms=solver_ms,
            solver_cost=solver_cost,
            chosen_role=action,
            final_role=final_role,
            pool=est.pool,
            cost_weight=est.cost_weight,
            admitted=True,
            drop_reason=None,
            est_start=est_start,
            est_duration_s=est.pred_duration_s,
            est_cost=est.pred_cost,
            est_cost_std=est.pred_cost_std,
            t_real_start=t_start,
            t_real_end=t_end,
            queue_wait_s=queue_wait_s,
            service_s=total_service_s,
            escalated=escalated,
            escalation_cost=esc_cost,
            raw_exec_cost=raw_cost,
            passed_raw=passed_raw,
        )
        in_flight.append(rec)
        all_records.append(rec)

    # Drain all remaining in-flight completions in strict chronological completion order
    in_flight.sort(key=lambda r: (r.t_real_end, r.seq_idx))
    for rec in in_flight:
        _complete_record(rec)
    in_flight.clear()

    return _summarize_simulation(
        allocator_name=allocator.name,
        records=all_records,
        active_windows=active_windows,
        window_budget=window_budget,
        window_raw_uncapped_spend=window_raw_uncapped_spend,
        window_billed_spend=window_billed_spend,
        window_solver_spend=window_solver_spend,
        admission_breaches=admission_breaches,
        keep_per_request=keep_per_request,
    )


def _summarize_simulation(
    *,
    allocator_name: str,
    records: Sequence[DispatchRecord],
    active_windows: set[int],
    window_budget: float,
    window_raw_uncapped_spend: Mapping[int, float],
    window_billed_spend: Mapping[int, float],
    window_solver_spend: Mapping[int, float],
    admission_breaches: int,
    keep_per_request: bool,
) -> dict[str, Any]:
    n = len(records)
    admitted = [r for r in records if r.admitted]
    dropped = [r for r in records if not r.admitted]
    truncated = [r for r in admitted if r.truncated]
    late = [r for r in admitted if r.late and not r.truncated]
    escalated = [r for r in admitted if r.escalated]
    satisfied = sum(r.satisfaction for r in records)
    mean_sat = satisfied / n if n else 0.0

    # Solver overhead & net utility after solver cost
    solver_ms_list = [r.solver_ms for r in records]
    total_solver_cost = sum(window_solver_spend.values())
    total_window_budget = window_budget * max(len(active_windows), 1)
    solver_budget_frac = total_solver_cost / max(total_window_budget, 1e-9)
    net_utility_after_solver = mean_sat - solver_budget_frac

    # Budget breach accounting across active 5-min windows
    breach_windows = 0
    total_overshoot = 0.0
    max_window_overshoot_pct = 0.0
    window_sat_map: dict[int, float] = {}
    by_win: dict[int, list[DispatchRecord]] = defaultdict(list)
    for r in records:
        by_win[r.window_id].append(r)
    for w in sorted(active_windows):
        raw_s = window_raw_uncapped_spend.get(w, 0.0)
        if raw_s > window_budget + 1e-9:
            breach_windows += 1
            over = raw_s - window_budget
            total_overshoot += over
            max_window_overshoot_pct = max(max_window_overshoot_pct, over / window_budget)
        w_recs = by_win[w]
        w_sat = sum(x.satisfaction for x in w_recs) / len(w_recs) if w_recs else 0.0
        w_sol = window_solver_spend.get(w, 0.0) / max(window_budget, 1e-9)
        window_sat_map[w] = w_sat - w_sol

    total_overshoot_pct = total_overshoot / max(total_window_budget, 1e-9)
    truncation_rate = len(truncated) / n if n else 0.0
    billed_overshoot = sum(
        max(0.0, window_billed_spend.get(w, 0.0) - window_budget) for w in active_windows
    )
    budget_compliant = (
        admission_breaches == 0
        and billed_overshoot <= 1e-6
        and truncation_rate <= MAX_ALLOWED_TRUNCATION_RATE
        and total_overshoot_pct <= MAX_ALLOWED_OVERSHOOT_PCT
    )

    # Starvation metrics: consecutive drop streak, peak-burst windows, per-suite disparity
    max_drop_streak = 0
    cur_streak = 0
    for r in records:
        if not r.admitted:
            cur_streak += 1
            if cur_streak > max_drop_streak:
                max_drop_streak = cur_streak
        else:
            cur_streak = 0

    # Top-10% busiest windows (peak burst slice)
    win_sizes = sorted(((len(v), w) for w, v in by_win.items()), reverse=True)
    top_k = max(1, len(win_sizes) // 10)
    burst_wids = {w for _, w in win_sizes[:top_k]}
    burst_recs = [r for r in records if r.window_id in burst_wids]
    burst_admit_rate = (
        sum(1 for r in burst_recs if r.admitted) / len(burst_recs) if burst_recs else 0.0
    )
    burst_sat = sum(r.satisfaction for r in burst_recs) / len(burst_recs) if burst_recs else 0.0

    by_suite: dict[str, list[DispatchRecord]] = defaultdict(list)
    for r in records:
        by_suite[r.suite].append(r)
    per_suite: dict[str, dict[str, Any]] = {}
    starved_suites = 0
    for s in sorted(by_suite.keys()):
        s_recs = by_suite[s]
        adm = sum(1 for x in s_recs if x.admitted) / len(s_recs)
        sat_s = sum(x.satisfaction for x in s_recs) / len(s_recs)
        if adm < 0.10:
            starved_suites += 1
        per_suite[s] = {
            "n": len(s_recs),
            "admission_rate": round(adm, 4),
            "satisfaction": round(sat_s, 4),
        }

    # Route counts & physical pool occupancy shares
    route_counts = Counter(r.chosen_role for r in records)
    pool_machine_s: dict[str, float] = defaultdict(float)
    for r in admitted:
        pool_machine_s[r.pool] += r.billed_exec_cost

    admitted_elapsed = [r.elapsed_total_s for r in admitted]
    admitted_wait = [r.queue_wait_s for r in admitted]

    summary: dict[str, Any] = {
        "allocator": allocator_name,
        "window_budget_machine_s": round(window_budget, 3),
        "n_requests": n,
        "admitted": len(admitted),
        "dropped_misses": len(dropped),
        "truncated_requests": len(truncated),
        "late_completions": len(late),
        "escalations": len(escalated),
        "escalation_cost_machine_s": round(sum(r.escalation_cost for r in escalated), 3),
        "mean_satisfaction": round(mean_sat, 6),
        "net_utility_after_solver": round(net_utility_after_solver, 6),
        "burst_top10pct_satisfaction": round(burst_sat, 6),
        "burst_top10pct_admission_rate": round(burst_admit_rate, 4),
        "route_counts": dict(sorted(route_counts.items())),
        "elapsed_s_admitted": {
            "mean": round(sum(admitted_elapsed) / len(admitted_elapsed), 3) if admitted_elapsed else 0.0,
            "p50": round(quantile(admitted_elapsed, 0.50), 3),
            "p90": round(quantile(admitted_elapsed, 0.90), 3),
            "p99": round(quantile(admitted_elapsed, 0.99), 3),
        },
        "queue_wait_s_admitted": {
            "mean": round(sum(admitted_wait) / len(admitted_wait), 3) if admitted_wait else 0.0,
            "p50": round(quantile(admitted_wait, 0.50), 3),
            "p90": round(quantile(admitted_wait, 0.90), 3),
        },
        "solver_overhead": {
            "mean_ms": round(sum(solver_ms_list) / len(solver_ms_list), 4) if solver_ms_list else 0.0,
            "p95_ms": round(quantile(solver_ms_list, 0.95), 4),
            "max_ms": round(max(solver_ms_list), 4) if solver_ms_list else 0.0,
            "total_ms": round(sum(solver_ms_list), 3),
            "solver_budget_fraction": round(solver_budget_frac, 8),
        },
        "occupancy_billed_machine_s": {k: round(v, 3) for k, v in sorted(pool_machine_s.items())},
        "total_billed_machine_s": round(sum(window_billed_spend.values()), 3),
        "total_raw_uncapped_machine_s": round(sum(window_raw_uncapped_spend.values()), 3),
        "budget_utilization": round(
            sum(window_billed_spend.values()) / max(total_window_budget, 1e-9), 4
        ),
        "budget_breaches": {
            "admission_breaches": admission_breaches,
            "billed_hard_cap_overshoot_machine_s": round(billed_overshoot, 6),
            "truncation_rate": round(truncation_rate, 6),
            "realized_breach_windows": breach_windows,
            "active_windows": len(active_windows),
            "breach_window_rate": round(breach_windows / max(len(active_windows), 1), 4),
            "total_overshoot_machine_s": round(total_overshoot, 3),
            "total_overshoot_pct": round(total_overshoot_pct, 6),
            "max_window_overshoot_pct": round(max_window_overshoot_pct, 6),
            "budget_compliant": budget_compliant,
        },
        "starvation": {
            "drop_rate": round(len(dropped) / n, 4) if n else 0.0,
            "max_consecutive_drops": max_drop_streak,
            "burst_top10pct_drop_rate": round(1.0 - burst_admit_rate, 4),
            "starved_suites_lt10pct_admit": starved_suites,
            "n_suites": len(per_suite),
            "per_suite": per_suite,
        },
        "_window_utility_map": window_sat_map,
    }
    if keep_per_request:
        summary["per_request_routes"] = [
            {
                "i": r.seq_idx,
                "task_id": r.task_id,
                "w": r.window_id,
                "suite": r.suite,
                "route": r.chosen_role,
                "final_route": r.final_role,
                "sat": int(r.satisfaction),
                "adm": int(r.admitted),
                "trunc": int(r.truncated),
                "late": int(r.late),
                "esc": int(r.escalated),
                "wait_s": round(r.queue_wait_s, 2),
                "el_s": round(r.elapsed_total_s, 2),
                "sol_ms": round(r.solver_ms, 3),
                "cost": round(r.billed_exec_cost, 2),
            }
            for r in records
        ]
    return summary


def block_bootstrap_delta_ci(
    win_a: Mapping[int, float],
    win_b: Mapping[int, float],
    *,
    n_boot: int = 2000,
    seed: int = 20261201,
) -> dict[str, float]:
    """Paired 5-minute-window block bootstrap 95% CI for mean(win_a - win_b)."""
    keys = sorted(set(win_a.keys()) & set(win_b.keys()))
    if not keys:
        return {"mean_window_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_windows": 0}
    diffs = [win_a[k] - win_b[k] for k in keys]
    mean_d = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return {
        "mean_window_delta": round(mean_d, 6),
        "ci95_low": round(boots[int(0.025 * (n_boot - 1))], 6),
        "ci95_high": round(boots[int(0.975 * (n_boot - 1))], 6),
        "n_windows": n,
    }


def compute_calibration_window_stats(
    cal_events: Sequence[ArrivalEvent],
    window_s: float = DEFAULT_WINDOW_SECONDS,
) -> dict[str, float]:
    """Compute strictly causal calibration-split arrival & incumbent demand priors."""
    if not cal_events:
        return {"mean_window_demand": 100.0, "mean_arrivals_per_window": 10.0, "mean_rate_per_s": 0.03}
    t0 = cal_events[0].t_arr
    by_w: dict[int, list[ArrivalEvent]] = defaultdict(list)
    for ev in cal_events:
        by_w[int((ev.t_arr - t0) // window_s)].append(ev)
    win_demands: list[float] = []
    win_counts: list[int] = []
    for evs in by_w.values():
        d = sum(e.estimates[e.incumbent_role].pred_cost for e in evs if e.incumbent_role in e.estimates)
        win_demands.append(d)
        win_counts.append(len(evs))
    mean_arr = sum(win_counts) / len(win_counts)
    return {
        "mean_window_demand": sum(win_demands) / len(win_demands),
        "mean_arrivals_per_window": mean_arr,
        "mean_rate_per_s": mean_arr / window_s,
    }


def run_budget_sweep(
    *,
    cal_events: Sequence[ArrivalEvent],
    heldout_events: Sequence[ArrivalEvent],
    budget_fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
    primary_budget_fraction: float = PRIMARY_BUDGET_FRACTION,
    escalation_map: Mapping[str, str | None] = THREEWAY_ESCALATION_NEXT,
    window_s: float = DEFAULT_WINDOW_SECONDS,
    slo_s: float = DEFAULT_SLO_SECONDS,
    emit_per_request_at_primary: bool = True,
) -> dict[str, Any]:
    """Run identical multi-budget comparison of all allocators on a held-out burst stream."""
    cal_stats = compute_calibration_window_stats(cal_events, window_s=window_s)
    cal_estimates = [e.estimates for e in cal_events]

    # Reference mean active-window unconstrained incumbent demand on held-out trace
    # is used ONLY to scale the experimental budget grid labels — never fed to allocators!
    # Allocators only see the declared scalar `window_budget` and `cal_stats`.
    ho_t0 = heldout_events[0].t_arr
    ho_win_dem: dict[int, float] = defaultdict(float)
    for ev in heldout_events:
        w = int((ev.t_arr - ho_t0) // window_s)
        r = ev.realizations[ev.incumbent_role]
        w_pool = ev.estimates[ev.incumbent_role].cost_weight
        ho_win_dem[w] += w_pool * r.service_s
    ref_mean_window_demand = sum(ho_win_dem.values()) / max(len(ho_win_dem), 1)

    grid_results: list[dict[str, Any]] = []
    primary_per_request: dict[str, list[dict[str, Any]]] | None = None

    for frac in budget_fractions:
        budget = round(ref_mean_window_demand * frac, 3)
        keep_pr = emit_per_request_at_primary and abs(frac - primary_budget_fraction) < 1e-6

        allocators: list[BaseAllocator] = [
            IncumbentAllocator(),
            CheapestFixedAllocator(),
            PercentilePacingAllocator(
                cal_estimates,
                cal_mean_window_demand=cal_stats["mean_window_demand"],
                window_budget=budget,
            ),
            PilotKnapsackAllocator(
                cal_estimates,
                cal_mean_arrivals_per_window=cal_stats["mean_arrivals_per_window"],
            ),
            LookaheadBudgetAllocator(
                cal_estimates,
                cal_mean_rate_per_s=cal_stats["mean_rate_per_s"],
                online_correction=False,
            ),
            LookaheadBudgetAllocator(
                cal_estimates,
                cal_mean_rate_per_s=cal_stats["mean_rate_per_s"],
                online_correction=True,
            ),
        ]

        arm_out: dict[str, dict[str, Any]] = {}
        win_maps: dict[str, dict[int, float]] = {}
        for alloc in allocators:
            res = simulate_replay(
                heldout_events,
                alloc,
                window_budget=budget,
                window_s=window_s,
                slo_s=slo_s,
                escalation_map=escalation_map,
                keep_per_request=keep_pr,
            )
            win_maps[alloc.name] = res.pop("_window_utility_map")
            if keep_pr and "per_request_routes" in res:
                if primary_per_request is None:
                    primary_per_request = {}
                primary_per_request[alloc.name] = res.pop("per_request_routes")
            arm_out[alloc.name] = res

        la = arm_out["lookahead_corrected"]
        la_nc = arm_out["lookahead_no_correction"]
        pace = arm_out["percentile_pacing"]
        pilot = arm_out["pilot_knapsack"]
        inc = arm_out["incumbent"]

        ci_vs_pace = block_bootstrap_delta_ci(
            win_maps["lookahead_corrected"], win_maps["percentile_pacing"]
        )
        ci_vs_pilot = block_bootstrap_delta_ci(
            win_maps["lookahead_corrected"], win_maps["pilot_knapsack"]
        )
        ci_vs_inc = block_bootstrap_delta_ci(
            win_maps["lookahead_corrected"], win_maps["incumbent"]
        )

        grid_results.append(
            {
                "budget_fraction": frac,
                "window_budget_machine_s": budget,
                "arms": arm_out,
                "deltas_lookahead_corrected": {
                    "net_utility_vs_percentile_pacing": round(
                        la["net_utility_after_solver"] - pace["net_utility_after_solver"], 6
                    ),
                    "net_utility_vs_pilot_knapsack": round(
                        la["net_utility_after_solver"] - pilot["net_utility_after_solver"], 6
                    ),
                    "net_utility_vs_incumbent": round(
                        la["net_utility_after_solver"] - inc["net_utility_after_solver"], 6
                    ),
                    "net_utility_vs_lookahead_no_correction": round(
                        la["net_utility_after_solver"] - la_nc["net_utility_after_solver"], 6
                    ),
                    "burst_top10pct_sat_vs_percentile_pacing": round(
                        la["burst_top10pct_satisfaction"] - pace["burst_top10pct_satisfaction"], 6
                    ),
                    "window_bootstrap_ci95_vs_pacing": ci_vs_pace,
                    "window_bootstrap_ci95_vs_pilot": ci_vs_pilot,
                    "window_bootstrap_ci95_vs_incumbent": ci_vs_inc,
                },
            }
        )

    # Aggregate summary across all budgets in the sweep
    mean_delta_pace = sum(
        g["deltas_lookahead_corrected"]["net_utility_vs_percentile_pacing"] for g in grid_results
    ) / len(grid_results)
    mean_delta_pilot = sum(
        g["deltas_lookahead_corrected"]["net_utility_vs_pilot_knapsack"] for g in grid_results
    ) / len(grid_results)
    mean_delta_inc = sum(
        g["deltas_lookahead_corrected"]["net_utility_vs_incumbent"] for g in grid_results
    ) / len(grid_results)
    all_compliant = all(
        g["arms"]["lookahead_corrected"]["budget_breaches"]["budget_compliant"]
        for g in grid_results
    )
    wins_vs_pacing = sum(
        1
        for g in grid_results
        if g["deltas_lookahead_corrected"]["net_utility_vs_percentile_pacing"] > 0.0
    )

    out: dict[str, Any] = {
        "calibration_priors": {k: round(v, 4) for k, v in cal_stats.items()},
        "heldout_reference_mean_window_demand_machine_s": round(ref_mean_window_demand, 3),
        "window_seconds": window_s,
        "slo_seconds": slo_s,
        "budget_grid": grid_results,
        "aggregate_across_budgets": {
            "mean_net_utility_delta_vs_pacing": round(mean_delta_pace, 6),
            "mean_net_utility_delta_vs_pilot": round(mean_delta_pilot, 6),
            "mean_net_utility_delta_vs_incumbent": round(mean_delta_inc, 6),
            "budgets_beating_pacing": f"{wins_vs_pacing}/{len(grid_results)}",
            "all_budgets_compliant_lookahead_corrected": all_compliant,
            "all_budgets_compliant_percentile_pacing": all(
                g["arms"]["percentile_pacing"]["budget_breaches"]["budget_compliant"]
                for g in grid_results
            ),
            "all_budgets_compliant_pilot_knapsack": all(
                g["arms"]["pilot_knapsack"]["budget_breaches"]["budget_compliant"]
                for g in grid_results
            ),
            "all_budgets_compliant_incumbent": all(
                g["arms"]["incumbent"]["budget_breaches"]["budget_compliant"]
                for g in grid_results
            ),
        },
    }
    if primary_per_request is not None:
        # Compact side-by-side per-request route/outcome ledger for the 4 core allocators
        # (preserves every single arrival's route, satisfaction, flags, elapsed time, and solver ms).
        core_arms = (
            ("inc", "incumbent"),
            ("pace", "percentile_pacing"),
            ("pilot", "pilot_knapsack"),
            ("la_corr", "lookahead_corrected"),
        )
        n_req = len(primary_per_request["incumbent"])
        compact_rows: list[dict[str, Any]] = []
        for idx in range(n_req):
            base = primary_per_request["incumbent"][idx]
            entry: dict[str, Any] = {
                "i": base["i"],
                "task_id": base["task_id"],
                "w": base["w"],
                "suite": base["suite"],
            }
            for short_k, arm_k in core_arms:
                r = primary_per_request[arm_k][idx]
                entry[short_k] = (
                    f"{r['route']}|sat={r['sat']}|trunc={r['trunc']}|late={r['late']}"
                    f"|esc={r['esc']}|el={r['el_s']}|sol_ms={r['sol_ms']}"
                )
            compact_rows.append(entry)
        out["primary_budget_per_request_routes"] = {
            "budget_fraction": primary_budget_fraction,
            "window_budget_machine_s": round(ref_mean_window_demand * primary_budget_fraction, 3),
            "encoding": "route|sat={0,1}|trunc={0,1}|late={0,1}|esc={0,1}|el=<elapsed_s>|sol_ms=<solver_ms>",
            "n_rows": len(compact_rows),
            "rows": compact_rows,
        }
    return out


# ── End-to-end Receipt Builder ─────────────────────────────────────────────


def run_full_campaign(
    *,
    progress_dir: Path = DEFAULT_PROGRESS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    budget_fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
) -> dict[str, Any]:
    """Execute full ROUTE-BUDGET-LOOKAHEAD replay across retained traces & build receipt."""
    t_run_start = time.perf_counter()

    # 1. Load real retained timestamped arrivals (Aug 2026 primary + Jul 2026 cross-era burst)
    aug_cal_raw, aug_cal_prov = load_progress_arrivals(progress_dir, AUG_CAL_PROGRESS_FILES)
    aug_ho_raw, aug_ho_prov = load_progress_arrivals(progress_dir, AUG_HELDOUT_BURST_FILES)
    jul_cal_raw, jul_cal_prov = load_progress_arrivals(progress_dir, JUL_CAL_PROGRESS_FILES)
    jul_ho_raw, jul_ho_prov = load_progress_arrivals(progress_dir, JUL_HELDOUT_BURST_FILES)

    # 2. Load real paired 4-arm multi-role evaluations (chronological cal -> heldout)
    tw_cal, tw_cal_prov = load_threeway_tasks(eval_dir, THREEWAY_CAL_FILES)
    tw_cal_qids = {t.question_id for t in tw_cal}
    tw_ho, tw_ho_prov = load_threeway_tasks(
        eval_dir, THREEWAY_HELDOUT_FILES, exclude_qids=tw_cal_qids
    )
    predictor = ThreeWayDemandPredictor(tw_cal)

    # 3. Track 1 (Primary Gate): Real Aug 2026 burst timestamps x Real held-out 4-arm 3way tasks
    aug_cal_paired = build_paired_arrival_stream(
        aug_cal_raw, tw_cal, predictor, pair_seed="rtg09-aug-cal"
    )
    aug_ho_paired = build_paired_arrival_stream(
        aug_ho_raw, tw_ho, predictor, pair_seed="rtg09-aug-ho"
    )
    primary_replay = run_budget_sweep(
        cal_events=aug_cal_paired,
        heldout_events=aug_ho_paired,
        budget_fractions=budget_fractions,
        primary_budget_fraction=PRIMARY_BUDGET_FRACTION,
        escalation_map=THREEWAY_ESCALATION_NEXT,
        emit_per_request_at_primary=True,
    )

    # 4. Track 1b (Cross-Era Extreme Burst): Real Jul 5 extreme-burst timestamps (10.7x peak)
    jul_cal_paired = build_paired_arrival_stream(
        jul_cal_raw, tw_cal, predictor, pair_seed="rtg09-jul-cal"
    )
    jul_ho_paired = build_paired_arrival_stream(
        jul_ho_raw, tw_ho, predictor, pair_seed="rtg09-jul-ho"
    )
    jul_burst_replay = run_budget_sweep(
        cal_events=jul_cal_paired,
        heldout_events=jul_ho_paired,
        budget_fractions=budget_fractions,
        primary_budget_fraction=PRIMARY_BUDGET_FRACTION,
        escalation_map=THREEWAY_ESCALATION_NEXT,
        emit_per_request_at_primary=False,
    )

    # 5. Track 2 (Native Verbatim Progress-Log Replay): Aug 3-8 cal -> Aug 9-10 held-out
    aug_cal_comp = [a for a in aug_cal_raw if a.wall_s is not None]
    aug_ho_comp = [a for a in aug_ho_raw if a.wall_s is not None]
    native_cal_events = build_native_progress_stream(aug_cal_comp, aug_cal_comp)
    native_ho_events = build_native_progress_stream(aug_cal_comp, aug_ho_comp)
    native_replay = run_budget_sweep(
        cal_events=native_cal_events,
        heldout_events=native_ho_events,
        budget_fractions=budget_fractions,
        primary_budget_fraction=PRIMARY_BUDGET_FRACTION,
        escalation_map=NATIVE_ESCALATION_NEXT,
        emit_per_request_at_primary=False,
    )

    # 6. Decision gate evaluation (strictly per handoffs/active/routing-program.md:557)
    # "Advance only on budget compliance and positive held-out utility over pacing after solver cost."
    prim_agg = primary_replay["aggregate_across_budgets"]
    prim_cell = next(
        g
        for g in primary_replay["budget_grid"]
        if abs(g["budget_fraction"] - PRIMARY_BUDGET_FRACTION) < 1e-6
    )
    jul_agg = jul_burst_replay["aggregate_across_budgets"]
    nat_agg = native_replay["aggregate_across_budgets"]

    gate_primary_compliant = bool(prim_agg["all_budgets_compliant_lookahead_corrected"])
    gate_primary_positive_mean = prim_agg["mean_net_utility_delta_vs_pacing"] > 0.0
    gate_primary_cell_positive = (
        prim_cell["deltas_lookahead_corrected"]["net_utility_vs_percentile_pacing"] > 0.0
        and prim_cell["deltas_lookahead_corrected"]["window_bootstrap_ci95_vs_pacing"]["ci95_low"]
        > 0.0
    )
    gate_cross_era_compliant = bool(jul_agg["all_budgets_compliant_lookahead_corrected"])
    gate_cross_era_positive = jul_agg["mean_net_utility_delta_vs_pacing"] > 0.0

    verdict = (
        "ADVANCE"
        if (
            gate_primary_compliant
            and gate_primary_positive_mean
            and gate_primary_cell_positive
            and gate_cross_era_compliant
            and gate_cross_era_positive
        )
        else "NO-GO"
    )

    total_wall_s = round(time.perf_counter() - t_run_start, 3)

    return {
        "schema": "epyc.route_budget_lookahead.v1",
        "task_id": "ROUTE-BUDGET-LOOKAHEAD",
        "handoff_row": "RTG-09",
        "handoff_anchor": "handoffs/active/routing-program.md:556",
        "mode": "non-inference-offline-replay",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_harness_wall_s": total_wall_s,
        "inputs_referenced": [
            "research/deep-dives/intake-nov27-kernel-systems/stage3-plan.md",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3016.md",
            "research/deep-dives/intake-nov27-kernel-systems/intake-3023.md",
        ],
        "satisfaction_and_utility_definition": {
            "per_request_satisfaction": (
                "1.0 iff admitted AND not budget-truncated AND "
                "(t_real_end - t_arr) <= SLO_seconds (180s) AND final executed route passed; "
                "0.0 for drops/misses, mid-execution budget truncations, late completions, or failed answers."
            ),
            "net_utility_after_solver": (
                "mean_satisfaction - (total_solver_wall_s * SOLVER_BUDGET_WEIGHT) / total_active_window_budget; "
                "solver wall-clock latency is also added directly to t_decision and deducted from each 5-min window budget."
            ),
            "solver_budget_weight_machine_s_per_s": SOLVER_BUDGET_WEIGHT,
            "budget_compliance_gate": {
                "admission_breaches_required": 0,
                "billed_hard_cap_overshoot_required": 0.0,
                "max_truncation_rate": MAX_ALLOWED_TRUNCATION_RATE,
                "max_total_uncapped_overshoot_pct": MAX_ALLOWED_OVERSHOOT_PCT,
            },
            "hardware_occupancy_model": {
                "source": "orchestration/stack_topology.yaml + stack_priors.yaml + contention_matrix.yaml",
                "pools": {
                    "cpu_half": {
                        "slots": CPU_HALVES,
                        "cost_weight_machine_s_per_s": POOL_WEIGHTS["cpu_half"],
                        "description": "2 disjoint 48-core NPS4 halves (nodes 0-1, 2-3); blocked when cpu_full held",
                    },
                    "gpu_mi210": {
                        "slots": GPU_SLOTS,
                        "cost_weight_machine_s_per_s": POOL_WEIGHTS["gpu_mi210"],
                        "batch_contention_slope": GPU_BATCH_CONTENTION_SLOPE,
                        "description": "MI210 ROCm0 + host lane 184-191; CPU-disjoint (contention ratio 1.69-5.30 ALLOW)",
                    },
                    "cpu_full": {
                        "slots": 1,
                        "cost_weight_machine_s_per_s": POOL_WEIGHTS["cpu_full"],
                        "description": "96-core all-4-NUMA-regions lock; serializes both CPU halves while held",
                    },
                },
                "paired_3way_role_to_pool": THREEWAY_ROLE_POOL,
                "paired_3way_escalation_ladder": THREEWAY_ESCALATION_NEXT,
                "native_role_to_pool": NATIVE_ROLE_POOL,
                "native_escalation_ladder": NATIVE_ESCALATION_NEXT,
            },
        },
        "trace_and_dataset_provenance": {
            "zero_fabricated_traces": True,
            "aug_2026_calibration_progress_logs": aug_cal_prov,
            "aug_2026_heldout_burst_progress_logs": aug_ho_prov,
            "jul_2026_calibration_progress_logs": jul_cal_prov,
            "jul_2026_heldout_burst_progress_logs": jul_ho_prov,
            "threeway_calibration_files": tw_cal_prov,
            "threeway_heldout_files": tw_ho_prov,
            "threeway_excluded_outage_files": list(THREEWAY_EXCLUDED_OUTAGE_FILES),
            "threeway_split_counts": {
                "calibration_unique_tasks": len(tw_cal),
                "heldout_unique_tasks": len(tw_ho),
                "qid_overlap": len(tw_cal_qids & {t.question_id for t in tw_ho}),
            },
            "arrival_burstiness": {
                "aug_2026_cal": summarize_arrival_burstiness(aug_cal_raw),
                "aug_2026_heldout_burst": summarize_arrival_burstiness(aug_ho_raw),
                "jul_2026_cal": summarize_arrival_burstiness(jul_cal_raw),
                "jul_2026_heldout_extreme_burst": summarize_arrival_burstiness(jul_ho_raw),
            },
        },
        "replays": {
            "primary_paired_aug2026_burst": primary_replay,
            "cross_era_paired_jul2026_extreme_burst": jul_burst_replay,
            "native_verbatim_aug2026_progress_caveated": {
                "caveat": (
                    "Single-arm production progress logs observe only the executed incumbent role; "
                    "non-incumbent counterfactual outcomes are empirical calibration-split (Aug 3-8) "
                    "+ xmas.candidate_metrics estimates. Use primary_paired_aug2026_burst for exact "
                    "per-question 4-arm ground truth."
                ),
                **native_replay,
            },
        },
        "decision_gate": {
            "criterion": (
                "Advance only on budget compliance and positive held-out utility over pacing after solver cost."
            ),
            "checks": {
                "primary_aug_all_budgets_compliant": gate_primary_compliant,
                "primary_aug_mean_delta_over_pacing_positive": gate_primary_positive_mean,
                "primary_aug_operating_point_delta_and_ci95_positive": gate_primary_cell_positive,
                "cross_era_jul_all_budgets_compliant": gate_cross_era_compliant,
                "cross_era_jul_mean_delta_over_pacing_positive": gate_cross_era_positive,
            },
            "headline_metrics": {
                "primary_aug_mean_delta_vs_pacing": prim_agg["mean_net_utility_delta_vs_pacing"],
                "primary_aug_mean_delta_vs_pilot": prim_agg["mean_net_utility_delta_vs_pilot"],
                "primary_aug_mean_delta_vs_incumbent": prim_agg["mean_net_utility_delta_vs_incumbent"],
                "primary_aug_operating_point_frac": PRIMARY_BUDGET_FRACTION,
                "primary_aug_operating_point_delta_vs_pacing": prim_cell["deltas_lookahead_corrected"][
                    "net_utility_vs_percentile_pacing"
                ],
                "primary_aug_operating_point_ci95_vs_pacing": prim_cell["deltas_lookahead_corrected"][
                    "window_bootstrap_ci95_vs_pacing"
                ],
                "cross_era_jul_mean_delta_vs_pacing": jul_agg["mean_net_utility_delta_vs_pacing"],
                "native_aug_mean_delta_vs_pacing": nat_agg["mean_net_utility_delta_vs_pacing"],
            },
            "verdict": verdict,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ROUTE-BUDGET-LOOKAHEAD zero-future-leakage routing replay harness."
    )
    parser.add_argument("--progress-dir", type=Path, default=DEFAULT_PROGRESS_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    receipt = run_full_campaign(progress_dir=args.progress_dir, eval_dir=args.eval_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    gate = receipt["decision_gate"]
    hl = gate["headline_metrics"]
    print(f"Wrote receipt: {args.out}")
    print(f"Verdict: {gate['verdict']}")
    print(
        f"Primary Aug 9-10 burst mean delta vs pacing: {hl['primary_aug_mean_delta_vs_pacing']:+.6f} "
        f"(vs pilot: {hl['primary_aug_mean_delta_vs_pilot']:+.6f}, "
        f"vs incumbent: {hl['primary_aug_mean_delta_vs_incumbent']:+.6f})"
    )
    print(
        f"Operating point (frac={hl['primary_aug_operating_point_frac']}): "
        f"delta_vs_pacing={hl['primary_aug_operating_point_delta_vs_pacing']:+.6f} "
        f"CI95={hl['primary_aug_operating_point_ci95_vs_pacing']}"
    )
    print(
        f"Cross-era Jul 5 burst mean delta vs pacing: {hl['cross_era_jul_mean_delta_vs_pacing']:+.6f}"
    )
    print(f"Native Aug 9-10 mean delta vs pacing: {hl['native_aug_mean_delta_vs_pacing']:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
