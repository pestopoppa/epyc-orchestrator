"""Session-boundary admission gate + deterministic burst-replay comparator.

Layers ABOVE ``SharedKVPoolAdmission``: decisions are taken only at a session's
FIRST request; later turns of an admitted session are never gated here.
Default-OFF (``ORCHESTRATOR_SESSION_ADMISSION_GATE``); nothing in production
routing imports or calls this module unless the flag is enabled.

Policies compared (all host-side, no inference):
  * ``rampmeter`` - expected-session-KV metering (busy = full, idle weighted by
    ``ToolWaitHistogram`` return probability, plus expected remaining growth).
  * ``salt``      - fail-fast first-turn 429 + Retry-After; session window from
    a turn-indexed life table with Gaussian safety margin.
  * ``tandem``    - WSPT (uncached tokens / weight) ordering with aging cap and
    undiscounted full-context accounting of paused (tool-waiting) programs.
  * ``none``      - admit everything (collapse reference).
  * ``srpt`` / ``wasserstein_mds`` - historical role remaining-latency priority
    with Tandem's full-context accounting and aging cap.
"""

from __future__ import annotations

import heapq
import math
import os
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.inference.barter_slot_valuation import ToolWaitHistogram

ENV_FLAG = "ORCHESTRATOR_SESSION_ADMISSION_GATE"
KAIROS_POLICIES = ("srpt", "wasserstein_mds")
POLICIES = ("none", "rampmeter", "salt", "tandem", *KAIROS_POLICIES)
ADMIT, QUEUED, REJECT = "admit", "queued", "reject"


def gate_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on")


def _wasserstein(left: list[float], right: list[float]) -> float:
    """Integrate the difference between two empirical quantile functions."""
    i = j = lower = 0
    n, m = len(left), len(right)
    distance = 0.0
    while i < n and j < m:
        left_end, right_end = (i + 1) * m, (j + 1) * n
        upper = min(left_end, right_end)
        distance += (upper - lower) / (n * m) * abs(left[i] - right[j])
        i += left_end == upper
        j += right_end == upper
        lower = upper
    return distance


def _remaining_scores(
    policy: str, role_durations_s: Mapping[str, Sequence[float]]
) -> dict[str, float]:
    roles = sorted(role_durations_s)
    samples = [sorted(role_durations_s[role]) for role in roles]
    if any(not row or any(not math.isfinite(x) or x < 0 for x in row) for row in samples):
        raise ValueError("each role needs finite, nonnegative duration samples")
    if policy == "srpt":
        return {role: sum(row) / len(row) for role, row in zip(roles, samples)}
    if not roles:
        return {}

    import numpy as np

    distributions = [[0.0], *samples]
    distances = np.zeros((len(distributions), len(distributions)))
    for i, left in enumerate(distributions):
        for j in range(i):
            distances[i, j] = distances[j, i] = _wasserstein(left, distributions[j])
    squared = distances**2
    means = squared.mean(axis=0)
    gram = -0.5 * (squared - means[:, None] - means[None, :] + means.mean())
    values, vectors = np.linalg.eigh(gram)
    coordinates = vectors[:, -1] * math.sqrt(max(float(values[-1]), 0.0))
    return dict(zip(roles, map(float, abs(coordinates[1:] - coordinates[0]))))


@dataclass(slots=True)
class Decision:
    verdict: str
    retry_after_s: float = 0.0
    http_status: int = 200
    reason: str = ""


@dataclass(slots=True)
class LiveSession:
    sid: str
    role: str = "interactive"
    ctx: int = 0
    turn: int = 0
    busy: bool = True
    tool: str | None = None
    idle_since: float = 0.0
    ctx_by_turn: list[int] = field(default_factory=list)


@dataclass(slots=True)
class Waiting:
    sid: str
    role: str
    first_prompt: int
    uncached: int
    arrival_s: float
    weight: float = 1.0
    application_start_s: float | None = None


class SessionAdmissionGate:
    """Policy-pluggable session gate. All state is explicit; clock is passed in.

    Kairos policies use historical remaining workflow durations by role.
    A role without history queues behind scored roles until the aging cap.
    """

    def __init__(
        self,
        pool_tokens: int,
        policy: str = "rampmeter",
        *,
        expected_turns: float = 8.0,
        growth_per_turn: float = 1500.0,
        headroom: float = 0.0,
        z: float = 1.28,
        retry_after_s: float = 5.0,
        min_ended_for_life_table: int = 5,
        prior_footprint: float | None = None,
        aging_cap_s: float = 60.0,
        role_weights: dict[str, float] | None = None,
        histogram: ToolWaitHistogram | None = None,
        role_durations_s: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        self.pool = int(pool_tokens)
        self.policy = policy
        self._priority_scores = (
            _remaining_scores(policy, role_durations_s or {}) if policy in KAIROS_POLICIES else {}
        )
        self.expected_turns = expected_turns
        self.growth = growth_per_turn
        self.headroom = headroom
        self.z = z
        self.retry_after_s = retry_after_s
        self.min_ended = min_ended_for_life_table
        self.prior_footprint = prior_footprint
        self.aging_cap_s = aging_cap_s
        self.role_weights = role_weights or {"interactive": 4.0}
        self.hist = histogram or ToolWaitHistogram()
        self.live: dict[str, LiveSession] = {}
        self.waiting: list[Waiting] = []
        self._ended_profiles: list[list[int]] = []

    # ---- estimators -------------------------------------------------
    def _remaining_growth(self, turn: int) -> float:
        return self.growth * max(self.expected_turns - turn - 1, 0.0)

    def rampmeter_demand(self, now: float) -> float:
        total = 0.0
        for s in self.live.values():
            full = s.ctx + self._remaining_growth(s.turn)
            if s.busy:
                total += full
            else:
                q = self.hist.conditional_moments(s.tool, max(now - s.idle_since, 0.0))[0]
                total += q * full
        return total

    def tandem_demand(self) -> float:
        # Paused programs are charged their FULL context (undiscounted).
        return float(sum(s.ctx for s in self.live.values()))

    def life_table(self) -> tuple[float, float] | None:
        """Return (f_life, sigma) from ended sessions, or None before warm-up."""
        n = len(self._ended_profiles)
        if n < self.min_ended:
            return None
        kmax = max(len(p) for p in self._ended_profiles)
        pooled = sum(sum(p) for p in self._ended_profiles) / max(
            sum(len(p) for p in self._ended_profiles), 1
        )
        surv, num, den = 1.0, 0.0, 0.0
        for k in range(kmax):
            reached = [p for p in self._ended_profiles if len(p) > k]
            r = len(reached)
            if r == 0:
                break
            ended_k = sum(1 for p in reached if len(p) == k + 1)
            phi_emp = sum(p[k] for p in reached) / r
            w = r / (r + 3.0)  # shrink sparse rows toward pooled mean
            phi = w * phi_emp + (1 - w) * pooled
            num += surv * phi
            den += surv
            surv *= 1.0 - ended_k / r
        f_life = num / den if den > 0 else pooled
        means = [sum(p) / len(p) for p in self._ended_profiles]
        mu = sum(means) / n
        sigma = math.sqrt(sum((m - mu) ** 2 for m in means) / n)
        return f_life, sigma

    def salt_window(self, candidate_first_prompt: int = 0) -> int:
        lt = self.life_table()
        if lt is None:  # cold start: smoothed current mean footprint
            cur = [s.ctx for s in self.live.values() if s.ctx > 0]
            f = sum(cur) / len(cur) if cur else (self.prior_footprint or candidate_first_prompt or 1)
            sigma = 0.0
        else:
            f, sigma = lt
        f = max(float(f), 1.0)
        n = 1
        while (n + 1) * f + self.z * sigma * math.sqrt(n + 1) <= self.pool:
            n += 1
        return n

    # ---- admission --------------------------------------------------
    def _fits(self, w: Waiting, now: float) -> bool:
        if not self.live:
            return True  # empty system always admits the head => livelock freedom
        cap = self.pool * (1.0 - self.headroom)
        if self.policy == "none":
            return True
        if self.policy == "rampmeter":
            need = w.first_prompt + self._remaining_growth(-1)
            return self.rampmeter_demand(now) + need <= cap
        if self.policy == "tandem" or self.policy in KAIROS_POLICIES:
            return self.tandem_demand() + w.first_prompt <= cap
        return len(self.live) < self.salt_window(w.first_prompt)

    def submit(
        self, sid: str, now: float, first_prompt: int, *, role: str = "interactive",
        cached_prefix: int = 0, retry: bool = False, application_start_s: float | None = None,
    ) -> Decision:
        w = Waiting(sid, role, first_prompt, max(first_prompt - cached_prefix, 0), now,
                    self.role_weights.get(role, 1.0), application_start_s)
        if self.policy == "salt":
            if self._fits(w, now):
                self._admit(w)
                return Decision(ADMIT)
            return Decision(REJECT, self.retry_after_s, 429, "session window full")
        if self.policy == "none":
            self._admit(w)
            return Decision(ADMIT)
        self.waiting.append(w)
        if sid in self.release_waiting(now):
            return Decision(ADMIT)
        return Decision(QUEUED)

    def _order(self, now: float) -> list[Waiting]:
        if self.policy != "tandem" and self.policy not in KAIROS_POLICIES:
            return sorted(self.waiting, key=lambda w: w.arrival_s)  # FCFS
        aged = [w for w in self.waiting if now - w.arrival_s >= self.aging_cap_s]
        rest = [w for w in self.waiting if now - w.arrival_s < self.aging_cap_s]
        aged.sort(key=lambda w: w.arrival_s)
        if self.policy in KAIROS_POLICIES:
            rest.sort(key=lambda w: (
                self._priority_scores.get(w.role, math.inf),
                w.application_start_s if w.application_start_s is not None else w.arrival_s,
                w.arrival_s,
            ))
        else:
            rest.sort(key=lambda w: (w.uncached / w.weight, w.arrival_s))
        return aged + rest

    def release_waiting(self, now: float) -> list[str]:
        out: list[str] = []
        while self.waiting:
            head = self._order(now)[0]
            if not self._fits(head, now):
                break  # head-of-line blocking keeps aged heads from starving
            self.waiting.remove(head)
            self._admit(head)
            out.append(head.sid)
        return out

    def _admit(self, w: Waiting) -> None:
        self.live[w.sid] = LiveSession(w.sid, w.role, ctx=w.first_prompt)

    # ---- lifecycle hooks (never gate admitted sessions) -------------
    def on_turn_start(self, sid: str, ctx: int, now: float) -> None:
        s = self.live[sid]
        if not s.busy and s.tool is not None:
            self.hist.observe(s.tool, max(now - s.idle_since, 0.0), returned=True)
        s.busy, s.ctx, s.tool = True, ctx, None
        s.ctx_by_turn.append(ctx)
        s.turn = len(s.ctx_by_turn) - 1

    def on_tool_wait(self, sid: str, tool: str, now: float) -> None:
        s = self.live[sid]
        s.busy, s.tool, s.idle_since = False, tool, now

    def on_end(self, sid: str, now: float) -> None:
        s = self.live.pop(sid)
        if s.ctx_by_turn:
            self._ended_profiles.append(s.ctx_by_turn)


# ---- deterministic discrete-event replay --------------------------------
@dataclass(slots=True)
class Turn:
    prompt_tokens: int
    service_s: float
    tool: str | None = None
    tool_wait_s: float = 0.0


@dataclass(slots=True)
class TraceSession:
    sid: str
    arrival_s: float
    turns: list[Turn]
    role: str = "interactive"
    cached_prefix: int = 0
    application_start_s: float | None = None

    @property
    def duration_s(self) -> float:
        return sum(t.service_s + t.tool_wait_s for t in self.turns)


def synthetic_burst_trace(
    seed: int = 0, *, background: int = 6, burst: int = 40, burst_start_s: float = 60.0,
    burst_width_s: float = 20.0, horizon_s: float = 240.0, max_turns: int = 10,
) -> list[TraceSession]:
    """Deterministic agent-session trace: steady background plus a session burst."""
    rng = random.Random(seed)
    tools = ("shell", "python", "search", "read_file")
    out: list[TraceSession] = []

    def mk(i: int, t0: float, role: str) -> TraceSession:
        n = rng.randint(3, max_turns)
        base = rng.randint(3000, 9000)
        turns = []
        for k in range(n):
            tool = rng.choice(tools) if k < n - 1 else None
            turns.append(Turn(base + k * rng.randint(800, 2200), rng.uniform(1.0, 4.0), tool,
                              rng.uniform(1.0, 20.0) if tool else 0.0))
        return TraceSession(f"s{i:04d}", t0, turns, role, cached_prefix=min(2000, base // 2))

    i = 0
    for _ in range(background):
        out.append(mk(i, rng.uniform(0, horizon_s), "interactive" if i % 3 else "batch"))
        i += 1
    for _ in range(burst):
        out.append(mk(i, burst_start_s + rng.uniform(0, burst_width_s),
                      "interactive" if i % 3 else "batch"))
        i += 1
    out.sort(key=lambda s: (s.arrival_s, s.sid))
    return out


def load_trace_jsonl(path: str) -> list[TraceSession]:
    """Load recorded sessions: one JSON object per line
    ``{session_id, arrival_s, role?, cached_prefix?, application_start_s?, turns:[{prompt_tokens, service_s, tool?, tool_wait_s?}]}``."""
    import json

    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d: dict[str, Any] = json.loads(line)
            out.append(TraceSession(
                str(d["session_id"]), float(d["arrival_s"]),
                [Turn(int(t["prompt_tokens"]), float(t["service_s"]), t.get("tool"),
                      float(t.get("tool_wait_s", 0.0))) for t in d["turns"]],
                d.get("role", "interactive"), int(d.get("cached_prefix", 0)),
                float(d["application_start_s"]) if d.get("application_start_s") is not None else None,
            ))
    out.sort(key=lambda s: (s.arrival_s, s.sid))
    return out


def replay(
    trace: list[TraceSession], policy: str, pool_tokens: int, *, max_retries: int = 6,
    max_events: int = 1_000_000, collapse_threshold: float = 0.02, **gate_kw: Any,
) -> dict[str, Any]:
    """Replay ``trace`` through one policy; fully deterministic (no wall clock)."""
    gate = SessionAdmissionGate(pool_tokens, policy, **gate_kw)
    by_id = {s.sid: s for s in trace}
    heap: list[tuple[float, int, str, str, int]] = []
    seq = 0

    def push(t: float, kind: str, sid: str, k: int = 0) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(heap, (t, seq, kind, sid, k))

    for s in trace:
        push(s.arrival_s, "arrive", s.sid)
    admit_at: dict[str, float] = {}
    rejected: set[str] = set()
    done: set[str] = set()
    workflow_latencies: list[float] = []
    # LRU context residency model. Reloads incur no modeled latency.
    resident: dict[str, int] = {}
    resident_tokens = evictions = 0
    retries: dict[str, int] = {}
    over_s = peak = 0.0
    last_t = trace[0].arrival_s if trace else 0.0
    events = 0

    def start(sid: str, t: float) -> None:
        admit_at[sid] = t
        push(t, "turn", sid, 0)

    while heap:
        events += 1
        if events > max_events:
            break
        t, _, kind, sid, k = heapq.heappop(heap)
        occ = sum(x.ctx for x in gate.live.values())
        peak = max(peak, occ / pool_tokens)
        if occ > pool_tokens:
            over_s += t - last_t
        last_t = t
        s = by_id[sid]
        if kind in ("arrive", "retry"):
            d = gate.submit(sid, t, s.turns[0].prompt_tokens, role=s.role,
                            cached_prefix=s.cached_prefix, retry=kind == "retry",
                            application_start_s=s.application_start_s)
            for admitted_sid in gate.live:
                if admitted_sid not in admit_at:
                    start(admitted_sid, t)
            if d.verdict == REJECT:
                retries[sid] = retries.get(sid, 0) + 1
                if retries[sid] > max_retries:
                    rejected.add(sid)
                else:
                    push(t + d.retry_after_s + 0.001 * (hash_idx(sid) % 10), "retry", sid)
        elif kind == "turn":
            turn = s.turns[k]
            gate.on_turn_start(sid, turn.prompt_tokens, t)
            resident_tokens -= resident.pop(sid, 0)
            resident[sid] = turn.prompt_tokens
            resident_tokens += turn.prompt_tokens
            while resident_tokens > pool_tokens:
                resident_tokens -= resident.pop(next(iter(resident)))
                evictions += 1
            t_end = t + turn.service_s
            if turn.tool and k + 1 < len(s.turns):
                push(t_end, "tool", sid, k)
            elif k + 1 < len(s.turns):
                push(t_end, "turn", sid, k + 1)
            else:
                push(t_end, "end", sid)
        elif kind == "tool":
            turn = s.turns[k]
            gate.on_tool_wait(sid, turn.tool or "default", t)
            push(t + turn.tool_wait_s, "turn", sid, k + 1)
        elif kind == "end":
            gate.on_end(sid, t)
            done.add(sid)
            resident_tokens -= resident.pop(sid, 0)
            app_start = s.application_start_s if s.application_start_s is not None else s.arrival_s
            workflow_latencies.append(t - app_start)
        if kind in ("end", "arrive", "retry", "tool", "turn"):
            for r in gate.release_waiting(t):
                start(r, t)

    span = max(last_t - (trace[0].arrival_s if trace else 0.0), 1e-9)
    delays = sorted(admit_at[x] - by_id[x].arrival_s for x in admit_at)
    bounds_ok = True
    cap = gate.aging_cap_s if policy in ("tandem", *KAIROS_POLICIES) else 0.0
    for x, a in admit_at.items():
        si = by_id[x]
        b = cap + sum(o.duration_s for o in trace
                      if o.sid != x and o.arrival_s <= si.arrival_s + cap) + (
            max_retries * gate.retry_after_s * 1.01 if policy == "salt" else 0.0)
        bounds_ok &= (a - si.arrival_s) <= b + 1e-6
    resolved = len(done) + len(rejected) == len(trace) and not gate.waiting and not gate.live

    def pct(p: float) -> float:
        return delays[min(int(p * len(delays)), len(delays) - 1)] if delays else 0.0

    workflow_latencies.sort()

    def workflow_pct(p: float) -> float | None:
        if not workflow_latencies:
            return None
        return workflow_latencies[math.ceil(p * len(workflow_latencies)) - 1]

    return {
        "workflow_latency_p50_s": workflow_pct(0.50),
        "workflow_latency_p95_s": workflow_pct(0.95),
        "kv_evictions": evictions,
        "policy": policy, "sessions": len(trace), "admitted": len(admit_at),
        "completed": len(done), "rejected": len(rejected),
        "rejected_share": len(rejected) / max(len(trace), 1),
        "first_call_delay_mean_s": sum(delays) / len(delays) if delays else 0.0,
        "first_call_delay_p99_s": pct(0.99), "first_call_delay_max_s": delays[-1] if delays else 0.0,
        "starvation_bound_holds": bounds_ok, "livelock_free": resolved and events <= max_events,
        "collapse_s": over_s, "collapse_fraction": over_s / span,
        "collapse_avoided": over_s / span <= collapse_threshold, "peak_occupancy_ratio": peak,
    }


def hash_idx(sid: str) -> int:
    return sum(ord(c) for c in sid)


def compare_policies(trace: list[TraceSession], pool_tokens: int, **kw: Any) -> dict[str, dict[str, Any]]:
    return {p: replay(trace, p, pool_tokens, **kw) for p in POLICIES}


def kairos_verdict(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the predeclared threshold; partial runs are ineligible."""
    baseline_p95 = baseline["workflow_latency_p95_s"]
    candidate_p95 = candidate["workflow_latency_p95_s"]
    reduction = None
    if baseline_p95 is not None and baseline_p95 > 0 and candidate_p95 is not None:
        reduction = 1 - candidate_p95 / baseline_p95
    eviction_delta = candidate["kv_evictions"] - baseline["kv_evictions"]
    comparable = (
        candidate["livelock_free"]
        and baseline["livelock_free"]
        and candidate["completed"] == baseline["completed"] == baseline["sessions"]
        and candidate["sessions"] == baseline["sessions"]
    )
    adopt = (
        comparable
        and reduction is not None
        and candidate_p95 <= baseline_p95 * 0.90
        and eviction_delta <= 0
    )
    return {
        "verdict": "adopt" if adopt else "stop",
        "p95_reduction": reduction,
        "kv_eviction_delta": eviction_delta,
        "comparable": comparable,
    }


def replay_kairos_burst(
    trace: list[TraceSession],
    historical_trace: list[TraceSession],
    pool_tokens: int,
    **gate_kw: Any,
) -> dict[str, Any]:
    """Compare six policies on a frozen WAL export loaded with load_trace_jsonl.

    Historical sessions provide role-duration samples separately from the burst.
    The receipt compares each Kairos arm against each incumbent.
    """
    durations: dict[str, list[float]] = defaultdict(list)
    for session in historical_trace:
        durations[session.role].append(session.duration_s)
    if not durations:
        raise ValueError("historical WAL duration samples are required")
    results = compare_policies(trace, pool_tokens, role_durations_s=durations, **gate_kw)
    return {
        "policies": results,
        "verdicts": {
            policy: {
                baseline: kairos_verdict(results[policy], results[baseline])
                for baseline in POLICIES
                if baseline not in KAIROS_POLICIES
            }
            for policy in KAIROS_POLICIES
        },
    }
