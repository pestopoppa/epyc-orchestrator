#!/usr/bin/env python3
"""Whole-slot joint (ready, victim) recovery-unit valuation (ORCH-BARTER-SLOT-VAL-1).

Adapts Barter (arXiv:2611.36233v1, Eqs. 2-18 & Alg. 1) and FlashStates
whole recovery-unit pricing to llama-server's slot-based caching (``np=4``).

Key invariants:
- Strictly gated behind ``features().barter_slot_valuation`` (default ``False``).
- Preserves a ``< 1.0 s`` short-wait TTL hold (avoiding Barter's sub-second
  mean-JCT regression vs Continuum TTL).
- Strictly forbids arbitrary GDN suffix truncation: hybrid GDN slots (e.g.
  Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next) are evicted ONLY as whole
  recovery units (recurrent checkpoint + private KV pages together).
- Pure-Python hot path engineered for ``< 50 us`` per joint decision over
  realistic slot tables (``np=4..8``).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence

SHORT_WAIT_TTL_S: float = 1.0
DEFAULT_TAU_S: float = 1.0
DEFAULT_HORIZON_S: float = 10.0
DEFAULT_PRESSURE_LAMBDA: float = 0.12
DEFAULT_EXEC_DELAY_GAMMA: float = 0.65
MAX_READY_CANDIDATES: int = 4

# Fixed bucket boundaries (seconds) for O(1) suffix survival queries.
_BUCKET_EDGES: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
)
_NUM_BUCKETS: int = len(_BUCKET_EDGES)

# Analytical cold-start mean wait priors (seconds) by coarse tool class.
_DEFAULT_TOOL_PRIORS_S: dict[str, float] = {
    "lookup": 0.35,
    "read": 0.35,
    "grep": 0.40,
    "glob": 0.30,
    "stat": 0.25,
    "edit": 2.00,
    "lint": 2.50,
    "bash": 6.00,
    "repl": 5.50,
    "test": 12.00,
    "pytest": 15.00,
    "web": 10.00,
    "fetch": 8.00,
}
_FALLBACK_PRIOR_MEAN_S: float = 3.0
_FALLBACK_PRIOR_RETURN_PROB: float = 0.90


class GDNSuffixTruncationError(ValueError):
    """Raised whenever partial/suffix KV truncation is attempted on a hybrid GDN slot."""


@dataclass(frozen=True, slots=True)
class PrefillCostProfile:
    """Offline FlashStates / Barter prefill and recovery-unit rebuild profile.

    Models ``T_prepare(d, L) = c0 + c1*(L - d) + c2*(L^2 - d^2)`` plus optional
    recurrent-state rebuild/restore overhead when ``d == 0``.
    """

    base_overhead_s: float = 0.015
    linear_s_per_tok: float = 2.5e-4
    quad_s_per_tok2: float = 1.5e-8
    state_restore_bw_bps: float = 2.2e10

    def prepare_time(
        self,
        reusable_prefix_tokens: int,
        prompt_tokens: int,
        recovery_unit_bytes: int = 0,
    ) -> float:
        """Estimate preparation time (seconds) for tokens ``[d, L)``."""
        d = reusable_prefix_tokens if reusable_prefix_tokens > 0 else 0
        L = prompt_tokens if prompt_tokens > d else d
        if L <= d:
            return 0.0
        delta = L - d
        t = (
            self.base_overhead_s
            + self.linear_s_per_tok * delta
            + self.quad_s_per_tok2 * (L * L - d * d)
        )
        if d == 0 and recovery_unit_bytes > 0 and self.state_restore_bw_bps > 0.0:
            t += recovery_unit_bytes / self.state_restore_bw_bps
        return t


class _ToolSurvivalBuckets:
    """O(1)-query suffix accumulators for one tool class."""

    __slots__ = (
        "n_ret_ge",
        "n_term_ge",
        "sum_exp_ret_ge",
        "sum_exp_all_ge",
        "total_obs",
        "total_wait_s",
    )

    def __init__(self) -> None:
        self.n_ret_ge: list[int] = [0] * _NUM_BUCKETS
        self.n_term_ge: list[int] = [0] * _NUM_BUCKETS
        self.sum_exp_ret_ge: list[float] = [0.0] * _NUM_BUCKETS
        self.sum_exp_all_ge: list[float] = [0.0] * _NUM_BUCKETS
        self.total_obs: int = 0
        self.total_wait_s: float = 0.0

    def record(self, wait_s: float, returned: bool, horizon_s: float) -> None:
        w = wait_s if wait_s > 0.0 else 0.0
        idx = bisect_right(_BUCKET_EDGES, w) - 1
        if idx < 0:
            idx = 0
        exp_val = math.exp(-w / horizon_s)
        n_ret = self.n_ret_ge
        n_term = self.n_term_ge
        s_ret = self.sum_exp_ret_ge
        s_all = self.sum_exp_all_ge
        if returned:
            for b in range(idx + 1):
                n_ret[b] += 1
                s_ret[b] += exp_val
                s_all[b] += exp_val
        else:
            for b in range(idx + 1):
                n_term[b] += 1
                s_all[b] += exp_val
        self.total_obs += 1
        self.total_wait_s += w


class ToolWaitHistogram:
    """Per-tool empirical survival tracker with O(1) conditional moments.

    Computes Barter Eqs. (8) and (10):
        ``q_j = Pr(Y_j = 1 | T_j >= e)``
        ``kappa_j = E[exp(-(T_j - e) / h) * Y_j | T_j >= e]``
        ``mu_j = E[integral_0^{T_j - e} exp(-u / h) du | T_j >= e]``
    using precomputed suffix sums so online decisions never scan raw histories.
    """

    __slots__ = ("horizon_s", "_inv_h", "prior_return_prob", "_tools", "_global", "_prior_cache")

    def __init__(
        self,
        horizon_s: float = DEFAULT_HORIZON_S,
        prior_return_prob: float = _FALLBACK_PRIOR_RETURN_PROB,
    ) -> None:
        self.horizon_s = horizon_s if horizon_s > 0.0 else DEFAULT_HORIZON_S
        self._inv_h = 1.0 / self.horizon_s
        self.prior_return_prob = prior_return_prob
        self._tools: dict[str, _ToolSurvivalBuckets] = {}
        self._global = _ToolSurvivalBuckets()
        self._prior_cache: dict[str, tuple[float, float, float]] = {}

    def observe(self, tool_name: str, wait_s: float, *, returned: bool = True) -> None:
        """Record one completed tool wait (returning or terminating)."""
        key = (tool_name or "default").strip().lower() or "default"
        buckets = self._tools.get(key)
        if buckets is None:
            buckets = _ToolSurvivalBuckets()
            self._tools[key] = buckets
        buckets.record(wait_s, returned, self.horizon_s)
        self._global.record(wait_s, returned, self.horizon_s)

    def _prior_moments(self, key: str) -> tuple[float, float, float]:
        cached = self._prior_cache.get(key)
        if cached is not None:
            return cached
        mean_s = _DEFAULT_TOOL_PRIORS_S.get(key)
        if mean_s is None:
            for prefix, val in _DEFAULT_TOOL_PRIORS_S.items():
                if prefix in key:
                    mean_s = val
                    break
            else:
                mean_s = _FALLBACK_PRIOR_MEAN_S
        h = self.horizon_s
        q = self.prior_return_prob
        # Exponential survival prior with mean `mean_s`.
        inv_denom = 1.0 / (h + mean_s)
        kappa = q * h * inv_denom
        mu = h * mean_s * inv_denom
        res = (q, kappa, mu)
        self._prior_cache[key] = res
        return res

    def conditional_moments(
        self, tool_name: str | None, elapsed_s: float
    ) -> tuple[float, float, float]:
        """Return ``(q_j, kappa_j, mu_j)`` conditioned on tool and elapsed wait."""
        tools = self._tools
        if tool_name is None:
            key = "default"
            buckets = tools.get("default")
        else:
            buckets = tools.get(tool_name)
            if buckets is not None:
                key = tool_name
            else:
                key = tool_name.strip().lower() or "default"
                buckets = tools.get(key)
        if buckets is None or buckets.total_obs < 3:
            buckets = self._global if self._global.total_obs >= 3 else None
        if buckets is None:
            return self._prior_moments(key)

        e = elapsed_s if elapsed_s > 0.0 else 0.0
        idx = bisect_right(_BUCKET_EDGES, e) - 1
        if idx < 0:
            idx = 0
        n_ret = buckets.n_ret_ge[idx]
        n_tot = n_ret + buckets.n_term_ge[idx]
        if n_tot < 3:
            return self._prior_moments(key)

        h = self.horizon_s
        # Factor exp(-(t - e) / h) = exp(e / h) * exp(-t / h) for exact O(1) lookup.
        e_over_h = e * self._inv_h
        scale = math.exp(e_over_h) if e_over_h < 50.0 else 1.0
        inv_n = 1.0 / n_tot
        q_emp = n_ret * inv_n
        kappa_emp = scale * (buckets.sum_exp_ret_ge[idx] * inv_n)
        if kappa_emp > q_emp:
            kappa_emp = q_emp
        elif kappa_emp < 0.0:
            kappa_emp = 0.0
        exp_all = scale * (buckets.sum_exp_all_ge[idx] * inv_n)
        if exp_all > 1.0:
            exp_all = 1.0
        elif exp_all < 0.0:
            exp_all = 0.0
        mu_emp = h * (1.0 - exp_all)

        # Smooth small-sample tails with weak prior weight (alpha = 1.0).
        p_q, p_k, p_m = self._prior_cache.get(key) or self._prior_moments(key)
        w = n_tot / (n_tot + 1.0)
        omw = 1.0 - w
        q = w * q_emp + omw * p_q
        kappa = w * kappa_emp + omw * p_k
        if kappa > q:
            kappa = q
        mu = w * mu_emp + omw * p_m
        return (q, kappa, mu)

    def clear(self) -> None:
        self._tools.clear()
        self._global = _ToolSurvivalBuckets()


@dataclass(slots=True)
class WorkflowProgress:
    """Cross-turn workflow progress accounting (Barter Eqs. 3-5).

    ``eligible_wait_s`` accumulates across turns and NEVER resets on turn
    completion or tool return. ``useful_service_s`` excludes wasted re-prefill.
    """

    workflow_id: str
    eligible_wait_s: float = 0.0
    useful_service_s: float = 0.0
    completed_turns: int = 0
    reprefill_s: float = 0.0

    def weight(self, tau_s: float = DEFAULT_TAU_S) -> float:
        return 1.0 + self.eligible_wait_s / (self.useful_service_s + tau_s)


@dataclass(slots=True)
class ReadyWorkflow:
    """A ready LLM turn waiting for slot admission."""

    workflow_id: str
    prefix_hash: str
    prompt_tokens: int
    reusable_prefix_tokens: int = 0
    eligible_wait_s: float = 0.0
    useful_service_s: float = 0.0
    recovery_unit_bytes: int = 0
    is_hybrid_gdn: bool = True
    role: str | None = None
    session_id: str | None = None


@dataclass(slots=True)
class SlotRecoveryUnit:
    """Snapshot of one llama-server slot's FlashStates recovery unit."""

    slot_id: int
    prefix_hash: str = ""
    workflow_id: str | None = None
    cached_tokens: int = 0
    shared_prefix_tokens: int = 0
    recovery_unit_bytes: int = 0
    is_hybrid_gdn: bool = True
    in_flight: bool = False
    tool_pending: bool = False
    tool_name: str | None = None
    tool_wait_start: float | None = None
    workflow_eligible_wait_s: float = 0.0
    workflow_useful_service_s: float = 0.0
    lru_rank: int = 0


@dataclass(frozen=True, slots=True)
class ReclamationPlan:
    """Whole-slot reclamation plan (arbitrary GDN suffix cuts forbidden)."""

    victim_slot_id: int | None
    eviction_granularity: str = "whole_slot"  # "none" | "whole_slot"
    evicted_tokens: int = 0
    retained_tokens_after_cut: int = 0
    is_hybrid_gdn: bool = True


def validate_reclamation_plan(
    plan: ReclamationPlan,
    slot: SlotRecoveryUnit | None = None,
) -> None:
    """Enforce whole-recovery-unit eviction; forbid arbitrary GDN suffix truncation."""
    if plan.eviction_granularity == "none":
        if plan.victim_slot_id is not None:
            raise ValueError("none-granularity plan must not specify victim_slot_id")
        return
    is_gdn = plan.is_hybrid_gdn or (slot is not None and slot.is_hybrid_gdn)
    if plan.eviction_granularity != "whole_slot" or plan.retained_tokens_after_cut != 0:
        if is_gdn:
            raise GDNSuffixTruncationError(
                "Arbitrary GDN suffix truncation is strictly forbidden; "
                "evict the whole recovery unit only "
                f"(got granularity={plan.eviction_granularity!r}, "
                f"retained_tokens_after_cut={plan.retained_tokens_after_cut})"
            )
        raise ValueError(
            "PrefixRouter supports whole_slot eviction only "
            f"(got granularity={plan.eviction_granularity!r}, "
            f"retained_tokens_after_cut={plan.retained_tokens_after_cut})"
        )


def assert_no_gdn_suffix_truncation(
    cached_tokens: int,
    keep_tokens: int,
    *,
    is_hybrid_gdn: bool = True,
) -> None:
    """Guard rejecting partial suffix truncation (``0 < keep_tokens < cached_tokens``)."""
    if 0 < keep_tokens < cached_tokens:
        if is_hybrid_gdn:
            raise GDNSuffixTruncationError(
                f"Arbitrary GDN suffix truncation forbidden: cannot keep "
                f"{keep_tokens}/{cached_tokens} tokens without whole recovery-unit eviction"
            )
        raise ValueError(
            f"Partial suffix truncation forbidden in whole-slot router: "
            f"keep_tokens={keep_tokens}, cached_tokens={cached_tokens}"
        )


@dataclass(frozen=True, slots=True)
class JointAdmissionDecision:
    """Result of one whole-slot joint ``(ready, victim)`` valuation step."""

    action: str  # "admit_hit" | "admit_free" | "admit_evict" | "defer"
    workflow_id: str | None
    slot_id: int | None
    margin: float
    opportunity: float
    reclamation_cost: float
    plan: ReclamationPlan
    ttl_protected_slots: tuple[int, ...] = ()
    evaluated_pairs: int = 0


def evaluate_joint_slot_valuation(
    ready: Sequence[ReadyWorkflow],
    slots: Sequence[SlotRecoveryUnit],
    *,
    now: float,
    histogram: ToolWaitHistogram,
    cost_profile: PrefillCostProfile,
    tau_s: float = DEFAULT_TAU_S,
    pressure_lambda: float = DEFAULT_PRESSURE_LAMBDA,
    exec_delay_gamma: float = DEFAULT_EXEC_DELAY_GAMMA,
    short_wait_ttl_s: float = SHORT_WAIT_TTL_S,
    max_ready_candidates: int = MAX_READY_CANDIDATES,
    allow_defer: bool = True,
) -> JointAdmissionDecision:
    """Evaluate whole-slot joint ``(ready, victim)`` pairs in ``< 50 us``.

    Implements Barter Eqs. (5)-(18) and Algorithm 1 specialized to whole-slot
    FlashStates recovery units:
    1. Prefix hit on an idle slot (including a workflow returning to its own
       TTL-held slot) or empty free slot takes ordinary zero-eviction admission.
    2. Under full slot contention, excludes in-flight slots and ``< 1 s``
       short-wait TTL-protected tool-pending slots from eviction.
    3. Scores each legal ``(ready i, victim v)`` pair via ``M_i(v) = O_i - C_i(v)``
       using O(1)-adjusted pairwise contention around a single per-decision
       precomputation.
    4. Defers when no legal victim exists or when best ``M_i(v) <= 0`` (and
       deferral is permitted).
    """
    if not ready or not slots:
        return JointAdmissionDecision(
            action="defer",
            workflow_id=None,
            slot_id=None,
            margin=0.0,
            opportunity=0.0,
            reclamation_cost=0.0,
            plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
            ttl_protected_slots=(),
            evaluated_pairs=0,
        )

    c0 = cost_profile.base_overhead_s
    c1 = cost_profile.linear_s_per_tok
    c2 = cost_profile.quad_s_per_tok2
    inv_bw = (
        1.0 / cost_profile.state_restore_bw_bps
        if cost_profile.state_restore_bw_bps > 0.0
        else 0.0
    )

    idle_by_prefix: dict[str, SlotRecoveryUnit] = {}
    free_slots: list[SlotRecoveryUnit] = []
    ttl_protected_ids: list[int] = []
    legal_victims: list[SlotRecoveryUnit] = []
    in_flight_count = 0
    in_flight_omega = 0.0

    for slot in slots:
        if slot.in_flight:
            in_flight_count += 1
            in_flight_omega += 1.0 + slot.workflow_eligible_wait_s / (
                slot.workflow_useful_service_s + tau_s
            )
            continue
        ph = slot.prefix_hash
        if not ph:
            free_slots.append(slot)
            continue
        existing = idle_by_prefix.get(ph)
        if existing is None or slot.cached_tokens > existing.cached_tokens:
            idle_by_prefix[ph] = slot

        if (
            slot.tool_pending
            and slot.tool_wait_start is not None
            and (now - slot.tool_wait_start) < short_wait_ttl_s
        ):
            ttl_protected_ids.append(slot.slot_id)
            continue
        legal_victims.append(slot)

    ttl_tuple = tuple(ttl_protected_ids)

    # Compute Barter reference priority P_i = omega_i / (K_i + tau) and check
    # ordinary no-eviction admissions (prefix hit on idle slot, or free slot).
    best_hit: tuple[float, int, ReadyWorkflow, SlotRecoveryUnit, float] | None = None
    best_free: tuple[float, int, ReadyWorkflow, float] | None = None
    ranked_ready: list[tuple[float, int, ReadyWorkflow, float, float, float]] = []

    for idx, req in enumerate(ready):
        omega_i = 1.0 + req.eligible_wait_s / (req.useful_service_s + tau_s)
        rph = req.prefix_hash
        hit_slot = idle_by_prefix.get(rph) if rph else None
        pt = req.prompt_tokens
        if hit_slot is not None:
            reusable = hit_slot.cached_tokens
            if req.reusable_prefix_tokens > reusable:
                reusable = req.reusable_prefix_tokens
            if pt > reusable:
                d_h = reusable if reusable > 0 else 0
                k_hit = c0 + c1 * (pt - d_h) + c2 * (pt * pt - d_h * d_h)
            else:
                k_hit = 0.0
            p_hit = omega_i / (k_hit + tau_s)
            if best_hit is None or p_hit > best_hit[0]:
                best_hit = (p_hit, -idx, req, hit_slot, k_hit)

        d_i = req.reusable_prefix_tokens if req.reusable_prefix_tokens > 0 else 0
        if pt > d_i:
            k_i = c0 + c1 * (pt - d_i) + c2 * (pt * pt - d_i * d_i)
            if d_i == 0 and req.recovery_unit_bytes > 0:
                k_i += req.recovery_unit_bytes * inv_bw
        else:
            k_i = 0.0
        x_i = k_i + tau_s
        p_i = omega_i / x_i
        ranked_ready.append((p_i, -idx, req, omega_i, k_i, x_i))
        if free_slots and (best_free is None or p_i > best_free[0]):
            best_free = (p_i, -idx, req, k_i)

    # Ordinary no-eviction admission beats displacement (Algorithm 1, baseline f).
    if best_hit is not None:
        _, _, req, hit_slot, k_hit = best_hit
        return JointAdmissionDecision(
            action="admit_hit",
            workflow_id=req.workflow_id,
            slot_id=hit_slot.slot_id,
            margin=k_hit + tau_s,
            opportunity=k_hit + tau_s,
            reclamation_cost=0.0,
            plan=ReclamationPlan(
                victim_slot_id=None,
                eviction_granularity="none",
                is_hybrid_gdn=req.is_hybrid_gdn,
            ),
            ttl_protected_slots=ttl_tuple,
            evaluated_pairs=0,
        )

    if best_free is not None:
        _, _, req, k_free = best_free
        free_slot = min(free_slots, key=lambda s: s.lru_rank)
        return JointAdmissionDecision(
            action="admit_free",
            workflow_id=req.workflow_id,
            slot_id=free_slot.slot_id,
            margin=k_free + tau_s,
            opportunity=k_free + tau_s,
            reclamation_cost=0.0,
            plan=ReclamationPlan(
                victim_slot_id=None,
                eviction_granularity="none",
                is_hybrid_gdn=req.is_hybrid_gdn,
            ),
            ttl_protected_slots=ttl_tuple,
            evaluated_pairs=0,
        )

    # Contention path: all slots are occupied. Respect < 1 s short-wait TTL hold.
    if not legal_victims:
        return JointAdmissionDecision(
            action="defer",
            workflow_id=None,
            slot_id=None,
            margin=0.0,
            opportunity=0.0,
            reclamation_cost=0.0,
            plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
            ttl_protected_slots=ttl_tuple,
            evaluated_pairs=0,
        )

    # Bound candidate ready exploration by descending reference priority P_i.
    if len(ranked_ready) > max_ready_candidates:
        ranked_ready.sort(key=lambda item: (item[0], item[1]), reverse=True)
        cand_ready = ranked_ready[:max_ready_candidates]
    else:
        cand_ready = ranked_ready

    n_ready = len(cand_ready)
    n_victims = len(legal_victims)
    num_slots = len(slots)
    lambda_s = pressure_lambda * (1.0 + len(ready) / (num_slots if num_slots > 0 else 1))

    # Build compact parallel tuples for ready entries (kappa = 1.0).
    r_omega = [item[3] for item in cand_ready]
    r_k = [item[4] for item in cand_ready]
    r_x = [item[5] for item in cand_ready]

    # Build compact parallel tuples for legal whole-slot victims.
    v_omega: list[float] = []
    v_q: list[float] = []
    v_kappa: list[float] = []
    v_dk: list[float] = []
    v_hold: list[float] = []
    cond_moments = histogram.conditional_moments

    for slot in legal_victims:
        if slot.tool_pending:
            elapsed = (
                (now - slot.tool_wait_start)
                if slot.tool_wait_start is not None
                else short_wait_ttl_s
            )
            q_v, kappa_v, mu_v = cond_moments(slot.tool_name, elapsed)
            omega_v = 1.0 + slot.workflow_eligible_wait_s / (
                slot.workflow_useful_service_s + tau_s
            )
            # Whole FlashStates recovery-unit re-prefill penalty (no suffix cut!).
            ct = slot.cached_tokens
            sh = slot.shared_prefix_tokens if slot.shared_prefix_tokens > 0 else 0
            if ct > sh:
                dk_v = c0 + c1 * (ct - sh) + c2 * (ct * ct - sh * sh)
                if sh == 0 and slot.recovery_unit_bytes > 0:
                    dk_v += slot.recovery_unit_bytes * inv_bw
            else:
                dk_v = 0.0
            priv_tokens = ct - sh
            if priv_tokens < 0:
                priv_tokens = 0
            b_priv = priv_tokens * (1.0 / 1024.0) + slot.recovery_unit_bytes * (
                1.0 / 67108864.0
            )
            if b_priv < 1.0:
                b_priv = 1.0
            hold_v = lambda_s * b_priv * mu_v
        else:
            # Completed/unreferenced idle slot: zero future re-prefill cost.
            q_v = 0.0
            kappa_v = 0.0
            omega_v = 1.0
            dk_v = 0.0
            hold_v = 0.0
        v_omega.append(omega_v)
        v_q.append(q_v)
        v_kappa.append(kappa_v)
        v_dk.append(dk_v)
        v_hold.append(hold_v)

    # Precompute admission opportunity O_i (Barter Eqs. 15 & 17) for each ready i.
    # O_i = (Phi_B - Phi_C) - L_i, where L_i models Barter's execution delay
    # Omega_s * e_i * (t_A - t_B) so high-priority / short-preparation requests
    # beat slow dominated requests under Smith's rule.
    omega_ready_sum = 0.0
    for oi in r_omega:
        omega_ready_sum += oi
    in_flight_delay_coeff = (
        (in_flight_omega / num_slots) * (1.0 - exec_delay_gamma) * 0.25
        if in_flight_count > 0 and num_slots > 0
        else 0.0
    )
    exec_delay_coeff = exec_delay_gamma * omega_ready_sum + in_flight_delay_coeff

    opp_by_i: list[float] = [0.0] * n_ready
    for i in range(n_ready):
        oi = r_omega[i]
        xi = r_x[i]
        ki = r_k[i]
        o_val = oi * ki - exec_delay_coeff * ki
        # Pairwise interaction with other ready requests (kappa_k = 1.0).
        for k in range(n_ready):
            if k == i:
                continue
            ok = r_omega[k]
            xk = r_x[k]
            oi_xk = oi * xk
            before = ok * xi
            if oi_xk < before:
                before = oi_xk
            after = ok * tau_s
            if oi_xk < after:
                after = oi_xk
            o_val += before - after
        # Pairwise interaction with pending slots (currently cached: X_v = tau_s).
        for v in range(n_victims):
            kv = v_kappa[v]
            if kv == 0.0:
                continue
            ov = v_omega[v]
            oi_tau = oi * tau_s
            before = ov * xi
            if oi_tau < before:
                before = oi_tau
            after = ov * tau_s
            if oi_tau < after:
                after = oi_tau
            o_val += kv * (before - after)
        opp_by_i[i] = o_val

    # Precompute baseline whole-slot reclamation cost base_c[v] (Barter Eq. 16)
    # before adjusting the single k == i term from X_i to tau_s.
    base_c_by_v: list[float] = [0.0] * n_victims
    for v in range(n_victims):
        qv = v_q[v]
        kv = v_kappa[v]
        if qv == 0.0 and kv == 0.0:
            base_c_by_v[v] = 0.0
            continue
        ov = v_omega[v]
        dkv = v_dk[v]
        xv_evict = dkv + tau_s
        c_val = qv * ov * dkv - v_hold[v]
        if kv > 0.0:
            # Pairwise increase against all ready entries at pre-state X_k.
            for k in range(n_ready):
                ok = r_omega[k]
                xk = r_x[k]
                ov_xk = ov * xk
                ev = ok * xv_evict
                if ov_xk < ev:
                    ev = ov_xk
                kp = ok * tau_s
                if ov_xk < kp:
                    kp = ov_xk
                c_val += kv * (ev - kp)
            # Pairwise increase against other pending slots (at X_k = tau_s).
            ov_tau = ov * tau_s
            for u in range(n_victims):
                if u == v:
                    continue
                ku = v_kappa[u]
                if ku == 0.0:
                    continue
                ou = v_omega[u]
                ev = ou * xv_evict
                if ov_tau < ev:
                    ev = ov_tau
                kp = ou * tau_s
                if ov_tau < kp:
                    kp = ov_tau
                c_val += kv * ku * (ev - kp)
        base_c_by_v[v] = c_val

    # Jointly evaluate all R x V pairs in O(1) per pair.
    best_margin = -math.inf
    best_p = -math.inf
    best_neg_lru = -1_000_000
    best_i = 0
    best_v = 0
    best_opp = 0.0
    best_cost = 0.0
    evaluated = n_ready * n_victims
    v_lru = [s.lru_rank for s in legal_victims]

    for i in range(n_ready):
        oi = r_omega[i]
        xi = r_x[i]
        p_i = cand_ready[i][0]
        o_i = opp_by_i[i]
        oi_tau = oi * tau_s
        for v in range(n_victims):
            kv = v_kappa[v]
            c_iv = base_c_by_v[v]
            if kv > 0.0:
                # Adjust only the single k == i term (X_i -> tau_s in branch C/A).
                ov = v_omega[v]
                oi_ev = oi * (v_dk[v] + tau_s)
                ov_xi = ov * xi
                ov_tau = ov * tau_s
                old_term = (oi_ev if oi_ev < ov_xi else ov_xi) - (
                    oi_tau if oi_tau < ov_xi else ov_xi
                )
                new_term = (oi_ev if oi_ev < ov_tau else ov_tau) - (
                    oi_tau if oi_tau < ov_tau else ov_tau
                )
                c_iv += kv * (new_term - old_term)
            margin = o_i - c_iv
            if margin > best_margin or (
                margin == best_margin
                and (p_i > best_p or (p_i == best_p and -v_lru[v] > best_neg_lru))
            ):
                best_margin = margin
                best_p = p_i
                best_neg_lru = -v_lru[v]
                best_i = i
                best_v = v
                best_opp = o_i
                best_cost = c_iv

    chosen_req = cand_ready[best_i][2]
    chosen_slot = legal_victims[best_v]

    # Admission gate: require positive margin M_i(v) > 0 unless deferral is
    # disabled or the victim is an idle completed slot (zero re-prefill cost).
    if best_margin > 0.0 or not allow_defer or (not chosen_slot.tool_pending):
        plan = ReclamationPlan(
            victim_slot_id=chosen_slot.slot_id,
            eviction_granularity="whole_slot",
            evicted_tokens=chosen_slot.cached_tokens,
            retained_tokens_after_cut=0,
            is_hybrid_gdn=chosen_slot.is_hybrid_gdn,
        )
        return JointAdmissionDecision(
            action="admit_evict",
            workflow_id=chosen_req.workflow_id,
            slot_id=chosen_slot.slot_id,
            margin=best_margin,
            opportunity=best_opp,
            reclamation_cost=best_cost,
            plan=plan,
            ttl_protected_slots=ttl_tuple,
            evaluated_pairs=evaluated,
        )

    return JointAdmissionDecision(
        action="defer",
        workflow_id=None,
        slot_id=None,
        margin=best_margin,
        opportunity=best_opp,
        reclamation_cost=best_cost,
        plan=ReclamationPlan(victim_slot_id=None, eviction_granularity="none"),
        ttl_protected_slots=ttl_tuple,
        evaluated_pairs=evaluated,
    )
