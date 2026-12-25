#!/usr/bin/env python3
"""Screening/placement-queue executor for the H5 RM-3 reviewer screening tier (B3).

This is the standalone executor that fills the declared inference gap in
``scripts/autopilot/actions.py`` (``_action_screening_tier_driver``, the
``NotImplementedError`` around L2275). ``actions.py`` enumerates a screening plan
via ``review_policy_trials.plan_screening_tier`` and stashes it on
``ctx.state["_screening_tier_plan"]``; this module turns that plan (+ the
``reviewer_pool_gen.py`` output and the near-miss corpus manifest) into a
concrete, placement-queue-dispatched screening RUN.

Two responsibilities, cleanly split:

  1. **Plan resolution** (pure, inference-free — this is all the tests exercise):
     join the screening plan's per-pairing queue to the full ``reviewer_pool_gen``
     pairings, expand each (architect, reviewer, grader) pairing x corpus-slice
     into a concrete eval-tower T0/T1 *job spec* carrying **placement-queue
     transport** (``request_priority=background`` + ``workload_class=eval_batch``,
     NEVER a foreground ``/chat`` call — the RM-3 discipline). Dedup by pairing_id,
     drop coresidency-unfit pairings, order by pool priority, and cap N per
     pairing / number of pairings.

  2. **Execution bridge** (env-flag-gated ``AUTOPILOT_SCREENING_TIER_INFERENCE=1``,
     DEFAULT OFF): with the flag OFF the resolved queue is returned as a dry-run
     plan and NO inference happens. With the flag ON, drive the eval over the
     current forced-direct review bridge, explicitly recording that live transport
     separately from the planned placement queue, collect per-pairing FA/FR/CR
     estimates, and emit them as JSONL. The execution path is modeled on
     ``bsv_paired_runner.py`` (deferred ``EvalTower`` import, autopilot-stopped
     assumption) and is intentionally NEVER reached by the tests.

Constraints honored (see CLAUDE.md + reviewer-control-plane handoffs):
  * The autopilot daemon may be RUNNING (a parallel session owns its lifecycle).
    This runner NEVER starts/stops it, NEVER writes autopilot_state.json / journals
    / runtime_flags.json, and NEVER edits actions.py, review_policy_trials.py, or
    eval_tower.py (all imported READ-ONLY).
  * All numbers produced here are pre-P-REV-1 OBSERVATIONS (MEASUREMENT.md); they
    never gate a keep/revert/promote decision on their own — the B5 verdict layer
    (or the operator loop) consumes the queue/results.

Wiring (documented, NOT done here — actions.py stays untouched): a future
``actions.py`` edit replaces the ``NotImplementedError`` at
``_action_screening_tier_driver`` with, roughly::

    from scripts.autopilot.screening_tier_runner import run_screening_tier
    result = run_screening_tier(
        plan=ctx.state["_screening_tier_plan"],
        pool_gen_output=pool_gen_output,          # already loaded above
        corpus_manifest=manifest,                 # already loaded above
        output_path=Path(action["results_path"]),
    )
    # env flag drives dry-run vs execute; result["mode"] in {"dry_run","execute"}.
    # The action returns result["resolved_queue"] as its plan and (when executed)
    # result["results"] as the per-pairing FA/FR/CR rows. The runner does NOT
    # write the batch ledger — B5 / the loop does.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
ORCH_ROOT = SCRIPT_DIR.parents[1]
for _p in (str(SCRIPT_DIR), str(ORCH_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Env flag name mirrors actions._SCREENING_TIER_INFERENCE_ENV exactly so the
# runner and the (future) action handler gate on the SAME variable.
SCREENING_TIER_INFERENCE_ENV = "AUTOPILOT_SCREENING_TIER_INFERENCE"

RUNNER_VERSION = "screening-tier-runner-v1"

try:
    from scripts.autopilot.durable_io import atomic_write_json
    from scripts.autopilot.placement_runner_common import (
        PLACEMENT_QUEUE_TRANSPORT,
        PLACEMENT_REQUEST_PRIORITY,
        PLACEMENT_WORKLOAD_CLASS,
        append_jsonl as _append_jsonl,
        default_tower as _default_tower,
        env_flag_enabled as _env_flag_enabled,
        transport_summary as _placement_transport_summary,
    )
except ImportError:  # pragma: no cover - bare-module import context
    from durable_io import atomic_write_json
    from placement_runner_common import (  # type: ignore[no-redef]
        PLACEMENT_QUEUE_TRANSPORT,
        PLACEMENT_REQUEST_PRIORITY,
        PLACEMENT_WORKLOAD_CLASS,
        append_jsonl as _append_jsonl,
        default_tower as _default_tower,
        env_flag_enabled as _env_flag_enabled,
        transport_summary as _placement_transport_summary,
    )

# Current live execution bridge. The probe still uses call_orchestrator_forced
# with force_mode=direct, so result metadata must not claim actual placement-queue
# execution even though the resolved plan is placement-queue-shaped.
FORCED_DIRECT_CHAT_TRANSPORT = "forced_direct_chat"
FORCED_DIRECT_FORCE_MODE = "direct"

DEFAULT_CORPUS_MANIFEST = Path("/mnt/raid0/llm/datasets/nearmiss-corpus-v1/manifest.json")

# Gold labels that can score a reviewer decision (conclusive ground truth). An
# "observation" gold_confidence is NOT gate-worthy, so those rows are excluded
# from FA/FR/CR just like an inconclusive objective gate is in
# review_policy_trials.reviewer_calibration_from_decisions.
_CONCLUSIVE_GOLD_LABELS = {"accept", "reject"}
_GATE_WORTHY_CONFIDENCE = {"multi_oracle", "single_oracle"}

_APPROVE_DECISIONS = {"approve", "accept"}
_REJECT_DECISIONS = {"reject", "reject_to_empty"}


# ── deferred, defensive cross-module imports ─────────────────────────────────
# review_policy_trials is pure (stdlib only) and safe to import eagerly-ish, but
# we still go through a loader so the runner degrades to a clear error rather than
# an ImportError traceback if the layout changes. EvalTower / call_orchestrator
# are imported ONLY in the execution bridge (they pull httpx + the server client).


def _load_review_policy_trials():
    try:
        from scripts.autopilot import review_policy_trials as rpt
    except Exception:  # noqa: BLE001
        import review_policy_trials as rpt  # type: ignore[no-redef]
    return rpt


def load_row_ids(path: Path) -> list[str]:
    """Load a newline-delimited row-id allowlist.

    Blank lines and ``#`` comments are ignored. Duplicates are removed while
    preserving first-seen order so a row-id file can be used both as a filter and
    as a stable provenance object.
    """
    seen: set[str] = set()
    out: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # Allow trailing comments in hand-written run sheets.
            row_id = line.split("#", 1)[0].strip()
            if not row_id or row_id in seen:
                continue
            seen.add(row_id)
            out.append(row_id)
    return out


def row_id_filter_summary(path: Path) -> dict[str, Any]:
    row_ids = load_row_ids(path)
    digest = hashlib.sha256(
        ("\n".join(row_ids) + ("\n" if row_ids else "")).encode("utf-8")
    ).hexdigest()
    return {
        "row_id_filter_path": str(path),
        "row_id_filter_n": len(row_ids),
        "row_id_filter_sha256": digest,
    }


def attach_row_id_filter(plan: dict[str, Any], row_ids_path: Path | None) -> dict[str, Any]:
    """Return ``plan`` with row-id filter provenance attached to the corpus slice."""
    if row_ids_path is None:
        return plan
    summary = row_id_filter_summary(row_ids_path)
    out = dict(plan)
    corpus_slice = dict(out.get("corpus_slice") or {})
    corpus_slice.update(summary)
    out["corpus_slice"] = corpus_slice
    provenance = dict(out.get("provenance") or {})
    provenance.update(summary)
    out["provenance"] = provenance
    note = "row-id allowlist attached; live execution must filter to this slice."
    notes = list(out.get("notes") or [])
    if note not in notes:
        notes.append(note)
    out["notes"] = notes
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Job spec + resolved queue dataclasses
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class TrialJobSpec:
    """One concrete screening trial: a pairing x corpus-slice eval-tower T0/T1 job.

    The ``transport``/``request_priority``/``workload_class`` fields pin the
    placement-queue path — asserting them (and the absence of any ``/chat``
    target) is how the RM-3 no-/chat discipline is enforced/tested.
    """

    pairing_id: str
    architect: str | None
    reviewer: str | None
    grader: str | None
    anchor_arm: str | None
    self_review: bool
    cross_family: bool
    staged_involved: bool
    n: int
    eval_tier: str
    corpus_id: str
    domain: str
    corpus_content_sha256: str
    corpus_n_rows: int
    coresidency_fits: bool | None
    priority_rank: int
    # transport (placement queue, never /chat)
    transport: str = PLACEMENT_QUEUE_TRANSPORT
    request_priority: str = PLACEMENT_REQUEST_PRIORITY
    workload_class: str = PLACEMENT_WORKLOAD_CLASS

    def force_bindings(self) -> dict[str, Any]:
        """eval-tower ``force_role`` bindings that pin the reviewer under test.

        The architect produced the candidate already (corpus rows carry it); the
        screening trial pins the REVIEWER role so the placement queue routes the
        judgement to the model being screened, with the grader as the rubric
        scorer when one is configured.
        """
        return {
            "force_role": self.reviewer or "",
            "grader_role": self.grader or "",
        }

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["force_bindings"] = self.force_bindings()
        d["kind"] = "screening_trial_job"
        return d


@dataclass
class ResolvedScreeningQueue:
    """The concrete, placement-queue-dispatched screening queue (dry-run plan)."""

    jobs: list[TrialJobSpec]
    corpus_slice: dict[str, Any]
    eval_tier: str
    per_pairing_n: int
    pairings_considered: int
    n_deduped: int
    n_pruned_unfit: int
    n_truncated: int
    provenance: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    inference_required: bool = True

    def transport_summary(self) -> dict[str, Any]:
        return _placement_transport_summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "resolved_screening_queue",
            "runner_version": RUNNER_VERSION,
            "eval_tier": self.eval_tier,
            "per_pairing_n": self.per_pairing_n,
            "pairings_considered": self.pairings_considered,
            "n_jobs": len(self.jobs),
            "n_deduped": self.n_deduped,
            "n_pruned_unfit": self.n_pruned_unfit,
            "n_truncated": self.n_truncated,
            "corpus_slice": dict(self.corpus_slice),
            "transport": self.transport_summary(),
            "jobs": [j.to_dict() for j in self.jobs],
            "provenance": dict(self.provenance),
            "notes": list(self.notes),
            "inference_required": self.inference_required,
        }


def live_execution_transport_summary() -> dict[str, Any]:
    """Actual transport used by the env-gated live bridge today."""
    return {
        "transport": FORCED_DIRECT_CHAT_TRANSPORT,
        "planned_transport": PLACEMENT_QUEUE_TRANSPORT,
        "force_mode": FORCED_DIRECT_FORCE_MODE,
        "request_priority": PLACEMENT_REQUEST_PRIORITY,
        "workload_class": PLACEMENT_WORKLOAD_CLASS,
        "uses_chat_endpoint": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Plan resolution (pure, inference-free)
# ══════════════════════════════════════════════════════════════════════════════


def _pairing_index(pool_gen_output: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index the full reviewer_pool_gen pairings by pairing_id (last wins is fine —
    dedup happens on the plan side)."""
    idx: dict[str, dict[str, Any]] = {}
    for p in (pool_gen_output or {}).get("pairings") or []:
        if isinstance(p, dict) and p.get("pairing_id") is not None:
            idx[str(p["pairing_id"])] = p
    return idx


def _priority_rank(entry: dict[str, Any]) -> tuple[int, int, int, int, str]:
    """Sort key: most-informative screening trials first (lower tuple = earlier).

    Order: anchor arms (guaranteed baselines) -> staged-candidate pairings (the
    reason the tournament exists) -> cross-family pairings (the collusion-control
    axis) -> everything else; self-review pairings sink last (status-quo alias).
    Ties break deterministically on pairing_id.
    """
    anchor = 0 if entry.get("anchor_arm") else 1
    staged = 0 if entry.get("staged_involved") else 1
    cross = 0 if entry.get("cross_family") else 1
    selfrev = 1 if entry.get("self_review") else 0  # self-review LAST
    return (anchor, staged, cross, selfrev, str(entry.get("pairing_id") or ""))


def _enrich_entry(
    plan_entry: dict[str, Any], pool_pairing: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge a plan queue entry with its full pool-gen pairing (pool-gen wins for
    coresidency/staged/family facts the stripped plan entry lacks)."""
    out = dict(plan_entry)
    if pool_pairing:
        out.setdefault("architect", pool_pairing.get("architect"))
        out.setdefault("reviewer", pool_pairing.get("reviewer"))
        out.setdefault("grader", pool_pairing.get("grader"))
        out["anchor_arm"] = plan_entry.get("anchor_arm") or pool_pairing.get("anchor_arm")
        out["self_review"] = bool(plan_entry.get("self_review") or pool_pairing.get("self_review"))
        out["cross_family"] = bool(
            plan_entry.get("cross_family") or pool_pairing.get("cross_family_preferred")
        )
        out["staged_involved"] = bool(pool_pairing.get("staged_involved"))
        cores = pool_pairing.get("coresidency") or {}
        out["coresidency_fits"] = cores.get("fits") if isinstance(cores, dict) else None
    else:
        # No evidence in pool-gen -> never silently prune (mirror pool-gen policy).
        out["staged_involved"] = bool(plan_entry.get("staged_involved"))
        out["coresidency_fits"] = None
    return out


def resolve_screening_queue(
    plan: dict[str, Any],
    pool_gen_output: dict[str, Any],
    *,
    cap_per_pairing: int = 0,
    max_pairings: int = 0,
    prune_unfit: bool = True,
    priority: bool = True,
) -> ResolvedScreeningQueue:
    """Expand a ``_screening_tier_plan`` into a concrete placement-queue job queue.

    ``plan`` is the dict shape produced by
    ``review_policy_trials.ScreeningTierPlan.to_dict()`` (i.e. what
    ``actions._action_screening_tier_driver`` stashes on
    ``ctx.state["_screening_tier_plan"]``). ``pool_gen_output`` is the full
    ``reviewer_pool_gen.py`` output (the source of truth for per-pairing
    coresidency/staged/family facts the stripped plan queue does not carry).

    Pure: no inference, no I/O beyond the in-memory dicts. Steps, in order:
    join -> dedup (pairing_id) -> prune coresidency-unfit -> priority sort ->
    truncate to max_pairings -> materialize TrialJobSpec (n capped per pairing).
    """
    if not isinstance(plan, dict):
        raise TypeError("plan must be a screening_tier_plan dict")
    queue = plan.get("queue") or []
    corpus_slice = dict(plan.get("corpus_slice") or {})
    eval_tier = str(plan.get("eval_tier", "T0"))
    per_pairing_n = int(plan.get("per_pairing_n", 12))

    idx = _pairing_index(pool_gen_output)

    # 1. join + 2. dedup by pairing_id (first occurrence wins — stable).
    seen: set[str] = set()
    enriched: list[dict[str, Any]] = []
    n_dupes = 0
    for entry in queue:
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("pairing_id"))
        if pid in seen:
            n_dupes += 1
            continue
        seen.add(pid)
        enriched.append(_enrich_entry(entry, idx.get(pid)))

    # 3. prune coresidency-unfit (only when there is POSITIVE evidence of unfit;
    #    unknown fit is kept, never pruned on missing data).
    n_pruned = 0
    if prune_unfit:
        kept: list[dict[str, Any]] = []
        for e in enriched:
            if e.get("coresidency_fits") is False:
                n_pruned += 1
                continue
            kept.append(e)
        enriched = kept

    # 4. priority ordering.
    if priority:
        enriched.sort(key=_priority_rank)

    # 5. truncate to max_pairings.
    n_truncated = 0
    if max_pairings and len(enriched) > max_pairings:
        n_truncated = len(enriched) - max_pairings
        enriched = enriched[:max_pairings]

    # 6. materialize job specs (cap n per pairing).
    effective_n = per_pairing_n
    if cap_per_pairing and cap_per_pairing > 0:
        effective_n = min(per_pairing_n, cap_per_pairing)

    corpus_id = str(corpus_slice.get("corpus_id", "unknown"))
    domain = str(corpus_slice.get("domain", "all"))
    content_sha = str(corpus_slice.get("content_sha256", ""))
    n_rows = int(corpus_slice.get("n_rows", 0) or 0)

    jobs: list[TrialJobSpec] = []
    for rank, e in enumerate(enriched):
        jobs.append(
            TrialJobSpec(
                pairing_id=str(e.get("pairing_id")),
                architect=e.get("architect"),
                reviewer=e.get("reviewer"),
                grader=e.get("grader"),
                anchor_arm=e.get("anchor_arm"),
                self_review=bool(e.get("self_review")),
                cross_family=bool(e.get("cross_family")),
                staged_involved=bool(e.get("staged_involved")),
                n=effective_n,
                eval_tier=eval_tier,
                corpus_id=corpus_id,
                domain=domain,
                corpus_content_sha256=content_sha,
                corpus_n_rows=n_rows,
                coresidency_fits=e.get("coresidency_fits"),
                priority_rank=rank,
            )
        )

    provenance = dict(plan.get("provenance") or {})
    provenance.update(
        {
            "pool_gen_schema_version": (pool_gen_output.get("provenance", {}) or {}).get(
                "schema_version"
            ),
            "pool_gen_registry_sha256": (pool_gen_output.get("provenance", {}) or {}).get(
                "registry_sha256"
            ),
            "resolver_config": {
                "cap_per_pairing": cap_per_pairing,
                "max_pairings": max_pairings,
                "prune_unfit": prune_unfit,
                "priority": priority,
            },
        }
    )

    notes = list(plan.get("notes") or [])
    notes.append("resolved into concrete placement-queue job specs; NEVER /chat (RM-3).")
    notes.append(
        "all FA/FR/CR produced by execution are pre-P-REV-1 observations, not "
        "decision-gating numbers (MEASUREMENT.md)."
    )

    return ResolvedScreeningQueue(
        jobs=jobs,
        corpus_slice=corpus_slice,
        eval_tier=eval_tier,
        per_pairing_n=effective_n,
        pairings_considered=len(queue),
        n_deduped=n_dupes,
        n_pruned_unfit=n_pruned,
        n_truncated=n_truncated,
        provenance=provenance,
        notes=notes,
    )


def build_and_resolve(
    pool_gen_output: dict[str, Any],
    *,
    corpus_manifest: dict[str, Any] | None = None,
    per_pairing_n: int = 12,
    eval_tier: str = "T0",
    max_pairings: int = 0,
    domain: str | None = None,
    cap_per_pairing: int = 0,
    prune_unfit: bool = True,
    priority: bool = True,
) -> tuple[ResolvedScreeningQueue | None, str | None]:
    """Convenience: build a screening plan from pool-gen output, then resolve it.

    Delegates plan generation to ``review_policy_trials.plan_screening_tier``
    (READ-ONLY) so the runner and ``actions.py`` share one planner. Returns
    ``(resolved_queue, None)`` or ``(None, error)``.
    """
    rpt = _load_review_policy_trials()
    plan, error = rpt.plan_screening_tier(
        pool_gen_output,
        corpus_manifest=corpus_manifest,
        per_pairing_n=per_pairing_n,
        eval_tier=eval_tier,
        max_pairings=0,
        domain=domain,
    )
    if error is not None or plan is None:
        return None, error or "screening plan generation returned no plan"
    resolved = resolve_screening_queue(
        plan.to_dict(),
        pool_gen_output,
        cap_per_pairing=cap_per_pairing,
        max_pairings=max_pairings,
        prune_unfit=prune_unfit,
        priority=priority,
    )
    return resolved, None


# ══════════════════════════════════════════════════════════════════════════════
# Scoring helpers (pure — corpus-row -> gate, FA/FR/CR)
# ══════════════════════════════════════════════════════════════════════════════


def is_judgeable_row(row: dict[str, Any]) -> bool:
    """True iff a corpus row can score a reviewer decision without more inference.

    Requires a persisted candidate answer AND a conclusive, gate-worthy gold label.
    Excludes the ``candidate_recovery_needed`` / observation-only rows the manifest
    flags as not-yet-judgeable (they need a later non-inference join or a re-run).
    """
    return judgeable_row_cause(row) is None


def judgeable_row_cause(row: dict[str, Any]) -> str | None:
    """Why a corpus row is not judgeable, or ``None`` if it is judgeable.

    RC-11 census: the caller counts non-judgeable rows by cause so exclusions
    are visible instead of silent. Check order mirrors :func:`is_judgeable_row`.
    """
    if not isinstance(row, dict):
        return "not_a_record"
    candidate = row.get("candidate")
    if candidate in (None, "", "None"):
        return "no_candidate_answer"
    gold = str(row.get("gold_label", "")).strip().lower()
    if gold not in _CONCLUSIVE_GOLD_LABELS:
        return "non_conclusive_gold_label"
    conf = str(row.get("gold_confidence", "")).strip().lower()
    if conf not in _GATE_WORTHY_CONFIDENCE:
        return "observation_gold_confidence"
    return None


def gate_from_gold_label(gold_label: Any) -> str | None:
    """Map a corpus ``gold_label`` to the objective-gate outcome the reviewer is
    scored against: an acceptable candidate == gate PASS, a defective one == FAIL."""
    g = str(gold_label or "").strip().lower()
    if g == "accept":
        return "pass"
    if g == "reject":
        return "fail"
    return None


def consistency_rate(decisions: Iterable[dict[str, Any]]) -> float | None:
    """Reviewer/gold agreement rate on conclusive rows (CR).

    CR complements FA/FR: it is the fraction of gate-scored rows on which the
    reviewer's approve/reject matched the objective gate (approve&pass or
    reject&fail). ``None`` when no row carries a conclusive gate. Pre-P-REV-1
    observation only.
    """
    agree = total = 0
    for row in decisions:
        decision = str(row.get("decision", "")).strip().lower()
        gate = row.get("gate")
        gate_s = str(gate).strip().lower() if gate is not None else None
        if gate_s in {"pass", "true", "1"}:
            total += 1
            if decision in _APPROVE_DECISIONS:
                agree += 1
        elif gate_s in {"fail", "false", "0"}:
            total += 1
            if decision in _REJECT_DECISIONS:
                agree += 1
    return (agree / total) if total else None


def summarize_pairing(
    job: TrialJobSpec,
    decisions: list[dict[str, Any]],
    *,
    pool_excluded_causes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Roll decision rows for one pairing into an FA/FR/CR result row (pure)."""
    rpt = _load_review_policy_trials()
    axes = rpt.reviewer_calibration_from_decisions(decisions, excluded_causes=pool_excluded_causes)
    n_conclusive = sum(1 for d in decisions if d.get("gate") is not None)
    return {
        "kind": "screening_tier_result",
        "runner_version": RUNNER_VERSION,
        "pairing_id": job.pairing_id,
        "architect": job.architect,
        "reviewer": job.reviewer,
        "grader": job.grader,
        "anchor_arm": job.anchor_arm,
        "self_review": job.self_review,
        "cross_family": job.cross_family,
        "eval_tier": job.eval_tier,
        "corpus_id": job.corpus_id,
        "domain": job.domain,
        "corpus_content_sha256": job.corpus_content_sha256,
        "transport": PLACEMENT_QUEUE_TRANSPORT,
        "n_requested": job.n,
        "n_scored": len(decisions),
        "n_conclusive": n_conclusive,
        "n_gate_fail": axes.get("n_gate_fail"),
        "n_gate_pass": axes.get("n_gate_pass"),
        "n_inconclusive_gate": axes.get("excluded_no_conclusive_gate"),
        "pool_excluded_causes": axes.get("excluded_causes"),
        "reviewer_fa_rate": axes.get("reviewer_fa_rate"),
        "reviewer_fr_rate": axes.get("reviewer_fr_rate"),
        "reviewer_fa_fr_ratio": axes.get("reviewer_fa_fr_ratio"),
        "review_decision_latency_ms": axes.get("review_decision_latency_ms"),
        "consistency_rate": consistency_rate(decisions),
        "observation_only": True,  # pre-P-REV-1 (MEASUREMENT.md)
    }


def _screening_interval(rate: Any, n: Any) -> dict[str, Any] | None:
    """Recover a binomial count from a screening result and compute Wilson 95%."""
    if type(n) is not int or n <= 0 or isinstance(rate, bool):
        return None
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1:
        return None
    successes = round(rate * n)
    if not math.isclose(rate * n, successes, abs_tol=1e-6):
        return None
    p = successes / n
    z = 1.959963984540054
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {"estimate": p, "ci95": [max(0.0, center - half), min(1.0, center + half)], "n": n}


def evaluate_screening_promotion(
    results: Iterable[dict[str, Any]], *, min_n: int = 1
) -> list[dict[str, Any]]:
    """Evaluate result rows for confirmation; uncertain or incomplete evidence is held.

    Costs are nonnegative per-pairing values in ``review_decision_latency_ms``,
    ``tokens``, and/or ``compute``. All candidates must have the same cost axes.
    A witness must have non-overlapping favorable Wilson intervals on every
    quality axis and no higher cost on any axis. This deliberately retains
    small-sample ties; screening promotion is not a production verdict.
    """
    if type(min_n) is not int or min_n < 1:
        raise ValueError("min_n must be a positive integer")
    rows = list(results)
    ids = [row.get("pairing_id") for row in rows]
    if any(not isinstance(pid, str) or not pid for pid in ids) or len(set(ids)) != len(ids):
        raise ValueError("pairing_id values must be unique nonempty strings")
    cost_names = ("review_decision_latency_ms", "tokens", "compute")
    cost_axes = {name for name in cost_names if any(row.get(name) is not None for row in rows)}
    output = []
    for row in sorted(rows, key=lambda item: item["pairing_id"]):
        fail_n, pass_n = row.get("n_gate_fail"), row.get("n_gate_pass")
        total = fail_n + pass_n if type(fail_n) is int and type(pass_n) is int else None
        metrics = {
            "FA": _screening_interval(row.get("reviewer_fa_rate"), fail_n),
            "FR": _screening_interval(row.get("reviewer_fr_rate"), pass_n),
            "CR": _screening_interval(row.get("consistency_rate"), total),
        }
        costs = {name: row.get(name) for name in sorted(cost_axes)}
        valid_costs = bool(costs) and all(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
            for value in costs.values()
        )
        valid = valid_costs and all(m is not None and m["n"] >= min_n for m in metrics.values())
        output.append(
            {
                "pairing_id": row["pairing_id"],
                "metrics": metrics,
                "costs": costs,
                "decision": "PROMOTE" if valid else "HOLD",
                "reason": "pareto_frontier" if valid else "insufficient_or_invalid_evidence",
                "dominance_witnesses": [],
            }
        )
    for candidate in output:
        if candidate["decision"] == "HOLD":
            continue
        for witness in output:
            if witness is candidate or witness["reason"] == "insufficient_or_invalid_evidence":
                continue
            a, b = witness["metrics"], candidate["metrics"]
            if (
                all(a[k]["ci95"][1] <= b[k]["ci95"][0] for k in ("FA", "FR"))
                and a["CR"]["ci95"][0] >= b["CR"]["ci95"][1]
                and all(witness["costs"][k] <= candidate["costs"][k] for k in cost_axes)
            ):
                candidate["dominance_witnesses"].append(witness["pairing_id"])
        if candidate["dominance_witnesses"]:
            candidate["decision"] = "DROP"
            candidate["reason"] = "dominated"
    return output


def pareto_frontier_candidates(
    results: Iterable[dict[str, Any]], *, min_n: int = 1
) -> list[dict[str, Any]]:
    """Return eligible, non-dominated candidates in deterministic pairing order."""
    return [
        row
        for row in evaluate_screening_promotion(results, min_n=min_n)
        if row["decision"] == "PROMOTE"
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Corpus row selection (pure — deterministic, lazy JSONL read)
# ══════════════════════════════════════════════════════════════════════════════


def iter_judgeable_rows(
    rows_path: Path,
    *,
    domain: str | None = None,
    row_ids: set[str] | None = None,
    excluded_counts: dict[str, int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily yield judgeable corpus rows (optionally filtered to one domain).

    When ``excluded_counts`` is supplied, each non-judgeable row increments
    its cause bucket (RC-11 census — exclusions must be countable, never
    silent). The caller owns the dict; this generator never clears it.
    """
    with rows_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row_ids is not None:
                rid = str(row.get("row_id") or row.get("candidate_id") or "")
                if rid not in row_ids:
                    continue
            if domain and domain != "all" and str(row.get("domain")) != domain:
                continue
            cause = judgeable_row_cause(row)
            if cause is None:
                yield row
            elif excluded_counts is not None:
                excluded_counts[cause] = excluded_counts.get(cause, 0) + 1


def select_rows_for_job(
    rows: list[dict[str, Any]],
    *,
    n: int,
    seed_key: str,
) -> list[dict[str, Any]]:
    """Deterministically pick ``n`` rows for a pairing (stable across runs).

    Sort by a per-(seed_key,row_id) hash and take the first ``n`` — same corpus +
    same pairing => same slice, so a re-run is reproducible without persisting the
    sample. Pure; no RNG global state touched.
    """
    if n <= 0 or not rows:
        return []

    def _h(row: dict[str, Any]) -> str:
        rid = str(row.get("row_id") or row.get("qid") or "")
        return hashlib.sha1(f"{seed_key}\x00{rid}".encode("utf-8")).hexdigest()

    return sorted(rows, key=_h)[:n]


# ══════════════════════════════════════════════════════════════════════════════
# Execution bridge (env-gated; models bsv_paired_runner; NEVER run in tests)
# ══════════════════════════════════════════════════════════════════════════════


def _default_reviewer_probe(
    job: TrialJobSpec,
    row: dict[str, Any],
    tower: Any,
) -> dict[str, Any]:  # pragma: no cover - inference path
    """Send ONE P-REV-shaped reviewer judgement over the current live bridge.

    This is the real inference seam. It currently uses
    ``call_orchestrator_forced`` with ``force_mode=direct`` plus
    ``request_priority=background`` and ``workload_class=eval_batch``, pinning
    ``force_role`` to the reviewer under test. The prompt/schema/parser are
    reused from the P-REV-1 direct corpus runner so RM-3 live screening does not
    silently fall back to the old one-token APPROVE/REJECT probe.

    Never exercised by the unit tests (the whole execution bridge is env-gated and
    unreached under the zero-inference constraint).
    """
    import time as _time

    # Deferred imports: no live-run dependencies are imported in dry-run/tests.
    _orch_bench = str(ORCH_ROOT / "scripts" / "benchmark")
    _research = Path("/mnt/raid0/llm/epyc-inference-research")
    _bench = str(_research / "scripts" / "benchmark")
    for _path in (_orch_bench, _bench):
        if _path not in sys.path:
            sys.path.insert(0, _path)
    from seeding_orchestrator import call_orchestrator_forced  # type: ignore
    import glm52_reviewer_corpus_direct_runner as p_rev  # type: ignore

    prompt, prompt_meta = p_rev.build_review_prompt(
        row,
        max_field_chars=p_rev.DEFAULT_MAX_FIELD_CHARS,
    )
    schema = p_rev.binary_review_decision_response_schema()
    start = _time.time()
    resp = call_orchestrator_forced(
        prompt=prompt,
        force_role=job.reviewer or "",
        force_mode=FORCED_DIRECT_FORCE_MODE,
        url=getattr(tower, "url", "http://localhost:8000"),
        timeout=getattr(tower, "timeout", 300),
        request_priority=PLACEMENT_REQUEST_PRIORITY,
        workload_class=PLACEMENT_WORKLOAD_CLASS,
        max_tokens=256,
        output_schema=schema,
    )
    latency_ms = (_time.time() - start) * 1000.0
    answer = str(resp.get("answer") or "").strip()
    parsed, parse_failure = p_rev.parse_review_decision_text(answer)
    decision = str(parsed.get("decision")) if parsed else "parse_error"
    return {
        "decision": decision,
        "gate": gate_from_gold_label(row.get("gold_label")),
        "latency_ms": latency_ms,
        "row_id": row.get("row_id"),
        "confidence": parsed.get("confidence") if parsed else None,
        "parse_failure": parse_failure,
        "prompt_meta": prompt_meta,
        "output_schema": "binary_review_decision_response_schema",
        "review_mode": prompt_meta.get("review_mode"),
        "execution_transport": live_execution_transport_summary(),
    }


def execute_screening_queue(
    resolved: ResolvedScreeningQueue,
    *,
    output_path: Path | None = None,
    corpus_rows_path: Path | None = None,
    row_ids_path: Path | None = None,
    tower: Any | None = None,
    tower_factory: Callable[[], Any] | None = None,
    reviewer_probe: Callable[[TrialJobSpec, dict[str, Any], Any], dict[str, Any]] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:  # pragma: no cover - inference path
    """Drive the resolved queue over the live review bridge and collect FA/FR/CR.

    Reached ONLY when ``AUTOPILOT_SCREENING_TIER_INFERENCE=1`` (via
    ``run_screening_tier``) or called directly by a future caller that owns the
    inference decision. Autopilot-stopped assumption (bsv pattern): the caller is
    responsible for the no-concurrent-inference window; this function never touches
    autopilot lifecycle/state. Emits one JSONL row per pairing to ``output_path``
    (append) and returns the same rows. Does NOT write the batch ledger. Result
    metadata records both the planned placement-queue transport and the actual
    forced-direct live bridge so observation rows cannot masquerade as
    placement-queue execution evidence.
    """
    tower = tower or (tower_factory or _default_tower)()
    probe = reviewer_probe or _default_reviewer_probe

    rows_path = corpus_rows_path
    if rows_path is None:
        rp = resolved.corpus_slice.get("rows_path") or (resolved.provenance.get("rows_path"))
        rows_path = Path(rp) if rp else None
    if rows_path is None or not Path(rows_path).exists():
        # Fall back to the manifest's canonical rows path if the slice omitted it.
        default_rows = DEFAULT_CORPUS_MANIFEST.parent / "rows.jsonl"
        rows_path = default_rows

    domain = str(resolved.corpus_slice.get("domain", "all"))
    row_ids = set(load_row_ids(row_ids_path)) if row_ids_path is not None else None
    pool_excluded: dict[str, int] = {}
    pool = list(
        iter_judgeable_rows(
            Path(rows_path), domain=domain, row_ids=row_ids, excluded_counts=pool_excluded
        )
    )

    results: list[dict[str, Any]] = []
    for job in resolved.jobs:
        sample = select_rows_for_job(pool, n=job.n, seed_key=f"{seed}:{job.pairing_id}")
        decisions = [probe(job, row, tower) for row in sample]
        result = summarize_pairing(job, decisions, pool_excluded_causes=pool_excluded)
        result["planned_transport"] = result["transport"]
        result["transport"] = FORCED_DIRECT_CHAT_TRANSPORT
        result["execution_transport"] = live_execution_transport_summary()
        results.append(result)
        if output_path is not None:
            _append_jsonl(Path(output_path), result)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Top-level orchestration (env-gated dry-run vs execute)
# ══════════════════════════════════════════════════════════════════════════════


def run_screening_tier(
    plan: dict[str, Any],
    pool_gen_output: dict[str, Any],
    *,
    corpus_manifest: dict[str, Any] | None = None,
    output_path: Path | None = None,
    shortlist_path: Path | None = None,
    promotion_min_n: int = 1,
    corpus_rows_path: Path | None = None,
    row_ids_path: Path | None = None,
    cap_per_pairing: int = 0,
    max_pairings: int = 0,
    prune_unfit: bool = True,
    priority: bool = True,
    seed: int = 42,
    tower: Any | None = None,
    tower_factory: Callable[[], Any] | None = None,
    reviewer_probe: Callable[[TrialJobSpec, dict[str, Any], Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve the queue, then dry-run OR execute depending on the inference flag.

    DEFAULT (``AUTOPILOT_SCREENING_TIER_INFERENCE`` unset/false): returns the
    resolved queue as a dry-run plan and runs NO inference — this is the entire
    surface the unit tests exercise. When the flag is set the resolved queue is
    driven over the live execution bridge via :func:`execute_screening_queue`.
    Confirmation candidates are saved to ``shortlist_path`` or, when only
    ``output_path`` is supplied, to its ``.confirmation-shortlist.json`` sidecar.

    ``plan`` may be a ``_screening_tier_plan`` dict (already generated by
    ``actions.py`` / ``plan_screening_tier``); the resolver joins it to
    ``pool_gen_output``. (Building a plan from scratch is :func:`build_and_resolve`.)
    """
    plan = attach_row_id_filter(plan, row_ids_path)
    resolved = resolve_screening_queue(
        plan,
        pool_gen_output,
        cap_per_pairing=cap_per_pairing,
        max_pairings=max_pairings,
        prune_unfit=prune_unfit,
        priority=priority,
    )

    if not _env_flag_enabled(SCREENING_TIER_INFERENCE_ENV):
        return {
            "mode": "dry_run",
            "runner_version": RUNNER_VERSION,
            "inference_ran": False,
            "reason": (
                f"{SCREENING_TIER_INFERENCE_ENV} not set; resolved queue returned as "
                "a dry-run plan (no inference, RM-3 placement-queue transport)."
            ),
            "n_jobs": len(resolved.jobs),
            "resolved_queue": resolved.to_dict(),
        }

    if type(promotion_min_n) is not int or promotion_min_n < 1:
        raise ValueError("promotion_min_n must be a positive integer")
    if output_path is not None:
        if shortlist_path is None:
            shortlist_path = output_path.with_suffix(".confirmation-shortlist.json")
        if shortlist_path.resolve() == output_path.resolve():
            raise ValueError("shortlist path must differ from the screening results path")

    results = execute_screening_queue(
        resolved,
        output_path=output_path,
        corpus_rows_path=corpus_rows_path,
        row_ids_path=row_ids_path,
        tower=tower,
        tower_factory=tower_factory,
        reviewer_probe=reviewer_probe,
        seed=seed,
    )
    decisions = evaluate_screening_promotion(results, min_n=promotion_min_n)
    shortlist = {
        "kind": "screening_confirmation_shortlist",
        "runner_version": RUNNER_VERSION,
        "observation_only": True,
        "min_n": promotion_min_n,
        "pairing_ids": [row["pairing_id"] for row in decisions if row["decision"] == "PROMOTE"],
        "decisions": decisions,
    }
    if shortlist_path is not None:
        atomic_write_json(shortlist_path, shortlist, trailing_newline=True)
    return {
        "mode": "execute",
        "runner_version": RUNNER_VERSION,
        "inference_ran": True,
        "n_jobs": len(resolved.jobs),
        "output_path": str(output_path) if output_path else None,
        "execution_transport": live_execution_transport_summary(),
        "resolved_queue": resolved.to_dict(),
        "results": results,
        "confirmation_shortlist": shortlist,
        "confirmation_shortlist_path": str(shortlist_path) if shortlist_path else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI (__main__)
# ══════════════════════════════════════════════════════════════════════════════


def _load_json_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Resolve + (optionally, env-gated) execute the H5 RM-3 reviewer "
            "screening tier over the placement queue. Default is a pure dry-run "
            "that prints the resolved queue and runs NO inference."
        )
    )
    p.add_argument(
        "--pool-gen",
        required=True,
        help="path to reviewer_pool_gen.py output JSON (source of pairings)",
    )
    p.add_argument(
        "--plan",
        default=None,
        help="optional path to a prebuilt _screening_tier_plan JSON; if omitted "
        "one is built from --pool-gen via review_policy_trials.plan_screening_tier",
    )
    p.add_argument(
        "--corpus-manifest",
        default=str(DEFAULT_CORPUS_MANIFEST),
        help="near-miss corpus manifest.json (metadata only when resolving)",
    )
    p.add_argument("--per-pairing-n", type=int, default=12)
    p.add_argument("--tier", default="T0", help="eval tier tag (T0 or T1)")
    p.add_argument("--domain", default=None, help="restrict to one corpus domain slice")
    p.add_argument("--max-pairings", type=int, default=0, help="cap number of pairings (0=all)")
    p.add_argument(
        "--cap-per-pairing", type=int, default=0, help="cap N trials per pairing (0=plan n)"
    )
    p.add_argument("--no-prune", action="store_true", help="keep coresidency-unfit pairings")
    p.add_argument(
        "--no-priority", action="store_true", help="preserve plan order (no priority sort)"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output",
        default=None,
        help="JSONL path for per-pairing FA/FR/CR results (execute path only)",
    )
    p.add_argument(
        "--shortlist-output",
        type=Path,
        help="confirmation shortlist JSON path (defaults to an --output sidecar)",
    )
    p.add_argument(
        "--promotion-min-n",
        type=int,
        default=1,
        help="minimum sample count per Wilson quality axis for confirmation eligibility",
    )
    p.add_argument(
        "--row-ids",
        default=None,
        help=(
            "newline-delimited corpus row-id allowlist; attaches provenance in "
            "dry-run and filters live execution to that exact slice"
        ),
    )
    p.add_argument(
        "--run",
        action="store_true",
        help="attempt execution (STILL env-gated by "
        f"{SCREENING_TIER_INFERENCE_ENV}=1; otherwise falls back to dry-run)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rpt = _load_review_policy_trials()

    pool_gen_output = rpt.load_pool_gen_output(Path(args.pool_gen))
    if not pool_gen_output.get("pairings"):
        print(
            json.dumps(
                {"error": f"no pairings loadable from {args.pool_gen!r}"},
                indent=2,
            )
        )
        return 2

    manifest = rpt.load_corpus_manifest(Path(args.corpus_manifest))

    if args.plan:
        plan = _load_json_file(Path(args.plan))
    else:
        plan_obj, error = rpt.plan_screening_tier(
            pool_gen_output,
            corpus_manifest=manifest,
            per_pairing_n=args.per_pairing_n,
            eval_tier=args.tier,
            max_pairings=0,
            domain=args.domain,
        )
        if error is not None or plan_obj is None:
            print(json.dumps({"error": error or "no plan"}, indent=2))
            return 2
        plan = plan_obj.to_dict()
    row_ids_path = Path(args.row_ids) if args.row_ids else None
    if row_ids_path is not None:
        if not row_ids_path.exists():
            print(json.dumps({"error": f"row-id file not found: {row_ids_path}"}, indent=2))
            return 2
        plan = attach_row_id_filter(plan, row_ids_path)

    if not args.run:
        # Pure resolution — no inference, whatever the env flag says.
        resolved = resolve_screening_queue(
            plan,
            pool_gen_output,
            cap_per_pairing=args.cap_per_pairing,
            max_pairings=args.max_pairings,
            prune_unfit=not args.no_prune,
            priority=not args.no_priority,
        )
        print(json.dumps(resolved.to_dict(), indent=2, sort_keys=True, default=str))
        return 0

    result = run_screening_tier(
        plan,
        pool_gen_output,
        corpus_manifest=manifest,
        output_path=Path(args.output) if args.output else None,
        shortlist_path=args.shortlist_output,
        promotion_min_n=args.promotion_min_n,
        row_ids_path=row_ids_path,
        cap_per_pairing=args.cap_per_pairing,
        max_pairings=args.max_pairings,
        prune_unfit=not args.no_prune,
        priority=not args.no_priority,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
