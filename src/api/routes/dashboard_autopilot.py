"""Autopilot-plane payload builders extracted from ``dashboard.py`` (LOOP-83 / A1-07)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse, Response

from scripts.autopilot.state_lock import (
    OPERATOR_PAUSE_OWNER,
    clear_pause_lease,
    supersede_pause_lease,
)
from scripts.autopilot.state_ownership import clear_halt_latch, halt_latch_message
from src.autopilot_core.frontier_hygiene import anti_mem_since_ts, default_core_rotation_period
from src.autopilot_core.journal_reconstruction import (
    _reference_point_for_policy,
    objectives_from_journal_row,
)
from src.autopilot_core.pareto_math import hypervolume
from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    LEGACY_OBJECTIVE_POLICY,
    RATE_4D_OBJECTIVE_POLICY,
)


def apply_autopilot_control_action(dash_mod: Any,
    *,
    action: str,
    note: str = "",
    state_path: Path | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    if state_path is None:
        state_path = dash_mod._AUTOPILOT_STATE_PATH
    if audit_path is None:
        audit_path = dash_mod._AUTOPILOT_CONTROL_AUDIT_PATH
    _append_jsonl = dash_mod._append_jsonl
    _atomic_write_json = dash_mod._atomic_write_json
    _read_json_object = dash_mod._read_json_object
    _utc_iso = dash_mod._utc_iso
    state_write_lock = dash_mod.state_write_lock
    action = str(action or "").strip().lower()
    if action not in {"pause", "resume"}:
        raise ValueError("action must be 'pause' or 'resume'")
    note = str(note or "").strip()[:240]
    # H4: this dashboard write is one of 5+ processes doing a whole-file
    # read-modify-write of autopilot_state.json under `uvicorn --workers 6`.
    # Atomic tmp+replace prevents torn reads but NOT lost updates: without mutual
    # exclusion this pause/resume, based on a stale read, can clobber (or be
    # clobbered by) the autopilot daemon's per-trial save or host_health's
    # cache-flush. Serialize the ENTIRE read→modify→write across processes with
    # the shared flock. Kept short (no sleeps/inference inside) per the lock
    # contract; the audit append below runs OUTSIDE the lock. Fails open.
    with state_write_lock(state_path):
        state = _read_json_object(state_path)
        paused_pre = bool(state.get("paused", False))
        reason_pre = state.get("pause_reason")

        collision: dict[str, Any] | None = None
        halt_latch: dict[str, Any] | None = None
        if action == "pause":
            # Same operator authority as `autopilot.py pause`: SUPERSEDE any
            # automated pause lease held by an in-flight config-apply or cache
            # flush, so that operation cannot resume AutoPilot behind this click
            # when it finishes. Without this the dashboard button is a bypass of
            # the CLI's interlock.
            collision = supersede_pause_lease(state, OPERATOR_PAUSE_OWNER)
            state["pause_reason"] = note or "dashboard operator pause"
        else:
            state["paused"] = False
            clear_pause_lease(state)
            state.pop("pause_reason", None)
            # Clearing the skip/meta halt latch is NOT ours to do unilaterally.
            # `consecutive_skip_actions`, `last_invalid_*` and
            # `consecutive_meta_actions` are daemon-owned: the AutoPilot daemon
            # holds them in one in-memory dict for the whole run and rewrites them
            # wholesale at its next save. This endpoint used to zero them anyway,
            # report "resume ok", and have the halt reappear seconds later on the
            # daemon's next save — silent success over a lost write. The gated
            # helper writes them only when nothing will overwrite us (daemon
            # absent) and otherwise reports that it delegated to the daemon, which
            # clears the latch from its own memory on the resume edge.
            halt_latch = clear_halt_latch(state_path, state)

        _atomic_write_json(state_path, state)
    row = {
        "ts": _utc_iso(),
        "source": "dashboard",
        "action": action,
        "note": note,
        "state_path": str(state_path),
        "paused_pre": paused_pre,
        "paused_post": bool(state.get("paused", False)),
        "pause_reason_pre": reason_pre,
        "pause_reason_post": state.get("pause_reason"),
        "pause_collision": collision,
        "halt_latch": halt_latch,
        "trial_counter": state.get("trial_counter"),
    }
    _append_jsonl(audit_path, row)
    return {
        "status": "ok",
        "action": action,
        "state_path": str(state_path),
        "audit_path": str(audit_path),
        "paused_pre": paused_pre,
        "paused": bool(state.get("paused", False)),
        "pause_reason": state.get("pause_reason"),
        "pause_collision": collision,
        # Whether the halt latch actually came off, and if not, who will clear it.
        # A resume that could not clear the latch must SAY SO here; the UI renders
        # `halt_latch_message`.
        "halt_latch": halt_latch,
        "halt_latch_message": halt_latch_message(halt_latch),
        "dispatch_deficiency": state.get("_dispatch_deficiency"),
        "trial_counter": state.get("trial_counter"),
    }


def build_autopilot_progress_payload(dash_mod: Any) -> dict[str, Any]:
    """Live progress estimate for the autopilot's currently-running trial.

    Sources, in priority order:
      1. For deep_eval/structural_experiment: tails the autopilot stdout log
         for `Tn progress: X/Y` lines — these are the authoritative per-question
         completion markers, so percent = X/Y exactly (no estimation) and the
         tier label is surfaced as `eval_label`.
      2. Otherwise: full quantile distribution (p25/p50/p75/p90) of historical
         durations for the same `action_type`, derived from successive
         `timestamp` deltas in the journal (autopilot runs trials serially,
         so gap ≈ runtime).
      3. Fallback: aggregate distribution across all action types.

    The journal schema has NO numeric duration field — only an ISO `timestamp`
    written when the trial completes. Earlier versions of this endpoint looked
    for `trial_duration_s`/`wall_time_s`/`duration_s` which don't exist.

    Bar denominator is **p90, not p50**: trial-runtime distributions are
    heavily right-skewed (rollback has p90 ≈ 6× p50), so a p50 bar saturates
    to 99% on the majority of trials and conveys nothing. With p90 as the
    "expected ceiling," ~10% of trials cross into the slow tail (`slow_tail=True`),
    making that signal actually meaningful. The frontend draws ticks at
    p25/p50/p75 inside the bar so the operator can see where elapsed sits
    in the distribution at a glance; `now_percentile` is the precise CDF rank.
    """
    _AUTOPILOT_STATE_PATH = dash_mod._AUTOPILOT_STATE_PATH
    _autopilot_current_code_health = dash_mod._autopilot_current_code_health
    _autopilot_state_generation = dash_mod._autopilot_state_generation
    _baseline_promotion_summary = dash_mod._baseline_promotion_summary
    _effective_journal_trial_rows = dash_mod._effective_journal_trial_rows
    _newest_autopilot_log = dash_mod._newest_autopilot_log
    _parse_journal_ts = dash_mod._parse_journal_ts
    _read_autopilot_journal_rows = dash_mod._read_autopilot_journal_rows
    _record_degraded = dash_mod._record_degraded
    _stamp = dash_mod._stamp
    _tail_deep_eval_progress = dash_mod._tail_deep_eval_progress
    _trial_outcome_summary = dash_mod._trial_outcome_summary
    logger = dash_mod.logger
    out: dict[str, Any] = {
        "in_flight": False,
        "autopilot_alive": False,
        "trial_id": None,
        "action_type": None,
        "eval_label": None,
        "started_at": None,
        "elapsed_s": None,
        "expected_s": None,  # log_tail: extrapolated projected total; others: p50 (legacy meta label)
        "percent": None,  # elapsed/p90 * 100 (action_p50/aggregate_p50); X/Y * 100 (log_tail)
        "recent_avg_duration_s": None,
        "recent_p25": None,  # distribution quantiles used by the tick-style bar
        "recent_p50": None,
        "recent_p75": None,
        "recent_p90": None,  # bar denominator for action_p50/aggregate_p50
        "now_percentile": None,  # CDF rank of elapsed within same-action history, 0.0..1.0
        "slow_tail": False,  # True when elapsed > p90 — bar saturates, signals genuine tail
        "percent_source": None,  # "log_tail" | "action_p50" | "aggregate_p50" | "fallback"
        "n_action_type_samples": None,
        "log_tail_progress": None,  # {"completed": X, "total": Y} when percent_source=log_tail
        "baseline_promotions": {
            "count": 0,
            "recent": [],
            "latest_trial_id": None,
            "latest_promotion_trial_id": None,
            "trials_since_promotion": None,
        },
        "outcome_kpis": {
            "keepable_rate": {
                "count": 0,
                "total": 0,
                "rate": None,
            },
            "wasted_eval_rate": {
                "count": 0,
                "total": 0,
                "rate": None,
            },
            "learning_excluded_rate": {
                "count": 0,
                "total": 0,
                "rate": None,
            },
            "active_trial_count": 0,
            "regression_per_active_trial": {
                "count": 0,
                "total": 0,
                "rate": None,
            },
            "promotions_per_100_active_trials": {
                "count": 0,
                "total": 0,
                "per_100": None,
            },
        },
        "current_code_health": None,
    }
    degraded_errors: list[dict[str, str]] = []
    try:
        current_code_health = _autopilot_current_code_health(errors=degraded_errors)
    except TypeError:
        current_code_health = _autopilot_current_code_health()
    # Is autopilot alive? Quick pgrep-equivalent
    try:
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                cmd = (p / "cmdline").read_bytes().decode(errors="replace")
            except Exception:
                continue
            if "autopilot.py" in cmd and "start" in cmd:
                out["autopilot_alive"] = True
                break
    except Exception as exc:
        _record_degraded("proc_scan", exc, errors=degraded_errors, logger=logger)

    # Read state.json for in_flight_trial
    if _AUTOPILOT_STATE_PATH.exists():
        try:
            state = json.loads(_AUTOPILOT_STATE_PATH.read_text())
            in_flight = state.get("in_flight_trial") or {}
            if in_flight and in_flight.get("trial_id") is not None:
                started_at = float(in_flight.get("started_at", 0)) or None
                elapsed = (time.time() - started_at) if started_at else None
                out.update(
                    {
                        "in_flight": True,
                        "trial_id": in_flight.get("trial_id"),
                        "action_type": (in_flight.get("action") or {}).get("type"),
                        "started_at": started_at,
                        "elapsed_s": elapsed,
                    }
                )
        except Exception as exc:
            _record_degraded("autopilot_state", exc, errors=degraded_errors, logger=logger)

    # Per-action_type durations from journal: successive-timestamp deltas
    # (autopilot is serial, so entry[i].timestamp − entry[i-1].timestamp
    # approximates the runtime of entry[i] modulo ~seconds of dispatch overhead).
    by_action: dict[str, list[float]] = {}
    all_durations: list[float] = []
    raw_entries = _read_autopilot_journal_rows()
    if raw_entries:
        try:
            entries = list(raw_entries)
            baseline_promotions = _baseline_promotion_summary(
                raw_entries,
                current_run_only=True,
            )
            outcome_kpis = _trial_outcome_summary(
                raw_entries,
                current_run_only=True,
            )
            entries = _effective_journal_trial_rows(entries)
            # Sort by timestamp ascending so deltas make sense even if the
            # journal was rewritten out-of-order (shouldn't happen, but cheap).
            entries.sort(key=lambda e: _parse_journal_ts(e.get("timestamp")) or 0)
            for i in range(1, len(entries)):
                a = _parse_journal_ts(entries[i].get("timestamp"))
                b = _parse_journal_ts(entries[i - 1].get("timestamp"))
                if a is None or b is None:
                    continue
                dt = a - b
                # Drop: negative gaps, sub-30s (likely back-to-back fast failures
                # or quarantined trials), and >6h (likely overnight pauses or
                # exogenous-pause windows that don't reflect trial runtime).
                if not (30 < dt < 6 * 3600):
                    continue
                # Trust filter: skip if THIS entry was bug-quarantined
                if entries[i].get("bug_corrupted_by"):
                    continue
                at = entries[i].get("action_type") or "unknown"
                by_action.setdefault(at, []).append(dt)
                all_durations.append(dt)
            out["baseline_promotions"] = baseline_promotions
            out["outcome_kpis"] = outcome_kpis
        except Exception as exc:
            _record_degraded("autopilot_journal", exc, errors=degraded_errors, logger=logger)
    if current_code_health is not None:
        out["current_code_health"] = current_code_health

    def _stats(durs: list[float]) -> dict[str, float] | None:
        if not durs:
            return None
        ss = sorted(durs)
        n = len(ss)

        def q(p: float) -> float:
            return ss[min(n - 1, int(n * p))]

        return {
            "p25": q(0.25),
            "p50": q(0.5),
            "p75": q(0.75),
            "p90": q(0.9),
            "avg": sum(ss) / n,
            "n": n,
        }

    def _cdf_rank(value: float, durs: list[float]) -> float | None:
        # Fraction of past durations <= value. Used so the bar can answer
        # "where does *now* sit in the historical distribution?" instead of
        # the meaningless elapsed/p50 ratio. With small n, this is granular
        # (n=18 → 5.5pp steps) but still strictly more informative than a
        # saturating bar capped at 99%.
        if not durs:
            return None
        return sum(1 for d in durs if d <= value) / len(durs)

    # 1. Log-tail (authoritative for deep_eval-style multi-question evals)
    if out["in_flight"] and out["action_type"] in ("deep_eval", "structural_experiment"):
        log = _newest_autopilot_log()
        if log:
            progress = _tail_deep_eval_progress(log)
            if progress:
                completed = progress["completed"]
                total = progress["total"]
                if total > 0:
                    pct = (completed / total) * 100.0
                    out["percent"] = round(min(99.0, max(0.0, pct)), 1)
                    out["percent_source"] = "log_tail"
                    out["eval_label"] = progress["eval_label"]
                    out["log_tail_progress"] = {"completed": completed, "total": total}
                    # Also extrapolate an expected_s for the meta line:
                    # if X/Y done in elapsed_s, projected total ≈ elapsed_s × Y/X
                    if completed > 0 and out["elapsed_s"]:
                        out["expected_s"] = round(out["elapsed_s"] * total / completed, 1)

    # 2. Action-type-stratified distribution (when log-tail didn't apply)
    if out["expected_s"] is None and out["in_flight"]:
        at = out["action_type"] or "unknown"
        durs = by_action.get(at, [])
        s = _stats(durs)
        if s and s["n"] >= 2:
            out["expected_s"] = round(s["p50"], 1)
            out["recent_p25"] = round(s["p25"], 1)
            out["recent_p50"] = round(s["p50"], 1)
            out["recent_p75"] = round(s["p75"], 1)
            out["recent_p90"] = round(s["p90"], 1)
            out["recent_avg_duration_s"] = round(s["avg"], 1)
            out["n_action_type_samples"] = s["n"]
            out["percent_source"] = "action_p50"
            if out["elapsed_s"] is not None:
                rank = _cdf_rank(out["elapsed_s"], durs)
                if rank is not None:
                    out["now_percentile"] = round(rank, 3)

    # 3. Aggregate distribution across all action types
    if out["expected_s"] is None and out["in_flight"]:
        s = _stats(all_durations)
        if s:
            out["expected_s"] = round(s["p50"], 1)
            out["recent_p25"] = round(s["p25"], 1)
            out["recent_p50"] = round(s["p50"], 1)
            out["recent_p75"] = round(s["p75"], 1)
            out["recent_p90"] = round(s["p90"], 1)
            out["recent_avg_duration_s"] = round(s["avg"], 1)
            out["n_action_type_samples"] = s["n"]
            out["percent_source"] = "aggregate_p50"
            if out["elapsed_s"] is not None:
                rank = _cdf_rank(out["elapsed_s"], all_durations)
                if rank is not None:
                    out["now_percentile"] = round(rank, 3)

    # 4. Hard fallback only if we have literally no journal data
    if out["expected_s"] is None and out["in_flight"]:
        out["expected_s"] = 1200.0
        out["percent_source"] = "fallback"

    # Percent: bar fill ratio.
    #   - log_tail: already set above to X/Y (true progress).
    #   - action_p50/aggregate_p50: elapsed/p90. p90 is "the slow-tail edge" —
    #     ~90% of past trials of this action_type finish by then, so the bar
    #     saturates only when we're genuinely in the tail. Allowed to exceed
    #     100 (slow_tail=True) so the JS can render "p93+" without lying.
    #   - fallback: elapsed/1200, clamped at 100.
    if out["percent"] is None and out["in_flight"] and out["elapsed_s"] is not None:
        denom = out["recent_p90"] if out["recent_p90"] else out["expected_s"]
        if denom:
            pct = (out["elapsed_s"] / denom) * 100.0
            out["slow_tail"] = pct > 100.0
            # Cap at 150 — anything beyond is visually identical "deep tail";
            # the precise number is in elapsed_s if anyone needs it.
            out["percent"] = round(min(150.0, max(0.0, pct)), 1)

    # H2: shared autopilot-plane epoch (cross-panel coherence cross-check).
    out["state_generation"] = _autopilot_state_generation()
    return _stamp(out, "autopilot_progress", errors=degraded_errors)


_T4_BASELINE_ENV = "ORCHESTRATOR_T4_SEALED_BASELINE_PATH"
_T4_BASELINE_DIRS = (
    "/mnt/raid0/llm/views/epyc-root-main/artifacts/operator",
    "/mnt/raid0/llm/epyc-root/artifacts/operator",
)


def _t4_baseline_paths() -> list[Path]:
    return _baseline_paths(_T4_BASELINE_ENV, "t4*_baseline_*.json")


_BASELINE_DATE_RE = re.compile(r"(?:^|[_-])(20\d{6})(?:$|[_.-])")
_Q38FN_DEFAULT_LABEL = "orcarouter_Qwen3.8-27B-Uncensored-Q8_0 + DFlash2-Q8_0"


def _baseline_date_key(path: Path) -> int:
    match = _BASELINE_DATE_RE.search(path.stem)
    return int(match.group(1)) if match else 0


def _baseline_paths(env: str, pattern: str) -> list[Path]:
    raw = (os.environ.get(env) or "").strip()
    if raw:
        return [] if raw.lower() in {"off", "none"} else [Path(raw)]
    found: list[tuple[int, int, Path]] = []
    for directory in _T4_BASELINE_DIRS:
        try:
            candidates = list(Path(directory).glob(pattern))
        except OSError:
            continue
        for path in candidates:
            try:
                found.append((_baseline_date_key(path), path.stat().st_mtime_ns, path))
            except OSError:
                continue
    return [path for _, _, path in sorted(found, reverse=True)]


def _t4_baseline_label(dataset_path: str | None, artifact_path: Path) -> str:
    for name in (Path(dataset_path).stem if dataset_path else "", artifact_path.stem):
        # A compact version uses its first digit as the major version.
        match = re.match(r"([a-z]+[0-9]+)[_-]?v([0-9]+?)\.?([0-9]+)(?:_|$)", name, re.I)
        if match:
            tier, major, minor = match.groups()
            return f"{tier.upper()}-v{major}.{minor} sealed baseline"
    return "T4 sealed baseline"


def _read_t4_sealed_baseline(path: Path, objective_policy: str) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    res = doc["result"]
    det = res.get("details") or {}
    meta = doc.get("meta") or {}
    n_q = res.get("n_questions")
    if n_q is None:
        n_q = det.get("n_questions", det.get("total"))
    wall = det.get("eval_wall_s") or res.get("eval_wall_s")
    row = {
        "tier": 4,
        "quality": res["quality"],
        "speed": res["speed"],
        "cost": res.get("cost"),
        "reliability": res["reliability"],
        "n_questions": n_q,
        "eval_wall_s": wall,
    }
    objs = objectives_from_journal_row(row, objective_policy=objective_policy)
    hv = None
    if objs is not None:
        hv = hypervolume([objs], ref=_reference_point_for_policy(objective_policy))
    ts = meta.get("ts_end")
    pol = det.get("t4_policy") or {}
    sb = pol.get("split_breakdown") or {}
    dev, hold = sb.get("dev") or {}, sb.get("holdout") or {}
    return {
        "label": _t4_baseline_label(meta.get("dataset_path"), path),
        "tier": 4,
        "quality": res.get("quality"),
        "pass_rate": (
            det["correct"] / det["total"]
            if det.get("correct") is not None and det.get("total")
            else None
        ),
        "task_rate_qph": det.get("task_rate_qph"),
        "scored_task_rate_qph": det.get("scored_task_rate_qph"),
        "goodput_qph": det.get("goodput_qph"),
        "speed": res.get("speed"),
        "reliability": res.get("reliability"),
        "auroc": res.get("auroc"),
        "n_questions": n_q,
        "eval_wall_s": wall,
        "dev_pass_rate": dev.get("pass_rate"),
        "holdout_pass_rate": hold.get("pass_rate"),
        "dev_n": dev.get("n"),
        "holdout_n": hold.get("n"),
        "hypervolume": hv,
        "dataset_version": pol.get("version"),
        "code_sha": meta.get("code_ref"),
        "timestamp": ts,
        "artifact_path": str(path),
    }


def _load_t4_sealed_baseline(objective_policy: str = RATE_4D_OBJECTIVE_POLICY) -> dict[str, Any] | None:
    """Read-only, fail-open view of the sealed T4 baseline artifact (never enters frontiers).

    Hypervolume uses the journal-reconstruction objective builder and reference point for
    ``objective_policy``, so it is comparable with ``hv_history_by_tier``.
    """
    for path in _t4_baseline_paths():
        try:
            return _read_t4_sealed_baseline(path, objective_policy)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def _logit_shift_quality(q_anchor: float, delta_logit: float) -> float:
    p = max(0.01, min(0.99, q_anchor / 3.0))
    logit = math.log(p / (1.0 - p))
    p_new = 1.0 / (1.0 + math.exp(-(logit + delta_logit)))
    return round(3.0 * p_new, 3)


def _receipt_model_label(meta: dict[str, Any]) -> str | None:
    """Resolve an active display label from receipt metadata when supplied."""
    explicit = meta.get("model_label")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    raw_model = meta.get("model")
    if not isinstance(raw_model, str) or not raw_model.strip():
        return None
    label = raw_model.strip()
    if "/" in label or label.endswith(".gguf"):
        label = Path(label).stem
    draft = meta.get("draft_model")
    if isinstance(draft, str) and draft.strip():
        draft_name = draft.strip()
        if "/" in draft_name or draft_name.endswith(".gguf"):
            draft_name = Path(draft_name).stem
        if draft_name and draft_name not in label:
            label = f"{label} + {draft_name}"
    return label


def _stratified_solo_ref(
    row: dict[str, Any],
    label: str,
    basis: str,
    sampling_mode: str | None,
    fraction_label: str | None = None,
) -> dict[str, Any]:
    sampling = row.get("sampling")
    if not isinstance(sampling, dict):
        sampling = {}
    if sampling.get("mode") != "stratified_subset" and sampling_mode != "stratified_subset":
        return {}
    frac = (
        fraction_label.strip()
        if isinstance(fraction_label, str) and fraction_label.strip()
        else "1/3"
    )
    return {
        "label": f"{label} ({frac} strat. measured)",
        "basis": f"{basis}, stratified subset extrapolated to full tier",
        "stratified_subset": True,
        "ci95": row.get("ci95"),
        "full_n": sampling.get("full_n", row.get("full_n")),
    }


_XAXIS_SHORT_NAMES = {"ds41f": "DS41F", "qwen4": "Qwen4", "lfm25": "LFM2.5"}
_XAXIS_CHAR_PX = 6.4
_XAXIS_MARGIN_PX = 10.0


def solo_xaxis_short_label(ref: dict[str, Any]) -> str:
    """Concise bottom-axis name; the full ``label`` stays on the quality line/tooltip."""
    model_id = str(ref.get("id", ""))
    if model_id == "q38fn":
        return "27B*" if ref.get("stratified_subset") else "27B"
    if model_id in _XAXIS_SHORT_NAMES:
        return _XAXIS_SHORT_NAMES[model_id]
    label = str(ref.get("label") or model_id)
    label = label.split(" (")[0].split(" + ")[0]
    return label.rsplit("_", 1)[-1][:14] or model_id


def assign_solo_xaxis_rows(
    refs: list[dict[str, Any]],
    plot_width: float = 640.0,
    margin: float = _XAXIS_MARGIN_PX,
) -> int:
    """Greedy lane placement: sets ``shortLabel``/``xLabel``/``xRow`` on each ref.

    Labels are centred at their linear-axis x position; a label goes in the first
    row whose last box is at least ``margin`` px away. Returns the row count so
    the caller can extend the bottom SVG margin.
    """
    top = max((r["qph"] for r in refs if r.get("qph")), default=0) or 1.0
    placed = []
    for ref in sorted(refs, key=lambda r: r.get("qph") or 0):
        short = solo_xaxis_short_label(ref)
        text = f"{short} {ref.get('qph')} q/h"
        half = len(text) * _XAXIS_CHAR_PX / 2
        cx = (ref.get("qph") or 0) / top * plot_width
        placed.append((ref, short, text, cx - half, cx + half))
    row_ends: list[float] = []
    for ref, short, text, left, right in placed:
        row = next((i for i, end in enumerate(row_ends) if left >= end + margin), None)
        if row is None:
            row_ends.append(right)
            row = len(row_ends) - 1
        else:
            row_ends[row] = right
        ref["shortLabel"], ref["xLabel"], ref["xRow"] = short, text, row
    count = max(len(row_ends), 1)
    for ref in refs:
        ref["xRowCount"] = count
    return count


def _solo_tier_refs(
    tier: str,
    row: dict[str, Any],
    sampling_mode: str | None = None,
    fraction_label: str | None = None,
    anchor_label: str | None = None,
) -> list[dict[str, Any]]:
    quality, rate = row.get("quality"), row.get("task_rate_qph")
    if (
        type(quality) not in (int, float)
        or not 0 < quality <= 3
        or type(rate) not in (int, float)
        or not 0 < rate <= sys.float_info.max
        or not math.isfinite(rate * 2.51)
    ):
        return []

    refs = []
    for model_id, label, role, color, deltas, ratio, deployment in (
        (
            "ds41f",
            "DS41F",
            "architect (:8074)",
            "#f87171",
            (0.67, 0.67, 0.67, 0.58),
            0.036,
            "deployed 2-slot CPU vs 4-slot GPU",
        ),
        (
            "q38fn",
            _Q38FN_DEFAULT_LABEL,
            "specialist (:8083)",
            "#2dd4bf",
            (0.20, 0.20, 0.65, -0.13),
            0.22,
            "deployed 4-slot throughput; model identity: SPECIALIST-SHOWDOWN-4WAY (EIR@7f1aba0ca)",
        ),
        (
            "lfm25",
            "LFM2.5-1.2B",
            "fast worker (:8102)",
            "#fb923c",
            (-1.15, -1.15, -1.80, -2.10),
            2.51,
            "matched 4x eval concurrency",
        ),
    ):
        delta = deltas[int(tier) - 1]
        refs.append(
            {
                "id": model_id,
                "label": label,
                "role": role,
                "color": color,
                "qDy": -4,
                "measured": False,
                "expandX": model_id != "lfm25",
                "q": _logit_shift_quality(quality, delta),
                "qph": round(rate * ratio, 1),
                "basis": (
                    f"anchored to measured Qwen4-35B ({delta:+.2f} logit public-card delta); "
                    f"speed {ratio}x ({deployment})"
                ),
            }
        )
    qwen4_label = anchor_label or "Qwen4-35B"
    basis = "measured solo frontdoor (allow_delegation=False, 4x eval concurrency)"
    refs.insert(
        2,
        {
            "id": "qwen4",
            "label": qwen4_label,
            "role": "worker (:8070)",
            "color": "#facc15",
            "qDy": 10,
            "measured": True,
            "expandX": True,
            "q": round(quality, 3),
            "qph": round(rate, 1),
            "n_questions": row.get("n_questions"),
            "leak_count": row.get("leak_count"),
            "pass_rate": row.get("pass_rate"),
            "basis": basis,
            **_stratified_solo_ref(row, qwen4_label, basis, sampling_mode, fraction_label),
        },
    )
    return refs


def _lfm25_receipt_paths() -> list[Path]:
    return _baseline_paths("ORCHESTRATOR_LFM25_SOLO_REFS_PATH", "lfm25_solo_t1_t4_baseline_*.json")


def _qwen4_receipt_paths() -> list[Path]:
    return _baseline_paths("ORCHESTRATOR_SOLO_MODEL_REFS_PATH", "qwen4_solo_t1_t4_baseline_*.json")


def _q38fn_receipt_paths() -> list[Path]:
    return _baseline_paths(
        "ORCHESTRATOR_QWEN38_27B_SOLO_REFS_PATH", "*qwen38_27b*solo_t1_t4_baseline_*.json"
    )


def _ds41f_receipt_paths() -> list[Path]:
    return _baseline_paths("ORCHESTRATOR_DS41F_SOLO_REFS_PATH", "ds41f_solo_t1_t4_baseline_*.json")


def _overlay_lfm25_solo_refs(result: dict[str, Any]) -> None:
    _overlay_solo_refs(
        result,
        _lfm25_receipt_paths(),
        "lfm25",
        "measured solo worker_fast (:8102, allow_delegation=False, 4x eval concurrency)",
    )


def _overlay_solo_refs(
    result: dict[str, Any],
    paths: list[Path],
    model_id: str,
    basis: str,
    *,
    default_model_token: str | None = None,
) -> None:
    for path in paths:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(doc, dict):
            continue
        meta, tiers = doc.get("meta"), doc.get("tiers")
        if not isinstance(meta, dict) or not isinstance(tiers, dict):
            continue

        receipt_label = _receipt_model_label(meta)
        effective_basis = (
            basis.replace(default_model_token, receipt_label)
            if receipt_label and default_model_token and default_model_token in basis
            else basis
        )
        updates = []
        for tier, refs in result["by_tier"].items():
            row = tiers.get(tier)
            if not isinstance(row, dict):
                continue
            quality, rate = row.get("quality"), row.get("task_rate_qph")
            if (
                type(quality) not in (int, float)
                or not 0 < quality <= 3
                or type(rate) not in (int, float)
                or not 0 < rate <= sys.float_info.max
            ):
                continue
            ref = next(ref for ref in refs if ref["id"] == model_id)
            base_label = (
                receipt_label
                if receipt_label
                else ("DS41F-1214" if model_id == "ds41f" else ref["label"])
            )
            update = {
                "measured": True,
                "expandX": model_id != "lfm25",
                "q": round(quality, 3),
                "qph": round(rate, 1),
                "n_questions": row.get("n_questions"),
                "leak_count": row.get("leak_count"),
                "pass_rate": row.get("pass_rate"),
                "basis": effective_basis,
                **(
                    {"label": base_label}
                    if receipt_label
                    else {}
                ),
                **_stratified_solo_ref(
                    row,
                    base_label,
                    effective_basis,
                    meta.get("sampling_mode"),
                    meta.get("subset_fraction_label"),
                ),
            }
            updates.append((ref, update))
        if not updates:
            continue
        metadata = {
            f"{model_id}_artifact_path": str(path),
            f"{model_id}_code_sha": meta.get("code_sha"),
        }
        try:
            json.dumps([metadata, [update for _, update in updates]], allow_nan=False)
        except (ValueError, RecursionError):
            continue
        for ref, update in updates:
            ref.update(update)
        result.update(metadata)
        return


def _load_solo_model_refs() -> dict[str, Any] | None:
    """Find the newest readable solo receipt with at least one measured tier."""
    for path in _qwen4_receipt_paths():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(doc, dict):
            continue
        meta, tiers = doc.get("meta"), doc.get("tiers")
        if not isinstance(meta, dict) or not isinstance(tiers, dict):
            continue
        anchor_label = _receipt_model_label(meta)
        by_tier = {}
        for tier in ("1", "2", "3", "4"):
            row = tiers.get(tier)
            if isinstance(row, dict) and (
                refs := _solo_tier_refs(
                    tier,
                    row,
                    meta.get("sampling_mode"),
                    meta.get("subset_fraction_label"),
                    anchor_label,
                )
            ):
                by_tier[tier] = refs
        if by_tier:
            result = {
                "source": "measured_anchor",
                "anchor_id": "qwen4",
                "artifact_path": str(path),
                "code_sha": meta.get("code_sha"),
                "timestamp": meta.get("ts_end"),
                "by_tier": by_tier,
                "default_tier": "2" if "2" in by_tier else next(iter(by_tier)),
            }
            try:
                json.dumps(result, allow_nan=False)
            except (ValueError, RecursionError):
                continue
            _overlay_lfm25_solo_refs(result)
            _overlay_solo_refs(
                result,
                _q38fn_receipt_paths(),
                "q38fn",
                f"measured solo coder_escalation (:8083, {_Q38FN_DEFAULT_LABEL}, "
                "allow_delegation=False, 4x eval concurrency)",
                default_model_token=_Q38FN_DEFAULT_LABEL,
            )
            _overlay_solo_refs(
                result,
                _ds41f_receipt_paths(),
                "ds41f",
                "measured solo architect_general (:8074, DS41F-1214-AD-MXFP4, "
                "allow_delegation=False, 4x eval concurrency)",
                default_model_token="DS41F-1214-AD-MXFP4",
            )
            for tier_refs in result["by_tier"].values():
                assign_solo_xaxis_rows(tier_refs)
            return result
    return None


_PARETO_PAYLOAD_CACHE: OrderedDict[tuple, bytes] = OrderedDict()
_PARETO_PAYLOAD_CACHE_LOCK = threading.Lock()
_PARETO_PAYLOAD_CACHE_MAX = 8
_PARETO_DISK_CACHE_DEFAULT = Path("/mnt/raid0/llm/tmp/pareto_response_cache")


def _pareto_disk_cache_dir() -> Path | None:
    raw = os.environ.get("ORCHESTRATOR_PARETO_DISK_CACHE_DIR")
    if raw is not None:
        raw = raw.strip()
        return None if raw.lower() in {"", "0", "off", "none"} else Path(raw)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return _PARETO_DISK_CACHE_DEFAULT if _PARETO_DISK_CACHE_DEFAULT.parent.is_dir() else None


def _pareto_disk_cache_path(key: tuple) -> Path | None:
    cache_dir = _pareto_disk_cache_dir()
    if cache_dir is None:
        return None
    # Key disk entries on file stats + scope + module mtime (process-independent across workers).
    try:
        mod_sig = _pareto_file_signature(Path(__file__))
    except OSError:
        mod_sig = None
    stable = (key[0], key[1], key[2], key[3], key[4], key[9], mod_sig)
    digest = hashlib.sha256(json.dumps(stable, default=str).encode()).hexdigest()[:24]
    return cache_dir / f"pareto_{digest}.json"


def _read_pareto_disk_cache(key: tuple) -> bytes | None:
    path = _pareto_disk_cache_path(key)
    if path is None or not path.is_file():
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def _write_pareto_disk_cache(key: tuple, payload: bytes) -> None:
    path = _pareto_disk_cache_path(key)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as fh:
            fh.write(payload)
            tmp = fh.name
        os.replace(tmp, path)
        files = sorted(
            path.parent.glob("pareto_*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        )
        for stale in files[_PARETO_PAYLOAD_CACHE_MAX:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def clear_pareto_response_cache() -> None:
    with _PARETO_PAYLOAD_CACHE_LOCK:
        _PARETO_PAYLOAD_CACHE.clear()


def _pareto_file_signature(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _pareto_cache_key(dash_mod: Any, max_dominated: int, scope_norm: str) -> tuple | None:
    shards = getattr(dash_mod, "_autopilot_journal_shards", None)
    base_path = getattr(dash_mod, "_AUTOPILOT_JOURNAL_PATH", None)
    if shards is None and base_path is None:
        return None
    try:
        journal_paths = shards() if shards is not None else (base_path,)
        journal_sig = tuple(_pareto_file_signature(path) for path in journal_paths)
        if not journal_sig:
            return None
        state_sig = _pareto_file_signature(dash_mod._AUTOPILOT_STATE_PATH)
        receipt_sig = tuple(
            _pareto_file_signature(path)
            for path in (
                *_t4_baseline_paths(),
                *_qwen4_receipt_paths(),
                *_lfm25_receipt_paths(),
                *_q38fn_receipt_paths(),
                *_ds41f_receipt_paths(),
            )
        )
        era_path = getattr(dash_mod, "instrument_eras_path", None)
        era_sig = (
            _pareto_file_signature(era_path())
            if era_path is not None and scope_norm in {"all", "all_eras", "history"}
            else None
        )
    except OSError:
        return None
    return (
        journal_sig,
        state_sig,
        receipt_sig,
        max_dominated,
        scope_norm,
        id(dash_mod._read_autopilot_journal_rows),
        id(dash_mod._pareto_from_journal),
        id(dash_mod._baseline_promotion_summary),
        id(dash_mod._objective_policy_comparison_summary),
        era_sig,
    )


async def build_pareto_response(
    dash_mod: Any, max_dominated: int = 600, scope: str = "current"
) -> Response:
    """Serve the serialized Pareto payload while its inputs are unchanged."""
    scope_norm = str(scope).strip().lower()
    key = await asyncio.to_thread(_pareto_cache_key, dash_mod, max_dominated, scope_norm)
    if key is not None:
        with _PARETO_PAYLOAD_CACHE_LOCK:
            cached = _PARETO_PAYLOAD_CACHE.get(key)
            if cached is not None:
                _PARETO_PAYLOAD_CACHE.move_to_end(key)
        if cached is not None:
            return Response(content=cached, media_type="application/json")
        disk_cached = await asyncio.to_thread(_read_pareto_disk_cache, key)
        if disk_cached is not None:
            with _PARETO_PAYLOAD_CACHE_LOCK:
                _PARETO_PAYLOAD_CACHE[key] = disk_cached
                _PARETO_PAYLOAD_CACHE.move_to_end(key)
                if len(_PARETO_PAYLOAD_CACHE) > _PARETO_PAYLOAD_CACHE_MAX:
                    _PARETO_PAYLOAD_CACHE.popitem(last=False)
            return Response(content=disk_cached, media_type="application/json")

    response = await _build_uncached_pareto_response(dash_mod, max_dominated, scope_norm)
    # A replay can overlap a journal append or a state rewrite.
    if key is not None and key == await asyncio.to_thread(
        _pareto_cache_key, dash_mod, max_dominated, scope_norm
    ):
        with _PARETO_PAYLOAD_CACHE_LOCK:
            _PARETO_PAYLOAD_CACHE[key] = response.body
            _PARETO_PAYLOAD_CACHE.move_to_end(key)
            if len(_PARETO_PAYLOAD_CACHE) > _PARETO_PAYLOAD_CACHE_MAX:
                _PARETO_PAYLOAD_CACHE.popitem(last=False)
        await asyncio.to_thread(_write_pareto_disk_cache, key, response.body)
    return response


def _read_pareto_state(path: Path) -> tuple[dict[str, Any], str | None]:
    if path.exists():
        try:
            return json.loads(path.read_text()), None
        except Exception as exc:
            return {}, f"failed to parse autopilot_state.json: {exc}"
    return {}, None


async def _build_uncached_pareto_response(
    dash_mod: Any, max_dominated: int, scope_norm: str
) -> JSONResponse:
    """Return the autopilot's Pareto archive for visualization.

    Prefer reconstructing all trusted progress from the append-only journal. This
    keeps the dashboard useful when autopilot is down and protects the panel
    from a stale `pareto_archive` cache inside autopilot_state.json.

    Objectives in the current archive follow ``pareto_objective_policy`` from
    AutoPilot state. Their stable 4D shape is (quality, rate, -cost,
    reliability), but the rate unit is policy-owned: legacy rows use request
    t/s while the live W3 policy uses questions/hour.

    `scope` selects the reconstruction window:
      - "current" (default): the operational current-era progress view —
        latest trial-id-reset segment, rows before `pareto_exclude_before_ts`
        dropped. This is the decision-grade view.
      - "all_eras" (also "all"/"history"): every journaled trial across
        instrument eras, era-labeled from orchestration/instrument_eras.yaml.
        Pre-E2 speeds get the codified ×`pareto_pre_epoch_speed_factor`
        deinflation so the speed axis is comparable; later era boundaries
        (e.g. the E5 v6+iqk kernel cutover) are labeled, never rescaled.
        Comparative visualization only — not decision-grade (MEASUREMENT.md:
        cross-era dominance never gates decisions). Assumes trial ids are
        monotonic across the retained journal shards (true since the 2026-05
        scrubs); a future deliberate rewind would interleave this view but
        leaves scope="current" correct.
    """
    _AUTOPILOT_STATE_PATH = dash_mod._AUTOPILOT_STATE_PATH
    _PARETO_SPEED_DEINFLATE_ERA_ID = dash_mod._PARETO_SPEED_DEINFLATE_ERA_ID
    _active_pareto_objective_policy = dash_mod._active_pareto_objective_policy
    _autopilot_era_regions = dash_mod._autopilot_era_regions
    _baseline_promotion_summary = dash_mod._baseline_promotion_summary
    _objective_policy_comparison_summary = dash_mod._objective_policy_comparison_summary
    _pareto_from_journal = dash_mod._pareto_from_journal
    _read_autopilot_journal_rows = dash_mod._read_autopilot_journal_rows
    data, state_error = await asyncio.to_thread(_read_pareto_state, _AUTOPILOT_STATE_PATH)

    state_trial_counter = None
    try:
        state_trial_counter = int(data.get("trial_counter"))
    except (TypeError, ValueError):
        state_trial_counter = None
    active_objective_policy, objective_policy_warning = _active_pareto_objective_policy(data)

    # The operator-facing Pareto/GEPA plots are current-run progress charts,
    # not "this API process since reload" and not all historical campaigns.
    # Use the latest journal segment after a trial-id reset so restarts inside
    # the current run survive while pre-current-stack rows stay out.
    # A deliberate Pareto rebase (e.g. the 2026-06-01 speed double-count correction)
    # records a stable `pareto_epoch_ts`: trials before it were measured under the old
    # metric and must NOT be reconstructed onto the frontier (they would dominate the
    # honest post-fix points on the changed axis). The trial counter is NOT reset on a
    # rebase, so `current_run_only` alone can't exclude them — scope by timestamp too.
    pareto_epoch_ts = None
    try:
        pareto_epoch_ts = float(data.get("pareto_epoch_ts") or 0.0) or None
    except (TypeError, ValueError):
        pareto_epoch_ts = None
    # Option (iii): rather than EXCLUDING pre-fix trials, keep them but de-inflate their
    # double-counted speed (factor tunable via state; default 0.5 ≈ the ~2x inflation of
    # no-thinking eval trials) so the metric correction is visible on the plot.
    deinflate_factor = 0.5
    try:
        deinflate_factor = float(data.get("pareto_pre_epoch_speed_factor", 0.5))
    except (TypeError, ValueError):
        deinflate_factor = 0.5
    try:
        pareto_exclude_before_ts = float(data.get("pareto_exclude_before_ts") or 0.0) or None
    except (TypeError, ValueError):
        pareto_exclude_before_ts = None
    # Do NOT cap reconstruction at state_trial_counter. The append-only journal —
    # not the periodically-saved state counter — is the source of truth for
    # progress (that is the whole reason this endpoint reconstructs from the
    # journal). `autopilot_state.json` is rewritten every trial in the happy path,
    # but a crash / SIGKILL / rewind between saves leaves the counter STALE; the
    # old `max_trial_id=state_trial_counter` cap then silently dropped every
    # journal row newer than the last save (the recurring "dashboard frozen at
    # ~700 while the journal holds 1000 trials" report). `current_run_only` +
    # `pareto_epoch_ts` already scope to the live run, so the cap only ever
    # truncated real data. We now surface the divergence as a warning instead.
    # B5-01: the read and the replays run off the event loop (this router shares the API
    # app with chat; a full replay is seconds of CPU).
    journal_rows = await asyncio.to_thread(_read_autopilot_journal_rows)
    baseline_promotions = await asyncio.to_thread(
        _baseline_promotion_summary,
        journal_rows,
        current_run_only=True,
    )
    all_eras = scope_norm in {"all", "all_eras", "history"}
    unfiltered = scope_norm in {"unfiltered", "current_unfiltered"}
    era_regions: list[dict[str, Any]] = []
    era_registry_error: str | None = None
    if all_eras:
        era_regions, era_registry_error = await asyncio.to_thread(_autopilot_era_regions)
        # E2 is the only rescaled boundary (see _PARETO_SPEED_DEINFLATE_ERA_ID).
        # Registry unreadable → fail open WITHOUT deinflation and surface the
        # error; the state's pareto_epoch_ts is NOT a substitute (it advances on
        # every rebase — currently the E5 cutover — and would falsify honest
        # E2..E5 speeds if used as the deinflate boundary here).
        deinflate_e2_ts = next(
            (
                region["from_ts"]
                for region in era_regions
                if _PARETO_SPEED_DEINFLATE_ERA_ID in (region.get("era_ids") or [])
            ),
            None,
        )
        journal_archive = await asyncio.to_thread(
            _pareto_from_journal,
            None,
            current_run_only=False,
            max_trial_id=None,
            deinflate_before_ts=deinflate_e2_ts,
            deinflate_factor=deinflate_factor if deinflate_e2_ts is not None else 1.0,
            exclude_before_ts=None,
            # One common, explicitly historical coordinate system for the
            # cross-era cloud. It is never decision-grade and is not described
            # as AutoPilot's live frontier.
            objective_policy=LEGACY_OBJECTIVE_POLICY,
            rows=journal_rows,
        )
        source = "journal_all_eras"
        source_reason = (
            "reconstructed from ALL journal shards across instrument eras "
            "(era-labeled; comparative visualization, not decision-grade)"
        )
    else:
        hygiene_kwargs: dict[str, Any] = {}
        if not unfiltered:
            period = default_core_rotation_period()
            rot_counter = state_trial_counter
            if os.environ.get("AUTOPILOT_ROTATION_ACTIVE_MUTATIONS_ONLY", "1") == "1":
                raw_active = data.get("active_mutation_counter")
                if raw_active is not None:
                    try:
                        rot_counter = int(raw_active)
                    except (TypeError, ValueError):
                        pass
            hygiene_kwargs = {
                "apply_frontier_hygiene": True,
                "rotation_period": period,
                "anti_mem_since": anti_mem_since_ts(),
                "current_rotation_floor": (
                    max(0, rot_counter) // period if rot_counter is not None else None
                ),
            }
        journal_archive = await asyncio.to_thread(
            _pareto_from_journal,
            None,
            current_run_only=True,
            max_trial_id=None,
            deinflate_before_ts=pareto_epoch_ts,
            deinflate_factor=deinflate_factor,
            exclude_before_ts=pareto_exclude_before_ts,
            objective_policy=active_objective_policy,
            rows=journal_rows,
            **hygiene_kwargs,
        )
        if unfiltered:
            source = "journal_current_run_unfiltered"
            source_reason = (
                "latest trial-id reset segment WITHOUT Wave Q.1 frontier hygiene "
                "(diagnostic; observational/prior-cohort entries may inflate HV)"
            )
        else:
            source = "journal_current_cohort"
            source_reason = (
                "Wave Q.1 active-cohort frontier hygiene: frontier/HV use only eligible "
                "entries in each tier's newest (rotation, anti-mem) cohort; demoted "
                "observational and prior-cohort entries stay in dominated/all_entries "
                "with their pareto_status"
            )

    objective_policy_comparison = None
    if journal_archive or data:
        objective_policy_comparison = await asyncio.to_thread(
            _objective_policy_comparison_summary,
            journal_rows,
            data,
            active_objective_policy,
        )

    return await asyncio.to_thread(
        _render_pareto_response,
        dash_mod,
        max_dominated=max_dominated,
        data=data,
        state_error=state_error,
        state_trial_counter=state_trial_counter,
        active_objective_policy=active_objective_policy,
        objective_policy_warning=objective_policy_warning,
        pareto_epoch_ts=pareto_epoch_ts,
        pareto_exclude_before_ts=pareto_exclude_before_ts,
        journal_rows=journal_rows,
        journal_archive=journal_archive,
        baseline_promotions=baseline_promotions,
        objective_policy_comparison=objective_policy_comparison,
        source=source,
        source_reason=source_reason,
        all_eras=all_eras,
        unfiltered=unfiltered,
        era_regions=era_regions,
        era_registry_error=era_registry_error,
    )


def _render_pareto_response(
    dash_mod: Any,
    *,
    max_dominated: int,
    data: dict[str, Any],
    state_error: str | None,
    state_trial_counter: int | None,
    active_objective_policy: str,
    objective_policy_warning: str | None,
    pareto_epoch_ts: float | None,
    pareto_exclude_before_ts: float | None,
    journal_rows: list[dict[str, Any]] | None,
    journal_archive: dict[str, Any] | None,
    baseline_promotions: dict[str, Any],
    objective_policy_comparison: dict[str, Any] | None,
    source: str,
    source_reason: str,
    all_eras: bool,
    unfiltered: bool,
    era_regions: list[dict[str, Any]],
    era_registry_error: str | None,
) -> JSONResponse:
    _attach_decision_question_mix = dash_mod._attach_decision_question_mix
    _attach_task_rate_telemetry = dash_mod._attach_task_rate_telemetry
    _autopilot_state_generation = dash_mod._autopilot_state_generation
    _decision_question_mix_from_row = dash_mod._decision_question_mix_from_row
    _effective_journal_trial_rows = dash_mod._effective_journal_trial_rows
    _label_pareto_entries_with_eras = dash_mod._label_pareto_entries_with_eras
    _shape_pareto_entry = dash_mod._shape_pareto_entry
    _stamp = dash_mod._stamp
    journal_row_count = len(journal_rows or [])
    state_archive_present = isinstance(data.get("pareto_archive"), dict) and bool(
        data.get("pareto_archive")
    )
    stale_state_warning = None
    if journal_archive:
        _j_max = journal_archive.get("journal_max_trial_id")
        if (
            state_trial_counter is not None
            and isinstance(_j_max, int)
            and state_trial_counter < _j_max
        ):
            stale_state_warning = {
                "state_trial_counter": state_trial_counter,
                "journal_max_trial_id": _j_max,
                "detail": (
                    f"autopilot_state.json trial_counter ({state_trial_counter}) lags "
                    f"the journal (max trial {_j_max}); showing all journaled trials. "
                    "State file is likely stale (autopilot crashed or was rewound "
                    "between saves)."
                ),
            }

    if journal_archive:
        archive = journal_archive
    elif data:
        archive = data.get("pareto_archive", {}) or {}
        source = "state_archive"
        source_reason = "journal unavailable or no trusted current-run entries"
    else:
        return JSONResponse(
            _stamp(
                {
                    "available": False,
                    "state_generation": _autopilot_state_generation(),
                    "reason": state_error
                    or "autopilot_state.json and autopilot_journal.jsonl not found",
                    "frontier": [],
                    "dominated": [],
                    "hypervolume_history": [],
                    "t4_sealed_baseline": _load_t4_sealed_baseline(active_objective_policy),
                    "solo_model_refs": _load_solo_model_refs(),
                },
                "pareto",
            )
        )

    legacy_state_archive_warning = None
    if source == "state_archive":
        legacy_state_archive_warning = {
            "state_archive_present": state_archive_present,
            "journal_rows_available": journal_row_count,
            "detail": (
                "dashboard fell back to autopilot_state.json:pareto_archive; "
                "treat this as a legacy state-cache view and run strict archive "
                "authority validation before using it for decisions"
            ),
        }

    canonical_tier = int(archive.get("canonical_tier", DEFAULT_FRONTIER_TIER))
    active_instrument_eras = (
        data.get("active_instrument_eras")
        if isinstance(data.get("active_instrument_eras"), dict)
        else {}
    )
    frontier_rerun_required = (
        data.get("frontier_rerun_required")
        if isinstance(data.get("frontier_rerun_required"), dict)
        else None
    )
    multitier_policy = (
        data.get("multitier_promotion_policy")
        if isinstance(data.get("multitier_promotion_policy"), dict)
        else {}
    )
    multitier_bundle = (
        data.get("multitier_baseline_bundle")
        if isinstance(data.get("multitier_baseline_bundle"), dict)
        else {}
    )
    multitier_pending = (
        data.get("multitier_pending_validation")
        if isinstance(data.get("multitier_pending_validation"), dict)
        else None
    )
    multitier_tiers = multitier_bundle.get("tiers") or {}
    multitier_promotion = {
        "enabled": multitier_policy.get("enabled") is True,
        "policy_version": multitier_policy.get("policy_version")
        or multitier_bundle.get("policy_version"),
        "required_tiers": multitier_policy.get("required_tiers") or [2, 3],
        "baseline_tiers": sorted(
            int(tier)
            for tier in multitier_tiers
            if str(tier).isdigit()
        )
        if isinstance(multitier_tiers, dict)
        else [],
        "status": (
            str(multitier_pending.get("status") or "pending")
            if multitier_pending
            else "ready" if multitier_policy.get("enabled") is True else "disabled"
        ),
        "next_tier": multitier_pending.get("next_tier") if multitier_pending else None,
        "candidate": multitier_pending.get("candidate") if multitier_pending else None,
        "last_event": data.get("multitier_last_event")
        if isinstance(data.get("multitier_last_event"), dict)
        else None,
    }
    frontiers_by_tier_raw = archive.get("frontiers_by_tier", {}) or {}
    hv_history_by_tier_raw = archive.get("hv_history_by_tier", {}) or {}
    frontier_raw = (
        frontiers_by_tier_raw.get(str(canonical_tier))
        or frontiers_by_tier_raw.get(canonical_tier)
        or archive.get("frontier", [])
        or []
    )
    all_raw = archive.get("all_entries", []) or []
    t0_audit_raw = archive.get("t0_audit", []) or []
    t0_audit_shaped = [_shape_pareto_entry(e) for e in t0_audit_raw]
    hv_history = (
        hv_history_by_tier_raw.get(str(canonical_tier))
        or hv_history_by_tier_raw.get(canonical_tier)
        or archive.get("hypervolume_history", [])
        or []
    )
    frontier = [_shape_pareto_entry(e) for e in frontier_raw]
    frontiers_by_tier = {
        str(tier): [_shape_pareto_entry(e) for e in entries]
        for tier, entries in frontiers_by_tier_raw.items()
    }
    frontier_ids = {f["trial_id"] for f in frontier if f["trial_id"] is not None}

    # Dominated entries: newest first, trimmed to max_dominated to bound payload.
    dominated_only = [e for e in all_raw if e.get("trial_id") not in frontier_ids]
    dominated_only.sort(key=lambda e: e.get("trial_id") or 0, reverse=True)
    dominated_shaped = [_shape_pareto_entry(e) for e in dominated_only[:max_dominated]]

    hv_shaped: list[list[float]] = []
    for h in hv_history:
        if isinstance(h, (list, tuple)) and len(h) >= 2:
            try:
                hv_shaped.append([int(h[0]), float(h[1])])
            except (TypeError, ValueError):
                continue

    # Join task_rate/goodput/tokens-per-solved (+ offered_load) back onto every
    # shipped point from the SAME folded journal rows this panel reconstructs.
    # These are descriptive companions; current-scope dominance is owned by
    # ``active_objective_policy`` above.
    rows_by_tid: dict[int, dict[str, Any]] = {}
    for row in _effective_journal_trial_rows(journal_rows or []):
        try:
            rows_by_tid[int(row.get("trial_id"))] = row
        except (TypeError, ValueError):
            continue
    _attach_task_rate_telemetry(
        (
            frontier,
            dominated_shaped,
            t0_audit_shaped,
            *frontiers_by_tier.values(),
        ),
        rows_by_tid,
    )
    _attach_decision_question_mix(
        (
            frontier,
            dominated_shaped,
            t0_audit_shaped,
            *frontiers_by_tier.values(),
        ),
        rows_by_tid,
    )
    current_decision_question_mix = next(
        (
            mix
            for _, row in sorted(rows_by_tid.items(), reverse=True)
            if (mix := _decision_question_mix_from_row(row)) is not None
        ),
        None,
    )
    # All-era view: stamp every shipped point with its era region, and report
    # per-region trial ranges so the client can shade era bands on the timeline.
    eras_payload: list[dict[str, Any]] | None = None
    if all_eras and era_regions:
        for entries in (
            frontier,
            dominated_shaped,
            t0_audit_shaped,
            *frontiers_by_tier.values(),
        ):
            _label_pareto_entries_with_eras(entries, era_regions)
        region_stats: dict[int, dict[str, Any]] = {}
        seen_trial_ids: set[Any] = set()
        # `frontier` mirrors the canonical tier of `frontiers_by_tier`, so
        # iterating the by-tier lists + dominated + t0 covers every point once.
        for entries in (dominated_shaped, t0_audit_shaped, *frontiers_by_tier.values()):
            for entry in entries:
                tid, idx = entry.get("trial_id"), entry.get("era_index")
                if idx is None or tid is None or tid in seen_trial_ids:
                    continue
                seen_trial_ids.add(tid)
                stats = region_stats.setdefault(
                    idx, {"n_points": 0, "first_trial_id": None, "last_trial_id": None}
                )
                stats["n_points"] += 1
                stats["first_trial_id"] = (
                    tid if stats["first_trial_id"] is None else min(stats["first_trial_id"], tid)
                )
                stats["last_trial_id"] = (
                    tid if stats["last_trial_id"] is None else max(stats["last_trial_id"], tid)
                )
        eras_payload = [
            {
                **region,
                **region_stats.get(
                    region["index"],
                    {"n_points": 0, "first_trial_id": None, "last_trial_id": None},
                ),
            }
            for region in era_regions
        ]

    return JSONResponse(
        _stamp(
            {
                "available": True,
                # H2: shared autopilot-plane epoch (cross-panel coherence check).
                "state_generation": _autopilot_state_generation(),
                "source": source,
                "source_reason": source_reason,
                "scope": "all_eras" if all_eras else "unfiltered" if unfiltered else "current",
                "objective_policy": (
                    LEGACY_OBJECTIVE_POLICY if all_eras else active_objective_policy
                ),
                "active_objective_policy": active_objective_policy,
                "objective_policy_warning": objective_policy_warning,
                "decision_grade": not all_eras
                and not unfiltered
                and objective_policy_warning is None,
                "objective_policy_context": (
                    "historical_legacy_comparator" if all_eras else "active"
                ),
                "active_instrument_eras": active_instrument_eras,
                "pareto_epoch_ts": pareto_epoch_ts,
                "pareto_exclude_before_ts": pareto_exclude_before_ts,
                "frontier_rerun_required": frontier_rerun_required,
                "multitier_promotion": multitier_promotion,
                "eras": eras_payload,
                "era_registry_error": era_registry_error if all_eras else None,
                # Visibility into why trials may be missing from the frontier, so the
                # operator never has to guess whether the plot is stale or the data is.
                "stale_state_warning": stale_state_warning,
                "legacy_state_archive_warning": legacy_state_archive_warning,
                "archive_authority": {
                    "source": source,
                    "journal_rows_available": journal_row_count,
                    "state_archive_present": state_archive_present,
                    "state_error": state_error,
                    "using_legacy_state_archive": source == "state_archive",
                },
                # Historical comparator only. W3 already flipped; this never
                # presents a pending decision or gates AutoPilot.
                "objective_policy_comparison": objective_policy_comparison,
                # `canonical_tier` / `eval_tier` are OUTER lanes. This is the
                # latest INNER question-difficulty composition of the core.
                "current_decision_question_mix": current_decision_question_mix,
                "state_trial_counter": state_trial_counter,
                "journal_max_trial_id": archive.get("journal_max_trial_id")
                if isinstance(archive, dict)
                else None,
                "exclusions": archive.get("exclusions") if isinstance(archive, dict) else None,
                "frontier_hygiene": (
                    archive.get("frontier_hygiene") or {"enabled": False}
                    if isinstance(archive, dict)
                    else {"enabled": False}
                ),
                "baseline_promotions": baseline_promotions,
                "frontier": frontier,
                "frontiers_by_tier": frontiers_by_tier,
                "dominated": dominated_shaped,
                "t0_audit": t0_audit_shaped,
                "hypervolume_history": hv_shaped,
                "hv_history_by_tier": hv_history_by_tier_raw,
                "t4_sealed_baseline": _load_t4_sealed_baseline(active_objective_policy),
                "solo_model_refs": _load_solo_model_refs(),
                "totals": {
                    "frontier_size": len(frontier),
                    "all_entries": len(all_raw),
                    "hv_points": len(hv_shaped),
                    "demoted_observational": (archive.get("frontier_hygiene") or {}).get(
                        "demoted_observational_count", 0
                    ),
                    "demoted_prior_cohort": (archive.get("frontier_hygiene") or {}).get(
                        "demoted_prior_cohort_count", 0
                    ),
                },
                "canonical_tier": canonical_tier,
                "session_start_ts": archive.get("session_start_ts"),
                "journal_run_start_index": archive.get("journal_run_start_index"),
                "journal_run_start_trial_id": archive.get("journal_run_start_trial_id"),
                "journal_run_start_ts": archive.get("journal_run_start_ts"),
                "objective_axes": [
                    {"key": "quality", "index": 0, "direction": "max", "label": "quality"},
                    {
                        "key": "rate",
                        "index": 1,
                        "direction": "max",
                        "label": (
                            "median request t/s (historical comparator)"
                            if all_eras or active_objective_policy == LEGACY_OBJECTIVE_POLICY
                            else "task rate (questions/hour)"
                        ),
                    },
                    {"key": "neg_cost", "index": 2, "direction": "max", "label": "-cost"},
                    {"key": "reliability", "index": 3, "direction": "max", "label": "reliability"},
                ],
            },
            "pareto",
        )
    )


def build_gepa_status_payload(dash_mod: Any) -> dict[str, Any]:
    """Recent GEPA progress lines + parsed trial state + sentinel completion count."""
    log_path = dash_mod._resolved_autopilot_log()
    _decision_question_mix_from_row = dash_mod._decision_question_mix_from_row
    _degraded = dash_mod._degraded
    _effective_journal_trial_rows = dash_mod._effective_journal_trial_rows
    _parse_journal_ts = dash_mod._parse_journal_ts
    _parse_trial_state = dash_mod._parse_trial_state
    _read_autopilot_journal_rows = dash_mod._read_autopilot_journal_rows
    _record_degraded = dash_mod._record_degraded
    _stamp = dash_mod._stamp
    _suite_metric_for_dashboard = dash_mod._suite_metric_for_dashboard
    _todays_progress_log = dash_mod._todays_progress_log
    logger = dash_mod.logger
    # Early exits still carry the freshness envelope: a missing/unreadable
    # autopilot log is exactly the dead-producer case the envelope must report
    # (an unstamped body hides it from /api/health consumers).
    if not log_path.exists():
        return _stamp({"active": False, "lines": [], "state": {}}, "gepa")
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as f:
            if size > 256 * 1024:
                f.seek(-256 * 1024, 2)
            tail = f.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        payload = _stamp({"active": False, "lines": [], "state": {}}, "gepa")
        _degraded(payload, "autopilot_log", exc)
        return payload

    lines = tail.splitlines()
    gepa_lines = [
        line
        for line in lines
        if "gepa" in line.lower()
        or "Trial" in line
        or "sentinel" in line.lower()
        or "Dispatching action" in line
        or "prompt_forge" in line
    ][-30:]
    trial_state = _parse_trial_state(tail)

    # Sentinel completion progress: count chat-XXX task_completed events since
    # the last "evaluating baseline" line in the autopilot log.
    sentinels_done = 0
    trial_start_ts: float | None = None
    for line in lines:
        if "GEPA: evaluating baseline" in line:
            # Parse the timestamp from the line (format: 2026-05-21 17:24:44,...)
            m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
            if m:
                try:
                    trial_start_ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                except Exception:
                    pass
    if trial_start_ts is not None and trial_state.get("baseline_score") is None:
        # We're mid-baseline: count completed chat tasks since trial_start_ts
        log_path = _todays_progress_log()
        if log_path.exists():
            with open(log_path) as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if e.get("event_type") != "task_completed":
                        continue
                    tid = e.get("task_id")
                    if not tid or not tid.startswith("chat-"):
                        continue
                    try:
                        ts = datetime.fromisoformat(
                            e["timestamp"].replace("Z", "+00:00")
                        ).timestamp()
                    except Exception:
                        continue
                    # autopilot log times are local (CEST); JSONL is UTC. Add
                    # a generous timezone tolerance (7200s = 2h).
                    if ts >= trial_start_ts - 7200:
                        sentinels_done += 1
    trial_state["sentinels_completed"] = sentinels_done

    # Last 10 trials from autopilot_journal for trajectory. Read ALL journal
    # shards (base + rotations) via the shard-aware helper — a raw byte-tail on
    # the base file alone silently freezes at the last trial before a rotation
    # (e.g. trial 999 in autopilot_journal.jsonl while the live run advances in
    # autopilot_journal_1.jsonl). See _autopilot_journal_shards() for the full
    # rationale; this is the same stale-panel bug the frontier/trial panels
    # already fixed by routing through _read_autopilot_journal_rows().
    degraded_errors: list[dict[str, str]] = []
    recent_trials: list[dict[str, Any]] = []
    journal_rows = _read_autopilot_journal_rows()
    if journal_rows:
        try:
            # Include killed/bug-corrupted placeholders here (tagged, not dropped).
            # They are still excluded from every FRONTIER/HV computation upstream,
            # but silently filtering them from the trajectory list made the panel
            # look frozen after a mid-trial kill/restart — the operator's newest
            # trial simply vanished with no signal it had died. The client greys +
            # tags these rows so recent activity is always visible.
            for j in _effective_journal_trial_rows(journal_rows)[-15:]:
                eval_details = (
                    j.get("eval_details") if isinstance(j.get("eval_details"), dict) else {}
                )
                learning_exclusion = (
                    eval_details.get("learning_exclusion") if isinstance(eval_details, dict) else {}
                )
                if not isinstance(learning_exclusion, dict):
                    learning_exclusion = {}
                learning_excluded_by = str(learning_exclusion.get("by") or "").strip()
                keep_revert_decision = str(j.get("keep_revert_decision") or "").strip()
                bug_corrupted_by = str(j.get("bug_corrupted_by") or "").strip()
                recent_trials.append(
                    {
                        "trial_id": j.get("trial_id"),
                        "timestamp": j.get("timestamp", ""),
                        "species": j.get("species"),
                        # Tier is REQUIRED context here: quality is scored per-tier and
                        # is NOT comparable across tiers (T3 expert/hard rows sit well
                        # below T1 by design), so a tier-less trajectory row reads a
                        # healthy T3 eval as a quality regression. Default to the
                        # canonical tier when absent (legacy rows predate the field).
                        "tier": j.get("tier", DEFAULT_FRONTIER_TIER),
                        "decision_question_mix": _decision_question_mix_from_row(j),
                        "quality": j.get("quality"),
                        "speed": j.get("speed"),
                        "cost": j.get("cost"),
                        "reliability": j.get("reliability"),
                        "pareto_status": j.get("pareto_status"),
                        "real_suite_v1": _suite_metric_for_dashboard(j, "real_suite_v1"),
                        # Non-empty when the trial was killed mid-flight or otherwise
                        # quarantined; the client renders these muted + tagged.
                        "bug_corrupted_by": bug_corrupted_by or None,
                        "quarantine_label": (
                            "killed" if "killed" in bug_corrupted_by else "corrupted"
                        )
                        if bug_corrupted_by
                        else None,
                        "learning_excluded_by": learning_excluded_by or None,
                        "keep_revert_decision": keep_revert_decision or None,
                        "exclusion_label": (
                            "seq-refuted"
                            if learning_excluded_by == "seq_refuted"
                            else (
                                "excluded"
                                if learning_excluded_by or keep_revert_decision == "excluded"
                                else None
                            )
                        ),
                        "description": (j.get("config_snapshot", {}).get("description") or "")[
                            :140
                        ],
                    }
                )
        except Exception as exc:
            _record_degraded("gepa_recent_trials", exc, errors=degraded_errors, logger=logger)

    # GEPA optimizer-provenance windows (display-only honesty labels, 2026-07-26).
    # Canonical constant lives in scripts/autopilot/optimization_brief.py (cites
    # the 2026-07-25 GEPA no-op incident); fail-open to [] so a scripts-path
    # import problem can never break the panel.
    try:
        from scripts.autopilot.optimization_brief import GEPA_PROVENANCE_WINDOWS

        all_provenance_windows = list(GEPA_PROVENANCE_WINDOWS)
    except Exception:
        all_provenance_windows = []

    # Only ship caveats that apply to at least one row actually rendered in
    # ``recent_trials``. The historical window remains canonical and will
    # reappear whenever an affected row is in view; showing it over an entirely
    # post-fix trajectory falsely claimed that "trials below" were hatched.
    recent_trial_timestamps = [
        ts
        for trial in recent_trials
        if (ts := _parse_journal_ts(trial.get("timestamp"))) is not None
    ]
    provenance_windows = [
        window
        for window in all_provenance_windows
        if any(
            (window.get("from_ts") is None or ts >= float(window["from_ts"]))
            and (window.get("until_ts") is None or ts < float(window["until_ts"]))
            for ts in recent_trial_timestamps
        )
    ]

    return _stamp(
        {
            "active": bool(gepa_lines),
            "lines": gepa_lines,
            "state": trial_state,
            "recent_trials": recent_trials,
            "current_decision_question_mix": next(
                (
                    trial["decision_question_mix"]
                    for trial in reversed(recent_trials)
                    if trial.get("decision_question_mix") is not None
                ),
                None,
            ),
            # Trials timestamped inside any window carry broken optimizer
            # provenance (the reflective-mutation path was a no-op); the
            # client hatches/greys those rows + shows a caveat badge.
            "provenance_windows": provenance_windows,
        },
        "gepa",
        errors=degraded_errors,
    )

