"""Safety gate: quality floor, regression guards, rollback triggers.

Loads frozen baseline from autopilot_baseline.yaml and enforces constraints.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
import statistics
from collections import deque, namedtuple
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from scripts.autopilot.era_fence_discriminability_gate import (
    ComparisonAxis,
    OperatorEraBridgeWaiver,
    TrialRecord,
    evaluate_era_fence_discriminability,
)

from src.autopilot_core.tier_specs import (
    DEFAULT_FRONTIER_TIER,
    MIN_FRONTIER_EVAL_TIER,
    OBJECTIVE_AXIS_NEG_COST,
    OBJECTIVE_AXIS_QUALITY,
    OBJECTIVE_AXIS_RATE,
    OBJECTIVE_AXIS_RELIABILITY,
    LEGACY_OBJECTIVE_POLICY,
    RATE_AXIS_UNIT_QUESTIONS_PER_HOUR,
    RATE_AXIS_UNIT_TOKENS_PER_SECOND,
    has_objective_axis,
    objective_value,
    objectives_match_axes,
    rate_axis_unit,
    seq_task_rate_qph_from,
)
from src.autopilot_core.action_identity import representative_cluster_key, row_config_identity
from src.autopilot_core.pareto_math import median_objectives
from src.autopilot_core.progress_retry import (
    eval_incomplete as _retry_eval_incomplete,
    exempt as _retry_exempt,
    progress_aware_retry_cap_enabled,
    qids_of as _retry_qids_of,
)
from src.autopilot_core.rlvr_tiers import rlvr_reward_from_result
from src.autopilot_core.rlvr_verifiers import (
    EvalTowerRLVRVerifier,
    RLVRRewardSignal,
    RLVRVerifierConfig,
    rlvr_verifiers_enabled,
)
from src.autopilot_core.authority_consent import (
    SEQ_P0_2_BRIDGE_MODE,
    seq_p0_2_bridge_status,
)
from src.autopilot_core.protected_actions import (
    PROTECTED_ACTION_CLASSES,
    PROTECTED_ACTION_CONTRACT_VERSION,
    PROTECTED_ACTION_ESCALATION_REASON,
    PROTECTED_ACTION_NAMES,
    PROTECTED_ACTION_REGISTRY,
    ProtectedActionAssessment,
    ProtectedActionClass,
    classify_protected_action,
    is_protected_action,
    protected_action_contract_digest,
)

log = logging.getLogger("autopilot.safety")


def _env_truthy(name: str) -> bool:
    """Return True when env var ``name`` is set to a truthy token."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_BASELINE_PATH = (
    Path(__file__).resolve().parents[2] / "orchestration" / "autopilot_baseline.yaml"
)

# Remediation shown whenever the baseline file is unreadable/unparseable. Kept as a
# single constant so the raised message and the docs stay in lockstep.
_BASELINE_REMEDIATION = (
    "Restore the file from git or recompute via `autopilot.py checkpoint --production-best`."
)


class BaselineCorruptError(RuntimeError):
    """Raised when the baseline YAML is unreadable/unparseable.

    The gate deliberately refuses to start on a silent default: a missing or
    zeroed baseline passes every trial, so falling back quietly would weaken
    regression gating exactly when the operator most needs it enforced.
    Remediation: restore the file from git or recompute via
    ``autopilot.py checkpoint --production-best``.
    """


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write ``text`` to ``path`` (mirrors state_store.save_state).

    Write to a per-pid temp file, flush + fsync, then os.replace onto the target
    so a SIGKILL or process crash mid-write can never leave a truncated baseline
    YAML on disk (the old truncate-in-place write_text could).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# Hard-coded safety thresholds
# Quality is scored on a 0-3 scale (eval_tower: fraction_correct * 3.0); reliability
# is a 0-1 fraction. QUALITY_MAX guards the baseline loader: a persisted baseline.quality
# (or per-suite value) above this is physically impossible and indicates a corrupt/
# wrong-scale baseline file. Such a value silently force-reverts every trial via the
# regression gate (observed 2026-05-27→05-31: a stale baseline of 9.900 reverted ~160
# trials, including genuinely-good q=2.4 ones). Reject + fall back to defaults instead.
QUALITY_MAX = 3.0
RELIABILITY_MAX = 1.0
# T0 thresholds (10 sentinel questions — inflated scale, saturates at 3.0)
QUALITY_FLOOR_T0 = 2.0  # Average quality >= 2.0/3.0
# T1/T2 thresholds (50-500 real benchmark questions — honest signal)
QUALITY_FLOOR_T1 = 1.0  # ~33% correct minimum
REGRESSION_THRESHOLD = -0.05  # Max quality drop vs baseline (fraction of baseline)
PER_SUITE_REGRESSION = -0.1  # Max per-suite quality drop (fixed floor; see below)
# Minimum per-suite sample below which a threshold-crossing per-suite regression
# is advisory unless the suite collapses catastrophically. At n questions a single
# correct->incorrect flip moves the 0-3 score by 3/n, so sparse result/baseline
# samples can produce large apparent drops. The threshold below still detects
# those drops; SafetyGate.check decides whether the sparse signal is binding.
# (2026-06-06: at ~2 q/suite the -0.1 floor fired -1.5 "regressions" on every
# seeder trial, mass-excluding via mad_noise and deadlocking the planner/critic.)
# (2026-07-04: W8 candidate generation deadlocked again when a T1 general baseline
# with n=2 scored 3.0 and moderate 5-question candidate drops bound as AP-24
# terminal failures. Keep sparse drops visible as warnings, but require either
# adequate support or a catastrophic drop before failing the trial.)
PER_SUITE_BINDING_MIN_COUNT = 5
PER_SUITE_LOW_SUPPORT_CATASTROPHIC_DROP = 2.5
# (2026-07-16 rollback thrash, trials 1404-1433; resume-precondition in epyc-root
# handoffs/active/autopilot-continuous-optimization.md: a debugbench baseline
# measured on only n=2 scored 3.0, so a 0.0 trial read as a -3.0 "catastrophic"
# collapse and the low-support escape above still hard-failed the trial, feeding
# consecutive_failures into ~10 straight rollbacks.) A baseline sampled below
# this minimum has no resolution to certify ANY hard per-suite rollback — its
# score is quantized to multiples of 3/n, so a collapse is indistinguishable
# from a couple of unlucky draws. Threshold-crossing drops against such a
# baseline stay visible as advisory warnings (the suite is NOT dropped from
# scoring); they just never bind. Env-overridable via
# AUTOPILOT_PER_SUITE_BASELINE_MIN_N (malformed/non-positive values ignored).
PER_SUITE_BASELINE_HARD_MIN_N = 5
# tool_use sentinel suite (5 questions, REPL-mode, substring scoring) is inherently
# flaky — models invoke the tool correctly but don't reliably echo the returned secret.
# A single-question drop is -0.6 on the 0-3 scale, enough to trip the per-suite regression
# gate on essentially every config change. Keep the signal visible as an advisory warning,
# but only treat it as a hard violation when the regression is catastrophic (3+ questions
# failed, delta <= -3.0 on the 0-3 scale).
TOOL_USE_CATASTROPHIC_REGRESSION = 3.0  # magnitude; delta <= -this is hard-fail for tool_use
# B2 / SG-1 float-representation guard. per_suite_regression_threshold() returns the
# single-flip quantum (3/n) as the boundary, and its docstring states a delta must be
# "MORE negative" than the threshold to count. But `fraction*3` and `-max(...,3/n)` are
# computed separately, so a delta that is exactly one flip lands ~1e-16 to one side of the
# threshold at random — 185 (n,k) pairs cross the bare `<` purely from float rounding
# (see the artifact sweep). Comparing against `threshold - PER_SUITE_EPS` restores the
# documented intent: a delta equal to one flip is at-resolution noise, not a violation.
PER_SUITE_EPS = 1e-9
# B1 / REL-1 reliability floor. Below this non-error fraction the eval's per-question
# outcomes are untrustworthy (infra errors), so the quality-floor / regression / per-suite
# checks are computed over garbage. Env-overridable via AUTOPILOT_RELIABILITY_FLOOR (see
# _reliability_floor). A reliability-floor failure signals RETRY, not a revert.
RELIABILITY_FLOOR = 0.8
# B8 / SG-0: warn this many days before the contention matrix crosses the
# MATRIX_STALENESS_DAYS wall (in src.scheduling.contention). Past the wall the matrix goes
# STALE, _baseline_eligible fails-closed, and the baseline ratchet FREEZES.
PRE_EXPIRY_WARN_DAYS = 7
# D4 (audit MET-1): version of the ``METRIC <key>: <value>`` grep-line contract emitted by
# EvalResult.to_grep_lines. v1 = implicit / pre-2026-07-20 (conditional emission; a NaN
# printed the bare string ``nan``; NaN-gated keys were silently dropped). v2 = UNCONDITIONAL
# emission with an explicit ``null`` absence sentinel + sanitized interpolated names. The one
# blessed parser is scripts.autopilot.metric_lines.parse_metric_lines — NOT ad-hoc grep/awk.
METRIC_LINE_SCHEMA_VERSION = 2
# SG-7 (B9): minimum quality delta that counts as a REAL change against a degenerate /
# saturated MAD window (MAD == 0, i.e. every recent same-tier sample is identical). The old
# rule ("any nonzero delta is significant") let a single-question flip masquerade as a fresh
# gain. ~2 single-flip quanta: 2 * (3/n) ≈ 0.2 at n ≈ 30. The result's per-suite counts / n
# are NOT in scope inside _mad_significance, so this fixed floor stands in for 2*(3/n).
MAD_ZERO_MIN_DELTA = 0.2


def _reliability_floor() -> float:
    """Resolve the reliability floor (B1/REL-1), env-overridable via AUTOPILOT_RELIABILITY_FLOOR.

    A missing/malformed/out-of-[0,1] override is ignored (falls back to RELIABILITY_FLOOR)
    and logged, so a fat-fingered env var can never silently disarm the guard."""
    raw = os.environ.get("AUTOPILOT_RELIABILITY_FLOOR", "").strip()
    if not raw:
        return RELIABILITY_FLOOR
    try:
        val = float(raw)
    except ValueError:
        log.warning(
            "Ignoring non-numeric AUTOPILOT_RELIABILITY_FLOOR=%r; using %.2f",
            raw,
            RELIABILITY_FLOOR,
        )
        return RELIABILITY_FLOOR
    if not 0.0 <= val <= 1.0:
        log.warning(
            "Ignoring out-of-range AUTOPILOT_RELIABILITY_FLOOR=%r (need 0..1); using %.2f",
            raw,
            RELIABILITY_FLOOR,
        )
        return RELIABILITY_FLOOR
    return val


SPEED_PHYSICAL_CEILING_ENV = "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS"
TTFT_PHYSICAL_FLOOR_ENV = "AUTOPILOT_TTFT_PHYSICAL_FLOOR_MS"
TPOT_PHYSICAL_FLOOR_ENV = "AUTOPILOT_TPOT_PHYSICAL_FLOOR_MS"


SPEED_PHYSICAL_BOUND_FLAG_ENV = "AUTOPILOT_SPEED_PHYSICAL_BOUND"
SPEED_CEILINGS_PATH = Path(__file__).resolve().parents[2] / "orchestration" / "autopilot_speed_ceilings.yaml"
_SPEED_CEILING_TABLE_CACHE: dict[str, Any] = {"path": None, "mtime": None, "table": None}


def _speed_bound_flag_on() -> bool:
    """AP-72: the runtime-toggleable `autopilot_speed_physical_bound` flag (default OFF).

    Read per call through ``src.flag_env`` so a ``POST /config`` runtime override toggles it with
    no restart; falls back to the plain environment if the overlay is unavailable.
    """
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(SPEED_PHYSICAL_BOUND_FLAG_ENV, "")
    except Exception:
        raw = os.environ.get(SPEED_PHYSICAL_BOUND_FLAG_ENV, "")
    return str(raw or "").strip().lower() in {"1", "true", "on", "yes"}


def _load_speed_ceiling_table(path: Path | None = None) -> dict[str, Any] | None:
    """Load orchestration/autopilot_speed_ceilings.yaml (mtime-cached). None when missing/invalid."""
    path = Path(path) if path is not None else SPEED_CEILINGS_PATH
    try:
        mtime = path.stat().st_mtime
    except OSError:
        log.warning("AP-72 ceiling table %s missing; physicality bound stays off", path)
        return None
    cache = _SPEED_CEILING_TABLE_CACHE
    if cache["path"] == str(path) and cache["mtime"] == mtime:
        return cache["table"]
    table: dict[str, Any] | None
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        table = loaded if isinstance(loaded, dict) and isinstance(loaded.get("models"), dict) else None
        if table is None:
            log.warning("AP-72 ceiling table %s malformed; physicality bound stays off", path)
    except Exception as exc:  # fail-open: a bad table can only turn the bound off
        log.warning("AP-72 ceiling table %s unreadable (%s); physicality bound stays off", path, exc)
        table = None
    cache.update(path=str(path), mtime=mtime, table=table)
    return table


def _model_ceiling(entry: Any, concurrency: int | None) -> float | None:
    """roofline_tps x slots, recomputed from the entry's own inputs (never a stale cached
    product); ``concurrency`` caps the slots for a single-model eval. Margin applied by caller."""
    try:
        roofline = float(entry["roofline_tps"])
        slots = int(entry["slots"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(roofline) and roofline > 0 and slots >= 1):
        return None
    if concurrency is not None and concurrency >= 1:
        slots = min(slots, int(concurrency))
    return roofline * slots


def speed_ceiling_from_table(
    result: Any, table: Mapping[str, Any] | None = None, *, bottleneck_role: str | None = None
) -> float | None:
    """AP-72: the per-model physical ceiling (tokens/s) for ``result``'s eval, or None = no bound.

    ceiling = measured decode roofline x concurrent slots x (1 + margin). Models the eval touched
    come from ``result.details['speed_ceiling_model']`` (explicit), else the roles in
    ``result.routing_distribution``, else the bottleneck role. Several models -> the SUM of their
    full-slot ceilings (an upper bound). Any role/model not in the table -> None (fail-open, logged):
    the table never bounds what it has no measurement for.
    """
    table = table if table is not None else _load_speed_ceiling_table()
    if not table:
        return None
    models = table.get("models") or {}
    aliases = table.get("role_aliases") or {}
    try:
        margin = float(table.get("margin", 0.10))
    except (TypeError, ValueError):
        margin = 0.10
    if not math.isfinite(margin) or margin < 0:
        log.warning("AP-72 ceiling table margin invalid; physicality bound stays off")
        return None
    touched = _physicality_model_ids(result, models, aliases, bottleneck_role=bottleneck_role)
    if not touched:
        return None
    conc = None
    if len(touched) == 1:
        try:
            conc = int(getattr(result, "eval_concurrency", 0) or 0) or None
        except (TypeError, ValueError):
            conc = None
    total = 0.0
    for m in touched:
        base = _model_ceiling(models[m], conc)
        if base is None:
            log.warning("AP-72: ceiling inputs for %r invalid; bound NOT applied (fail-open)", m)
            return None
        total += base
    return total * (1.0 + margin)


def _physicality_model_ids(
    result: Any,
    models: Mapping[str, Any],
    aliases: Mapping[str, Any],
    *,
    bottleneck_role: str | None = None,
) -> list[str]:
    role_to_models: dict[str, list[str]] = {}
    for mid, entry in models.items():
        for role in (entry.get("roles") or ()) if isinstance(entry, Mapping) else ():
            role_to_models.setdefault(str(role), []).append(str(mid))
    for role, mids in aliases.items():
        role_to_models[str(role)] = [str(m) for m in (mids or ())]

    details = getattr(result, "details", None) or {}
    explicit = str(details.get("speed_ceiling_model") or "").strip()
    labels: list[str]
    if explicit:
        labels = [explicit]
    else:
        dist = getattr(result, "routing_distribution", None) or {}
        labels = [str(r) for r, share in dist.items() if (share or 0) > 0]
        if not labels:
            labels = [bottleneck_role or os.environ.get("AUTOPILOT_EVAL_BOTTLENECK_ROLE", "frontdoor")]

    touched: list[str] = []
    for label in labels:
        mids = [label] if label in models else role_to_models.get(label)
        if not mids or any(m not in models for m in mids):
            log.warning(
                "AP-72: no measured roofline for %r (not in autopilot_speed_ceilings.yaml); "
                "speed physicality bound NOT applied (fail-open)",
                label,
            )
            return []
        for m in mids:
            if m not in touched:
                touched.append(m)
    return touched


def _positive_floor_ms(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _latency_floor_from_table(
    model_ids: list[str], models: Mapping[str, Any], key: str
) -> float | None:
    # A mixed-model trial can contain samples from the fastest measured model.
    floors: list[float] = []
    for model_id in model_ids:
        entry = models[model_id]
        floor = _positive_floor_ms(entry.get(key)) if isinstance(entry, Mapping) else None
        if floor is None:
            return None
        floors.append(floor)
    return min(floors, default=None)


def _physical_latency_floors(
    result: Any, *, resolve_ttft: bool, resolve_tpot: bool
) -> tuple[float | None, float | None]:
    if not (resolve_ttft or resolve_tpot) or not _speed_bound_flag_on():
        return None, None

    ttft_env = os.environ.get(TTFT_PHYSICAL_FLOOR_ENV, "").strip() if resolve_ttft else ""
    tpot_env = os.environ.get(TPOT_PHYSICAL_FLOOR_ENV, "").strip() if resolve_tpot else ""
    ttft_floor = _positive_floor_ms(ttft_env)
    tpot_floor = _positive_floor_ms(tpot_env)
    table_ttft = resolve_ttft and not ttft_env
    table_tpot = resolve_tpot and not tpot_env
    if table_ttft or table_tpot:
        table = _load_speed_ceiling_table() or {}
        models = dict(table.get("models") or {})
        current_models = table.get("c27r5_models")
        if isinstance(current_models, Mapping):
            for model_id, entry in current_models.items():
                if isinstance(entry, Mapping):
                    legacy = models.get(model_id)
                    models[model_id] = (
                        {**legacy, **entry} if isinstance(legacy, Mapping) else entry
                    )
        if models:
            model_ids = _physicality_model_ids(result, models, table.get("role_aliases") or {})
            if table_ttft:
                ttft_floor = _latency_floor_from_table(model_ids, models, "ttft_floor_ms")
            if table_tpot:
                tpot_floor = _latency_floor_from_table(model_ids, models, "tpot_floor_ms")
    return ttft_floor, tpot_floor


def _speed_physical_ceiling(result: Any = None) -> float | None:
    """AP-72: the physical bound on a trial's reported speed (tokens/s). Default OFF.

    Order: AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS (one explicit number, wins) -> else, only when the
    ``autopilot_speed_physical_bound`` flag is on and a result is supplied, the per-model table
    (orchestration/autopilot_speed_ceilings.yaml) -> else None (off). A malformed or non-positive
    env value is ignored with a warning, which leaves the bound off; it can never loosen another
    gate. This module does not guess a hardware number: table values carry their sources.
    """
    raw = os.environ.get(SPEED_PHYSICAL_CEILING_ENV, "").strip()
    if not raw:
        if result is not None and _speed_bound_flag_on():
            return speed_ceiling_from_table(result)
        return None
    try:
        val = float(raw)
    except ValueError:
        log.warning("Ignoring non-numeric %s=%r (physicality bound stays off)", SPEED_PHYSICAL_CEILING_ENV, raw)
        return None
    if not math.isfinite(val) or val <= 0.0:
        log.warning("Ignoring non-positive %s=%r (physicality bound stays off)", SPEED_PHYSICAL_CEILING_ENV, raw)
        return None
    return val


def _warn_matrix_pre_expiry() -> None:
    """Read-only heads-up (B8/SG-0): warn when the contention matrix is within
    PRE_EXPIRY_WARN_DAYS of the MATRIX_STALENESS_DAYS wall, past which it goes STALE and
    _baseline_eligible fails-closed — freezing the baseline ratchet.

    Uses ONLY read-only reads of contention's exposed DEFAULT_MATRIX_PATH + staleness
    constant; the file mtime is the exact signal matrix_status() ages against, so no
    private state of src.scheduling.contention is touched or mutated. Fail-soft: any error
    (module unimportable, path missing, stat error) is swallowed — this is an advisory
    countdown and must never affect eligibility."""
    try:
        import time as _time

        from src.scheduling.contention import (
            DEFAULT_MATRIX_PATH,
            MATRIX_STALENESS_DAYS,
        )

        path = DEFAULT_MATRIX_PATH
        if not path.exists():
            return
        age_days = (_time.time() - path.stat().st_mtime) / 86400.0
        remaining = MATRIX_STALENESS_DAYS - age_days
        if 0.0 <= remaining <= PRE_EXPIRY_WARN_DAYS:
            log.warning(
                "baseline ratchet freezes in ~%d day(s) — schedule contention-matrix "
                "re-measurement (matrix age %.1fd, staleness wall %dd).",
                math.ceil(remaining),
                age_days,
                MATRIX_STALENESS_DAYS,
            )
    except Exception:  # noqa: BLE001 — advisory only; never affect eligibility
        pass


def _drop_over_archive_max_tiers(
    baselines_by_tier: dict[int, float],
    path: Path,
    ceiling: Callable[[int], float | None] | None = None,
) -> None:
    """B3 / SG-4: drop tier baselines whose quality exceeds the same-tier Pareto archive max.

    A persisted/applied tier baseline strictly above the same-tier frontier max is
    unachievable/corrupt — it force-reverts every honest trial and gate-locks the loop
    (2026-05-31). Mutates ``baselines_by_tier`` IN PLACE, logging each drop at error level.
    A tier whose archive is empty/unreadable (fresh bootstrap) is skipped so a legitimate
    first write is never blocked. Factored out of Baseline.load() so apply_state() applies
    the identical defense-in-depth guard to state-sourced tier baselines."""
    ceiling = ceiling or _archive_quality_ceiling()
    for tier, tier_quality in list(baselines_by_tier.items()):
        tier_archive_max = ceiling(tier)
        if tier_archive_max is None:
            continue
        if tier_quality > tier_archive_max + BASELINE_ARCHIVE_TOLERANCE:
            log.error(
                "Persisted/applied T%d baseline quality %.3f in %s exceeds same-tier Pareto "
                "archive max %.3f — unachievable/corrupt; dropping tier baseline.",
                tier,
                tier_quality,
                path,
                tier_archive_max,
            )
            del baselines_by_tier[tier]


def per_suite_regression_threshold(result_n: int | None, baseline_n: int | None) -> float:
    """Resolution-aware per-suite regression threshold (a negative number).

    A suite delta must be MORE negative than this to count as a violation. The
    bound is the coarser of the two samples' single-flip quantum (3/n) and never
    tighter than the fixed PER_SUITE_REGRESSION floor. Missing/zero counts fall
    back to the fixed floor (pre-2026-06-06 behavior)."""
    quanta = [abs(PER_SUITE_REGRESSION)]
    if result_n and result_n > 0:
        quanta.append(3.0 / result_n)
    if baseline_n and baseline_n > 0:
        quanta.append(3.0 / baseline_n)
    return -max(quanta)


def _per_suite_baseline_min_n() -> int:
    """Resolve the minimum baseline sample for a BINDING per-suite regression.

    Env-overridable via AUTOPILOT_PER_SUITE_BASELINE_MIN_N. A missing/malformed/
    non-positive override is ignored (falls back to PER_SUITE_BASELINE_HARD_MIN_N)
    and logged, so a fat-fingered env var can never silently disarm the guard."""
    raw = os.environ.get("AUTOPILOT_PER_SUITE_BASELINE_MIN_N", "").strip()
    if not raw:
        return PER_SUITE_BASELINE_HARD_MIN_N
    try:
        val = int(raw)
    except ValueError:
        log.warning(
            "Ignoring non-integer AUTOPILOT_PER_SUITE_BASELINE_MIN_N=%r; using %d",
            raw,
            PER_SUITE_BASELINE_HARD_MIN_N,
        )
        return PER_SUITE_BASELINE_HARD_MIN_N
    if val < 1:
        log.warning(
            "Ignoring non-positive AUTOPILOT_PER_SUITE_BASELINE_MIN_N=%r; using %d",
            raw,
            PER_SUITE_BASELINE_HARD_MIN_N,
        )
        return PER_SUITE_BASELINE_HARD_MIN_N
    return val


def _per_suite_regression_binding(
    suite_delta: float, result_n: int | None, baseline_n: int | None,
    *, binding_cap_observer: Any = None,
) -> bool:
    """Whether a threshold-crossing per-suite drop should fail the trial."""
    if result_n is None or baseline_n is None:
        return True
    if result_n <= 0 or baseline_n <= 0:
        return True
    if baseline_n < _per_suite_baseline_min_n():
        # 2026-07-16 thrash guard: a baseline this sparse cannot certify a hard
        # rollback, however catastrophic the apparent drop (see
        # PER_SUITE_BASELINE_HARD_MIN_N). The caller keeps the drop visible as
        # an advisory warning.
        return False
    if min(result_n, baseline_n) >= PER_SUITE_BINDING_MIN_COUNT:
        return True
    binding = suite_delta < -PER_SUITE_LOW_SUPPORT_CATASTROPHIC_DROP
    if binding and binding_cap_observer is not None:
        try:
            binding_cap_observer(PER_SUITE_LOW_SUPPORT_CATASTROPHIC_DROP)
        except Exception:
            pass
    return binding


ARCHITECT_ROUTING_CAP = 0.80  # Max fraction routed to architect-tier
MAX_CONSECUTIVE_FAILURES = 3  # Auto-rollback after this many failures
# MAD noise filter (intake-421 pi-autoresearch). Quality history depth + significance threshold.
MAD_HISTORY_DEPTH = 10
MAD_MIN_SAMPLES = 3  # Below this, skip MAD check (insufficient data → accept)
MAD_Z_THRESHOLD = 2.0  # Improvement counts as real only if > this many MADs ABOVE history median
MAD_CONSISTENCY = 1.4826  # Scaling so MAD ≈ σ under normal distribution

# Quality-history provenance (defect #4 fix). Rolling MAD-window samples are no longer bare
# floats: each carries the era + timestamp + core_id it was measured under so the MAD median
# cannot silently mix an eval-instrument boundary (E7: 79k/41-suite pool + B7 scorer). Legacy
# bare floats decode to era="" and are treated as pre-boundary priors — dropped from a
# post-boundary MAD window when an active eval_quality era is set. When no active era is set
# (the default / all pre-existing tests) the era field is inert and every sample participates,
# so the MAD math is byte-identical to the pre-provenance gate.
_QualityObs = namedtuple("_QualityObs", ["q", "ts", "era", "core_id"])


def _now_iso() -> str:
    """Current UTC timestamp as ISO8601 with a trailing Z (matches journal timestamps)."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _coerce_quality_obs(entry: Any, *, default_era: str = "") -> "_QualityObs | None":
    """Normalize a persisted quality-history entry to a ``_QualityObs``.

    Accepts a bare float (legacy state → era from ``default_era``, no timestamp) or a
    provenance mapping ``{"q"/"quality", "ts"/"timestamp", "era", "core_id"}``. Returns
    None for junk (non-finite / unparseable) so a corrupt row can never poison the window.
    """
    if isinstance(entry, _QualityObs):
        return entry
    if isinstance(entry, dict):
        raw_q = entry.get("q", entry.get("quality"))
        try:
            q = float(raw_q)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(q):
            return None
        return _QualityObs(
            q=q,
            ts=str(entry.get("ts") or entry.get("timestamp") or ""),
            era=str(entry.get("era") or "") or default_era,
            core_id=str(entry.get("core_id") or ""),
        )
    try:
        q = float(entry)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(q):
        return None
    return _QualityObs(q=q, ts="", era=default_era, core_id="")


# A production-best baseline must never claim a quality the system has never actually
# achieved. Every trustworthy trial that clears the safety gate is recorded on the Pareto
# frontier, so a promotion whose quality exceeds the frontier max is a phantom/contaminated
# measurement (e.g. a T0-saturated or wrong-scale eval) that was never archived. Refusing it
# closes the exact hole that wrote a 2.900 baseline above the 2.400 archive max on 2026-05-31,
# which force-reverted every honest trial and gate-locked the loop into no-op distillation.
BASELINE_ARCHIVE_TOLERANCE = 1e-6  # float-compare slack for the archive-max guard
BASELINE_PROMOTION_REPRO_MIN = 3  # replicated cluster members before baseline ratchet
DEFAULT_BASELINE_QUALITY = 1.16  # Documented 2026-04-04 T2 calibration fallback


def _pareto_archive_for_safety_guard() -> Any | None:
    """Journal-authoritative QUALITY-CEILING view (legacy policy, all eras).

    Gate-frontier split (2026-09-16): this unscoped view now serves ONLY the load-path
    corruption bound (``Baseline.load`` / ``apply_state`` / ``_drop_over_archive_max_tiers``),
    which reads the quality axis alone — axis 1's unit never reaches it. Promotion evidence
    (archive-max refusal, frontier-representative check, reproduced fields) reads the LIVE
    scope through :func:`_promotion_guard_view`. See decision note D3 in
    ``docs/autopilot/gate-frontier-live-scope-2026-09-16.md``: epoch-fencing the ceiling
    would delete an operator-reseeded baseline whenever the young live-era frontier sits
    below it.
    """
    try:
        from scripts.autopilot.experiment_journal import ExperimentJournal
        from scripts.autopilot.pareto_archive import (
            ParetoArchive,
            pareto_archive_from_journal_rows,
        )

        journal = ExperimentJournal()
        rows = [asdict(entry) for entry in journal.all_entries()]
        if hasattr(journal, "supersession_events"):
            rows.extend(journal.supersession_events())
        archive = pareto_archive_from_journal_rows(
            rows,
            None,
            current_run_only=False,
        )
        return archive if archive is not None else ParetoArchive()
    except Exception as exc:  # noqa: BLE001
        log.warning("Archive-max guard: could not read Pareto frontier (%s)", exc)
        return None


@dataclass(frozen=True)
class PromotionGuardView:
    """The archive a baseline PROMOTION is checked against, with the policy it was built under.

    ``scope`` is ``"live"`` when the autopilot installed a provider (live objective policy,
    live epoch fence — :func:`configure_promotion_guard_archive`), ``"legacy_unscoped"`` for
    the pre-2026-09-16 fallback (legacy t/s replay over every era), or ``"unavailable"`` when
    the archive could not be built (``error`` says why; promotion over an existing baseline is
    then REFUSED — the guard never fails open).
    ``objective_policy`` decides the UNIT of the rate axis; see
    :func:`promotion_fields_from_objectives`.

    Decision (c): the archive INCLUDES the pending candidate row(s) handed to
    ``update_baseline``, so a clean candidate can be its own cluster's representative.
    ``reproductions(tier, fingerprint)`` lists the live-regime cluster members of one config
    (NON_COMPARABLE rows excluded) for the empty-frontier rule (b).
    """

    archive: Any
    objective_policy: str
    scope: str
    exclude_before_ts: float | None = None
    reproductions: Callable[[int, str], list[dict[str, Any]]] | None = None
    error: str = ""


PromotionGuardProvider = Callable[..., "PromotionGuardView | None"]
_PROMOTION_GUARD_PROVIDER: PromotionGuardProvider | None = None
_LEGACY_GUARD_FALLBACK_WARNED = False
# Per-update_baseline evaluation context: the pending candidate row(s) and a one-build
# cache (the live rebuild costs ~1 s; one promotion decision used to rebuild it 4 times).
_GUARD_CONTEXT: dict[str, Any] | None = None

PROMOTION_RULE_FRONTIER = "frontier"
PROMOTION_RULE_EMPTY_FRONTIER_REPRO = "empty_frontier_repro"
PROMOTION_RULE_SEED = "seed"
PROMOTION_RULE_UNGUARDED = "archive_unavailable_no_baseline"
EMPTY_FRONTIER_MIN_REPRO_ENV = "AUTOPILOT_EMPTY_FRONTIER_MIN_REPRO"
DEFAULT_EMPTY_FRONTIER_MIN_REPRO = 3


def empty_frontier_min_repro() -> int:
    """N for rule (b). Values below 2 (or unparseable) are refused and fall back to 3."""
    raw = os.environ.get(EMPTY_FRONTIER_MIN_REPRO_ENV, "").strip()
    if not raw:
        return DEFAULT_EMPTY_FRONTIER_MIN_REPRO
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 2:
        log.error(
            "%s=%r refused (must be an integer >= 2: one trial is not a reproduction); using %d.",
            EMPTY_FRONTIER_MIN_REPRO_ENV,
            raw,
            DEFAULT_EMPTY_FRONTIER_MIN_REPRO,
        )
        return DEFAULT_EMPTY_FRONTIER_MIN_REPRO
    return value


def configure_promotion_guard_archive(provider: PromotionGuardProvider | None) -> None:
    """Install (or clear, with None) the live-scope archive provider for promotion checks.

    The autopilot installs one at startup that rebuilds the frontier from the journal under
    the LIVE ``pareto_objective_policy`` and ``pareto_exclude_before_ts`` — the same
    authority path (``_journal_archive_payload_for_authority``) that seeds the live archive.
    The provider is called as ``provider(pending_rows=(...))``.
    """
    global _PROMOTION_GUARD_PROVIDER, _LEGACY_GUARD_FALLBACK_WARNED
    _PROMOTION_GUARD_PROVIDER = provider
    _LEGACY_GUARD_FALLBACK_WARNED = False


def _build_promotion_guard_view(pending_rows: tuple[dict[str, Any], ...]) -> PromotionGuardView:
    global _LEGACY_GUARD_FALLBACK_WARNED
    provider = _PROMOTION_GUARD_PROVIDER
    if provider is not None:
        try:
            view = provider(pending_rows=pending_rows)
        except Exception as exc:  # noqa: BLE001
            log.error("Promotion guard: live-scope archive UNAVAILABLE (%s)", exc)
            return PromotionGuardView(
                archive=None,
                objective_policy="",
                scope="unavailable",
                error=f"live-scope archive unavailable: {exc}"[:300],
            )
        if view is None or view.archive is None:
            return PromotionGuardView(
                archive=None,
                objective_policy="",
                scope="unavailable",
                error="live-scope provider returned no archive",
            )
        return view
    if not _LEGACY_GUARD_FALLBACK_WARNED:
        _LEGACY_GUARD_FALLBACK_WARNED = True
        log.warning(
            "Promotion guard: no live-scope archive provider installed; falling back to the "
            "LEGACY tokens/second replay over every era. Rate-axis fields are still routed "
            "by unit, so frontdoor_speed stays tokens/second."
        )
    archive = _pareto_archive_for_safety_guard()
    if archive is None:
        return PromotionGuardView(
            archive=None,
            objective_policy="",
            scope="unavailable",
            error="legacy archive unreadable",
        )
    return PromotionGuardView(
        archive=archive,
        objective_policy=getattr(archive, "objective_policy", None) or LEGACY_OBJECTIVE_POLICY,
        scope="legacy_unscoped",
    )


def _promotion_guard_view() -> PromotionGuardView:
    """Archive view for promotion evidence (cached for one ``update_baseline`` call)."""
    ctx = _GUARD_CONTEXT
    if ctx is None:
        return _build_promotion_guard_view(())
    if "view" not in ctx:
        ctx["view"] = _build_promotion_guard_view(tuple(ctx.get("pending_rows") or ()))
    return ctx["view"]


def _promotion_frontier(tier: int | None) -> tuple[PromotionGuardView, list[Any]] | None:
    view = _promotion_guard_view()
    if view.archive is None:
        return None
    return view, list(view.archive.frontier(tier=tier))


def _pending_candidate_row(source_trial_id: int | None) -> dict[str, Any] | None:
    ctx = _GUARD_CONTEXT
    if ctx is None or source_trial_id is None:
        return None
    for row in ctx.get("pending_rows") or ():
        try:
            if int(row.get("trial_id")) == int(source_trial_id):
                return row
        except (TypeError, ValueError):
            continue
    return None


def _frontier_context(archive: Any, tier: int | None = None) -> tuple[float, frozenset[int]] | None:
    """(best_quality, frozenset of same-tier frontier trial_ids) of ``archive``, or None if it
    is empty/unreadable (None); the caller treats None as "cannot verify → skip"."""
    if archive is None:
        return None
    frontier = archive.frontier(tier=tier)
    if not frontier:
        return None
    t = DEFAULT_FRONTIER_TIER if tier is None else int(tier)
    policy = getattr(archive, "objective_policy", None)  # W3e: 3D archives read their own axes
    best_q = max(
        objective_value(e.objectives, OBJECTIVE_AXIS_QUALITY, t, policy) for e in frontier
    )
    ids = frozenset(e.trial_id for e in frontier)
    return best_q, ids


def _archive_quality_ceiling() -> Callable[[int], float | None]:
    """Same-tier frontier max quality for the load-path corruption guards.

    B2-20: the guard archive is a full journal replay; this builds it at most once (on first
    use) for one Baseline.load / apply_state, which used to replay it 1 + tiers times each.
    Fail-soft: an empty/unreadable archive yields None, so bootstrap is never blocked."""
    archive = functools.cache(_pareto_archive_for_safety_guard)

    def ceiling(tier: int) -> float | None:
        found = _frontier_context(archive(), tier)
        return found[0] if found is not None else None

    return ceiling


# Promotion-field name that carries a questions/hour rate. Deliberately NOT an EvalResult
# field: ``update_baseline`` pops it before ``replace(result, ...)`` and hands it to
# ``Baseline.update_tier`` as ``frontdoor_task_rate_qph``.
PROMOTION_FIELD_TASK_RATE_QPH = "task_rate_qph"


def promotion_fields_from_objectives(
    objectives: Any, tier: int, objective_policy: str = LEGACY_OBJECTIVE_POLICY
) -> dict[str, float] | None:
    """W3e: fields a reproduced frontier representative supplies, read by axis NAME and UNIT.

    None when the tuple does not match the axes the tier declares, or when the policy's
    rate unit is unknown (refuse rather than guess). A tier that retires an axis simply
    stops supplying that field.

    The RATE axis is routed by the unit ``objective_policy`` gives it:
      * tokens/second  -> ``speed`` (the value ``frontdoor_speed`` and the 0.8x floor use);
      * questions/hour -> ``task_rate_qph`` ONLY. It never lands in ``speed``: that would put
        q/h into ``frontdoor_speed`` and every later trial (t/s) would fail the 0.8x floor.
        ``speed`` is then left to the source trial's own tokens/second measurement.
    """
    t = int(tier)
    p = objective_policy
    unit = rate_axis_unit(p)
    if unit is None or not objectives_match_axes(objectives, t, p):
        return None
    fields = {"quality": objective_value(objectives, OBJECTIVE_AXIS_QUALITY, t, p)}
    if has_objective_axis(OBJECTIVE_AXIS_RATE, t, p):
        rate = objective_value(objectives, OBJECTIVE_AXIS_RATE, t, p)
        if unit == RATE_AXIS_UNIT_TOKENS_PER_SECOND:
            fields["speed"] = rate
        elif unit == RATE_AXIS_UNIT_QUESTIONS_PER_HOUR:
            fields[PROMOTION_FIELD_TASK_RATE_QPH] = rate
        else:  # pragma: no cover - rate_axis_unit only returns the two units above
            return None
    if has_objective_axis(OBJECTIVE_AXIS_NEG_COST, t, p):
        fields["cost"] = -objective_value(objectives, OBJECTIVE_AXIS_NEG_COST, t, p)
    if has_objective_axis(OBJECTIVE_AXIS_RELIABILITY, t, p):
        fields["reliability"] = objective_value(objectives, OBJECTIVE_AXIS_RELIABILITY, t, p)
    return fields


def _normalize_float_by_tier(raw: Any, path: Path) -> dict[int, float]:
    """Normalize JSON/YAML tier keys to int and reject impossible quality values."""
    normalized: dict[int, float] = {}
    for tier, value in (raw or {}).items():
        try:
            t = int(tier)
        except (TypeError, ValueError):
            log.error("Ignoring baseline tier key %r in %s; expected integer tier", tier, path)
            continue
        q = Baseline._validate_quality(value, None, f"baselines_by_tier[{t}]", path)
        if q is not None:
            normalized[t] = q
    return normalized


def _normalize_suite_by_tier(raw: Any, path: Path) -> dict[int, dict[str, float | None]]:
    """Normalize nested per-suite baselines keyed by eval tier."""
    normalized: dict[int, dict[str, float | None]] = {}
    for tier, suites in (raw or {}).items():
        try:
            t = int(tier)
        except (TypeError, ValueError):
            log.error(
                "Ignoring per-suite baseline tier key %r in %s; expected integer tier", tier, path
            )
            continue
        normalized[t] = {
            suite: Baseline._validate_quality(
                q, None, f"per_suite_quality_by_tier[{t}][{suite}]", path
            )
            for suite, q in (suites or {}).items()
        }
    return normalized


def _normalize_counts_by_tier(raw: Any, path: Path) -> dict[int, dict[str, int]]:
    """Normalize nested per-suite question counts keyed by eval tier (ints >= 0)."""
    normalized: dict[int, dict[str, int]] = {}
    for tier, suites in (raw or {}).items():
        try:
            t = int(tier)
        except (TypeError, ValueError):
            log.error(
                "Ignoring per-suite count tier key %r in %s; expected integer tier", tier, path
            )
            continue
        tier_counts: dict[str, int] = {}
        for suite, n in (suites or {}).items():
            try:
                c = int(n)
            except (TypeError, ValueError):
                continue
            if c >= 0:
                tier_counts[suite] = c
        normalized[t] = tier_counts
    return normalized


def _normalize_tier_revisions(raw: Any, path: Path) -> dict[int, int]:
    """Normalize persisted per-tier baseline revisions (monotonic ints >= 0).

    EV-14c: the revision is the moved-reference detector — a measurement window pins
    the tier revision before it starts and compares after, so a re-score that moves
    the baseline mid-window is detected instead of silently collapsed over. A corrupt
    revision (negative / non-numeric) is dropped loudly: restoring one would pin a
    reference identity that cannot be compared.
    """
    normalized: dict[int, int] = {}
    for tier, revision in (raw or {}).items():
        try:
            t = int(tier)
        except (TypeError, ValueError):
            log.error(
                "Ignoring baseline revision tier key %r in %s; expected integer tier",
                tier,
                path,
            )
            continue
        try:
            r = int(revision)
        except (TypeError, ValueError):
            log.error(
                "Ignoring corrupt baseline revision %r for T%s in %s; expected integer",
                revision,
                t,
                path,
            )
            continue
        if r >= 0:
            normalized[t] = r
    return normalized


def _fmt_metric(value: Any, spec: str) -> str:
    """D4 / FIELD-1 (MET-1): format a numeric METRIC value for ``to_grep_lines``.

    Emits the literal ``null`` for an UNAVAILABLE value — ``None`` or a non-finite
    float (NaN / inf) — instead of the bare string ``nan`` (indistinguishable from a
    real token, and coerced to 0 by awk). A real zero still formats normally
    (``0``/``0.0000``). For any finite value the output is byte-identical to the
    pre-v2 ``format(value, spec)``, so this only ever changes the absence sentinel.
    """
    if value is None:
        return "null"
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return "null"
    if not math.isfinite(fv):
        return "null"
    return format(value, spec)


def _san_metric_name(name: Any) -> str:
    """MET-2: neutralize a value interpolated into a METRIC key/value.

    Suite / species / role names are embedded directly in ``METRIC <key>: <value>``
    lines. A stray ``:`` or whitespace in the name would break ``awk -F': '`` field
    splitting (and the blessed metric_lines parser splits on the first ``': '``), so
    collapse any run of ``:``/whitespace to a single ``_``. A clean name (the common
    case, e.g. ``coder``) is returned unchanged."""
    return re.sub(r"[:\s]+", "_", str(name))


def resolution_band_decision(delta: float, resolution_band: float) -> str:
    """Classify a signed gain; equality at the sampling resolution is inconclusive."""
    if not math.isfinite(delta) or not math.isfinite(resolution_band) or resolution_band < 0:
        raise ValueError("delta and nonnegative resolution_band must be finite")
    if delta > resolution_band:
        return "PASS"
    if delta < -resolution_band:
        return "FAIL"
    return "INCONCLUSIVE_BAND"


def compute_adaptation_test_gap(
    adaptation_score: float,
    sealed_test_score: float,
    baseline_adaptation_score: float,
    baseline_sealed_test_score: float,
    *,
    max_negative_transfer: float = -0.02,
) -> dict[str, Any]:
    """Audit split gains on a common score scale, without consulting the sealed split to tune."""
    values = (
        adaptation_score,
        sealed_test_score,
        baseline_adaptation_score,
        baseline_sealed_test_score,
        max_negative_transfer,
    )
    if not all(math.isfinite(value) for value in values) or max_negative_transfer > 0:
        raise ValueError("scores must be finite and max_negative_transfer nonpositive")
    adaptation_delta = adaptation_score - baseline_adaptation_score
    sealed_delta = sealed_test_score - baseline_sealed_test_score
    return {
        "adaptation_delta": adaptation_delta,
        "sealed_delta": sealed_delta,
        "transfer_gap": adaptation_delta - sealed_delta,
        "overfit_flagged": adaptation_delta > 0 and sealed_delta < max_negative_transfer,
    }


def audit_champion_transfer(champions: Any) -> list[dict[str, Any]]:
    """Return transfer audits for accepted E23 configuration champions only.

    Rows carry experiment='E23', accepted=True, and the four score fields used
    by compute_adaptation_test_gap. Missing scores fail explicitly, never as zero.
    """
    score_keys = (
        "adaptation_score",
        "sealed_test_score",
        "baseline_adaptation_score",
        "baseline_sealed_test_score",
    )
    return [
        {**champion, **compute_adaptation_test_gap(*(champion[key] for key in score_keys))}
        for champion in champions
        if champion.get("experiment") == "E23" and champion.get("accepted") is True
    ]


def _resolution_evidence(result: Any) -> dict[str, Any]:
    """Read optional EV14 evidence; integrity failures always take precedence.

    details['resolution_band'] carries delta and resolution_band in the same
    score units. Absent band evidence leaves the legacy quality gates in charge.
    """
    details = getattr(result, "details", {}) or {}
    if not isinstance(details, Mapping):
        return {"invalidated": True, "resolution_band_decision": None}
    evidence = details.get("resolution_band") or {}
    if not isinstance(evidence, Mapping):
        return {"invalidated": True, "resolution_band_decision": None}
    reliability = result.reliability
    threshold = evidence.get("invalidate_threshold", _reliability_floor())
    missing = details.get("missing_fraction", 0.0)
    maximum = evidence.get("max_missing_fraction", 0.2)
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (reliability, threshold, missing, maximum)
    ):
        return {"invalidated": True, "resolution_band_decision": None}
    infra_raw = details.get("infra_failed", False)
    infra_bool = isinstance(infra_raw, bool) and infra_raw
    infra_detail_count = (
        int(infra_raw) if isinstance(infra_raw, int) and not isinstance(infra_raw, bool) else 0
    )
    infra_count = max(int(getattr(result, "infra_failed_count", 0) or 0), infra_detail_count)
    scoring_count = int(getattr(result, "scoring_failed_count", 0) or 0)
    failed_count = max(0, infra_count) + max(0, scoring_count)
    n_total = (
        int(getattr(result, "n_questions", 0) or 0)
        or int(details.get("total", 0) or 0)
        or int(details.get("n_questions_requested", 0) or 0)
    )
    count_invalid = (
        (failed_count / n_total) > maximum if n_total > 0 else failed_count > 0
    )
    invalid = (
        infra_bool
        or bool(details.get("corrupted_run", False))
        or count_invalid
        or not math.isfinite(reliability)
        or not 0 <= reliability <= 1
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
        or reliability < threshold
        or not math.isfinite(missing)
        or not 0 <= missing <= 1
        or not math.isfinite(maximum)
        or not 0 <= maximum <= 1
        or missing > maximum
    )
    decision = None
    if evidence and not invalid:
        try:
            decision = resolution_band_decision(evidence["delta"], evidence["resolution_band"])
        except (KeyError, TypeError, ValueError):
            invalid = True
    return {"invalidated": bool(invalid), "resolution_band_decision": decision}


def _apply_resolution_evidence(verdict: SafetyVerdict, result: Any) -> SafetyVerdict:
    evidence = _resolution_evidence(result)
    verdict.invalidated = evidence["invalidated"]
    verdict.resolution_band_decision = evidence["resolution_band_decision"]
    if verdict.invalidated:
        verdict.passed = False
        verdict.categories.append("invalidated")
        verdict.violations.append("INVALIDATE: repair evaluation infrastructure and rerun")
    elif verdict.resolution_band_decision in {"FAIL", "INCONCLUSIVE_BAND"}:
        verdict.passed = False
        verdict.categories.append("resolution_band")
        verdict.violations.append(f"EV14: {verdict.resolution_band_decision}")
    return verdict


@dataclass
class SafetyVerdict:
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)  # AP-14: deficiency categories
    # LEDGER-W4: the anytime-valid sequential e-process journal block for this trial
    # (E_quality, E_rate_noninf, k, z, joint state), populated only when the default-off
    # AUTOPILOT_SEQ_VERDICT path runs and the caller supplies per-question results.
    # None preserves the legacy verdict shape for every existing caller/fixture.
    seq: dict[str, Any] | None = None
    # B1 / REL-1: True when reliability fell below the floor and the quality-floor /
    # regression / per-suite checks were SUPPRESSED (evidence untrustworthy). The trial
    # failed, but it signals RETRY, not a revert — callers use this to avoid treating an
    # infra-error trial as a quality regression, and the gate skips the consecutive-failure
    # increment for it. Defaults False so every existing verdict is behavior-identical.
    reliability_blocked: bool = False
    # ETR-5: first-class carrier for ETR-2's state. True when the candidate's quality was a
    # PLACEHOLDER (EvalResult.quality_measured=False): the quality legs were suppressed and
    # the trial failed closed. Kept distinct from reliability_blocked (REL-1 is a DIFFERENT
    # cause — reliability below the floor) so a consumer can tell the two apart; both mean
    # RETRY, not revert, which `retry_not_revert` folds for consumers that only need that.
    quality_unmeasured: bool = False
    # W-23 (AP-27): deterministic RLVR reward signal attached ONLY when
    # `autopilot_rlvr_verifiers` is enabled (observe-only; None when flag is off).
    rlvr: dict[str, Any] | None = None
    # B2-02: the MAD noise-filter leg's contribution, so a seq-aware re-check can swap it
    # for the sequential leg without re-running the other legs.
    mad_leg: "GateLeg | None" = field(default=None, repr=False, compare=False)

    resolution_band_decision: str | None = None
    invalidated: bool = False

    @property
    def search_evo_verdict(self) -> str:
        """Corrupted evidence is neither an accepted nor a rejected experiment."""
        if self.invalidated or self.reliability_blocked or self.quality_unmeasured:
            return "INVALIDATE"
        if self.resolution_band_decision == "INCONCLUSIVE_BAND":
            return "INCONCLUSIVE_BAND"
        return "ACCEPT" if self.passed else "REJECT"

    @property
    def retry_not_revert(self) -> bool:
        """True when the failure is untrustworthy/absent evidence, not a measured regression."""
        return (
            self.invalidated
            or self.resolution_band_decision == "INCONCLUSIVE_BAND"
            or self.reliability_blocked
            or self.quality_unmeasured
        )

    def __bool__(self) -> bool:
        return self.passed


@dataclass
class EvalResult:
    """Evaluation result from EvalTower."""

    tier: int
    quality: float  # Average quality 0-3
    speed: (
        float  # Objective speed t/s: median request in serial, aggregate batch in concurrent evals.
    )
    cost: float  # Normalized cost 0-1
    reliability: float  # Fraction of non-error responses
    per_suite_quality: dict[str, float] = field(default_factory=dict)
    # Per-suite question counts for this eval (2026-06-06). Lets the per-suite
    # regression gate scale its threshold to sampling resolution (3/n per flip):
    # at ~2 questions/suite the score quantizes to {0,1.5,3} and a one-question
    # flip would otherwise trip the fixed -0.1 gate every trial. Empty ⇒ gate
    # falls back to the fixed -0.1 floor (pre-2026-06-06 behavior).
    per_suite_counts: dict[str, int] = field(default_factory=dict)
    routing_distribution: dict[str, float] = field(default_factory=dict)
    n_questions: int = 0
    # Per-question paired-design ledger vector, journaled in JSONL only. Each
    # item is compact: {qid, suite, correct, latency_ms, tools_used}.
    question_results: list[dict[str, Any]] = field(default_factory=list)
    core_id: str = ""  # Versioned paired-core identity for instrument-era tracking.
    details: dict[str, Any] = field(default_factory=dict)
    # ── INFRA-FAILED disposition rollup (2026-08-03 incident) ────────────
    # A question whose endpoint was unreachable, refused the request (HTTP
    # 4xx), timed out, or returned nothing produced NO MEASUREMENT. Such rows
    # are excluded from `quality`'s denominator, but the exclusion itself must
    # be visible: a run where 70/100 rows infra-failed and a run where the
    # model answered 70 questions wrong are different facts about the world and
    # were previously reported with the same numbers.
    #
    # quality_measured is FALSE when nothing was scored at all. `quality` is a
    # float on the Pareto/SafetyGate contract and cannot be None, so the 0.0 it
    # carries in that case is a PLACEHOLDER — consumers that treat quality as a
    # measurement MUST check this flag first. Defaults keep every existing
    # construction site behaviour-identical.
    infra_failed_count: int = 0
    scoring_failed_count: int = 0
    # ETR-1 (operator ruling 2026-09-23): rows whose disposition is
    # `task_failed` — an agent/config-caused error, neither infra nor
    # scoring-instrument failure — stay IN the quality denominator and score
    # incorrect, unlike infra_failed_count/scoring_failed_count above which
    # stay excluded. Carried as its own count so a reader can see how many
    # of a run's zeros came from agent failures vs platform failures.
    task_failed_count: int = 0
    infra_failed_reasons: dict[str, int] = field(default_factory=dict)
    quality_measured: bool = True
    quality_unmeasured_reason: str = ""
    # HLE-4 observe-only metrics. The authoritative record schema lives in
    # src/trace/harness_schema.py; these fields only carry per-trial payloads
    # through EvalTower -> journal before any Pareto promotion is allowed.
    metric_schema_version: int = 1
    harness_metrics: dict[str, Any] = field(default_factory=dict)
    oracle_adequacy: dict[str, Any] = field(default_factory=dict)
    median_request_speed: float = 0.0  # Raw median per-request tokens/sec.
    aggregate_speed: float = 0.0  # Batch-level tokens/sec over eval wall time.
    eval_concurrency: int = 1  # Worker fan-out used by EvalTower for this batch.
    eval_wall_s: float = 0.0  # End-to-end EvalTower batch wall time.
    sum_request_elapsed_s: float = 0.0  # Sum of per-request elapsed times.
    speed_metric_mode: str = "median_request_tps"  # median_request_tps or aggregate_batch_tps.
    instruction_token_count: int = 0  # AP-16: per-request instruction overhead
    instruction_token_ratio: float = 0.0  # AP-16: instruction_tokens / total_input_tokens
    partial_count: int = 0  # Inference results with partial=True (read_timeout_partial)
    degraded_count: int = 0  # Inference results with degraded=True
    # Tool-use telemetry (2026-06-01). Trial-level rollup of per-question tool
    # invocations so the autopilot can measure — and learn to incentivize — model
    # tool use. tokens_generated/speed already credit tool-turn generation; these
    # surface the tool activity itself as an explicit, planner-visible signal.
    mean_tools_used: float = 0.0  # Mean tool invocations per (non-error) question.
    tool_use_rate: float = 0.0  # Fraction of questions that invoked >=1 tool.
    total_tool_calls: int = 0  # Total tool invocations across the trial.
    # Conditional credit, NOT a Pareto objective: marginal usefulness of tools =
    # P(correct | tools used) - P(correct | no tools). NaN until both arms have a
    # minimum sample. Used as a planner prior to steer tool-enabling experiments,
    # scored only by downstream quality/reliability movement — never optimized raw.
    tool_helpfulness: float = float("nan")
    # Per-suite marginal usefulness {suite: P(correct|tool) − P(correct|no tool)},
    # computed within-suite so cross-suite difficulty can't contaminate the signal.
    # The scalar tool_helpfulness above is the mean of these. Planner prior only.
    per_suite_tool_helpfulness: dict = field(default_factory=dict)
    # AM KV compaction telemetry (populated when compact action is used)
    avg_prompt_tokens: float = 0.0  # Average context length across results
    compaction_events: int = 0  # Number of compacted slots in this eval
    # EV-8: Diversity metrics (NIB2-42). All default to NaN ("unavailable"),
    # not zero, so SafetyGate NaN-guards cannot fire on missing signal.
    # Unpopulated (NaN) until EV-8 wiring lands to call diversity_metrics.compute_diversity().
    # diversity_semantic_embedding_agreement is inference-gated: it remains
    # NaN unless an embedder is wired in at eval time.
    diversity_entropy: float = math.nan
    diversity_distinct2: float = math.nan
    diversity_self_bleu: float = math.nan
    diversity_ttr: float = math.nan
    diversity_semantic_embedding_agreement: float = math.nan
    # EV-9 / MindDR rubric telemetry. NaN means unavailable; these are emitted
    # only when a rubric scorer actually populates them.
    rubric_reasoning_trajectory: float = math.nan
    rubric_tool_calls: float = math.nan
    rubric_outline: float = math.nan
    rubric_content_stage: float = math.nan
    # EV-2: Calibration metrics (from eval-tower-verification.md)
    ece: float = 0.0  # Expected Calibration Error (10-bin). Lower = better calibrated.
    auroc: float = 0.0  # Area Under ROC Curve. Higher = better discrimination. 0 if degenerate.
    calibration_violations: int = 0  # Questions where |confidence - correctness| > 0.5
    # Branching density: fraction of reasoning steps that are divergent/exploratory.
    # From intake-378 deep-dive: high branching (>0.30) = unproductive exploration.
    # 0.0 when no <think> blocks are present in eval answers.
    branching_density: float = 0.0
    # 2026-05-23 exogenous-restart resilience (handoff Phase 4).
    # n_exogenous_recovered: questions whose initial /chat raised but the
    #   retry-after-wait succeeded. Audit-only signal — the trial is still
    #   sound.
    # n_exogenous_unrecovered: questions whose initial /chat raised, a
    #   service reload was detected, the wait+retry FAILED. Trial gets
    #   tagged bug_corrupted_by="exogenous_operator_reload" in Phase 5.
    # n_external_restart: subset of recovered+unrecovered whose marker
    #   source was != stack_commands. Surfaced for audit.
    # exogenous_question_ids: per-question audit trail.
    # exogenous_marker_log: each retry's marker_changes dict, in order.
    n_exogenous_recovered: int = 0
    n_exogenous_unrecovered: int = 0
    n_external_restart: int = 0
    exogenous_question_ids: list[str] = field(default_factory=list)
    exogenous_marker_log: list[dict] = field(default_factory=list)
    # AP-4: reviewer-calibration Pareto axes (reviewer-control-plane H8). Optional
    # quality axes carried alongside task quality/throughput. All default to NaN
    # ("unavailable this trial") so an EvalResult produced WITHOUT a reviewer in
    # the loop still leaves the objectives 4-tuple below unchanged and SafetyGate/
    # Pareto never see these. (D4: to_grep_lines now emits them UNCONDITIONALLY as
    # the literal ``null`` when NaN — the absence is explicit, not a dropped line.)
    # They become live axes only once a review_policy_trial or a
    # shadow reviewer actually populates them. reviewer_fa_rate = P(reviewer
    # approved | gate FAIL) = false-accept; reviewer_fr_rate = P(reviewer rejected
    # | gate PASS) = false-reject; ratio + per-decision latency feed H-LB.
    reviewer_fa_rate: float = math.nan
    reviewer_fr_rate: float = math.nan
    reviewer_fa_fr_ratio: float = math.nan
    review_decision_latency_ms: float = math.nan
    # SafetyGate.check() is called by several action handlers and again by the
    # main loop. Cache the first verdict on the result so one trial mutates MAD
    # history / consecutive-failure state exactly once.
    gate_verdict: SafetyVerdict | None = field(default=None, repr=False, compare=False)
    # EV-14g: append only to preserve positional construction of older fields.
    # None means a legacy or manually constructed result made no count claim.
    n_questions_requested: int | None = None
    n_questions_completed: int | None = None
    # AP-72: medians over measured question rows. None means unavailable.
    ttft_ms: float | None = None
    tpot_ms: float | None = None

    @property
    def objectives(self) -> tuple[float, float, float, float]:
        return (self.quality, self.speed, -self.cost, self.reliability)

    def to_grep_lines(self, trial_id: int = 0, species: str = "") -> str:
        """AP-13 / D4 (audit MET-1, MET-2, FIELD-1): grep-parseable METRIC lines.

        CONTRACT v2 (2026-07-20): the first line is ``METRIC schema_version: 2``.
        Every key below is emitted UNCONDITIONALLY — an unavailable / NaN value emits
        the literal ``null`` (never the string ``nan``, never a silently dropped line);
        a real zero emits ``0``/``0.0000``. This kills the old absence-vs-zero
        ambiguity where a NaN-gated key was simply omitted, so a consumer could not
        tell "not measured" from "measured zero". Interpolated names (species / suite /
        role) are sanitized so a stray ``:``/whitespace cannot break ``awk -F': '``.

        Consumers MUST parse with scripts.autopilot.metric_lines.parse_metric_lines —
        NOT ad-hoc grep/awk (that is the whole point of the versioned contract).
        """
        _fmt = _fmt_metric
        lines = [
            # D4 (MET-1): explicit contract version; v1 was the implicit, pre-null format.
            f"METRIC schema_version: {METRIC_LINE_SCHEMA_VERSION}",
            f"METRIC trial: {trial_id}",
            f"METRIC species: {_san_metric_name(species)}",
            f"METRIC tier: {self.tier}",
            f"METRIC quality: {_fmt(self.quality, '.4f')}",
            f"METRIC speed: {_fmt(self.speed, '.2f')}",
            f"METRIC speed_metric_mode: {self.speed_metric_mode}",
            f"METRIC median_request_speed: {_fmt(self.median_request_speed, '.2f')}",
            f"METRIC aggregate_speed: {_fmt(self.aggregate_speed, '.2f')}",
            f"METRIC eval_concurrency: {self.eval_concurrency}",
            f"METRIC eval_wall_s: {_fmt(self.eval_wall_s, '.2f')}",
            f"METRIC cost: {_fmt(self.cost, '.4f')}",
            f"METRIC reliability: {_fmt(self.reliability, '.4f')}",
            f"METRIC n_questions: {self.n_questions}",
        ]
        if self.core_id:
            lines.append(f"METRIC core_id: {_san_metric_name(self.core_id)}")
        for suite, q in sorted(self.per_suite_quality.items()):
            lines.append(f"METRIC suite_{_san_metric_name(suite)}: {_fmt(q, '.4f')}")
        for role, frac in sorted(self.routing_distribution.items()):
            lines.append(f"METRIC route_{_san_metric_name(role)}: {_fmt(frac, '.4f')}")
        # AP-16: Instruction token budget
        lines.append(f"METRIC instruction_tokens: {self.instruction_token_count}")
        lines.append(f"METRIC instruction_ratio: {_fmt(self.instruction_token_ratio, '.4f')}")
        # D4 (FIELD-1): degradation counts now emit UNCONDITIONALLY. A real 0 ("clean,
        # no partials") is distinct from an absent line ("never measured").
        lines.append(f"METRIC partial_count: {self.partial_count}")
        lines.append(f"METRIC degraded_count: {self.degraded_count}")
        # EV-2: Calibration metrics. ece/auroc emit ``null`` when non-finite (were
        # 'nan' / dropped); calibration_violations is an always-present count.
        lines.append(f"METRIC ece: {_fmt(self.ece, '.4f')}")
        lines.append(f"METRIC auroc: {_fmt(self.auroc, '.4f')}")
        lines.append(f"METRIC calibration_violations: {self.calibration_violations}")
        # AP-27: report-only RLVR reward view. This is deliberately log-only;
        # EvalResult.objectives, SafetyGate verdicts, Pareto archive state, and
        # journal schema remain unchanged.
        rlvr = rlvr_reward_from_result(self)
        lines.append(f"METRIC rlvr_policy: {rlvr.policy}")
        lines.append(f"METRIC rlvr_signal: {rlvr.reward_signal}")
        lines.append(f"METRIC rlvr_reward: {_fmt(rlvr.reward, '.6f')}")
        lines.append(f"METRIC rlvr_ready: {int(rlvr.ready_for_training)}")
        if rlvr.blockers:
            # Bounded, variable-length list; only meaningful when non-empty (a
            # comma-joined string value, not a numeric metric) — stays conditional.
            lines.append(f"METRIC rlvr_blockers: {','.join(rlvr.blockers)}")
        # Branching density (intake-378) + AM compaction telemetry — unconditional now.
        lines.append(f"METRIC branching_density: {_fmt(self.branching_density, '.4f')}")
        lines.append(f"METRIC avg_prompt_tokens: {_fmt(self.avg_prompt_tokens, '.0f')}")
        lines.append(f"METRIC compaction_events: {self.compaction_events}")
        # D6 (FIELD-1 partial): tool-use telemetry block. The field comments have
        # promised this since 2026-06-01 but it was never emitted; wire it in now,
        # null-gated like the rest.
        lines.append(f"METRIC mean_tools_used: {_fmt(self.mean_tools_used, '.4f')}")
        lines.append(f"METRIC tool_use_rate: {_fmt(self.tool_use_rate, '.4f')}")
        lines.append(f"METRIC total_tool_calls: {self.total_tool_calls}")
        lines.append(f"METRIC tool_helpfulness: {_fmt(self.tool_helpfulness, '.4f')}")
        # per_suite_tool_helpfulness is a dict, NOT a scalar: emit one bounded
        # ``tool_helpfulness[<suite>]`` line per POPULATED (finite) suite, and skip
        # the scalar form of the dict entirely (unavailable per-suite entries are
        # simply absent from the map rather than emitted as null — bounded).
        psth = self.per_suite_tool_helpfulness
        if isinstance(psth, dict):
            for _suite, _val in sorted(psth.items()):
                try:
                    _fv = float(_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(_fv):
                    lines.append(f"METRIC tool_helpfulness[{_san_metric_name(_suite)}]: {_fv:.4f}")
        # EV-8: Diversity metrics — unconditional; NaN → ``null``.
        for _div_key, _div_val in (
            ("diversity_entropy", self.diversity_entropy),
            ("diversity_distinct2", self.diversity_distinct2),
            ("diversity_self_bleu", self.diversity_self_bleu),
            ("diversity_ttr", self.diversity_ttr),
            ("diversity_semantic_embedding_agreement", self.diversity_semantic_embedding_agreement),
        ):
            lines.append(f"METRIC {_div_key}: {_fmt(_div_val, '.4f')}")
        # EV-9 / MindDR rubric telemetry — unconditional; NaN → ``null``.
        for _rubric_key, _rubric_val in (
            ("rubric_reasoning_trajectory", self.rubric_reasoning_trajectory),
            ("rubric_tool_calls", self.rubric_tool_calls),
            ("rubric_outline", self.rubric_outline),
            ("rubric_content_stage", self.rubric_content_stage),
        ):
            lines.append(f"METRIC {_rubric_key}: {_fmt(_rubric_val, '.4f')}")
        # AP-4: reviewer-calibration axes — unconditional; NaN → ``null`` (was dropped).
        for _rev_key, _rev_val in (
            ("reviewer_fa_rate", self.reviewer_fa_rate),
            ("reviewer_fr_rate", self.reviewer_fr_rate),
            ("reviewer_fa_fr_ratio", self.reviewer_fa_fr_ratio),
            ("review_decision_latency_ms", self.review_decision_latency_ms),
        ):
            lines.append(f"METRIC {_rev_key}: {_fmt(_rev_val, '.4f')}")
        return "\n".join(lines)


@dataclass(frozen=True)
class BaselinePin:
    """Durable identity of a baseline reference a measurement window pins against.

    EV-14c: captured BEFORE a window starts (an EV-14a band run pins the reference
    before its first repeat; ``update_baseline`` pins it at promotion entry) via
    ``Baseline.pin_tier()``. ``Baseline.pin_moved(pin)`` reports whether the tier
    reference changed since the pin — so a band measured against a reference that
    was re-scored mid-window is DETECTED as moved, never silently read as stable.
    """

    tier: int
    quality: float | None
    per_suite_quality: dict[str, float | None]
    per_suite_counts: dict[str, int]
    revision: int
    eval_quality_era: str = ""


@dataclass
class Baseline:
    quality: float = DEFAULT_BASELINE_QUALITY
    speed: float = 10.0
    cost: float = 0.5
    reliability: float = 0.9
    per_suite_quality: dict[str, float] = field(default_factory=dict)
    baselines_by_tier: dict[int, float] = field(default_factory=dict)
    per_suite_quality_by_tier: dict[int, dict[str, float | None]] = field(default_factory=dict)
    # Per-suite question counts the baseline was measured at, per tier (2026-06-06).
    # Feeds per_suite_regression_threshold so the gate knows the baseline's own
    # sampling resolution. Empty until a baseline is refreshed post-2026-06-06; the
    # gate then falls back to the result's resolution (or the fixed -0.1 floor).
    per_suite_counts_by_tier: dict[int, dict[str, int]] = field(default_factory=dict)
    frontdoor_speed: float = 10.0
    # Gate-frontier (2026-09-16): the promoted config's questions/hour, kept SEPARATE from
    # ``frontdoor_speed`` so the tokens/second throughput floor never compares q/h against
    # t/s. Informational — no floor reads it (decision note D1). None on every record written
    # before it existed; a missing key decodes back to None.
    frontdoor_task_rate_qph: float | None = None
    # Eval-instrument era this baseline was captured under (defect #1/#4 fix). Empty on a
    # legacy baseline (pre-provenance state) — which the gate treats as a PRE-E7 stamp, so a
    # legacy baseline vs the active E7 era trips the re-baseline hold. Set whenever a
    # promotion lands under a known active era, and by an operator reseed.
    eval_quality_era: str = ""
    # Speed-instrument era this baseline's ``frontdoor_speed`` was captured under. Exact
    # analogue of ``eval_quality_era`` on the THROUGHPUT axis (2026-08-03). Before this
    # existed the gate carried no speed provenance at all: the throughput floor
    # (0.8 * frontdoor_speed) could be derived from a pre-v8 measurement and charged
    # against a post-v8 trial with nothing recorded to detect it. Empty on a legacy
    # baseline (pre-provenance state), which the gate treats as a pre-boundary stamp, so a
    # legacy baseline vs an active autopilot_speed era trips the throughput re-baseline
    # hold. Stamped by update_baseline() whenever a promotion actually refreshes
    # frontdoor_speed, and by an operator reseed.
    autopilot_speed_era: str = ""
    # Cost-instrument era this baseline's ``cost`` was captured under (INF-45 W2). Exact
    # analogue of ``eval_quality_era`` / ``autopilot_speed_era`` on the COST axis. Before this
    # existed ``cost`` was a bare 0.5 with no provenance. Empty on a legacy baseline, which
    # the gate treats as a pre-boundary stamp. Stamped by update_baseline() whenever a
    # promotion refreshes ``cost``; only emitted/decoded when known, so state stays
    # byte-identical until a cost era is configured.
    cost_era: str = ""
    # Path this baseline was loaded from. save() writes back here by default so a
    # gate constructed with a custom baseline_path (e.g. a tmp file in tests) can
    # NEVER clobber the production orchestration/autopilot_baseline.yaml. Excluded
    # from equality so two baselines with the same metrics still compare equal.
    # (2026-05-31: a test fixture's update_baseline() wrote quality=2.9 to the real
    #  baseline via the DEFAULT_BASELINE_PATH fallback, gate-locking the live loop.)
    source_path: Path | None = field(default=None, compare=False, repr=False)
    # EV-14c: per-tier monotonic revision of the tier baseline reference. Bumped by
    # update_tier() on every write that actually changes the reference identity (tier
    # quality, a per-suite entry, or a per-suite count). A measurement window
    # (e.g. an EV-14a band run) pins the reference before it starts via pin_tier()
    # and detects a moved reference afterwards via pin_moved() — a re-score can no
    # longer move the baseline silently under a running window. Persisted through
    # load/save/apply_state/to_state_dict so a restart cannot hide a move.
    tier_revisions: dict[int, int] = field(default_factory=dict)
    # Live measurement-window pins registered by pin_tier(), so update_tier can NAME
    # the windows its write invalidates. Never persisted: a pin is a per-process
    # window, and a persisted pin would outlive the process that measured against it.
    _pins: dict[str, BaselinePin] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def load(cls, path: Path | None = None, state: dict[str, Any] | None = None) -> Baseline:
        path = path or DEFAULT_BASELINE_PATH
        baseline = cls(source_path=path)
        ceiling = _archive_quality_ceiling()  # B2-20: one journal replay for every guard
        if not path.exists():
            log.warning("No baseline file at %s, using defaults", path)
        else:
            try:
                data = yaml.safe_load(path.read_text())
            except (yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
                raise BaselineCorruptError(
                    f"Baseline file {path} is unreadable/unparseable ({exc}). "
                    f"{_BASELINE_REMEDIATION}"
                ) from exc
            if data is None or not isinstance(data, dict):
                raise BaselineCorruptError(
                    f"Baseline file {path} is an empty or non-mapping baseline file. "
                    f"{_BASELINE_REMEDIATION}"
                )
            if "quality" not in data:
                # RC-12 (audit 2026-09-08): a persisted baseline that never named a
                # quality must not silently inherit the legacy calibration number.
                # Loud: strict same-tier gating is unaffected (SG-3 already forces
                # strict and skips when no same-tier baseline exists), but anything
                # reading the legacy top-level value sees a number nobody re-derived.
                log.warning(
                    "Baseline file %s names no quality source (no `quality` key); "
                    "applying the documented 2026-04-04 T2 calibration fallback %.3f "
                    "for legacy reads. Re-seed from a real eval before anything "
                    "decision-grade reads this baseline.",
                    path,
                    baseline.quality,
                )
            baseline._apply_fields(data, path, "", ceiling)
        if state:
            baseline.apply_state(state, path, ceiling=ceiling)
        return baseline

    def _apply_fields(
        self,
        data: Mapping[str, Any],
        path: Path,
        label_prefix: str,
        ceiling: Callable[[int], float | None],
    ) -> None:
        """Validate and apply every persisted field present in ``data``.

        B2-20: the one validator for the YAML file (load) and the state dict (apply_state).
        An invalid value is logged loudly and the current one kept — the class default on a
        fresh load, the previous value on a state apply."""
        if "quality" in data:
            quality = self._validate_quality(
                data.get("quality"), self.quality, label_prefix + "quality", path
            )
            # Above-archive-max guard (defense-in-depth). The scale guard only catches values
            # outside [0, QUALITY_MAX]; a 2.900 baseline over a 2.400 frontier max is in scale
            # yet unachievable, and it force-reverts every honest trial (2026-05-31). Skipped
            # when the archive is empty/unreadable (fresh start) so bootstrap is never blocked.
            archive_max = ceiling(DEFAULT_FRONTIER_TIER) if quality is not None else None
            if archive_max is not None and quality > archive_max + BASELINE_ARCHIVE_TOLERANCE:
                log.error(
                    "Baseline %squality %.3f in %s exceeds Pareto archive max %.3f — "
                    "unachievable/corrupt; it would gate-lock the loop. Keeping %.3f. "
                    "Recompute the baseline from a real eval "
                    "(autopilot.py checkpoint --production-best).",
                    label_prefix,
                    quality,
                    path,
                    archive_max,
                    self.quality,
                )
            elif quality is not None:
                self.quality = quality
        # speed/frontdoor_speed must be finite and > 0: a null/negative frontdoor_speed
        # either raises a TypeError inside check() (None * 0.8) or silently disarms the
        # throughput floor (result.speed < negative is never true). cost may be 0.
        if "speed" in data:
            self.speed = self._validate_positive_float(
                data.get("speed"), self.speed, label_prefix + "speed", path
            )
        if "cost" in data:
            self.cost = self._validate_positive_float(
                data.get("cost"), self.cost, label_prefix + "cost", path, allow_zero=True
            )
        if "reliability" in data:
            reliability = data.get("reliability")
            if (
                isinstance(reliability, bool)
                or not isinstance(reliability, (int, float))
                or not 0.0 <= reliability <= RELIABILITY_MAX
            ):
                log.error(
                    "Corrupt baseline %sreliability %r in %s (valid 0..%.1f); keeping %.3f",
                    label_prefix,
                    reliability,
                    path,
                    RELIABILITY_MAX,
                    self.reliability,
                )
            else:
                self.reliability = float(reliability)
        if "frontdoor_speed" in data:
            self.frontdoor_speed = self._validate_positive_float(
                data.get("frontdoor_speed"),
                self.frontdoor_speed,
                label_prefix + "frontdoor_speed",
                path,
            )
        if "frontdoor_task_rate_qph" in data:
            qph = self._optional_positive_float(
                data.get("frontdoor_task_rate_qph"), label_prefix + "frontdoor_task_rate_qph", path
            )
            if qph is not None:
                self.frontdoor_task_rate_qph = qph
        if "per_suite_quality" in data:
            self.per_suite_quality = {
                suite: self._validate_quality(
                    value, None, f"{label_prefix}per_suite_quality[{suite}]", path
                )
                for suite, value in (data.get("per_suite_quality") or {}).items()
            }
        self.baselines_by_tier.update(
            _normalize_float_by_tier(data.get("baselines_by_tier", {}), path)
        )
        # B3 / SG-4: the same above-archive-max guard per tier, for both sources.
        _drop_over_archive_max_tiers(self.baselines_by_tier, path, ceiling)
        self.per_suite_quality_by_tier.update(
            _normalize_suite_by_tier(data.get("per_suite_quality_by_tier", {}), path)
        )
        self.per_suite_counts_by_tier.update(
            _normalize_counts_by_tier(data.get("per_suite_counts_by_tier", {}), path)
        )
        self.tier_revisions.update(
            _normalize_tier_revisions(data.get("tier_revisions", {}), path)
        )

    @staticmethod
    def _validate_quality(
        value: float | None, fallback: float | None, label: str, path: Path
    ) -> float | None:
        """Reject an out-of-[0, QUALITY_MAX] quality value (corrupt/wrong-scale baseline).

        Returns `fallback` when the value is impossible, after logging loudly. A None
        value (per-suite "not yet populated") passes through unchanged so the per-suite
        regression gate stays disabled for that suite.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            log.error(
                "Corrupt baseline %s=%r in %s is not a number — the regression gate "
                "cannot compare it; falling back to %s. Recompute from a real 0-3 eval.",
                label,
                value,
                path,
                fallback,
            )
            return fallback
        if not 0.0 <= value <= QUALITY_MAX:
            log.error(
                "Corrupt baseline %s=%.3f in %s exceeds valid quality scale [0, %.1f] — "
                "this would force-revert every trial via the regression gate; "
                "falling back to %s. Recompute the baseline from a real 0-3 eval.",
                label,
                value,
                path,
                QUALITY_MAX,
                fallback,
            )
            return fallback
        return value

    @staticmethod
    def _optional_positive_float(value: Any, label: str, path: Path) -> float | None:
        """None for an absent value; a validated positive float otherwise (None if corrupt)."""
        if value is None:
            return None
        fval = Baseline._validate_positive_float(value, math.nan, label, path)
        return None if math.isnan(fval) else fval

    @staticmethod
    def _validate_positive_float(
        value: Any,
        fallback: float,
        label: str,
        path: Path,
        *,
        allow_zero: bool = False,
    ) -> float:
        """Reject a non-numeric / non-finite / non-positive baseline scalar.

        A null/None, bool, non-numeric string, NaN/inf, or <= 0 value (< 0 when
        ``allow_zero``) would later raise a TypeError inside check() or silently
        disarm a floor (e.g. a negative ``frontdoor_speed``). Log loudly and fall
        back to the safe default; mirrors the ``_validate_quality`` log style.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            log.error(
                "Corrupt baseline %s=%r in %s is not a number; using default %s.",
                label,
                value,
                path,
                fallback,
            )
            return fallback
        fval = float(value)
        if not math.isfinite(fval):
            log.error(
                "Corrupt baseline %s=%r in %s is non-finite; using default %s.",
                label,
                value,
                path,
                fallback,
            )
            return fallback
        below = fval < 0.0 if allow_zero else fval <= 0.0
        if below:
            log.error(
                "Corrupt baseline %s=%.3f in %s must be %s; using default %s.",
                label,
                fval,
                path,
                ">= 0" if allow_zero else "> 0",
                fallback,
            )
            return fallback
        return fval

    def save(self, path: Path | None = None) -> None:
        path = path or self.source_path or DEFAULT_BASELINE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 1,
            "quality": self.quality,
            "speed": self.speed,
            "cost": self.cost,
            "reliability": self.reliability,
            "per_suite_quality": self.per_suite_quality,
            "baselines_by_tier": self.baselines_by_tier,
            "per_suite_quality_by_tier": self.per_suite_quality_by_tier,
            "per_suite_counts_by_tier": self.per_suite_counts_by_tier,
            "tier_revisions": self.tier_revisions,
            "frontdoor_speed": self.frontdoor_speed,
        }
        if self.frontdoor_task_rate_qph is not None:
            data["frontdoor_task_rate_qph"] = self.frontdoor_task_rate_qph
        _atomic_write_text(path, yaml.dump(data, default_flow_style=False, allow_unicode=True))

    def apply_state(
        self,
        state: dict[str, Any],
        path: Path | None = None,
        *,
        ceiling: Callable[[int], float | None] | None = None,
    ) -> None:
        state_path = path or self.source_path or DEFAULT_BASELINE_PATH
        # ``baseline_state`` is the live authority while present (see
        # ``_baseline_state_for_startup_gate``): every field emitted by ``to_state_dict`` is
        # applied, so an operator reseed cannot start with stale speed/reliability floors.
        self._apply_fields(state, state_path, "state.", ceiling or _archive_quality_ceiling())
        era = state.get("eval_quality_era")
        if isinstance(era, str) and era.strip():
            self.eval_quality_era = era.strip()
        speed_era = state.get("autopilot_speed_era")
        if isinstance(speed_era, str) and speed_era.strip():
            self.autopilot_speed_era = speed_era.strip()
        cost_era = state.get("cost_era")
        if isinstance(cost_era, str) and cost_era.strip():
            self.cost_era = cost_era.strip()

    def quality_for_tier(self, tier: int, *, strict: bool = False) -> float | None:
        """Return same-tier quality baseline; lenient mode falls back to legacy `quality`."""
        tier_quality = self.baselines_by_tier.get(int(tier))
        if tier_quality is not None:
            return tier_quality
        return None if strict else self.quality

    def per_suite_for_tier(self, tier: int, *, strict: bool = False) -> dict[str, float | None]:
        """Return same-tier per-suite baselines; lenient mode falls back to legacy suite values."""
        tier_suites = self.per_suite_quality_by_tier.get(int(tier))
        if tier_suites is not None:
            return tier_suites
        return {} if strict else self.per_suite_quality

    def per_suite_counts_for_tier(self, tier: int) -> dict[str, int]:
        """Return the per-suite question counts the same-tier baseline was measured at.

        Empty when the baseline predates per-suite count tracking (2026-06-06) —
        callers then fall back to the result's own resolution / the fixed floor."""
        return self.per_suite_counts_by_tier.get(int(tier), {})

    def tier_revision(self, tier: int) -> int:
        """Current revision of the T<tier> baseline reference (0 before any write)."""
        return self.tier_revisions.get(int(tier), 0)

    def pin_tier(
        self, tier: int, pin_id: str | None = None, *, register: bool = True
    ) -> BaselinePin:
        """Capture the current T<tier> reference identity for a measurement window.

        EV-14c: call BEFORE the window starts (an EV-14a band run pins the reference
        before its first repeat). The returned pin records the tier revision, so any
        baseline write during the window is DETECTABLE via ``pin_moved()`` instead of
        being silently collapsed over. With ``register=True`` (the default) the pin is
        kept so ``update_tier()`` can NAME the windows its write invalidates; a
        window that IS the writer itself (``update_baseline``'s read-to-write span)
        passes ``register=False`` so its own write is not reported against it.
        """
        tier = int(tier)
        pin = BaselinePin(
            tier=tier,
            quality=self.quality_for_tier(tier, strict=True),
            per_suite_quality=dict(self.per_suite_quality_by_tier.get(tier, {})),
            per_suite_counts=dict(self.per_suite_counts_by_tier.get(tier, {})),
            revision=self.tier_revision(tier),
            eval_quality_era=self.eval_quality_era,
        )
        if register:
            key = pin_id or f"t{tier}-r{pin.revision}"
            self._pins.setdefault(key, pin)
        return pin

    def pin_moved(self, pin: BaselinePin) -> bool:
        """True when the T<tier> reference changed since ``pin`` was captured.

        A band measured against a moved reference is INVALID — never "no change".
        This is the detector that makes a silently-moved baseline impossible
        (EV-14c): callers that cannot tolerate the move refuse or re-measure.
        """
        return self.tier_revision(pin.tier) != pin.revision

    def pins_for_tier(self, tier: int) -> tuple[BaselinePin, ...]:
        """Registered measurement-window pins on one tier, oldest first."""
        tier = int(tier)
        return tuple(pin for pin in self._pins.values() if pin.tier == tier)

    @staticmethod
    def _fmt_quality(value: Any) -> str:
        """Render a quality reference for the moved-reference log line (None as absent)."""
        if value is None:
            return "absent"
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return str(value)

    def update_tier(self, result: EvalResult, *, task_rate_qph: float | None = None) -> None:
        """Rewrite the T<tier> baseline reference — with an explicit moved-reference record.

        EV-14c (defect, not enhancement): the pre-fix write was ``dict.update``
        semantics — a re-score of the same suite silently overwrote the prior baseline
        with no record that one existed, so a measurement window (e.g. an EV-14a band
        run) pinned against the old reference could not detect that its reference had
        been moved mid-window. This is the collapse point that gates decisions. Now:

        * every write that actually changes the reference identity (tier quality, a
          per-suite entry, or a per-suite count) bumps the tier revision — the
          reference is never "same" after a move;
        * the move is logged explicitly (BASELINE MOVED: prior -> new) — never silent;
        * every REGISTERED measurement pin the write invalidates is named in that log,
          so the windows affected are visible at write time, and
          ``pin_moved(pin)`` renders the same verdict at read time.
        """
        tier = int(result.tier)
        moved: list[str] = []
        prior_quality = self.baselines_by_tier.get(tier)
        if result.quality != prior_quality:
            moved.append(
                f"tier quality {self._fmt_quality(prior_quality)} -> "
                f"{self._fmt_quality(result.quality)}"
            )
            self.baselines_by_tier[tier] = result.quality
        suite_map = self.per_suite_quality_by_tier.setdefault(tier, {})
        for suite, quality in (result.per_suite_quality or {}).items():
            if quality != suite_map.get(suite):
                moved.append(
                    f"suite {suite!r} {self._fmt_quality(suite_map.get(suite))} -> "
                    f"{self._fmt_quality(quality)}"
                )
                suite_map[suite] = quality
        result_counts = getattr(result, "per_suite_counts", None) or {}
        if result_counts:
            count_map = self.per_suite_counts_by_tier.setdefault(tier, {})
            for suite, count in result_counts.items():
                if count != count_map.get(suite):
                    moved.append(f"suite {suite!r} counts {count_map.get(suite)} -> {count}")
                    count_map[suite] = count
        if tier == DEFAULT_FRONTIER_TIER:
            self.quality = result.quality
            self.per_suite_quality.update(result.per_suite_quality)
            if result.speed > 0:
                # ``result.speed`` is always the trial's tokens/second measurement: a
                # questions/hour promotion field is routed to ``task_rate_qph`` instead
                # (promotion_fields_from_objectives), never into ``speed``.
                self.frontdoor_speed = result.speed
            qph = task_rate_qph if task_rate_qph is not None else seq_task_rate_qph_from(result)
            if qph is not None and math.isfinite(float(qph)) and float(qph) > 0:
                self.frontdoor_task_rate_qph = float(qph)
            # B3 / MISC-1: the top-level speed/cost/reliability scalars describe the
            # DEFAULT_FRONTIER_TIER production point and feed the throughput floor; gate
            # them on the same tier check as quality/frontdoor_speed. Previously an
            # audit-only / off-frontier tier (e.g. T2) promotion clobbered them with its
            # own (differently-measured) numbers, corrupting the frontier baseline.
            self.speed = result.speed
            self.cost = result.cost
            self.reliability = result.reliability
        if not moved:
            return
        revision = self.tier_revisions.get(tier, 0) + 1
        self.tier_revisions[tier] = revision
        invalidated = self.pins_for_tier(tier)
        log.warning(
            "BASELINE MOVED T%d (%s); tier revision %d -> %d%s",
            tier,
            "; ".join(moved),
            revision - 1,
            revision,
            f"; invalidated measurement pins: {[key for key in self._pins if self._pins[key].tier == tier]}"
            if invalidated
            else "",
        )

    def to_state_dict(self) -> dict[str, Any]:
        """State payload for in-memory baseline promotions; YAML remains the seed config."""
        payload: dict[str, Any] = {
            "quality": self.quality,
            "speed": self.speed,
            "cost": self.cost,
            "reliability": self.reliability,
            "per_suite_quality": self.per_suite_quality,
            "baselines_by_tier": {
                str(tier): quality for tier, quality in sorted(self.baselines_by_tier.items())
            },
            "per_suite_quality_by_tier": {
                str(tier): suites for tier, suites in sorted(self.per_suite_quality_by_tier.items())
            },
            "per_suite_counts_by_tier": {
                str(tier): counts for tier, counts in sorted(self.per_suite_counts_by_tier.items())
            },
            "frontdoor_speed": self.frontdoor_speed,
        }
        # Only emit the revision map when non-empty — keeps a legacy (pre-EV-14c)
        # baseline's state payload byte-identical, and a missing key decodes back to
        # the no-writes-yet default (revision 0 per tier).
        if self.tier_revisions:
            payload["tier_revisions"] = {
                str(tier): revision for tier, revision in sorted(self.tier_revisions.items())
            }
        # Only emit the era stamp when known — keeps a legacy (unstamped) baseline's state
        # payload byte-identical, and lets a missing key decode back to the pre-E7 default.
        if self.eval_quality_era:
            payload["eval_quality_era"] = self.eval_quality_era
        # Same contract on the speed axis: only emit when known, so a legacy (unstamped)
        # baseline's state payload stays byte-identical and a missing key decodes back to
        # the pre-boundary default.
        if self.autopilot_speed_era:
            payload["autopilot_speed_era"] = self.autopilot_speed_era
        # Same contract on the cost axis (INF-45 W2): emit only when known.
        if self.cost_era:
            payload["cost_era"] = self.cost_era
        # Only emit when known — a pre-2026-09-16 payload stays byte-identical.
        if self.frontdoor_task_rate_qph is not None:
            payload["frontdoor_task_rate_qph"] = self.frontdoor_task_rate_qph
        return payload


@dataclass(frozen=True)
class BaselineUpdateResult:
    updated: bool
    reason: str
    tier: int
    previous_quality: float | None
    new_quality: float
    proof: dict[str, Any] = field(default_factory=dict)
    # B8 / SG-0: non-empty ONLY when _baseline_eligible refused the write (a stale or
    # unverifiable contention matrix froze the baseline ratchet). Operator remediation is
    # to re-measure/refresh the matrix so it is certified-fresh against the live topology.
    # Empty on every eligible path (including ordinary monotonic/seq skips), so a caller
    # can distinguish "ratchet frozen, go re-measure" from "candidate simply not better".
    ineligible_reason: str = ""
    # Gate-frontier (2026-09-16): which promotion rule the archive stage applied —
    # ``frontier`` | ``empty_frontier_repro`` | ``seed`` (plus ``refused_guard_unavailable`` /
    # ``archive_unavailable_no_baseline``). Empty when an earlier gate returned first.
    promotion_rule: str = ""
    # B4 / SEQ-2: machine token naming WHY the sequential anti-ratchet refused a write.
    # ``seq_inputs_unavailable`` = the sequential path is ON but no confirmed/refuted
    # verdict could be rendered (fresh journal / missing question_results) → fail-closed.
    # ``seq_not_confirmed`` = a verdict was rendered but did not clear confirm_e. Empty on
    # every other path, so a caller can tell "accumulate journal evidence" from "candidate
    # simply not confirmed yet" from an ordinary monotonic skip. Kept distinct from
    # ineligible_reason (which is reserved for the SG-0 matrix-freeze case).
    seq_refused_reason: str = ""
    # RTG-02 (2026-09-14): True when this call re-anchored the SPEED axis only —
    # ``frontdoor_speed`` refreshed and ``autopilot_speed_era`` stamped — while the quality
    # promotion itself was refused. Never True on a completed promotion (that path stamps
    # both eras as part of the write), so a caller can tell "the throughput fence just closed
    # on its own instrument" from "the baseline ratcheted".
    speed_reseeded: bool = False
    # AP-57 (operator ruled B, 2026-09-17): the provenance of that speed-axis reseed —
    # ``{previous_speed, new_speed, previous_speed_era, new_speed_era, tier}`` — so the
    # caller can journal an append-only ``speed_axis_reseed`` receipt. Empty unless
    # ``speed_reseeded`` is True.
    speed_reseed: dict[str, Any] = field(default_factory=dict)
    # B2-09: machine token naming the refusal path (``refused_*`` / ``skipped_*``); empty on a
    # completed promotion. The prose ``reason`` is for humans and may be reworded freely.
    refusal_code: str = ""
    # W-33: structured era-fence/discriminability/P3-canary receipt (verdict JSON dict) when
    # the caller supplied ``w33_inputs``; empty otherwise (legacy path unchanged).
    w33_gate: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class W33GateInputs:
    """Caller-supplied W-33 evidence for a promotion (incumbent vs candidate trial)."""

    incumbent: TrialRecord
    candidate: TrialRecord
    min_discriminable_n: int
    variance_ceiling: float
    axis: ComparisonAxis = "goodput_qph"
    waiver: OperatorEraBridgeWaiver | None = None
    seed: int = 0
    resamples: int = 10_000


@dataclass(frozen=True)
class _Refusal:
    code: str
    reason: str


REFUSAL_NOT_MONOTONIC = "skipped_not_monotonic"
_NO_QUANTUM_REASON = "missing n_questions/per-suite counts for reproduced baseline promotion"


# ── HIL-6 S4: side-effect-free verdict legs ─────────────────────────────────────
#
# The checks SafetyGate.check() runs, as pure functions over explicit evidence: no gate
# state is read or written, the live Pareto archive is never consulted, and nothing is
# logged. check() calls these in its original order and then applies its own side effects
# (consecutive failures, the MAD history window, the once-per-gate hold logs, the cached
# verdict on the EvalResult). verdict_from_evidence() composes the same legs for a caller that owns
# its own reference (the HIL sibling loop: its incumbent arm, never AutoPilot's baseline),
# so a sibling can consume a verdict but can never ratchet AutoPilot. Environment knobs
# (AUTOPILOT_RELIABILITY_FLOOR, AUTOPILOT_PER_SUITE_BASELINE_MIN_N) are configuration and
# are read the same way check() reads them; GateEvidence.reliability_floor pins the first.


@dataclass(frozen=True)
class GateLeg:
    """One check's contribution to a verdict, in check() order."""

    violations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()


def quality_not_finite_leg(quality: float) -> GateLeg:
    """SG-5 (B3b): a non-finite quality fails closed before any comparison."""
    if not math.isfinite(quality):
        return GateLeg(
            violations=("quality is not finite — degenerate eval",),
            categories=("quality_not_finite",),
        )
    return GateLeg()


def quality_unmeasured_leg(quality: float, quality_measured: bool, reason: str) -> GateLeg:
    """ETR-2: a placeholder quality (nothing scored) fails closed on the quality axis."""
    if quality_measured:
        return GateLeg()
    unmeasured_reason = str(reason or "") or "unspecified"
    return GateLeg(
        violations=(
            f"Quality NOT MEASURED ({unmeasured_reason}): the reported quality "
            f"{quality:.3f} is a placeholder, not a measurement — candidate is "
            "not promotable on the quality axis (ETR-2, fail-closed); quality floor / "
            "regression / per-suite checks suppressed",
        ),
        categories=("quality_not_measured",),
    )


def reliability_floor_leg(reliability: float, floor: float) -> GateLeg:
    """REL-1 (B1): below the floor the eval evidence is untrustworthy (RETRY, not revert)."""
    if math.isfinite(reliability) and reliability < floor:
        return GateLeg(
            violations=(
                f"Reliability {reliability:.2f} below floor {floor:.2f} — "
                "eval evidence untrustworthy (infra errors), quality checks suppressed",
            ),
            categories=("reliability_floor",),
        )
    return GateLeg()


def speed_physicality_leg(
    speed: float,
    ceiling: float | None,
    *,
    ttft_ms: float | None = None,
    tpot_ms: float | None = None,
    ttft_floor_ms: float | None = None,
    tpot_floor_ms: float | None = None,
) -> GateLeg:
    """AP-72 physical bounds over measured metrics, independent of reliability."""
    violations: list[str] = []
    categories: list[str] = []
    if ceiling is not None and math.isfinite(speed) and speed > ceiling:
        violations.append(
            f"Reported speed {speed:.1f} t/s exceeds the physical bound {ceiling:.1f} t/s — "
            "metric event is not physical (AP-72); trial invalid, not a keep"
        )
        categories.append("speed_above_physical_bound")
    for metric, measured, floor in (
        ("ttft", ttft_ms, ttft_floor_ms),
        ("tpot", tpot_ms, tpot_floor_ms),
    ):
        if floor is not None and measured is not None and math.isfinite(measured) and measured < floor:
            violations.append(
                f"Reported {metric.upper()} {measured:.6g} ms is below the physical floor "
                f"{floor:.6g} ms (AP-72)"
            )
            categories.append(f"{metric}_below_physical_floor")
    return GateLeg(violations=tuple(violations), categories=tuple(categories))


def quality_rebaseline_hold_leg(resident_era: str, active_era: str | None) -> GateLeg:
    """Defect #3: the eval-instrument re-baseline hold's warning (the legs it suppresses
    are skipped by the caller)."""
    return GateLeg(
        warnings=(
            "Eval-instrument re-baseline hold: resident baseline era="
            f"{resident_era or '<pre-boundary>'} != active eval_quality "
            f"era={active_era}; cross-era regression/per-suite/MAD gating "
            "SUPPRESSED. Reseed a same-era baseline (post-boundary eval) before quality "
            "promote/revert can resume.",
        ),
        categories=("quality_rebaseline_required",),
    )


def _observe_overage(observer: Any, name: str, values: Any) -> None:
    """Best-effort private telemetry; an observer can never alter a verdict."""
    if observer is not None:
        try:
            observer(name, *values())
        except Exception:  # telemetry is never on the safety decision path
            pass


def quality_floor_leg(quality: float, tier: int, *, observer: Any = None) -> GateLeg:
    """1. Tier-aware absolute quality floor."""
    quality_floor = QUALITY_FLOOR_T0 if tier == 0 else QUALITY_FLOOR_T1
    if quality < quality_floor:
        _observe_overage(observer, "quality_floor", lambda: (quality_floor - quality, quality_floor))
        return GateLeg(
            violations=(f"Quality floor violation: {quality:.3f} < {quality_floor} (tier {tier})",),
            categories=("quality_floor",),
        )
    return GateLeg()


def regression_leg(quality: float, baseline_q: float | None, *, observer: Any = None) -> tuple[GateLeg, bool]:
    """2. Relative regression vs the strict same-tier baseline.

    Returns the leg and whether the result is an improvement-or-flat against a positive
    baseline (the branch where check() applies its noise filter). ``baseline_q`` None or
    non-positive skips the comparison."""
    if baseline_q is None or not baseline_q > 0:
        return GateLeg(), False
    relative_delta = (quality - baseline_q) / baseline_q
    if relative_delta < REGRESSION_THRESHOLD:
        _observe_overage(observer, "regression", lambda: (REGRESSION_THRESHOLD - relative_delta, -REGRESSION_THRESHOLD))
        return GateLeg(
            violations=(
                f"Quality regression: {quality:.3f} vs baseline {baseline_q:.3f} "
                f"({relative_delta:+.1%}, threshold: {REGRESSION_THRESHOLD:+.0%})",
            ),
            categories=("regression",),
        ), False
    if relative_delta < 0:
        return GateLeg(
            warnings=(
                f"Slight quality drop: {quality:.3f} vs baseline {baseline_q:.3f} "
                f"({relative_delta:+.1%})",
            ),
        ), False
    return GateLeg(), True


def mad_significance(history: Any, new_quality: float) -> tuple[bool, float, float, float]:
    """Whether ``new_quality`` is significant against a MAD window snapshot.

    Returns (is_significant, z_mad, median, mad). Fewer than MAD_MIN_SAMPLES samples →
    (True, NaN, NaN, NaN): insufficient data to filter, accept at face value. One-sided
    (B2-03): only a gain over the history median is significant, and z is signed."""
    history = list(history)
    if len(history) < MAD_MIN_SAMPLES:
        return True, math.nan, math.nan, math.nan
    median_q = statistics.median(history)
    mad = statistics.median(abs(x - median_q) for x in history)
    if mad == 0:
        # SG-7 (B9): a saturated / degenerate window (every recent same-tier sample
        # identical) has MAD == 0. The old rule "any nonzero delta is significant"
        # promoted a single-question flip to a real gain. Require the delta to clear
        # TWO single-flip quanta before calling it significant. z is undefined for a
        # zero-MAD window → NaN; check() tags the resulting within-band case
        # ``mad_zero_window`` so a NaN z can no longer dodge the noise classification.
        return (new_quality - median_q > MAD_ZERO_MIN_DELTA), math.nan, median_q, 0.0
    z_mad = (new_quality - median_q) / (mad * MAD_CONSISTENCY)
    return z_mad > MAD_Z_THRESHOLD, z_mad, median_q, mad


def mad_noise_leg(
    quality: float, baseline_q: float | None, significance: tuple[bool, float, float, float]
) -> GateLeg:
    """MAD noise filter (intake-421) on an improvement: never blocks, only classifies."""
    is_sig, z_mad, median_q, mad = significance
    if is_sig:
        return GateLeg()
    categories = ["mad_noise"]
    # SG-7 (B9): a degenerate / saturated window yields a NaN z (MAD == 0); tag it
    # distinctly so it still rides the mad_noise exclusion path while staying auditable.
    if math.isnan(z_mad):
        categories.append("mad_zero_window")
    # B2-03: above the baseline but significantly BELOW the recent level is not a fresh gain
    # either; it rides the mad_noise exclusion, tagged distinctly.
    below_recent = (
        quality - median_q < -MAD_ZERO_MIN_DELTA if mad == 0 else z_mad < -MAD_Z_THRESHOLD
    )
    if below_recent:
        categories.append("below_recent_level")
    # Convergence-vs-corruption disambiguation (2026-05-31): a within-noise result whose
    # history median is itself significantly above the baseline REPRODUCES an established
    # gain; tag it so the planner never lumps it with noisy/untrustworthy trials.
    base_q = baseline_q
    reproduction_confirmed = (
        not below_recent
        and base_q is not None
        and base_q > 0
        and not math.isnan(median_q)
        and mad > 0
        and (median_q - base_q) > MAD_Z_THRESHOLD * mad * MAD_CONSISTENCY
    )
    if reproduction_confirmed:
        categories.append("reproduction_confirmed")
    convergence_note = (
        " Reproduces an established above-baseline level "
        "(history median {:.3f} >> baseline {:.3f}): this is a "
        "convergence/confirmation of an existing gain, NOT "
        "instrument noise or a corrupted trial.".format(median_q, base_q)
        if reproduction_confirmed
        else ""
    )
    verdict_text = (
        "Improvement over baseline but significantly BELOW recent level"
        if below_recent
        else "Improvement within noise"
    )
    return GateLeg(
        warnings=(
            f"{verdict_text} (MAD filter): q={quality:.3f} "
            f"vs history median {median_q:.3f} (MAD={mad:.4f}, z={z_mad:.2f}, "
            f"threshold={MAD_Z_THRESHOLD}); still journaled, excluded "
            f"from archive/learning by autopilot." + convergence_note,
        ),
        categories=tuple(categories),
    )


def per_suite_regression_leg(
    per_suite_quality: Any,
    baseline_suites: Any,
    result_counts: Any,
    baseline_counts: Any,
    *, observer: Any = None,
) -> GateLeg:
    """3. Resolution-aware per-suite regression (N-aware binding; see check())."""
    violations: list[str] = []
    warnings: list[str] = []
    categories: list[str] = []
    for suite, quality in per_suite_quality.items():
        baseline_q = baseline_suites.get(suite)
        if baseline_q is not None:
            suite_delta = quality - baseline_q
            result_n = result_counts.get(suite)
            baseline_n = baseline_counts.get(suite)
            threshold = per_suite_regression_threshold(result_n, baseline_n)
            # B2 / SG-1: fire only when the delta is strictly MORE negative than the
            # single-flip quantum (PER_SUITE_EPS absorbs float rounding at the boundary).
            if suite_delta < threshold - PER_SUITE_EPS:
                msg = (
                    f"Suite '{suite}' regression: {suite_delta:+.3f} "
                    f"(threshold: {threshold:+.3f}; "
                    f"n_result={result_n}, n_baseline={baseline_n})"
                )
                # tool_use sentinel suite is inherently flaky: only catastrophic drops
                # (delta <= -TOOL_USE_CATASTROPHIC_REGRESSION) are hard violations.
                is_tool_use_advisory = (
                    suite == "tool_use" and suite_delta > -TOOL_USE_CATASTROPHIC_REGRESSION
                )
                if is_tool_use_advisory:
                    warnings.append(
                        f"{msg} tool_use regression treated as advisory — "
                        f"only catastrophic drops (<= -{TOOL_USE_CATASTROPHIC_REGRESSION}) "
                        "are hard violations for this suite."
                    )
                    if "tool_use_regression_advisory" not in categories:
                        categories.append("tool_use_regression_advisory")
                else:
                    binding_cap: list[float] = []
                    binding = _per_suite_regression_binding(
                        suite_delta, result_n, baseline_n,
                        binding_cap_observer=binding_cap.append if observer is not None else None,
                    )
                    if binding:
                        violations.append(msg)
                        def observed_cap() -> float:
                            caps = [-threshold, *binding_cap]
                            if suite == "tool_use":
                                caps.append(TOOL_USE_CATASTROPHIC_REGRESSION)
                            return max(caps)
                        _observe_overage(observer, f"per_suite:{suite}", lambda: (
                            -suite_delta - observed_cap(), observed_cap()))
                        if "per_suite_regression" not in categories:
                            categories.append("per_suite_regression")
                    else:
                        min_baseline_n = _per_suite_baseline_min_n()
                        if baseline_n is not None and 0 < baseline_n < min_baseline_n:
                            # 2026-07-16 thrash: a tiny-n baseline cannot certify a HARD
                            # rollback; the suite still counts in aggregate scoring.
                            warnings.append(
                                f"{msg} treated as advisory (small-sample baseline): "
                                f"baseline n={baseline_n} < {min_baseline_n} is too "
                                "sparse to certify a hard rollback."
                            )
                        else:
                            warnings.append(
                                f"{msg} treated as advisory because per-suite support "
                                f"is below n={PER_SUITE_BINDING_MIN_COUNT} and the "
                                "drop is not catastrophic."
                            )
                        if "per_suite_regression_advisory" not in categories:
                            categories.append("per_suite_regression_advisory")
    return GateLeg(tuple(violations), tuple(warnings), tuple(categories))


def routing_diversity_leg(routing_distribution: Any, *, observer: Any = None) -> GateLeg:
    """4. Architect-tier routing cap."""
    architect_frac = routing_distribution.get("architect", 0.0)
    if architect_frac > ARCHITECT_ROUTING_CAP:
        _observe_overage(observer, "routing_diversity", lambda: (architect_frac - ARCHITECT_ROUTING_CAP, ARCHITECT_ROUTING_CAP))
        return GateLeg(
            violations=(
                f"Routing diversity violation: {architect_frac:.1%} architect-tier "
                f"(cap: {ARCHITECT_ROUTING_CAP:.0%})",
            ),
            categories=("routing_diversity",),
        )
    return GateLeg()


def throughput_speed_for_floor(result: Any) -> float:
    """Speed the throughput floor is judged on.

    Serial evals (concurrency <= 1) or a missing/non-positive ``aggregate_speed`` keep the
    per-request ``result.speed`` unchanged. Under fan-out (concurrency > 1) ``speed`` is a
    per-slot figure divided across slots, so the batch ``aggregate_speed`` is used when larger.
    """
    speed = result.speed
    details = getattr(result, "eval_details", None)
    src = details if isinstance(details, dict) else {}
    try:
        conc = int(src.get("eval_concurrency", getattr(result, "eval_concurrency", 1)) or 1)
        agg = float(src.get("aggregate_speed", getattr(result, "aggregate_speed", 0.0)) or 0.0)
    except (TypeError, ValueError):
        return speed
    if conc > 1 and math.isfinite(agg) and agg > 0 and agg > speed:
        log.info("throughput floor: aggregate_speed=%.1f t/s (concurrency=%d)", agg, conc)
        return agg
    return speed


def throughput_below_floor(speed: float, frontdoor_speed: float, reliability_blocked: bool) -> bool:
    """Whether the throughput leg must look at the host (speed under 80% of the reference)."""
    speed_unmeasured = reliability_blocked and speed <= 0.0
    return not speed_unmeasured and speed < frontdoor_speed * 0.8


def throughput_leg(
    speed: float,
    frontdoor_speed: float,
    *,
    reliability_blocked: bool,
    host_throttled: bool = False,
    host_triggers: Any = (),
    speed_rebaseline_hold: bool = False,
    resident_speed_era: str = "",
    active_speed_era: str | None = None,
    observer: Any = None,
) -> GateLeg:
    """5. Throughput floor. Host throttle state and the speed-era hold are INPUTS here;
    check() reads the host (read-only) only when :func:`throughput_below_floor`."""
    violations: list[str] = []
    warnings: list[str] = []
    categories: list[str] = []
    speed_unmeasured = reliability_blocked and speed <= 0.0
    if speed_unmeasured:
        warnings.append(
            "Throughput not measured (0.0 t/s) on a reliability-blocked trial: "
            "the infra failure that voided the eval evidence also voided the "
            "speed sample. NOT charged as a throughput violation."
        )
        categories.append("throughput_unmeasured")
    elif speed < frontdoor_speed * 0.8:
        base_msg = (
            f"Throughput floor: {speed:.1f} t/s < "
            f"{frontdoor_speed * 0.8:.1f} t/s "
            f"(80% of baseline {frontdoor_speed:.1f})"
        )
        if speed_rebaseline_hold:
            categories.append("throughput_rebaseline_required")
            warnings.append(
                f"{base_msg}. Speed-instrument re-baseline hold: resident baseline "
                f"autopilot_speed era="
                f"{resident_speed_era or '<pre-boundary>'} != active "
                f"autopilot_speed era={active_speed_era}; the floor derives "
                "from a frontdoor_speed measured on a DIFFERENT speed instrument, so "
                "this trial cannot be charged against it. Throughput violation DEMOTED "
                "to warning (reason=speed_rebaseline_required). Remediation: reseed "
                "baseline_state.frontdoor_speed from a post-boundary measurement "
                "(autopilot_speed_era must equal the active era) so the floor binds."
            )
        if host_throttled:
            warnings.append(
                f"{base_msg}. Host throttle detected ({'; '.join(host_triggers)}); "
                f"throughput violation DEMOTED to warning (reason=throttle_demoted). "
                f"Remediation deferred to the host_health cadence — RECOMMEND retry."
            )
            categories.append("throughput_throttle_demoted")
            categories.append("exogenous_cache_flush")
        elif not speed_rebaseline_hold:
            violations.append(base_msg)
            _observe_overage(observer, "throughput", lambda: (frontdoor_speed * 0.8 - speed, frontdoor_speed * 0.8))
            categories.append("throughput")
    elif speed < frontdoor_speed * 0.9:
        warnings.append(
            f"Speed marginal: {speed:.1f} t/s ({speed / frontdoor_speed:.0%} of baseline)"
        )
    return GateLeg(tuple(violations), tuple(warnings), tuple(categories))


PROXY_CHECK_ENFORCE_FLAG_ENV = "AUTOPILOT_PROXY_CHECK_ENFORCE"
PROXY_CHECK_ENFORCE_MIN_SINGLE_GAIN = 0.30
PROXY_CHECK_ENFORCE_MIN_DECLINED_SUITES = 2
PROXY_CHECK_ENFORCE_MIN_TOTAL_DECLINE = 0.50


def _proxy_check_enforce_flag_on() -> bool:
    """AP-65: opt-in binding gate for ``_proxy_check`` (default OFF = warning-only).

    Read via ``src.flag_env`` so runtime overrides toggle it without restart; falls back to
    ``os.environ`` when the runtime overlay is unavailable.
    """
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(PROXY_CHECK_ENFORCE_FLAG_ENV, "")
    except Exception:
        raw = os.environ.get(PROXY_CHECK_ENFORCE_FLAG_ENV, "")
    return str(raw or "").strip().lower() in {"1", "true", "on", "yes"}


def _proxy_check_deltas(
    per_suite_quality: Any, baseline_per_suite_quality: Any
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], list[float], list[float]]:
    improved: list[tuple[str, float]] = []
    declined: list[tuple[str, float]] = []
    common_cand: list[float] = []
    common_base: list[float] = []
    if not per_suite_quality or not baseline_per_suite_quality:
        return improved, declined, common_cand, common_base
    for suite, q in per_suite_quality.items():
        bq = baseline_per_suite_quality.get(suite)
        if q is None or bq is None:
            continue
        try:
            qf = float(q)
            bqf = float(bq)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(qf) and math.isfinite(bqf)):
            continue
        common_cand.append(qf)
        common_base.append(bqf)
        delta = qf - bqf
        if delta > 0.05:
            improved.append((suite, delta))
        elif delta < -0.02:
            declined.append((suite, delta))
    return improved, declined, common_cand, common_base


def proxy_check_warnings(per_suite_quality: Any, baseline_per_suite_quality: Any) -> list[str]:
    """6. Proxy-only improvement: gains in at most one suite while others declined."""
    warnings: list[str] = []
    improved, declined, _, _ = _proxy_check_deltas(per_suite_quality, baseline_per_suite_quality)

    # Flag if gains concentrated in ≤1 suite while others declined
    if improved and declined and len(improved) <= 1:
        imp_str = ", ".join(f"{s} +{d:.2f}" for s, d in improved)
        dec_str = ", ".join(f"{s} {d:+.2f}" for s, d in declined)
        warnings.append(f"Proxy-only improvement: gains in [{imp_str}] but declines in [{dec_str}]")
    return warnings


def proxy_check_leg(
    per_suite_quality: Any,
    baseline_per_suite_quality: Any,
    *,
    result_quality: float | None = None,
    baseline_quality: float | None = None,
    enforce: bool | None = None,
    observer: Any = None,
) -> GateLeg:
    """AP-65: proxy-only improvement leg (warning-only by default; threshold-binding when opt-in enabled).

    When ``enforce`` (``AUTOPILOT_PROXY_CHECK_ENFORCE`` / ``autopilot_proxy_check_enforce``) is
    False, behavior is byte-identical to :func:`proxy_check_warnings`. When True, promotes to a
    ``proxy_only_improvement`` violation only when overall quality rose, a single suite drove
    ``>= 0.30`` gain, and ``>= 2`` suites declined by ``<= -0.50`` aggregate (filtering out
    negative-quality speed/cost Pareto tradeoffs and single-question noise flips).
    """
    is_enforced = _proxy_check_enforce_flag_on() if enforce is None else bool(enforce)
    if not is_enforced:
        return GateLeg(warnings=tuple(proxy_check_warnings(per_suite_quality, baseline_per_suite_quality)))

    improved, declined, common_cand, common_base = _proxy_check_deltas(
        per_suite_quality, baseline_per_suite_quality
    )
    if not (improved and declined and len(improved) <= 1):
        return GateLeg()

    imp_str = ", ".join(f"{s} +{d:.2f}" for s, d in improved)
    dec_str = ", ".join(f"{s} {d:+.2f}" for s, d in declined)
    if (
        result_quality is not None
        and baseline_quality is not None
        and math.isfinite(float(result_quality))
        and math.isfinite(float(baseline_quality))
    ):
        overall_delta = float(result_quality) - float(baseline_quality)
    elif common_cand:
        overall_delta = (sum(common_cand) / len(common_cand)) - (sum(common_base) / len(common_base))
    else:
        overall_delta = 0.0

    sum_declined = sum(d for _, d in declined)
    if (
        overall_delta > 0.0
        and improved[0][1] >= PROXY_CHECK_ENFORCE_MIN_SINGLE_GAIN
        and len(declined) >= PROXY_CHECK_ENFORCE_MIN_DECLINED_SUITES
        and sum_declined <= -PROXY_CHECK_ENFORCE_MIN_TOTAL_DECLINE
    ):
        _observe_overage(
            observer,
            "proxy_only_improvement",
            lambda: (abs(sum_declined), PROXY_CHECK_ENFORCE_MIN_TOTAL_DECLINE),
        )
        return GateLeg(
            violations=(
                f"Proxy-only improvement (enforced): overall {overall_delta:+.3f}, "
                f"gains in [{imp_str}] but {len(declined)} suites declined [{dec_str}] "
                f"(total {sum_declined:+.2f} <= -{PROXY_CHECK_ENFORCE_MIN_TOTAL_DECLINE:.2f})",
            ),
            categories=("proxy_only_improvement",),
        )

    return GateLeg(
        warnings=(f"Proxy-only improvement: gains in [{imp_str}] but declines in [{dec_str}]",),
    )


@dataclass(frozen=True)
class GateEvidence:
    """Explicit, immutable reference and history for :func:`verdict_from_evidence`.

    ``baseline_*`` describe the REFERENCE the candidate is compared with (for AutoPilot: its
    strict same-tier baseline; for the HIL sibling: its own incumbent arm). ``mad_window`` is
    a snapshot of same-tier, same-era quality samples (empty = no noise filter). The hold
    flags and host state are inputs, never read from a gate or the host.
    """

    baseline_quality: float | None
    baseline_per_suite: Mapping[str, float | None] = field(default_factory=dict)
    baseline_per_suite_counts: Mapping[str, int] = field(default_factory=dict)
    frontdoor_speed: float = 10.0
    proxy_per_suite: Mapping[str, float] = field(default_factory=dict)
    mad_window: tuple[float, ...] = ()
    reliability_floor: float | None = None  # None: resolve as check() does (env-overridable)
    speed_physical_ceiling: float | None = None  # None: resolve as check() does (env; default off)
    quality_rebaseline_hold: bool = False
    resident_quality_era: str = ""
    active_quality_era: str | None = None
    speed_rebaseline_hold: bool = False
    resident_speed_era: str = ""
    active_speed_era: str | None = None
    host_throttled: bool = False
    host_triggers: tuple[str, ...] = ()
    ttft_floor_ms: float | None = None  # None: resolve from flagged runtime configuration
    tpot_floor_ms: float | None = None


def _result_physicality_leg(result: Any, evidence: GateEvidence | None = None) -> GateLeg:
    ceiling = evidence.speed_physical_ceiling if evidence is not None else None
    ttft_floor = evidence.ttft_floor_ms if evidence is not None else None
    tpot_floor = evidence.tpot_floor_ms if evidence is not None else None
    ttft = getattr(result, "ttft_ms", None)
    tpot = getattr(result, "tpot_ms", None)
    runtime_ttft, runtime_tpot = _physical_latency_floors(
        result,
        resolve_ttft=ttft is not None and ttft_floor is None,
        resolve_tpot=tpot is not None and tpot_floor is None,
    )
    return speed_physicality_leg(
        result.speed,
        ceiling if ceiling is not None else _speed_physical_ceiling(result),
        ttft_ms=ttft,
        tpot_ms=tpot,
        ttft_floor_ms=ttft_floor if ttft_floor is not None else runtime_ttft,
        tpot_floor_ms=tpot_floor if tpot_floor is not None else runtime_tpot,
    )


def _add(leg: GateLeg, violations: list[str], warnings: list[str], categories: list[str]) -> None:
    violations.extend(leg.violations)
    warnings.extend(leg.warnings)
    categories.extend(leg.categories)


def _speed_rebaseline_suite_advisory(leg: GateLeg, hold: bool) -> GateLeg:
    if not hold or not leg.violations:
        return leg
    return GateLeg(
        warnings=leg.warnings + tuple(
            f"[speed_rebaseline_required: pre-relaunch per-suite baseline advisory] {violation}"
            for violation in leg.violations
        ),
        categories=tuple(
            "per_suite_rebaseline_required" if category == "per_suite_regression" else category
            for category in leg.categories
        ),
    )


def verdict_from_evidence(result: Any, evidence: GateEvidence) -> SafetyVerdict:
    """The SafetyGate verdict as a pure function of (candidate, explicit evidence).

    Same legs, same order, same messages as :meth:`SafetyGate.check` on its non-sequential
    path. It mutates nothing (no gate counters, no MAD window, no cached verdict on
    ``result``), reads no gate state and never consults the live Pareto archive. The
    LEDGER-W4 sequential shadow is not part of it (it is advisory and needs per-question
    evidence plus the promotion-guard view).
    """
    violations: list[str] = []
    warnings: list[str] = []
    categories: list[str] = []
    quality = result.quality
    _add(quality_not_finite_leg(quality), violations, warnings, categories)
    quality_unmeasured = not bool(getattr(result, "quality_measured", True))
    _add(
        quality_unmeasured_leg(
            quality,
            not quality_unmeasured,
            str(getattr(result, "quality_unmeasured_reason", "") or ""),
        ),
        violations,
        warnings,
        categories,
    )
    floor = (
        evidence.reliability_floor
        if evidence.reliability_floor is not None
        else _reliability_floor()
    )
    reliability = reliability_floor_leg(result.reliability, floor)
    reliability_blocked = bool(reliability.violations)
    _add(reliability, violations, warnings, categories)
    _add(_result_physicality_leg(result, evidence), violations, warnings, categories)
    hold = not reliability_blocked and not quality_unmeasured and evidence.quality_rebaseline_hold
    if hold:
        _add(
            quality_rebaseline_hold_leg(evidence.resident_quality_era, evidence.active_quality_era),
            violations,
            warnings,
            categories,
        )
    if not reliability_blocked and not quality_unmeasured:
        _add(quality_floor_leg(quality, result.tier), violations, warnings, categories)
        baseline_q = None if hold else evidence.baseline_quality
        leg, improved = regression_leg(quality, baseline_q)
        _add(leg, violations, warnings, categories)
        if improved:
            _add(
                mad_noise_leg(quality, baseline_q, mad_significance(evidence.mad_window, quality)),
                violations,
                warnings,
                categories,
            )
        _add(
            _speed_rebaseline_suite_advisory(per_suite_regression_leg(
                result.per_suite_quality,
                {} if hold else evidence.baseline_per_suite,
                getattr(result, "per_suite_counts", None) or {},
                evidence.baseline_per_suite_counts,
            ), not hold and evidence.speed_rebaseline_hold and (
                baseline_q is None or quality >= baseline_q
            )),
            violations,
            warnings,
            categories,
        )
    _add(routing_diversity_leg(result.routing_distribution), violations, warnings, categories)
    below = throughput_below_floor(throughput_speed_for_floor(result), evidence.frontdoor_speed, reliability_blocked)
    _add(
        throughput_leg(
            throughput_speed_for_floor(result),
            evidence.frontdoor_speed,
            reliability_blocked=reliability_blocked,
            host_throttled=below and evidence.host_throttled,
            host_triggers=evidence.host_triggers,
            speed_rebaseline_hold=below and evidence.speed_rebaseline_hold,
            resident_speed_era=evidence.resident_speed_era,
            active_speed_era=evidence.active_speed_era,
        ),
        violations,
        warnings,
        categories,
    )
    _add(
        proxy_check_leg(
            result.per_suite_quality,
            evidence.proxy_per_suite,
            result_quality=getattr(result, "quality", None),
            baseline_quality=evidence.baseline_quality,
        ),
        violations,
        warnings,
        categories,
    )
    return _apply_resolution_evidence(
        SafetyVerdict(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
            categories=categories,
            seq=None,
            reliability_blocked=reliability_blocked,
            quality_unmeasured=quality_unmeasured,
        ),
        result,
    )


def gate_evidence_from(
    gate: "SafetyGate",
    result: Any,
    *,
    host_throttled: bool = False,
    host_triggers: tuple[str, ...] = (),
) -> GateEvidence:
    """Snapshot the evidence ``gate.check(result)`` would use, without touching gate state.

    For parity tests and replays only: AutoPilot's own reference. The sibling loop builds its
    GateEvidence from its incumbent arm instead and never calls this."""
    tier = int(result.tier)
    era = gate._eval_quality_era
    history = gate._quality_history_by_tier.get(tier, ())
    window = tuple(obs.q for obs in history if not era or (obs.era or "") == era)
    return GateEvidence(
        baseline_quality=gate.baseline.quality_for_tier(result.tier, strict=True),
        baseline_per_suite=dict(gate.baseline.per_suite_for_tier(result.tier)),
        baseline_per_suite_counts=dict(gate.baseline.per_suite_counts_for_tier(result.tier)),
        frontdoor_speed=gate.baseline.frontdoor_speed,
        proxy_per_suite=dict(gate.baseline.per_suite_quality),
        mad_window=window,
        quality_rebaseline_hold=gate.quality_rebaseline_required,
        resident_quality_era=gate.baseline.eval_quality_era or "",
        active_quality_era=gate._eval_quality_era,
        speed_rebaseline_hold=gate.speed_rebaseline_required,
        resident_speed_era=gate.baseline.autopilot_speed_era or "",
        active_speed_era=gate._autopilot_speed_era,
        host_throttled=host_throttled,
        host_triggers=tuple(host_triggers),
    )


def protected_action_leg(
    action: Mapping[str, Any] | str | ProtectedActionClass | None = None,
    *,
    human_approved: bool = False,
    **kwargs: Any,
) -> tuple[GateLeg, ProtectedActionAssessment]:
    """HG-3: fail-closed SafetyGate leg over the canonical protected-action contract.

    Shares ``src.autopilot_core.protected_actions`` directly with the reviewer control
    plane (zero drift). Any match across deploy, baseline_change,
    measurement_adjacent_edits, protected_branch_merges, or db_migrations yields a
    blocking hold unless explicit human approval is supplied.
    """
    assessment = classify_protected_action(action, **kwargs)
    if not assessment.is_protected:
        return GateLeg(), assessment
    names = ", ".join(assessment.matched_class_names)
    evidence_summary = ", ".join(
        f"{m.action_class.value}({m.matched_by}={m.evidence})" for m in assessment.matches
    )
    if human_approved:
        return (
            GateLeg(
                warnings=(
                    f"Protected action [{names}] cleared by explicit human approval "
                    f"({evidence_summary}; contract={assessment.contract_digest[:19]})",
                )
            ),
            assessment,
        )
    return (
        GateLeg(
            violations=(
                f"Protected action hold [{names}]: mandatory escalation / human gate "
                f"required ({evidence_summary}; reason={PROTECTED_ACTION_ESCALATION_REASON}; "
                f"contract={assessment.contract_digest[:19]})",
            ),
            categories=(
                "protected_action_hold",
                *(f"protected_action:{cls.value}" for cls in assessment.matched_classes),
            ),
        ),
        assessment,
    )


def protected_action_verdict(
    action: Mapping[str, Any] | str | ProtectedActionClass | None = None,
    *,
    human_approved: bool = False,
    **kwargs: Any,
) -> SafetyVerdict:
    """Pure HG-3 SafetyVerdict for an action context (no gate-state mutation)."""
    leg, _assessment = protected_action_leg(action, human_approved=human_approved, **kwargs)
    return SafetyVerdict(
        passed=len(leg.violations) == 0,
        violations=list(leg.violations),
        warnings=list(leg.warnings),
        categories=list(leg.categories),
    )


class SafetyGate:
    """Enforces safety constraints on trial results and canonical protected actions."""

    # HG-3: exact canonical protected-action contract shared with the reviewer control plane.
    PROTECTED_ACTION_REGISTRY = PROTECTED_ACTION_REGISTRY
    PROTECTED_ACTION_CLASSES = PROTECTED_ACTION_CLASSES
    PROTECTED_ACTION_NAMES = PROTECTED_ACTION_NAMES
    PROTECTED_ACTION_CONTRACT_VERSION = PROTECTED_ACTION_CONTRACT_VERSION
    protected_action_contract_digest = staticmethod(protected_action_contract_digest)
    classify_protected_action = staticmethod(classify_protected_action)
    is_protected_action = staticmethod(is_protected_action)

    def check_protected_action(
        self,
        action: Mapping[str, Any] | str | ProtectedActionClass | None = None,
        *,
        human_approved: bool = False,
        **kwargs: Any,
    ) -> SafetyVerdict:
        """Fail-closed HG-3 hold check over the canonical protected-action registry."""
        verdict = protected_action_verdict(action, human_approved=human_approved, **kwargs)
        if not verdict.passed:
            log.warning("SafetyGate protected-action HOLD: %s", "; ".join(verdict.violations))
        return verdict

    def __init__(
        self,
        baseline_path: Path | None = None,
        consecutive_failures: int = 0,
        quality_history: list[float] | None = None,
        quality_history_by_tier: dict[str | int, list[float]] | None = None,
        baseline_state: dict[str, Any] | None = None,
        use_sequential: bool | None = None,
        *,
        quality_history_provenance_by_tier: dict[str | int, list[Any]] | None = None,
        eval_quality_era: str | None = None,
        autopilot_speed_era: str | None = None,
        cost_era: str | None = None,
        quality_exclude_before_ts: float | None = None,
    ):
        self.baseline = Baseline.load(baseline_path, state=baseline_state)
        # LEDGER-W4 (01c §3): default-off anytime-valid sequential verdict path.
        # Flag source precedence: explicit arg > AUTOPILOT_SEQ_VERDICT env > off.
        # When off (the default), check()/update_baseline behave byte-identically to
        # the pre-W4 MAD-only gate. Deploy is evidence-gated (flip-rate >= 30% over
        # ~120 trusted vectors); flipping the env alone never changes behavior unless
        # the caller also threads per-question results into check().
        self.use_sequential = (
            _env_truthy("AUTOPILOT_SEQ_VERDICT") if use_sequential is None else bool(use_sequential)
        )
        # Active eval-instrument era fence (defect #1/#4). None => the quality axis runs
        # unfenced (single-era world / pre-existing tests) and every new-behavior branch below
        # is inert, so the gate is byte-identical to the pre-fence version. When set (from
        # active_instrument_eras.eval_quality in state), a legacy/pre-E7 baseline vs this era
        # trips the re-baseline hold, and the MAD window filters to same-era samples only.
        self._eval_quality_era = (eval_quality_era or "").strip() or None
        # Active SPEED-instrument era fence (2026-08-03). Exact analogue of the field above
        # on the throughput axis; sourced from active_instrument_eras.autopilot_speed — the
        # same era id autopilot.py already uses to fence the Pareto frontier
        # (pareto_epoch_ts / frontier_rerun_required). None => the speed axis runs unfenced
        # (single-era world / pre-existing tests) and every new branch below is inert, so
        # the gate is byte-identical to the pre-fence version.
        self._autopilot_speed_era = (autopilot_speed_era or "").strip() or None
        # Active COST-instrument era fence (INF-45 W2). Exact analogue of the two fields
        # above; sourced from active_instrument_eras.cost. None => the cost axis runs
        # unfenced and every cost-era branch is inert (byte-identical to pre-W2).
        self._cost_era = (cost_era or "").strip() or None
        # AP-57: provenance of the most recent speed-axis reseed (see _reseed_speed_axis_if_held).
        self._last_speed_reseed: dict[str, Any] = {}
        self._quality_exclude_before_ts = quality_exclude_before_ts
        self._rebaseline_hold_logged = False
        self._speed_rebaseline_hold_logged = False
        self._consecutive_failures = consecutive_failures
        # progress_aware_retry_cap: rows scored by the failing streak so far (None = no streak).
        self._failure_streak_qids: set[str] | None = None
        self._quality_history_by_tier: dict[int, deque[_QualityObs]] = {}
        # Precedence: provenance (rich, authoritative) > by_tier floats > flat floats. Legacy
        # bare floats decode with era="" (pre-boundary priors); a missing provenance key means
        # old state, which is exactly the pre-E7 case.
        if quality_history_provenance_by_tier:
            for tier, history in quality_history_provenance_by_tier.items():
                self._quality_history_by_tier[int(tier)] = self._obs_deque(history or [])
        if quality_history_by_tier:
            for tier, history in quality_history_by_tier.items():
                self._quality_history_by_tier.setdefault(int(tier), self._obs_deque(history or []))
        if quality_history:
            # Legacy flat state had no tier label. Seed all current tiers so resumes and
            # older unit fixtures preserve their pre-migration behavior until enough
            # same-tier samples replace the migrated window.
            for tier in (0, DEFAULT_FRONTIER_TIER, 2):
                self._quality_history_by_tier.setdefault(tier, self._obs_deque(quality_history))
        self._last_history_tier = DEFAULT_FRONTIER_TIER

    @staticmethod
    def _obs_deque(entries: list[Any]) -> deque:
        obs = (_coerce_quality_obs(entry) for entry in entries)
        return deque((o for o in obs if o is not None), maxlen=MAD_HISTORY_DEPTH)

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def quality_rebaseline_required(self) -> bool:
        """True when the resident baseline predates the active eval-instrument era.

        The fail-closed hold (defect #3): with an active ``eval_quality`` era set, a baseline
        stamped under a DIFFERENT (or no) era must not gate post-boundary results. Comparing a
        post-E7 result against a pre-E7 baseline/per-suite/MAD window would charge a
        scorer/pool change to the model. While this holds, the gate suppresses the
        baseline-comparison quality legs and refuses quality promotion until an operator
        reseeds a same-era baseline. Inert (always False) when no active era is set.
        """
        if not self._eval_quality_era:
            return False
        return (self.baseline.eval_quality_era or "") != self._eval_quality_era

    @property
    def cost_rebaseline_required(self) -> bool:
        """True when the resident baseline's ``cost`` predates the active cost era.

        COST-axis analogue of :attr:`quality_rebaseline_required` (INF-45 W2). Inert
        (always False) when no active ``cost`` era is set.
        """
        if not self._cost_era:
            return False
        return (self.baseline.cost_era or "") != self._cost_era

    def _log_rebaseline_hold_once(self, result: EvalResult) -> None:
        """Emit the re-baseline hold at ERROR exactly once per gate instance (loud, not spammy)."""
        if self._rebaseline_hold_logged:
            return
        self._rebaseline_hold_logged = True
        log.error(
            "EVAL-INSTRUMENT RE-BASELINE HOLD — resident baseline era=%r != active eval_quality "
            "era=%r. Post-boundary results (e.g. T%s q=%.3f) will NOT gate quality promote/revert "
            "against the pre-boundary baseline/per-suite/MAD window. REMEDIATION: reseed "
            "autopilot_state.json:baseline_state from a post-boundary eval (its "
            "eval_quality_era must equal %r) so the ratchet resumes. This is the fail-closed "
            "quality fence (defect #3), analogous to the speed axis's frontier_rerun_required.",
            self.baseline.eval_quality_era or "<pre-boundary>",
            self._eval_quality_era,
            getattr(result, "tier", "?"),
            float(getattr(result, "quality", float("nan"))),
            self._eval_quality_era,
        )

    @property
    def speed_rebaseline_required(self) -> bool:
        """True when the resident baseline's frontdoor_speed predates the active speed era.

        The THROUGHPUT-axis analogue of :attr:`quality_rebaseline_required` (2026-08-03).
        With an active ``autopilot_speed`` era set, a ``frontdoor_speed`` stamped under a
        DIFFERENT (or no) era cannot attribute a throughput drop to the config-under-test:
        the floor (0.8 * frontdoor_speed) was measured on a different speed instrument
        (kernel/binary/topology), so a post-boundary trial charged against it is charged
        against a number nobody can trace. While this holds the throughput violation is
        DEMOTED to a warning — deliberately NOT hard-failed, since charging a trial against
        an unattributable floor is exactly the defect. Inert (always False) when no active
        era is set.
        """
        if not self._autopilot_speed_era:
            return False
        return (self.baseline.autopilot_speed_era or "") != self._autopilot_speed_era

    def _log_speed_rebaseline_hold_once(self, result: EvalResult) -> None:
        """Emit the throughput re-baseline hold at ERROR exactly once per gate instance."""
        if self._speed_rebaseline_hold_logged:
            return
        self._speed_rebaseline_hold_logged = True
        log.error(
            "SPEED-INSTRUMENT RE-BASELINE HOLD — resident baseline autopilot_speed era=%r != "
            "active autopilot_speed era=%r. The throughput floor %.1f t/s (80%% of baseline "
            "frontdoor_speed %.1f) was measured under a DIFFERENT speed instrument, so this "
            "trial (%.1f t/s) will NOT be charged against it — the violation is DEMOTED to a "
            "warning. REMEDIATION: reseed autopilot_state.json:baseline_state from a "
            "post-boundary eval (its autopilot_speed_era must equal %r) so the throughput "
            "floor binds again. Analogue of the quality axis's eval-instrument hold.",
            self.baseline.autopilot_speed_era or "<pre-boundary>",
            self._autopilot_speed_era,
            self.baseline.frontdoor_speed * 0.8,
            self.baseline.frontdoor_speed,
            float(getattr(result, "speed", float("nan"))),
            self._autopilot_speed_era,
        )

    def _reseed_speed_axis_if_held(self, result: EvalResult) -> bool:
        """Re-anchor ``frontdoor_speed`` + ``autopilot_speed_era`` from an in-era measurement.

        RTG-02 (2026-09-14). The SPEED fence is a different instrument from the QUALITY fence
        and must be able to close on its own evidence. This is the one write that does that:
        called from the quality-hold refusal path in :meth:`update_baseline`, where the
        end-of-method speed stamp is unreachable by construction.

        Deliberately NARROW — it writes the throughput provenance pair and nothing else:

        * only while ``speed_rebaseline_required`` is True. It closes a held fence, it is not
          a speed ratchet: once the era matches, ``frontdoor_speed`` moves only through a real
          promotion, exactly as before.
        * only at ``DEFAULT_FRONTIER_TIER`` with ``speed > 0`` — the exact condition under
          which :meth:`Baseline.update_tier` would itself have rewritten ``frontdoor_speed``.
          Stamping an era onto a speed nobody re-measured is the provenance lie this field
          exists to prevent.
        * only AFTER ``_baseline_eligible`` passed (its caller's ordering), so the speed
          semantics (``speed_metric_mode``) and the contention-matrix/topology freshness are
          already certified for this measurement.
        * never touches quality, per-suite, tier revisions or ``eval_quality_era`` — the
          quality refusal that surrounds it stays fail-closed.

        Returns True when it wrote; the before/after pair is left on ``_last_speed_reseed``.
        """
        self._last_speed_reseed = {}
        if not self.speed_rebaseline_required:
            return False
        speed = float(getattr(result, "speed", 0.0) or 0.0)
        if int(result.tier) != DEFAULT_FRONTIER_TIER or speed <= 0:
            self._log_speed_rebaseline_hold_once(result)
            return False
        previous_speed = self.baseline.frontdoor_speed
        previous_era_raw = self.baseline.autopilot_speed_era or ""
        previous_era = previous_era_raw or "<pre-boundary>"
        self.baseline.frontdoor_speed = speed
        self.baseline.autopilot_speed_era = self._autopilot_speed_era or ""
        # AP-57: keep the before/after pair so the caller can journal the reseed receipt.
        self._last_speed_reseed = {
            "tier": int(result.tier),
            "previous_speed": previous_speed,
            "new_speed": speed,
            "previous_speed_era": previous_era_raw,
            "new_speed_era": self.baseline.autopilot_speed_era,
        }
        log.warning(
            "SPEED-AXIS RESEED (RTG-02) — the eval-quality re-baseline hold refused the "
            "QUALITY promotion, but the throughput fence is a different instrument and this "
            "measurement is in its era: frontdoor_speed %.1f -> %.1f t/s, autopilot_speed_era "
            "%s -> %s (T%d, %.1f t/s). The throughput floor now binds again; no quality value "
            "was written.",
            previous_speed,
            speed,
            previous_era,
            self._autopilot_speed_era,
            int(result.tier),
            speed,
        )
        return True

    @property
    def quality_history(self) -> list[float]:
        """Return the latest tier's rolling quality window (legacy state persistence)."""
        return self.quality_history_for_tier(self._last_history_tier)

    @property
    def quality_history_by_tier(self) -> dict[str, list[float]]:
        """Return rolling quality windows keyed by eval tier for state persistence."""
        return {
            str(tier): [obs.q for obs in history]
            for tier, history in sorted(self._quality_history_by_tier.items())
        }

    @property
    def quality_history_provenance_by_tier(self) -> dict[str, list[dict[str, Any]]]:
        """Return rolling quality windows WITH provenance (era/ts/core_id) for persistence.

        The authoritative persisted shape (defect #4): each sample records the era +
        timestamp + core_id it was measured under, so a resumed gate's MAD window cannot
        silently mix a pre-/post-boundary sample. The legacy float ``quality_history_by_tier``
        is still written alongside for any external float reader.
        """
        return {
            str(tier): [
                {"q": obs.q, "ts": obs.ts, "era": obs.era, "core_id": obs.core_id}
                for obs in history
            ]
            for tier, history in sorted(self._quality_history_by_tier.items())
        }

    def quality_history_for_tier(self, tier: int) -> list[float]:
        return [obs.q for obs in self._quality_history_by_tier.get(int(tier), deque())]

    def _history_for_tier(self, tier: int) -> deque:
        return self._quality_history_by_tier.setdefault(int(tier), deque(maxlen=MAD_HISTORY_DEPTH))

    def _mad_window_values(self, tier: int) -> list[float]:
        """Same-tier MAD samples, era-filtered when an eval_quality era is active.

        With an active era set, only samples measured under that same era participate —
        legacy bare floats (era="") and any other-era samples are pre-boundary priors and are
        excluded, so a post-boundary median cannot be dragged by a stale-instrument window.
        Without an active era the full window is used (pre-fence behavior).
        """
        history = self._history_for_tier(tier)
        if self._eval_quality_era:
            return [obs.q for obs in history if (obs.era or "") == self._eval_quality_era]
        return [obs.q for obs in history]

    def _mad_significance(self, new_quality: float, tier: int) -> tuple[bool, float, float, float]:
        """Decide whether ``new_quality`` is statistically significant vs history.

        Returns (is_significant, z_mad, median, mad). When history < MAD_MIN_SAMPLES,
        returns (True, NaN, NaN, NaN) — insufficient data to filter, accept at face value.
        HIL-6 S4: the statistic is :func:`mad_significance` over this gate's window.
        """
        return mad_significance(self._mad_window_values(tier), new_quality)

    def _sequential_verdict(
        self,
        result: EvalResult,
        *,
        question_results: Any,
        task_rate: float | None,
        baseline_profile: Any,
        baseline_task_rate: float | None,
        prior_quality_obs: Any = (),
        prior_rate_obs: Any = (),
        candidate: str = "",
        core_id: str = "",
    ) -> dict[str, Any]:
        """Fold this trial into the candidate's anytime-valid e-processes (01c §3).

        Pure given its inputs: rebuilds the candidate's prior quality (and, when a
        task_rate + baseline_task_rate are supplied, rate-non-inferiority) e-process
        from ``prior_*_obs``, applies one update for THIS trial, and returns the
        ``journal_seq_block`` augmented with the JOINT state and a ``confirmed`` flag.

        Joint rule (01c §3): ``confirmed`` iff E_quality >= confirm_e AND
        E_rate_noninf >= confirm_e. ``refuted`` if EITHER axis is refuted. Otherwise
        ``accumulating``. When no rate evidence is available the verdict can never be
        ``confirmed`` (E_rate is absent) — conservative by design: a candidate cannot
        ratchet the baseline on quality alone.

        OP-1/P0.2 bridge: when the operator-owned consent file and restart env
        both enable ``SEQ_P0_2_BRIDGE_MODE``, the rate axis is recorded as
        advisory while quality remains binding. This is a temporary era-fence
        bridge, not the default measurement rule.
        """
        from src.autopilot_core.sequential_verdict import (
            DEFAULT_POLICY,
            STATE_REFUTED,
            journal_seq_block,
            quality_trial_statistic,
            rate_noninferiority_z,
            rebuild_candidate_view,
            refutation_record,
        )

        policy = DEFAULT_POLICY
        cand = candidate or "candidate"
        core = core_id or "core"
        trial_id = getattr(result, "trial_id", None)

        # Quality axis: center this trial's per-qid outcomes against the baseline
        # profile, then fold into the candidate's prior quality e-process.
        stat = quality_trial_statistic(question_results, baseline_profile)
        q_view = rebuild_candidate_view(
            candidate=cand, core_id=core, observations=prior_quality_obs, policy=policy
        )
        q_state, q_update = q_view.quality_state.update(stat.z, policy=policy, trial_id=trial_id)

        # Rate-non-inferiority axis (only when a MEASURED task_rate + positive baseline
        # exist).
        #
        # SEQ-B: the guard used to be `task_rate is not None`. `task_rate_qph_from` returns
        # 0.0 as its "wall/n unavailable" sentinel, so an unmeasurable trial was fed to
        # `rate_noninferiority_z` as a measured throughput of ZERO questions/hour =>
        # y = -1 => the clip floor z = -0.9. That fabricates the strongest possible
        # negative observation out of a missing measurement, and because `next_lambda`
        # clips a nonpositive running mean to lambda = 0, the wealth then freezes at
        # `1 + 0.1*(-0.9) = 0.91` and multiplies by EXACTLY 1.0 forever after.
        # `seq_task_rate_qph_from` now returns None for "not measured"; requiring
        # `> 0` here additionally fails closed for any legacy caller still passing the
        # 0.0 sentinel. A skipped axis leaves E_rate absent, which can never confirm —
        # the conservative outcome, and the same skip-don't-fabricate doctrine
        # `rebuild_candidate_view` applies to out-of-domain z (SEQ-3a).
        rate_state = None
        rate_update = None
        rate_axis_skip_reason = ""
        if task_rate is None or float(task_rate) <= 0.0:
            rate_axis_skip_reason = "candidate_task_rate_not_measured"
        elif baseline_task_rate is None or float(baseline_task_rate) <= 0.0:
            rate_axis_skip_reason = "incumbent_task_rate_comparator_unavailable"
        if not rate_axis_skip_reason:
            z_rate = rate_noninferiority_z(
                float(task_rate),
                float(baseline_task_rate),
                margin=policy.rate_noninferiority_margin,
            )
            rate_view = rebuild_candidate_view(
                candidate=cand,
                core_id=core,
                observations=prior_rate_obs,
                policy=policy,
                expected_axis="rate",
            )
            rate_state, rate_update = rate_view.quality_state.update(
                z_rate, policy=policy, trial_id=trial_id
            )

        e_quality = q_state.wealth
        e_rate = rate_state.wealth if rate_state is not None else None
        q_name = q_state.state_name(policy)
        rate_name = rate_state.state_name(policy) if rate_state is not None else None
        bridge = seq_p0_2_bridge_status()
        rate_axis_advisory = bool(bridge["enabled"])

        # SEQ-3 (B9): a REFUTED rate axis blocks confirmation even under the advisory
        # (P0.2 bridge) mode. Refutation is strictly STRONGER evidence than mere
        # non-confirmation: the bridge relaxes the rate axis from *required-to-confirm*
        # down to advisory (see the confirm branch below), but it must NOT let an
        # actively-refuted rate axis ratchet the baseline. Previously advisory mode
        # ignored rate refutation entirely (`not rate_axis_advisory and ...`).
        if q_name == STATE_REFUTED or rate_name == STATE_REFUTED:
            state = "refuted"
        elif e_quality >= policy.confirm_e and (
            rate_axis_advisory or (e_rate is not None and e_rate >= policy.confirm_e)
        ):
            state = "confirmed"
        else:
            state = "accumulating"

        block = journal_seq_block(
            candidate=cand,
            core_id=core,
            quality_update=q_update,
            quality_state=q_state,
            policy=policy,
            rate_noninf_update=rate_update,
        )
        block["r_eff"] = stat.r_eff
        # SEQ-B: make an OMITTED rate axis visible. Before, an absent E_rate_noninf was
        # indistinguishable in the journal from an axis that ran and produced nothing, so
        # "the gate is unreachable" could not be told apart from "the gate is unfed".
        block["rate_axis_available"] = rate_update is not None
        if rate_axis_skip_reason:
            block["rate_axis_skip_reason"] = rate_axis_skip_reason
        # SEQ-B: journal the two numbers z_rate is actually made of. Diagnosing why
        # `z_rate` sat at its clip floor required reverse-engineering the candidate rate
        # out of `eval_details.goodput_qph` and re-deriving the comparator from 120 prior
        # rows; neither input was ever recorded next to the statistic it produced.
        if task_rate is not None:
            block["task_rate_qph"] = round(float(task_rate), 6)
        if baseline_task_rate is not None:
            block["baseline_task_rate_qph"] = round(float(baseline_task_rate), 6)
        if rate_axis_advisory:
            block["rate_axis_mode"] = SEQ_P0_2_BRIDGE_MODE
            block["rate_axis_binding"] = False
            block["p0_2_bridge"] = bridge
        else:
            block["rate_axis_mode"] = "binding_joint"
            block["rate_axis_binding"] = True
        # journal_seq_block records the QUALITY-only state; override with the joint
        # verdict so consumers (categories, update_baseline gate) read one decision.
        block["state"] = state
        block["confirmed"] = state == "confirmed"
        # SEQ-B2: capture the refutation COUNTERFACTUAL at stop time. A refuted
        # candidate stops accumulating trials, and trials never run can never be
        # recovered — so *which* axis refuted and the surviving margin on the OTHER
        # axis are recorded here or nowhere. Until now the journal carried only the
        # joint `state`, and the attribution existed exclusively post hoc in
        # `scripts/analysis/readjudicate_sequential_candidates.py`, reconstructable
        # only where both wealths happen to be present AND only under today's policy
        # constants (which the record therefore also pins). Additive and written only
        # on the refuted branch: legacy rows and non-stop rows are unchanged, and
        # every reader must treat the field as optional.
        if state == "refuted":
            block["refutation"] = refutation_record(
                e_quality=float(e_quality),
                e_rate=None if e_rate is None else float(e_rate),
                k=int(q_state.k),
                k_rate=int(rate_state.k) if rate_state is not None else None,
                policy=policy,
                source="live",
            )
        return block

    def check_with_constraint_observation(self, result: EvalResult, **kwargs: Any) -> tuple[SafetyVerdict, list[tuple[str, float, float]] | None]:
        """Return the ordinary verdict plus optional exact overage/cap observations.

        Cached or unencoded verdicts produce unknown, never invented numbers.
        """
        records: list[tuple[str, float, float]] = []
        def observe(name: str, overage: float, cap: float) -> None:
            records.append((name, overage, cap))
        verdict = self.check(result, _constraint_observer=observe, **kwargs)
        try:
            valid = (len(records) == len(verdict.violations) and all(
                math.isfinite(overage) and math.isfinite(cap) and overage > 0 and cap > 0
                for _, overage, cap in records))
        except Exception:
            valid = False
        return verdict, records if valid else None

    def _seq_leg(self, result: EvalResult, seq_kwargs: dict[str, Any]) -> tuple[dict, GateLeg]:
        """LEDGER-W4 (01c §3): the anytime-valid e-process verdict as a gate leg.

        Advisory at the safety gate: it never adds a violation, and baseline promotion is
        still gated downstream through update_baseline(seq_confirmed=...)."""
        block = self._sequential_verdict(result, **seq_kwargs)
        e_rate = block.get("E_rate_noninf")
        warning = (
            "Sequential verdict ({state}): E_quality={eq:.3f}, "
            "E_rate_noninf={er}, rate_axis_mode={rate_axis_mode}, "
            "k={k} (LEDGER-W4, AUTOPILOT_SEQ_VERDICT); "
            "baseline promotion {gate}.".format(
                state=block["state"],
                eq=block.get("E_quality", float("nan")),
                er=f"{e_rate:.3f}" if e_rate is not None else "n/a",
                rate_axis_mode=block.get("rate_axis_mode", "binding_joint"),
                k=block.get("k"),
                gate=(
                    "permitted (confirmed)" if block.get("confirmed") else "blocked until confirmed"
                ),
            )
        )
        return block, GateLeg(warnings=(warning,), categories=("seq_" + block["state"],))

    def _upgrade_cached_with_seq(
        self, result: EvalResult, cached: SafetyVerdict, seq_kwargs: dict[str, Any]
    ) -> SafetyVerdict:
        """B2-02: attach the seq leg to a cached legacy PASS without re-running the others.

        Re-running them re-sampled host state, so a recovered host could flip a throttle-
        demoted PASS that the rollback counter and MAD window had already acted on. Seq
        replaces the MAD noise filter, so the cached MAD leg is dropped."""
        mad = cached.mad_leg or GateLeg()
        seq_block, seq_leg = self._seq_leg(result, seq_kwargs)
        verdict = replace(
            cached,
            violations=list(cached.violations),
            warnings=[w for w in cached.warnings if w not in mad.warnings] + list(seq_leg.warnings),
            categories=[c for c in cached.categories if c not in mad.categories]
            + list(seq_leg.categories),
            seq=seq_block,
            mad_leg=None,
        )
        result.gate_verdict = verdict
        return verdict

    def check(
        self,
        result: EvalResult,
        *,
        question_results: Any = None,
        task_rate: float | None = None,
        baseline_profile: Any = None,
        baseline_task_rate: float | None = None,
        prior_quality_obs: Any = None,
        prior_rate_obs: Any = None,
        candidate: str = "",
        core_id: str = "",
        _constraint_observer: Any = None,
    ) -> SafetyVerdict:
        """Run all safety checks on an eval result.

        LEDGER-W4: when ``self.use_sequential`` is on AND the caller supplies
        ``question_results`` + ``baseline_profile``, the improvement branch uses the
        anytime-valid sequential e-process verdict (01c §3) in place of the MAD noise
        filter. All seq kwargs are keyword-only and default to ``None`` so every
        existing caller (which passes only ``result``) is unaffected — the seq path
        is inert unless both the flag and the per-question inputs are present.
        """
        seq_inputs_ready = (
            self.use_sequential and question_results is not None and bool(baseline_profile)
        )
        seq_kwargs = dict(
            question_results=question_results,
            task_rate=task_rate,
            baseline_profile=baseline_profile,
            baseline_task_rate=baseline_task_rate,
            prior_quality_obs=prior_quality_obs or (),
            prior_rate_obs=prior_rate_obs or (),
            candidate=candidate,
            core_id=core_id,
        )
        cached_verdict = result.gate_verdict
        if cached_verdict is not None:
            if cached_verdict.passed and cached_verdict.seq is None and seq_inputs_ready:
                return self._upgrade_cached_with_seq(result, cached_verdict, seq_kwargs)
            return cached_verdict

        violations = []
        warnings = []
        categories = []  # AP-14: track which checks failed
        seq_block: dict[str, Any] | None = None  # LEDGER-W4 journal block (default-off)
        mad_leg: GateLeg | None = None

        # HIL-6 S4: every leg below is a pure function (module level, above); this method
        # supplies its own state as their inputs, in the original order, and keeps the side
        # effects (once-per-gate hold logs, the host read, the counters further down).
        #
        # SG-5 (B3b): fail-closed on a non-finite quality BEFORE any comparison-based gate.
        # NaN/inf silently passes every `<`/`>` check, so a degenerate eval would otherwise
        # sail through the floor and the regression gate. Independent of the reliability
        # suppression below, and recorded first.
        _add(quality_not_finite_leg(result.quality), violations, warnings, categories)

        # ETR-2 (2026-07-20): READ quality_measured. A trial where NOTHING was scored carries
        # 0.0 as a PLACEHOLDER; fail CLOSED on the quality axis with a distinguishable reason
        # and SUPPRESS the floor / regression / per-suite legs exactly as REL-1 does. A
        # MEASURED 0.0 keeps quality_measured=True and is gated as a measurement, unchanged.
        quality_unmeasured = not bool(getattr(result, "quality_measured", True))
        _add(
            quality_unmeasured_leg(
                result.quality,
                not quality_unmeasured,
                str(getattr(result, "quality_unmeasured_reason", "") or ""),
            ),
            violations,
            warnings,
            categories,
        )

        # REL-1 (B1): below the reliability floor the per-question outcomes are untrustworthy
        # (infra errors): record a violation, mark the verdict reliability_blocked, SKIP the
        # quality legs; this trial signals RETRY, not revert (the consecutive-failure guard
        # below does not advance for it). Routing / throughput legs still run.
        reliability_leg = reliability_floor_leg(result.reliability, _reliability_floor())
        reliability_blocked = bool(reliability_leg.violations)
        _add(reliability_leg, violations, warnings, categories)

        _add(_result_physicality_leg(result), violations, warnings, categories)

        # Defect #3: eval-instrument re-baseline hold. With an active eval_quality era and a
        # resident baseline from another era, SUPPRESS the baseline-comparison legs
        # (regression, per-suite, MAD) rather than compare across the boundary; the absolute
        # floor still runs, and update_baseline() separately refuses quality promotion until a
        # same-era baseline is reseeded. Inert when no active era is set.
        quality_rebaseline_hold = (
            not reliability_blocked and not quality_unmeasured and self.quality_rebaseline_required
        )
        if quality_rebaseline_hold:
            _add(
                quality_rebaseline_hold_leg(self.baseline.eval_quality_era, self._eval_quality_era),
                violations,
                warnings,
                categories,
            )
            self._log_rebaseline_hold_once(result)

        if not reliability_blocked and not quality_unmeasured:
            # 1. Quality floor (tier-aware)
            _add(quality_floor_leg(result.quality, result.tier, observer=_constraint_observer), violations, warnings, categories)

            # 2. Regression vs the STRICT same-tier baseline (SG-3, B3a: no cross-tier legacy
            # fallback). With no same-tier baseline the gate is skipped and update_baseline
            # seeds it on the next eligible promotion. Under the re-baseline hold baseline_q
            # is forced None so the cross-era compare (and its MAD filter) is skipped.
            baseline_q = (
                None
                if quality_rebaseline_hold
                else self.baseline.quality_for_tier(result.tier, strict=True)
            )
            if baseline_q is None and not quality_rebaseline_hold:
                log.info(
                    "No strict same-tier T%d quality baseline — skipping regression gate "
                    "(baseline will seed on the next eligible promotion).",
                    result.tier,
                )
            regression, improved = regression_leg(result.quality, baseline_q, observer=_constraint_observer)
            _add(regression, violations, warnings, categories)
            if improved:
                if seq_inputs_ready:
                    # Seq evidence replaces the MAD noise filter as the "is this a real
                    # improvement?" significance test.
                    seq_block, seq_leg = self._seq_leg(result, seq_kwargs)
                    _add(seq_leg, violations, warnings, categories)
                else:
                    # Improvement or no change — MAD noise filter (intake-421). Never blocks;
                    # `mad_noise` is consumed by autopilot's classify_learning_exclusion()
                    # (journaled, but no archive.update / AP-22 memory for noise-level gains).
                    mad_leg = mad_noise_leg(
                        result.quality,
                        baseline_q,
                        self._mad_significance(result.quality, result.tier),
                    )
                    _add(mad_leg, violations, warnings, categories)

            # 3. Per-suite regression (resolution-aware since 2026-06-06; N-aware binding).
            # Under the re-baseline hold the pre-boundary per-suite baselines are withheld.
            _add(
                _speed_rebaseline_suite_advisory(per_suite_regression_leg(
                    result.per_suite_quality,
                    {}
                    if quality_rebaseline_hold
                    else self.baseline.per_suite_for_tier(result.tier),
                    getattr(result, "per_suite_counts", None) or {},
                    self.baseline.per_suite_counts_for_tier(result.tier),
                    observer=_constraint_observer,
                ), not quality_rebaseline_hold and self.speed_rebaseline_required and (
                    baseline_q is None or result.quality >= baseline_q
                )),
                violations,
                warnings,
                categories,
            )

        # 4. Routing diversity
        _add(routing_diversity_leg(result.routing_distribution, observer=_constraint_observer), violations, warnings, categories)

        # 5. Throughput floor. speed == 0 on a reliability-blocked trial is the ABSENCE of a
        # measurement, not a slow one (trial 1459, 2026-08-03), so it is never charged. Below
        # the 80% floor, first check whether the HOST is throttled (SG-9, B9; READ-ONLY — the
        # gate never remediates), and whether the floor itself is unattributable (speed-era
        # hold, 2026-08-03); either demotes the violation to a warning.
        host_throttled = False
        host_triggers: list[str] = []
        speed_rebaseline_hold = False
        if throughput_below_floor(throughput_speed_for_floor(result), self.baseline.frontdoor_speed, reliability_blocked):
            try:
                from scripts.autopilot.host_health import HostHealthState

                _hh_state = HostHealthState.snapshot()
                host_throttled, host_triggers = _hh_state.is_throttled()
            except Exception as exc:  # noqa: BLE001
                # SG-9 (B9): detection must never crash the gate, and a broken import must not
                # silently disable throttle detection forever: surface it.
                log.warning(
                    "Host-throttle detection failed (%s); throughput violation will "
                    "NOT be throttle-demoted this trial.",
                    exc,
                )
            speed_rebaseline_hold = self.speed_rebaseline_required
        _add(
            throughput_leg(
                throughput_speed_for_floor(result),
                self.baseline.frontdoor_speed,
                reliability_blocked=reliability_blocked,
                host_throttled=host_throttled,
                host_triggers=host_triggers,
                speed_rebaseline_hold=speed_rebaseline_hold,
                resident_speed_era=self.baseline.autopilot_speed_era,
                active_speed_era=self._autopilot_speed_era,
                observer=_constraint_observer,
            ),
            violations,
            warnings,
            categories,
        )
        if speed_rebaseline_hold:
            self._log_speed_rebaseline_hold_once(result)

        # 6. Proxy-only improvement detection (skeptical re-questioning)
        proxy_baseline_q = self.baseline.quality_for_tier(result.tier, strict=True)
        _add(
            proxy_check_leg(
                result.per_suite_quality,
                self.baseline.per_suite_quality,
                result_quality=getattr(result, "quality", None),
                baseline_quality=proxy_baseline_q,
                observer=_constraint_observer,
            ),
            violations,
            warnings,
            categories,
        )

        if seq_inputs_ready and seq_block is None:
            seq_block, seq_leg = self._seq_leg(result, seq_kwargs)
            _add(seq_leg, violations, warnings, categories)

        rlvr_payload: dict[str, Any] | None = None
        if rlvr_verifiers_enabled():
            try:
                rlvr_payload = self.verify_rlvr(
                    result,
                    question_results=question_results,
                ).as_dict()
            except Exception as exc:  # pragma: no cover - defensive fail-open
                log.warning("AP-27 RLVR verifier telemetry failed (%s)", type(exc).__name__)

        passed = len(violations) == 0
        verdict = SafetyVerdict(
            passed=passed,
            violations=violations,
            warnings=warnings,
            categories=categories,
            seq=seq_block,
            reliability_blocked=reliability_blocked,
            quality_unmeasured=quality_unmeasured,
            rlvr=rlvr_payload,
            mad_leg=mad_leg,
        )

        verdict = _apply_resolution_evidence(verdict, result)
        passed = verdict.passed

        # Consecutive failures: counted once per EvalResult (a re-entry returns the cached
        # verdict above, or upgrades it without side effects).
        if verdict.retry_not_revert:
            # REL-1 (B1): an untrustworthy-evidence failure signals RETRY, not a
            # revert — it must NOT advance the auto-rollback counter (nor reset it).
            # Otherwise a run of infra-error trials would trip should_rollback() and
            # revert a config that was never actually shown to regress.
            # ETR-2: the same reasoning covers an UNMEASURED quality — the absence of
            # a measurement is not evidence of a regression, so it blocks promotion
            # (violation above) without arming the auto-rollback.
            pass
        elif not passed:
            if self._failure_streak_advanced(result, question_results):
                pass  # progress_aware_retry_cap: scored new rows, not charged
            else:
                self._consecutive_failures += 1
        else:
            self._consecutive_failures = 0
            self._failure_streak_qids = None

        # Record this trial's quality in the rolling window (after the verdict
        # so the current measurement doesn't bias its own significance test).
        # Skip if quality is nonsensical (NaN / negative). Also skip trials that
        # FAILED the gate (regression / quality-floor / throughput violations):
        # those configs are reverted, so they are NOT part of the operating-
        # quality distribution and must not inflate the MAD noise band
        # (2026-05-31: a reverted −66% prompt-mutation regression widened the
        # band and helped mask a real reproduced gain). Narrow, deliberate:
        # bug-corrupted / killed trials never reach here with a clean
        # EvalResult, so they are already excluded from the window.
        if passed and not math.isnan(result.quality) and result.quality >= 0:
            # Defect #4: append WITH provenance. The era stamp is the active eval_quality era
            # (or "" when unfenced), so a resumed gate's MAD window filters to same-era samples
            # and a boundary crossing can never be silently averaged into the median.
            self._history_for_tier(result.tier).append(
                _QualityObs(
                    q=result.quality,
                    ts=_now_iso(),
                    era=self._eval_quality_era or "",
                    core_id=str(getattr(result, "core_id", "") or ""),
                )
            )
            self._last_history_tier = int(result.tier)

        result.gate_verdict = verdict
        return verdict

    def verify_rlvr(
        self,
        result: EvalResult,
        *,
        question_results: Any = None,
        config: RLVRVerifierConfig | None = None,
    ) -> RLVRRewardSignal:
        """Compute deterministic AP-27 RLVR verification signal against this gate's baseline."""
        verifier = EvalTowerRLVRVerifier(config=config)
        return verifier.verify(
            result,
            question_results=question_results,
            baseline=self.baseline,
        )

    def _proxy_check(self, result: EvalResult) -> list[str]:
        """Detect proxy-only improvements: quality up but concentrated in easy suites.

        Returns warnings (not violations) — these are suspicious but not blocking.
        Flags cases where overall quality improved but only 1 suite drove the gain
        while other suites declined.  (GPD "skeptical re-questioning" pattern.)
        HIL-6 S4: the rule is :func:`proxy_check_warnings`.
        """
        return proxy_check_warnings(result.per_suite_quality, self.baseline.per_suite_quality)

    def should_rollback(self) -> bool:
        """True if consecutive failures exceed threshold."""
        return self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES

    def _baseline_eligible(self, result: EvalResult) -> tuple[bool, str, dict]:
        """(eligible, reason, proof) for a production-baseline write. Eligible iff a recognized
        speed_metric_mode is set AND the contention matrix is certified-fresh against the LIVE
        topology (matrix_status==OK with the live hash). Fail-closed: if the live topology/matrix
        cannot be determined we are NOT eligible — a baseline must never be written on unknown
        state (operator audit #3, 2026-05-27). No env override by design (hard gate)."""
        # B8 / SG-0: emit the pre-expiry countdown wherever matrix freshness is consulted so
        # the operator hears about an impending ratchet freeze BEFORE the matrix goes STALE.
        _warn_matrix_pre_expiry()
        proof: dict[str, Any] = {
            "speed_metric_mode": getattr(result, "speed_metric_mode", None),
            "eval_concurrency": getattr(result, "eval_concurrency", None),
        }
        # C5 (commit 9204d6b7): when a partition (audit shadow / tool_sentinel) is
        # excluded from the decision subset, eval_tower stamps a `_partition_filtered`
        # provenance suffix on the SAME metric definition — median request TPS, now
        # computed over the decision subset rather than the full mixed batch. It is a
        # provenance marker, NOT a new instrument, so strip the known suffix before the
        # recognized-mode allowlist check. Without this the documented-default regime
        # (audit blocks active) would refuse EVERY baseline write — an unintended total
        # freeze of the baseline ratchet (loud/fail-closed, but wrong).
        mode = proof["speed_metric_mode"]
        base_mode = (
            mode[: -len("_partition_filtered")]
            if isinstance(mode, str) and mode.endswith("_partition_filtered")
            else mode
        )
        if base_mode not in {"median_request_tps", "aggregate_batch_tps"}:
            return False, f"unrecognized speed_metric_mode={mode!r}", proof
        try:
            from scripts.server.stack_numa import NUMA_CONFIG  # type: ignore[import-not-found]
            from src.scheduling.contention import (
                load_contention_matrix,
                matrix_status,
                MatrixStatus,
                topology_fingerprint_for_matrix,
            )

            matrix = load_contention_matrix()
            live = topology_fingerprint_for_matrix(NUMA_CONFIG, matrix)
            status = matrix_status(current_topology_hash=live)
            proof["topology_hash"] = live
            proof["matrix_status"] = status.value
            if status != MatrixStatus.OK:
                return False, f"matrix not certified-fresh (status={status.value})", proof
        except Exception as exc:  # noqa: BLE001
            proof["error"] = str(exc)
            return False, f"could not verify topology/matrix: {exc}", proof
        return True, "speed_metric_mode set + matrix OK against live topology", proof

    @staticmethod
    def _archive_best_quality(tier: int | None = None) -> float | None:
        """Max quality on the PROMOTION-scope same-tier frontier, or None if empty/unreadable.

        Fail-soft: a missing/unreadable archive returns None (the caller skips the archive-max
        guard but the scale + eligibility gates still apply), so this can never block a
        legitimate bootstrap write on a fresh state. An EMPTY live-scope frontier is handled
        separately by :meth:`_live_frontier_empty` (decision note D2)."""
        found = _promotion_frontier(tier)
        if found is None or not found[1]:
            return None
        t = DEFAULT_FRONTIER_TIER if tier is None else int(tier)
        policy = getattr(found[0].archive, "objective_policy", None) or found[0].objective_policy
        return max(
            objective_value(e.objectives, OBJECTIVE_AXIS_QUALITY, t, policy) for e in found[1]
        )

    @staticmethod
    def _archive_frontier_trial_ids(tier: int | None = None) -> frozenset[int]:
        """Trial ids on the promotion-scope same-tier frontier (empty if empty/unreadable)."""
        found = _promotion_frontier(tier)
        if found is None:
            return frozenset()
        return frozenset(int(e.trial_id) for e in found[1])

    @staticmethod
    def _prior_frontier_empty(tier: int | None = None, source_trial_id: int | None = None) -> bool:
        """True when the same-tier frontier holds no member OTHER than the candidate's config.

        The guard archive includes the pending candidate row (decision (c)), so the
        candidate's own representative cluster is always there once it is measured. Rule (b)
        governs exactly that cluster; the normal frontier rule takes over as soon as any
        other config holds a frontier point in the live epoch.
        """
        found = _promotion_frontier(tier)
        if found is None:
            return False
        _view, frontier = found
        row = _pending_candidate_row(source_trial_id)
        fingerprint = representative_cluster_key(row) if row is not None else None
        for entry in frontier:
            same_config = (
                bool(fingerprint) and getattr(entry, "config_fingerprint", "") == fingerprint
            )
            same_trial = source_trial_id is not None and int(entry.trial_id) == int(source_trial_id)
            if not (same_config or same_trial):
                return False
        return True

    @staticmethod
    def _live_frontier_empty(tier: int | None = None, source_trial_id: int | None = None) -> bool:
        """True when a LIVE-scope provider is installed and the prior same-tier evidence is empty.

        Only a live scope counts: the legacy fallback spans every era, so emptiness there is
        a genuinely fresh state (bootstrap), not "no evidence yet in this epoch"."""
        found = _promotion_frontier(tier)
        return (
            found is not None
            and found[0].scope == "live"
            and SafetyGate._prior_frontier_empty(tier, source_trial_id)
        )

    @staticmethod
    def _candidate_live_reproductions(
        tier: int, source_trial_id: int | None
    ) -> tuple[str, list[dict[str, Any]]] | None:
        """(served-config identity, live-regime reproductions) for the pending candidate.

        None when there is no candidate row or no reproduction source. The identity is ""
        when the candidate's action does not identify a served config (re-review B1)."""
        row = _pending_candidate_row(source_trial_id)
        view = _promotion_guard_view()
        if row is None or view.reproductions is None:
            return None
        identity = row_config_identity(row) or ""
        if not identity:
            return "", []
        return identity, list(view.reproductions(int(tier), identity))

    def _select_promotion_rule(
        self, tier: int, previous_quality: float | None, source_trial_id: int | None
    ) -> tuple[str, _Refusal | None]:
        """(rule, refusal or None). Rules: frontier | empty_frontier_repro | seed.

        Never fails open: an unavailable guard archive refuses promotion over an existing
        baseline (a tier with no baseline may still seed — bootstrap is never blocked).
        """
        view = _promotion_guard_view()
        if view.error:
            if previous_quality is None:
                return PROMOTION_RULE_SEED, None
            return "refused_guard_unavailable", _Refusal(
                "refused_guard_unavailable",
                f"promotion guard archive unavailable ({view.error}); promotion over an "
                "existing baseline REFUSED (fail-closed)",
            )
        if view.scope != "live":
            # Legacy all-era fallback keeps its pre-2026-09-16 semantics: check against the
            # frontier when it has a point, otherwise a genuinely fresh store (bootstrap).
            if self._archive_best_quality(tier) is not None:
                return PROMOTION_RULE_FRONTIER, None
            if previous_quality is None:
                return PROMOTION_RULE_SEED, None
            return PROMOTION_RULE_UNGUARDED, None
        if previous_quality is None and self._prior_frontier_empty(tier, source_trial_id):
            return PROMOTION_RULE_SEED, None
        rule = (
            PROMOTION_RULE_EMPTY_FRONTIER_REPRO
            if self._prior_frontier_empty(tier, source_trial_id)
            else PROMOTION_RULE_FRONTIER
        )
        candidate = _pending_candidate_row(source_trial_id)
        if candidate is not None and not row_config_identity(candidate):
            # Re-review B1: a measurement action (seed_batch, deep_eval, ...) or an
            # unresolved mutation request hashes its REQUEST, not the served config, so its
            # "reproduction cluster" spans config changes. It cannot be reproduction evidence.
            action_type = str(
                candidate.get("action_type")
                or (candidate.get("config_snapshot") or {}).get("type")
                or "?"
            )
            return rule, _Refusal(
                "refused_no_config_identity",
                f"candidate action {action_type!r} carries no served-config identity (only "
                "structural_experiment flags / numeric_trial params do); its reproductions "
                "would span config changes, so it cannot promote a baseline; REFUSED",
            )
        return rule, None

    @staticmethod
    def _archive_frontier_entry(
        source_trial_id: int | None, tier: int | None = None
    ) -> dict[str, Any] | None:
        """Same-tier frontier entry for source_trial_id, reduced to stable evidence fields."""
        if source_trial_id is None:
            return None
        found = _promotion_frontier(tier)
        if found is None:
            return None
        view, frontier = found
        for entry in frontier:
            if int(entry.trial_id) == int(source_trial_id):
                return {
                    "trial_id": int(entry.trial_id),
                    "objectives": tuple(float(x) for x in entry.objectives),
                    "n_reproductions": int(getattr(entry, "n_reproductions", 1) or 1),
                    "config_fingerprint": getattr(entry, "config_fingerprint", ""),
                    "objective_policy": view.objective_policy,
                    "scope": view.scope,
                }
        return None

    @staticmethod
    def _quality_quantum(result: EvalResult) -> float | None:
        """Smallest observable quality step for this eval on the 0-3 scale."""
        n = int(getattr(result, "n_questions", 0) or 0)
        if n <= 0:
            counts = getattr(result, "per_suite_counts", None) or {}
            n = sum(int(v) for v in counts.values() if int(v) > 0)
        if n <= 0 and isinstance(getattr(result, "details", None), dict):
            try:
                n = int(result.details.get("total", 0) or 0)
            except (TypeError, ValueError):
                n = 0
        return (3.0 / n) if n > 0 else None

    def _empty_frontier_promotion(
        self,
        result: EvalResult,
        tier: int,
        previous_quality: float | None,
        source_trial_id: int | None,
    ) -> _Refusal | tuple[EvalResult, float | None]:
        """Rule (b): a refusal, or (promotion_result, promoted q/h)."""
        n_min = empty_frontier_min_repro()
        found = self._candidate_live_reproductions(tier, source_trial_id)
        if found is None:
            return _Refusal(
                "refused_b_no_candidate_row",
                "empty-frontier rule (b): the candidate's journal row was not supplied, so its "
                "config and live-regime reproductions cannot be identified; REFUSED",
            )
        fingerprint, reps = found
        if not fingerprint:
            return _Refusal(
                "refused_no_config_identity",
                "empty-frontier rule (b): the candidate carries no served-config identity; "
                "REFUSED",
            )
        trial_ids = sorted({int(r["trial_id"]) for r in reps})
        log.info(
            "Empty-frontier rule (b) T%d fp=%s: %d of %d required comparable live-regime "
            "reproductions (trials %s)",
            tier,
            fingerprint,
            len(trial_ids),
            n_min,
            trial_ids,
        )
        if len(trial_ids) < n_min:
            return _Refusal(
                "refused_b_too_few_reproductions",
                f"empty-frontier rule (b): candidate config {fingerprint} has {len(trial_ids)} "
                f"of {n_min} required independent live-regime reproductions "
                "(COMPARABLE/UNVERIFIED only); REFUSED until the frontier fills or the config "
                "reproduces",
            )
        quantum = self._quality_quantum(result)
        if quantum is None:
            return _Refusal("refused_no_quantum", _NO_QUANTUM_REASON)
        by_id = {int(r["trial_id"]): r for r in reps}
        median = median_objectives([list(by_id[t]["objectives"]) for t in trial_ids])
        policy = _promotion_guard_view().objective_policy
        fields = promotion_fields_from_objectives(tuple(median), tier, policy)
        if fields is None:
            return _Refusal(
                "refused_b_median_axes",
                "empty-frontier rule (b): reproduction median does not match the tier axes",
            )
        required = float(previous_quality or 0.0) + quantum
        if fields["quality"] + BASELINE_ARCHIVE_TOLERANCE < required:
            return _Refusal(
                "refused_b_median_below_quantum",
                f"empty-frontier rule (b): reproduced median q={fields['quality']:.3f} does not "
                f"clear baseline {float(previous_quality or 0.0):.3f} by one quantum "
                f"({quantum:.4f})",
            )
        qph = fields.pop(PROMOTION_FIELD_TASK_RATE_QPH, None)
        return replace(result, **fields), qph

    def update_baseline(
        self,
        result: EvalResult,
        source_trial_id: int | None = None,
        *,
        seq_confirmed: bool | None = None,
        pending_journal_rows: Any = None,
        w33_inputs: W33GateInputs | None = None,
    ) -> BaselineUpdateResult:
        """Promotion decision; see :meth:`_update_baseline_impl`.

        ``pending_journal_rows`` (decision (c), 2026-09-16) are the journal row(s) this trial
        WILL record, built from the same values. The guard archive includes them, so a clean
        candidate is its own cluster's representative at decision time. The decision is
        atomic with the journal write: nothing it changes is persisted (state save,
        promotion event) until after ``journal.record``. The applied rule is returned as
        ``promotion_rule``.
        """
        global _GUARD_CONTEXT
        previous_context = _GUARD_CONTEXT
        _GUARD_CONTEXT = {"pending_rows": tuple(pending_journal_rows or ())}
        try:
            return self._update_baseline_impl(
                result, source_trial_id, seq_confirmed=seq_confirmed, w33_inputs=w33_inputs
            )
        finally:
            _GUARD_CONTEXT = previous_context

    def _update_baseline_impl(
        self,
        result: EvalResult,
        source_trial_id: int | None = None,
        *,
        seq_confirmed: bool | None = None,
        w33_inputs: W33GateInputs | None = None,
    ) -> BaselineUpdateResult:
        """Update same-tier baseline state with new production-best metrics — HARD-GATED on baseline eligibility
        (operator audit #3): refuses to write unless a recognized speed_metric_mode is set AND the
        contention matrix is certified-fresh against the live topology, so a measurement taken on a
        stale/wrong stack (or with unknown concurrent-speed semantics) can never poison the baseline.
        The baseline_eligible decision + topology/matrix proof are logged either way.

        PRECONDITION (archive-first ordering): `result` must already be admitted to the Pareto
        archive via archive.update() BEFORE promotion, and its `source_trial_id` passed here. The
        archive-max guard refuses any quality above the frontier max unless the source trial is
        actually on the frontier — this catches both phantom/contaminated measurements (never
        archived) and a caller that promotes a genuine new-best before archiving it. Promote in
        the order: archive.update(entry) → update_baseline(result, source_trial_id=entry.trial_id).

        The update is state-only: the YAML baseline remains a seed config; promotions live in
        autopilot_state.json via Baseline.to_state_dict().
        """
        tier = int(result.tier)
        # SG-3 (B3a): the monotonic gate compares against the STRICT same-tier baseline —
        # no cross-tier legacy fallback. When it is None (no prior same-tier baseline) the
        # monotonic check below is skipped and update_tier SEEDS the tier baseline.
        previous_quality = self.baseline.quality_for_tier(tier, strict=True)
        # EV-14c: pin the reference this promotion's gates compare against, so the
        # monotonic/quantum verdicts are provably rendered against the reference that
        # still exists at write time. Unregistered: this window IS the writer, and its
        # own write must not be reported against itself.
        entry_pin = self.baseline.pin_tier(tier, register=False)
        eligible, reason, proof = self._baseline_eligible(result)
        rule = ""

        def refuse(
            code: str,
            why: str,
            *,
            level: int | None = logging.WARNING,
            verb: str = "REFUSED",
            new_quality: float | None = None,
            **extra: Any,
        ) -> BaselineUpdateResult:
            """B2-09: log and build one refusal; ``code`` is the machine-readable path."""
            if level is not None:
                log.log(level, "Baseline update %s — %s", verb, why)
            quality = result.quality if new_quality is None else new_quality
            return BaselineUpdateResult(
                False, why, tier, previous_quality, quality, proof,
                promotion_rule=rule, refusal_code=code, **extra,
            )

        if not eligible:
            # B8 / SG-0: a frozen baseline ratchet is a loud failure, not a quiet skip —
            # nothing can promote until the operator refreshes the matrix, so log at ERROR
            # with the remediation and surface the reason distinctly via ineligible_reason.
            log.error(
                "Baseline update REFUSED — baseline_eligible=false (%s) | proof=%s | "
                "remediation: re-measure/refresh the contention matrix so it is "
                "certified-fresh against the live topology; the baseline ratchet stays "
                "FROZEN (no promotion possible) until then.",
                reason,
                proof,
            )
            return refuse("refused_ineligible", reason, level=None, ineligible_reason=reason)
        # ETR-2 (2026-07-20 audit): refuse to write a baseline from an UNMEASURED quality.
        # A placeholder 0.0 can only ever fail the monotonic check, but a placeholder is not
        # always 0.0-shaped: the flag is the only thing that separates "nothing was scored"
        # from "scored 0.0", and a baseline is the most load-bearing number in the loop.
        # Fail closed, loud, with its own ineligible_reason so the refusal is attributable.
        if not bool(getattr(result, "quality_measured", True)):
            unmeasured_reason = (
                str(getattr(result, "quality_unmeasured_reason", "") or "") or "unspecified"
            )
            reason = (
                f"quality was NOT MEASURED ({unmeasured_reason}): T{tier} q="
                f"{result.quality:.3f} is a placeholder, not a measurement; baseline "
                "promotion REFUSED (ETR-2, fail-closed). Remediation: re-run the eval so a "
                "real quality is scored (quality_measured=True) before it can ratchet."
            )
            return refuse(
                "refused_quality_not_measured", reason, level=logging.ERROR,
                ineligible_reason="quality_not_measured",
            )
        # Defect #3: eval-instrument re-baseline hold. A promotion computed against (or that
        # would overwrite) a pre-boundary baseline crosses the eval-instrument boundary — a
        # scorer/pool change could manufacture a spurious promotion. REFUSE until an operator
        # reseeds a same-era baseline (the documented remediation; the era stamp then matches
        # and this clears). Fail-closed, loud. Inert when no active eval_quality era is set.
        if self.quality_rebaseline_required:
            # RTG-02 (2026-09-14): re-anchor the SPEED axis before returning. The speed-era
            # stamp used to live only at the END of this method, so this early return made it
            # UNREACHABLE: while the quality hold is open no promotion completes, so
            # autopilot_speed_era is never stamped, so speed_rebaseline_required stays True
            # forever — and the quality hold's own remediation is an era-stamped baseline the
            # loop cannot produce. The stamp waited on a rebaseline that waited on the stamp.
            # The two fences are DIFFERENT INSTRUMENTS with DIFFERENT eras (eval scorer/pool
            # vs kernel/binary/topology); neither may be held hostage by the other. The
            # quality refusal below is unchanged and still fail-closed.
            speed_reseeded = self._reseed_speed_axis_if_held(result)
            reason = (
                "eval-instrument RE-BASELINE required: resident baseline era="
                f"{self.baseline.eval_quality_era or '<pre-boundary>'} != active eval_quality "
                f"era={self._eval_quality_era}; quality promotion REFUSED (defect #3, "
                "fail-closed). Remediation: reseed baseline_state from a post-boundary eval "
                "(eval_quality_era must equal the active era) before quality can ratchet."
            )
            if speed_reseeded:
                reason += (
                    " NOTE: the independent SPEED axis was re-anchored by this same "
                    f"measurement (autopilot_speed_era={self._autopilot_speed_era}, "
                    f"frontdoor_speed={self.baseline.frontdoor_speed:.1f} t/s)."
                )
            return refuse(
                "refused_quality_rebaseline_required", reason, level=logging.ERROR,
                ineligible_reason="quality_rebaseline_required",
                speed_reseeded=speed_reseeded,
                speed_reseed=dict(self._last_speed_reseed) if speed_reseeded else {},
            )
        # LEDGER-W4 (01c §3): when the sequential path is active, a promotion requires
        # a CONFIRMED joint e-process verdict (E_quality >= confirm_e AND
        # E_rate_noninf >= confirm_e). This is the anti-ratchet: a monotonic quality
        # uptick that has not cleared the anytime-valid thresholds is journaled but
        # cannot move the baseline. Inert when the flag is off (the legacy promotion
        # path is then unchanged).
        #
        # B4 / SEQ-2 (anti-ratchet, fail-closed; operator-decided 2026-07-20): when the
        # sequential path is ON but seq_confirmed is None, the per-question inputs were
        # UNAVAILABLE (fresh journal, missing question_results) — exactly the low-evidence
        # regime the anti-ratchet exists for. The old code let None silently fall through
        # to the legacy monotonic path, ratcheting the baseline on evidence it could not
        # verify. REFUSE the write and surface seq_inputs_unavailable, restoring the
        # docstring's stated intent (a candidate cannot ratchet on quality alone).
        if self.use_sequential and seq_confirmed is None:
            reason = (
                "sequential verdict UNAVAILABLE (no per-question evidence: fresh journal "
                "or missing question_results); baseline promotion REFUSED (B4/SEQ-2 "
                "anti-ratchet, fail-closed). Remediation: accumulate paired-core journal "
                "evidence so the anytime-valid e-process can render a confirmed/refuted "
                "verdict before this candidate can ratchet the baseline."
            )
            return refuse(
                "refused_seq_inputs_unavailable", reason,
                seq_refused_reason="seq_inputs_unavailable",
            )
        if self.use_sequential and seq_confirmed is not None and not seq_confirmed:
            reason = (
                "sequential verdict not confirmed (E_quality/E_rate_noninf below the "
                "confirm threshold); baseline promotion blocked (LEDGER-W4)"
            )
            return refuse(
                "skipped_seq_not_confirmed", reason, level=logging.INFO, verb="skipped",
                seq_refused_reason="seq_not_confirmed",
            )
        w33_receipt: dict[str, Any] = {}
        if w33_inputs is not None:
            # W-33: era-fence + discriminability + P3 canary. Fail-closed: anything but PASS
            # refuses, and the receipt rides on the result for audit/replay.
            w33_verdict = evaluate_era_fence_discriminability(
                w33_inputs.incumbent,
                w33_inputs.candidate,
                min_discriminable_n=w33_inputs.min_discriminable_n,
                variance_ceiling=w33_inputs.variance_ceiling,
                axis=w33_inputs.axis,
                operator_era_bridge_waiver=w33_inputs.waiver,
                seed=w33_inputs.seed,
                resamples=w33_inputs.resamples,
            )
            w33_receipt = json.loads(w33_verdict.to_json())
            if w33_verdict.verdict != "PASS":
                return refuse(
                    f"refused_w33_{w33_verdict.verdict.lower()}",
                    f"W-33 era-fence/discriminability gate {w33_verdict.verdict}: "
                    f"{w33_verdict.reason}; baseline promotion blocked (fail-closed)",
                    w33_gate=w33_receipt,
                )
        if tier < MIN_FRONTIER_EVAL_TIER:
            return refuse(
                "refused_audit_only_tier",
                f"tier {tier} is audit-only and cannot update production baselines",
            )
        if not 0.0 <= result.quality <= QUALITY_MAX:
            log.error(
                "Baseline update REFUSED — result.quality %.3f outside valid scale "
                "[0, %.1f]; refusing to persist a corrupt/wrong-scale baseline",
                result.quality,
                QUALITY_MAX,
            )
            return refuse("refused_quality_scale", "quality outside valid scale", level=None)
        if previous_quality is not None and result.quality <= previous_quality:
            return refuse(
                REFUSAL_NOT_MONOTONIC,
                f"not a monotonic same-tier improvement: T{tier} q={result.quality:.3f} "
                f"<= baseline {previous_quality:.3f}",
                level=logging.INFO,
                verb="skipped",
            )
        rule, refusal = self._select_promotion_rule(tier, previous_quality, source_trial_id)
        log.info(
            "Baseline promotion rule for T%d source_trial_id=%s: %s", tier, source_trial_id, rule
        )
        if refusal is not None:
            return refuse(refusal.code, refusal.reason, level=logging.ERROR)
        promotion_result = result
        promoted_task_rate_qph: float | None = None
        if rule == PROMOTION_RULE_EMPTY_FRONTIER_REPRO:
            # Operator decision (b), 2026-09-16: the live-epoch frontier holds no evidence
            # but this tier has a baseline. Promote only a config with >= N independent,
            # AP-55-comparable reproductions under the live regime; the promoted fields are
            # the median over exactly those reproductions.
            outcome = self._empty_frontier_promotion(result, tier, previous_quality, source_trial_id)
            if isinstance(outcome, _Refusal):
                return refuse(outcome.code, outcome.reason)
            promotion_result, promoted_task_rate_qph = outcome
            archive_max = None
        elif rule == PROMOTION_RULE_FRONTIER:
            archive_max = self._archive_best_quality(tier)
        else:
            archive_max = None  # seed / legacy-empty bootstrap: nothing to check against
        if archive_max is not None and result.quality > archive_max + BASELINE_ARCHIVE_TOLERANCE:
            # Above the frontier max. A genuine new-best must be archived FIRST (archive-first
            # precondition), so its source trial would already be on the frontier; if it is not,
            # this is either a phantom/contaminated measurement or a caller that skipped
            # archive.update(). Refuse either way — accepting it would force-revert every honest
            # trial and gate-lock the loop.
            on_frontier = (
                source_trial_id is not None
                and source_trial_id in self._archive_frontier_trial_ids(tier)
            )
            if not on_frontier:
                log.error(
                    "Baseline update REFUSED — result.quality %.3f exceeds Pareto archive "
                    "max %.3f for T%d and source_trial_id=%s is not on the frontier. Promote only "
                    "AFTER archive.update() admits the trial; an above-max value with no "
                    "archived source is a phantom/contaminated measurement that would "
                    "force-revert every honest trial and gate-lock the loop.",
                    result.quality,
                    archive_max,
                    tier,
                    source_trial_id,
                )
                return refuse(
                    "refused_above_archive_max", "quality exceeds same-tier archive max", level=None
                )
        if archive_max is not None:
            quantum = self._quality_quantum(result)
            if quantum is None:
                return refuse("refused_no_quantum", _NO_QUANTUM_REASON)
            repro_entry = self._archive_frontier_entry(source_trial_id, tier)
            if repro_entry is None:
                return refuse(
                    "refused_not_frontier_representative",
                    "source trial is not a same-tier frontier representative; "
                    "baseline promotions require reproduced frontier evidence",
                )
            objectives = tuple(repro_entry.get("objectives") or ())
            repro_fields = promotion_fields_from_objectives(
                objectives,
                tier,
                str(repro_entry.get("objective_policy") or LEGACY_OBJECTIVE_POLICY),
            )
            if repro_fields is None:
                return refuse(
                    "refused_objective_tuple", "frontier representative missing objective tuple"
                )
            n_reproductions = int(repro_entry.get("n_reproductions", 1) or 1)
            median_quality = repro_fields["quality"]
            required_quality = float(previous_quality or 0.0) + quantum
            if n_reproductions < BASELINE_PROMOTION_REPRO_MIN:
                return refuse(
                    "refused_too_few_reproductions",
                    f"baseline promotion needs >= {BASELINE_PROMOTION_REPRO_MIN} "
                    f"reproductions; source has {n_reproductions}",
                    level=logging.INFO,
                    verb="skipped",
                )
            if median_quality + BASELINE_ARCHIVE_TOLERANCE < required_quality:
                return refuse(
                    "refused_repro_median_below_quantum",
                    f"reproduced median q={median_quality:.3f} does not clear baseline "
                    f"{previous_quality:.3f} by one quantum ({quantum:.4f})",
                    level=logging.INFO,
                    verb="skipped",
                )
            promoted_task_rate_qph = repro_fields.pop(PROMOTION_FIELD_TASK_RATE_QPH, None)
            promotion_result = replace(result, **repro_fields)
        if previous_quality is None:
            # SG-3 (B3a): explicit seed of a tier that had no strict same-tier baseline.
            # No cross-tier legacy fallback was consulted to gate this write.
            log.info(
                "Seeding T%d baseline from q=%.3f (no prior strict same-tier baseline).",
                tier,
                promotion_result.quality,
            )
        # EV-14c: refuse when the reference moved after promotion start. Every gate
        # above compared against ``previous_quality`` / ``entry_pin``; if the tier
        # revision changed since, that reference no longer exists and the verdict is a
        # compare-to-ghost. In-process this cannot fire between the pin and the write
        # (single-threaded), but it makes the read-to-write race structurally
        # impossible rather than merely unobserved — the same fail-closed shape as
        # the archive-max guard, one layer down.
        if self.baseline.pin_moved(entry_pin):
            return refuse(
                "refused_reference_moved",
                "baseline reference moved during promotion (tier revision "
                f"{entry_pin.revision} -> {self.baseline.tier_revision(tier)}): the "
                "monotonic/quantum gates compared against a reference that no longer "
                "exists. REFUSED — re-run the promotion against the current baseline "
                "(EV-14c: a silently-moved reference is impossible).",
                new_quality=promotion_result.quality,
            )
        self.baseline.update_tier(promotion_result, task_rate_qph=promoted_task_rate_qph)
        # Defect #4: stamp the era this baseline was promoted under so a future boundary can
        # detect the cross-era condition (and so a post-reseed same-era promotion keeps the
        # stamp current). Only stamps when an active era is known; never clears an existing one.
        if self._eval_quality_era:
            self.baseline.eval_quality_era = self._eval_quality_era
        # 2026-08-03: stamp the SPEED era so a reseed closes the throughput hold naturally.
        # Gated on exactly the condition under which update_tier() actually rewrites
        # frontdoor_speed (frontier tier AND a positive speed sample) — stamping an era onto
        # a frontdoor_speed that was never re-measured would itself be a provenance lie, the
        # very failure mode this field exists to prevent.
        if (
            self._autopilot_speed_era
            and int(promotion_result.tier) == DEFAULT_FRONTIER_TIER
            and promotion_result.speed > 0
        ):
            self.baseline.autopilot_speed_era = self._autopilot_speed_era
        # INF-45 W2: stamp the COST era under the same condition update_tier() rewrites
        # ``cost`` (frontier tier). Inert when no cost era is active.
        if self._cost_era and int(promotion_result.tier) == DEFAULT_FRONTIER_TIER:
            self.baseline.cost_era = self._cost_era
        log.info(
            "Baseline state updated — baseline_eligible=true (%s) | proof=%s | T%d q=%.3f s=%.1f",
            reason,
            proof,
            tier,
            promotion_result.quality,
            promotion_result.speed,
        )
        return BaselineUpdateResult(
            True, reason, tier, previous_quality, promotion_result.quality, proof,
            promotion_rule=rule, w33_gate=w33_receipt,
        )

    def reset_failures(self) -> None:
        self._consecutive_failures = 0
        self._failure_streak_qids = None

    def _failure_streak_advanced(self, result: EvalResult, question_results: Any) -> bool:
        """True iff this failing attempt ended incomplete AND scored rows the streak had not
        (flag on only); a completed failing attempt is always charged.

        Always records the attempt's rows into the streak. The first failure of a
        streak has nothing to advance past and is charged.
        """
        if not progress_aware_retry_cap_enabled():
            return False
        qids = _retry_qids_of(
            question_results if question_results is not None else result.question_results
        )
        prior = self._failure_streak_qids
        self._failure_streak_qids = set(qids) if prior is None else (prior | qids)
        return _retry_exempt(prior, qids, _retry_eval_incomplete(result))

    @staticmethod
    def analyze_failure(result: EvalResult, verdict: SafetyVerdict) -> str:
        """Build a structured failure narrative from safety verdict and eval result.

        Pure rule-based (no LLM). Returns empty string if verdict passed.
        """
        if verdict.passed:
            return ""

        sections: list[str] = []

        # VIOLATIONS
        if verdict.violations:
            lines = ["VIOLATIONS:"]
            for v in verdict.violations:
                lines.append(f"  - {v}")
            sections.append("\n".join(lines))

        # DEGRADED SUITES (per-suite quality below floor)
        #
        # 2026-08-03 — same defect class as `throughput_unmeasured` above: ABSENT data was
        # being rendered as a measured 0.000. Two distinct problems lived here.
        #
        # (a) Absence rendered as a number. A per-suite entry that is None / NaN is "not
        #     measured", not "scored zero". `None < floor` raised TypeError (killing the
        #     whole narrative) and `nan < floor` is False (silently dropping the suite);
        #     neither says "absent". A suite that drew questions but had NONE of them
        #     scored (all errored) never reaches per_suite_quality at all, so it vanished
        #     with no trace. Both are now labelled explicitly in their own section.
        #
        # (b) Sample-size-blind rendering. Every rejection printed ~13 lines of
        #     "<suite>: 0.000 (floor: 1.0)". That is not 13 regressions: on a 50-question
        #     hybrid eval most suites draw n=1, where the 0-3 score can ONLY be 0.0 or 3.0,
        #     so a single missed question is indistinguishable from a total collapse
        #     (observed on trials 1456/1458 — every "degraded" suite had n_result=1). The
        #     gating legs already reason about this (PER_SUITE_BINDING_MIN_COUNT,
        #     PER_SUITE_BASELINE_HARD_MIN_N); this narrative did not, and it is the copy
        #     the planner actually reads. Carry n and flag low-resolution entries so a
        #     quantization artifact can never masquerade as a measured regression.
        quality_floor = QUALITY_FLOOR_T0 if result.tier == 0 else QUALITY_FLOOR_T1
        per_suite = getattr(result, "per_suite_quality", None) or {}
        suite_counts = getattr(result, "per_suite_counts", None) or {}
        details = getattr(result, "details", None) or {}
        total_counts = details.get("per_suite_total_counts")
        if not isinstance(total_counts, dict):
            total_counts = {}

        degraded: list[tuple[str, float, int | None]] = []
        unmeasured: list[str] = []
        for suite, q in per_suite.items():
            if (
                q is None
                or isinstance(q, bool)
                or not isinstance(q, (int, float))
                or not math.isfinite(float(q))
            ):
                unmeasured.append(f"{suite}: not measured (no per-suite score recorded)")
                continue
            if float(q) < quality_floor:
                raw_n = suite_counts.get(suite)
                n = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) else None
                degraded.append((suite, float(q), n))
        # Suites that drew questions but produced no scoreable answer at all: present in the
        # eval's per-suite TOTALS, absent from its per-suite scores. Absent, never zero.
        for suite, n_total in sorted(total_counts.items()):
            if suite in per_suite:
                continue
            unmeasured.append(f"{suite}: not measured (0 of {n_total} questions scored)")

        if degraded:
            lines = ["DEGRADED SUITES:"]
            low_res = 0
            for suite, q, n in sorted(degraded, key=lambda x: (x[1], x[0])):
                n_label = "n=unknown" if n is None else f"n={n}"
                line = f"  - {suite}: {q:.3f} (floor: {quality_floor}, {n_label})"
                if n is None or n < PER_SUITE_BINDING_MIN_COUNT:
                    low_res += 1
                    line += " [low-resolution]"
                lines.append(line)
            if low_res:
                lines.append(
                    f"  NOTE: {low_res} of {len(degraded)} entries are low-resolution "
                    f"(n < {PER_SUITE_BINDING_MIN_COUNT}, or n unknown): the 0-3 suite score "
                    "is quantized to multiples of 3/n, so a single missed question renders "
                    "as 0.000. Read these as sampling resolution, NOT as measured "
                    "regressions."
                )
            sections.append("\n".join(lines))

        if unmeasured:
            lines = ["SUITES WITHOUT A MEASURED SCORE (absent — NOT a score of 0.000):"]
            for entry in sorted(unmeasured):
                lines.append(f"  - {entry}")
            sections.append("\n".join(lines))

        # ROUTING IMBALANCE (>60% to one tier)
        for tier_name, frac in result.routing_distribution.items():
            if frac > 0.6:
                sections.append(f"ROUTING IMBALANCE:\n  - {tier_name}: {frac:.1%} of requests")

        # WARNINGS
        if verdict.warnings:
            lines = ["WARNINGS:"]
            for w in verdict.warnings:
                lines.append(f"  - {w}")
            sections.append("\n".join(lines))

        return "\n\n".join(sections)
