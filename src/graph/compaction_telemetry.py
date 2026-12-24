"""CF-3c durable CompactionQualityMonitor JSONL telemetry sink and calibration reader.

Provides:
- ``CompactionTelemetrySink`` / ``emit_compaction_quality_record(...)``:
  append-only, fail-open JSONL telemetry recording ``CompactionQualityMonitor``
  counters, compression ratio, factual-token retention, entity retention,
  shadow-vs-live mode, session/task IDs, degradation flags, and monotonic
  timestamps whenever ``compaction_shadow`` or ``two_level_condensation`` is
  enabled. Executes ZERO writes when both flags are False.
- ``summarize_compaction_telemetry(jsonl_path)``:
  read-only summary and threshold-calibration helper for CF-3c validation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph.compaction import PendingCompactionPlan

log = logging.getLogger(__name__)

SCHEMA = "epyc.orchestrator.compaction_quality.v1"
SUMMARY_SCHEMA = "epyc.orchestrator.compaction_telemetry_summary.v1"
PENDING_PLAN_SCHEMA = "epyc.orchestrator.pending_compaction_plan.v1"
TELEMETRY_LOG_ENV = "ORCHESTRATOR_COMPACTION_TELEMETRY_LOG"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DISABLED_ENV_VALUES = frozenset({"off", "0", "false", "none"})

_FILE_EXTS = r"(?:py|md|json|jsonl|yaml|yml|toml|sh|txt|gguf|cfg|ini|csv|sqlite)"
_FACTUAL_PATTERNS = (
    re.compile(r"/[\w./-]+\.[\w]+"),
    re.compile(rf"(?<![\w/.:\-])[\w.-]+\.{_FILE_EXTS}\b"),
    re.compile(r"\b\d+(?:\.\d+)*%?\b"),
    re.compile(r"\b(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{7,64}\b"),
    re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Za-z0-9]+)+\b"),
    re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b"),
)


def build_pending_compaction_record(plan: PendingCompactionPlan) -> dict[str, Any]:
    """Describe a staged rewrite and expected acknowledgement for offline replay."""
    return {
        "schema": PENDING_PLAN_SCHEMA,
        "event": "staged",
        "source_revision": plan.source_revision,
        "source_length": plan.source_length,
        "source_digest": plan.source_digest,
        "edited_token_ranges": [[span.start, span.end] for span in plan.edits],
        "cache_unit_tokens": plan.cache_unit_tokens,
        "first_edited_cache_unit": plan.first_edited_cache_unit,
        "compacted_length": plan.compacted_length,
        "compacted_digest": plan.compacted_digest,
    }


@dataclass(frozen=True)
class DegradationThresholds:
    """Thresholds governing CF-3c compaction degradation flag emission."""

    max_miss_rate: float = 0.25
    min_entity_retention: float = 0.50
    min_factual_token_retention: float = 0.50
    min_compression_ratio: float = 0.05
    max_compression_ratio: float = 0.95

    def to_dict(self) -> dict[str, float]:
        return {
            "max_miss_rate": self.max_miss_rate,
            "min_entity_retention": self.min_entity_retention,
            "min_factual_token_retention": self.min_factual_token_retention,
            "min_compression_ratio": self.min_compression_ratio,
            "max_compression_ratio": self.max_compression_ratio,
        }


DEFAULT_THRESHOLDS = DegradationThresholds()


def default_telemetry_path() -> Path:
    """Return the default JSONL path for compaction quality telemetry."""
    env_override = os.environ.get(TELEMETRY_LOG_ENV, "").strip()
    if env_override and env_override.lower() not in _DISABLED_ENV_VALUES:
        return Path(env_override)
    log_dir = Path(os.environ.get("ORCHESTRATOR_PATHS_LOG_DIR") or (_REPO_ROOT / "logs"))
    return log_dir / "compaction_quality" / "compaction_quality.jsonl"


def _extract_entities(text: str) -> set[str]:
    """Extract code/entity identifiers using session_log.extract_identifiers."""
    if not text:
        return set()
    from src.graph.session_log import extract_identifiers

    return extract_identifiers(text)


def extract_factual_tokens(text: str) -> set[str]:
    """Extract concrete factual tokens (paths, numbers, hashes, IDs, constants)."""
    if not text:
        return set()
    tokens: set[str] = set(_extract_entities(text))
    for pattern in _FACTUAL_PATTERNS:
        tokens.update(pattern.findall(text))
    return tokens


def compute_retention_metrics(pre_text: str, post_text: str) -> dict[str, Any]:
    """Compute compression ratio, entity retention, and factual-token retention."""
    pre = pre_text or ""
    post = post_text or ""
    pre_chars = len(pre)
    post_chars = len(post)
    compression_ratio = round(post_chars / pre_chars, 6) if pre_chars > 0 else 1.0

    pre_entities = _extract_entities(pre)
    post_entities = _extract_entities(post)
    preserved_entities = pre_entities & post_entities
    entity_retention = (
        round(len(preserved_entities) / len(pre_entities), 6) if pre_entities else 1.0
    )

    pre_factual = extract_factual_tokens(pre)
    post_factual = extract_factual_tokens(post)
    preserved_factual = pre_factual & post_factual
    factual_token_retention = (
        round(len(preserved_factual) / len(pre_factual), 6) if pre_factual else 1.0
    )

    return {
        "compression_ratio": compression_ratio,
        "factual_token_retention": factual_token_retention,
        "entity_retention": entity_retention,
        "pre_compaction_chars": pre_chars,
        "compacted_chars": post_chars,
        "pre_entity_count": len(pre_entities),
        "preserved_entity_count": len(preserved_entities),
        "pre_factual_token_count": len(pre_factual),
        "preserved_factual_token_count": len(preserved_factual),
    }


def _coerce_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return int(value)
    return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return default


def _monitor_snapshot(monitor: Any) -> dict[str, Any]:
    """Safely extract counter & rate fields from a CompactionQualityMonitor or mapping."""
    defaults = {
        "compactions_performed": 0,
        "segments_compacted": 0,
        "post_compaction_references": 0,
        "quality_checks": 0,
        "task_outcomes": 0,
        "give_up_outcomes": 0,
        "repl_task_outcomes": 0,
        "repl_max_turns_outcomes": 0,
    }
    if monitor is None:
        raw: Mapping[str, Any] = {}
    elif isinstance(monitor, Mapping):
        raw = monitor
    elif hasattr(monitor, "to_dict") and callable(monitor.to_dict):
        candidate = monitor.to_dict()
        raw = candidate if isinstance(candidate, Mapping) else {}
    else:
        raw = {}

    snap = {
        k: _coerce_int(raw.get(k, getattr(monitor, k, default) if monitor is not None else default))
        for k, default in defaults.items()
    }
    segs = snap["segments_compacted"]
    miss_rate = (snap["post_compaction_references"] / segs) if segs > 0 else 0.0
    tasks = snap["task_outcomes"]
    give_up_rate = (snap["give_up_outcomes"] / tasks) if tasks > 0 else 0.0
    repl_tasks = snap["repl_task_outcomes"]
    repl_max_rate = (snap["repl_max_turns_outcomes"] / repl_tasks) if repl_tasks > 0 else 0.0
    if monitor is not None and not isinstance(monitor, Mapping):
        miss_rate = _coerce_float(getattr(monitor, "miss_rate", miss_rate), miss_rate)
        give_up_rate = _coerce_float(getattr(monitor, "give_up_rate", give_up_rate), give_up_rate)
        repl_max_rate = _coerce_float(
            getattr(monitor, "repl_max_turns_rate", repl_max_rate), repl_max_rate
        )
    snap["miss_rate"] = round(miss_rate, 6)
    snap["give_up_rate"] = round(give_up_rate, 6)
    snap["repl_max_turns_rate"] = round(repl_max_rate, 6)
    return snap


def evaluate_degradation_flags(
    *,
    monitor_snap: Mapping[str, Any],
    retention: Mapping[str, Any],
    thresholds: DegradationThresholds = DEFAULT_THRESHOLDS,
) -> list[str]:
    """Compute sorted degradation flag labels for one compaction observation."""
    flags: list[str] = []
    if (
        _coerce_int(monitor_snap.get("segments_compacted", 0)) > 0
        and _coerce_float(monitor_snap.get("miss_rate", 0.0)) > thresholds.max_miss_rate
    ):
        flags.append("high_miss_rate")
    if (
        _coerce_int(retention.get("pre_entity_count", 0)) > 0
        and _coerce_float(retention.get("entity_retention", 1.0), 1.0)
        < thresholds.min_entity_retention
    ):
        flags.append("low_entity_retention")
    if (
        _coerce_int(retention.get("pre_factual_token_count", 0)) > 0
        and _coerce_float(retention.get("factual_token_retention", 1.0), 1.0)
        < thresholds.min_factual_token_retention
    ):
        flags.append("low_factual_token_retention")
    if _coerce_int(retention.get("pre_compaction_chars", 0)) > 0:
        ratio = _coerce_float(retention.get("compression_ratio", 1.0), 1.0)
        if ratio < thresholds.min_compression_ratio:
            flags.append("extreme_compression")
        elif (
            _coerce_int(monitor_snap.get("segments_compacted", 0)) > 0
            and ratio > thresholds.max_compression_ratio
        ):
            flags.append("ineffective_compression")
    if _coerce_int(monitor_snap.get("give_up_outcomes", 0)) > 0:
        flags.append("give_up_outcome")
    if _coerce_int(monitor_snap.get("repl_max_turns_outcomes", 0)) > 0:
        flags.append("repl_max_turns_outcome")
    return sorted(flags)


def _current_flags(flags: Any = None) -> Any:
    if flags is not None:
        return flags
    from src.features import features as _get_features

    return _get_features()


def is_compaction_telemetry_enabled(flags: Any = None) -> bool:
    """Return True iff compaction_shadow or two_level_condensation is enabled."""
    try:
        resolved = _current_flags(flags)
        return bool(resolved.compaction_shadow or resolved.two_level_condensation)
    except Exception:
        return False


class CompactionTelemetrySink:
    """Fail-open, append-only JSONL sink for CompactionQualityMonitor telemetry."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        thresholds: DegradationThresholds | None = None,
    ) -> None:
        self._explicit_path = Path(path) if path is not None else None
        self._thresholds = thresholds or DEFAULT_THRESHOLDS
        self._lock = threading.Lock()

    def resolve_path(self) -> Path | None:
        """Resolve destination JSONL path, or None if suppressed/disabled."""
        if self._explicit_path is not None:
            return self._explicit_path
        env_override = os.environ.get(TELEMETRY_LOG_ENV, "").strip()
        if env_override:
            if env_override.lower() in _DISABLED_ENV_VALUES:
                return None
            return Path(env_override)
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            and not os.environ.get("ORCHESTRATOR_PATHS_LOG_DIR", "").strip()
        ):
            return None
        return default_telemetry_path()

    def build_record(
        self,
        monitor: Any,
        *,
        event: str = "compaction",
        mode: str | None = None,
        session_id: str = "",
        task_id: str = "",
        turn: int = 0,
        role: str = "",
        trigger: str = "",
        pre_text: str = "",
        post_text: str = "",
        segments_evaluated: int = 0,
        segments_targeted: int = 0,
        prompt_tokens: int | None = None,
        extra_requests: int | None = None,
        tool_call_errors: int | None = None,
        monotonic_ts: float | None = None,
        ts_utc: str | None = None,
        flags: Any = None,
    ) -> dict[str, Any]:
        """Build a schema-stable telemetry record dictionary."""
        resolved_mode = mode
        if not resolved_mode:
            try:
                resolved_flags = _current_flags(flags)
                resolved_mode = "shadow" if resolved_flags.compaction_shadow else "live"
            except Exception:
                resolved_mode = "live"

        mon_snap = _monitor_snapshot(monitor)
        retention = compute_retention_metrics(pre_text, post_text)
        deg_flags = evaluate_degradation_flags(
            monitor_snap=mon_snap,
            retention=retention,
            thresholds=self._thresholds,
        )
        resolved_task_id = str(task_id or "")
        resolved_session_id = str(session_id or resolved_task_id)
        return {
            "schema": SCHEMA,
            "event": str(event or "compaction"),
            "mode": str(resolved_mode),
            "task_id": resolved_task_id,
            "session_id": resolved_session_id,
            "turn": int(turn),
            "role": str(role or ""),
            "trigger": str(trigger or ""),
            "monotonic_ts": float(
                monotonic_ts if monotonic_ts is not None else time.monotonic()
            ),
            "ts_utc": ts_utc or datetime.now(timezone.utc).isoformat(),
            "segments_evaluated": int(segments_evaluated),
            "segments_targeted": int(segments_targeted),
            # None = not measured (distinct from a measured zero).
            "prompt_tokens": None if prompt_tokens is None else int(prompt_tokens),
            "extra_requests": None if extra_requests is None else int(extra_requests),
            "tool_call_errors": None if tool_call_errors is None else int(tool_call_errors),
            **retention,
            **mon_snap,
            "degradation_flags": deg_flags,
            "degraded": bool(deg_flags),
        }

    def emit(
        self,
        monitor: Any,
        *,
        event: str = "compaction",
        mode: str | None = None,
        session_id: str = "",
        task_id: str = "",
        turn: int = 0,
        role: str = "",
        trigger: str = "",
        pre_text: str = "",
        post_text: str = "",
        segments_evaluated: int = 0,
        segments_targeted: int = 0,
        prompt_tokens: int | None = None,
        extra_requests: int | None = None,
        tool_call_errors: int | None = None,
        monotonic_ts: float | None = None,
        ts_utc: str | None = None,
        flags: Any = None,
    ) -> dict[str, Any] | None:
        """Append one JSONL record when compaction telemetry flags are enabled.

        Executes ZERO writes when both ``compaction_shadow`` and
        ``two_level_condensation`` are False. Never raises on disk/I/O errors.
        """
        if not is_compaction_telemetry_enabled(flags):
            return None
        try:
            target = self.resolve_path()
            if target is None:
                return None
            record = self.build_record(
                monitor,
                event=event,
                mode=mode,
                session_id=session_id,
                task_id=task_id,
                turn=turn,
                role=role,
                trigger=trigger,
                pre_text=pre_text,
                post_text=post_text,
                segments_evaluated=segments_evaluated,
                segments_targeted=segments_targeted,
                prompt_tokens=prompt_tokens,
                extra_requests=extra_requests,
                tool_call_errors=tool_call_errors,
                monotonic_ts=monotonic_ts,
                ts_utc=ts_utc,
                flags=flags,
            )
            line = json.dumps(record, sort_keys=True) + "\n"
            with self._lock:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
            return record
        except Exception as exc:
            log.debug("Compaction telemetry write failed (non-fatal): %s", exc)
            return None


_DEFAULT_SINK = CompactionTelemetrySink()


def emit_compaction_quality_record(
    monitor: Any,
    *,
    event: str = "compaction",
    mode: str | None = None,
    session_id: str = "",
    task_id: str = "",
    turn: int = 0,
    role: str = "",
    trigger: str = "",
    pre_text: str = "",
    post_text: str = "",
    segments_evaluated: int = 0,
    segments_targeted: int = 0,
    prompt_tokens: int | None = None,
    extra_requests: int | None = None,
    tool_call_errors: int | None = None,
    monotonic_ts: float | None = None,
    ts_utc: str | None = None,
    path: Path | str | None = None,
    sink: CompactionTelemetrySink | None = None,
    flags: Any = None,
) -> dict[str, Any] | None:
    """Fail-open helper to emit a CompactionQualityMonitor JSONL record."""
    try:
        active_sink = sink or (
            CompactionTelemetrySink(path=path) if path is not None else _DEFAULT_SINK
        )
        return active_sink.emit(
            monitor,
            event=event,
            mode=mode,
            session_id=session_id,
            task_id=task_id,
            turn=turn,
            role=role,
            trigger=trigger,
            pre_text=pre_text,
            post_text=post_text,
            segments_evaluated=segments_evaluated,
            segments_targeted=segments_targeted,
            prompt_tokens=prompt_tokens,
            extra_requests=extra_requests,
            tool_call_errors=tool_call_errors,
            monotonic_ts=monotonic_ts,
            ts_utc=ts_utc,
            flags=flags,
        )
    except Exception as exc:
        log.debug("emit_compaction_quality_record failed (non-fatal): %s", exc)
        return None


def _quantile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 6)
    idx = q * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 6)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 6)


def _metric_distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(float(v) for v in values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 6),
        "mean": round(sum(ordered) / len(ordered), 6),
        "p50": _quantile(ordered, 0.50),
        "p95": _quantile(ordered, 0.95),
        "max": round(ordered[-1], 6),
    }


def summarize_compaction_telemetry(
    jsonl_path: Path | str,
    *,
    thresholds: DegradationThresholds | None = None,
) -> dict[str, Any]:
    """Read-only summary and CF-3c threshold-calibration report over JSONL telemetry."""
    active_thresholds = thresholds or DEFAULT_THRESHOLDS
    p = Path(jsonl_path)
    if not p.exists():
        return {
            "schema": SUMMARY_SCHEMA,
            "path": str(p),
            "exists": False,
            "record_count": 0,
            "malformed_lines": 0,
            "unique_tasks": 0,
            "unique_sessions": 0,
            "mode_counts": {},
            "event_counts": {},
            "degraded_records": 0,
            "degraded_rate": 0.0,
            "degradation_flag_counts": {},
            "metrics": {
                "compression_ratio": _metric_distribution([]),
                "factual_token_retention": _metric_distribution([]),
                "entity_retention": _metric_distribution([]),
                "miss_rate": _metric_distribution([]),
            },
            "totals": {
                "compactions_performed": 0,
                "segments_compacted": 0,
                "post_compaction_references": 0,
                "task_outcomes": 0,
                "give_up_outcomes": 0,
                "repl_max_turns_outcomes": 0,
                "observed_miss_rate": 0.0,
            },
            "calibration_recommendations": {
                "thresholds": active_thresholds.to_dict(),
                "empirical_quantiles": {
                    "p10_compression_ratio": None,
                    "p90_compression_ratio": None,
                    "p10_entity_retention": None,
                    "p10_factual_token_retention": None,
                    "p90_miss_rate": None,
                },
                "ready_for_calibration": False,
                "sample_sufficiency_note": "telemetry file does not exist",
            },
        }

    records: list[dict[str, Any]] = []
    malformed_lines = 0
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
        else:
            malformed_lines += 1

    mode_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    deg_flag_counts: Counter[str] = Counter()
    tasks: set[str] = set()
    sessions: set[str] = set()
    degraded_records = 0

    compression_ratios: list[float] = []
    factual_retentions: list[float] = []
    entity_retentions: list[float] = []
    miss_rates: list[float] = []

    per_task_max: dict[str, dict[str, int]] = {}

    for idx, rec in enumerate(records):
        mode_counts[str(rec.get("mode") or "unknown")] += 1
        event_counts[str(rec.get("event") or "unknown")] += 1
        tid = str(rec.get("task_id") or "")
        sid = str(rec.get("session_id") or "")
        if tid:
            tasks.add(tid)
        if sid:
            sessions.add(sid)

        flags_list = rec.get("degradation_flags")
        if isinstance(flags_list, list):
            for fl in flags_list:
                deg_flag_counts[str(fl)] += 1
        if rec.get("degraded") or (isinstance(flags_list, list) and len(flags_list) > 0):
            degraded_records += 1

        if _coerce_int(rec.get("pre_compaction_chars", 0)) > 0:
            compression_ratios.append(_coerce_float(rec.get("compression_ratio", 1.0), 1.0))
        if _coerce_int(rec.get("pre_factual_token_count", 0)) > 0:
            factual_retentions.append(
                _coerce_float(rec.get("factual_token_retention", 1.0), 1.0)
            )
        if _coerce_int(rec.get("pre_entity_count", 0)) > 0:
            entity_retentions.append(_coerce_float(rec.get("entity_retention", 1.0), 1.0))
        if _coerce_int(rec.get("segments_compacted", 0)) > 0:
            miss_rates.append(_coerce_float(rec.get("miss_rate", 0.0)))

        agg_key = tid or sid or f"__anon_{idx}"
        bucket = per_task_max.setdefault(
            agg_key,
            {
                "compactions_performed": 0,
                "segments_compacted": 0,
                "post_compaction_references": 0,
                "task_outcomes": 0,
                "give_up_outcomes": 0,
                "repl_max_turns_outcomes": 0,
            },
        )
        for counter_key in bucket:
            bucket[counter_key] = max(
                bucket[counter_key], _coerce_int(rec.get(counter_key, 0))
            )

    totals = {
        key: sum(bucket[key] for bucket in per_task_max.values())
        for key in (
            "compactions_performed",
            "segments_compacted",
            "post_compaction_references",
            "task_outcomes",
            "give_up_outcomes",
            "repl_max_turns_outcomes",
        )
    }
    segs_total = totals["segments_compacted"]
    totals["observed_miss_rate"] = (
        round(totals["post_compaction_references"] / segs_total, 6)
        if segs_total > 0
        else 0.0
    )

    n = len(records)
    ready = len(tasks) >= 10 or n >= 20
    note = (
        "sufficient samples for empirical CF-3c threshold calibration"
        if ready
        else f"insufficient samples for calibration (tasks={len(tasks)}<10, records={n}<20)"
    )

    return {
        "schema": SUMMARY_SCHEMA,
        "path": str(p),
        "exists": True,
        "record_count": n,
        "malformed_lines": malformed_lines,
        "unique_tasks": len(tasks),
        "unique_sessions": len(sessions),
        "mode_counts": dict(sorted(mode_counts.items())),
        "event_counts": dict(sorted(event_counts.items())),
        "degraded_records": degraded_records,
        "degraded_rate": round(degraded_records / n, 6) if n > 0 else 0.0,
        "degradation_flag_counts": dict(sorted(deg_flag_counts.items())),
        "metrics": {
            "compression_ratio": _metric_distribution(compression_ratios),
            "factual_token_retention": _metric_distribution(factual_retentions),
            "entity_retention": _metric_distribution(entity_retentions),
            "miss_rate": _metric_distribution(miss_rates),
        },
        "totals": totals,
        "calibration_recommendations": {
            "thresholds": active_thresholds.to_dict(),
            "empirical_quantiles": {
                "p10_compression_ratio": _quantile(sorted(compression_ratios), 0.10),
                "p90_compression_ratio": _quantile(sorted(compression_ratios), 0.90),
                "p10_entity_retention": _quantile(sorted(entity_retentions), 0.10),
                "p10_factual_token_retention": _quantile(sorted(factual_retentions), 0.10),
                "p90_miss_rate": _quantile(sorted(miss_rates), 0.90),
            },
            "ready_for_calibration": ready,
            "sample_sufficiency_note": note,
        },
    }
