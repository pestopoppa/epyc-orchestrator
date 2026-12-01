#!/usr/bin/env python3
"""NIB2-83 residual error histogram and before/after infra classifier audit.

After ETR-1 (era ``E17-eval-task-failed-scores-zero-quality``, cutover
``2026-09-23T21:37:09+00:00``, policy ``task_failed_scores_zero_v1``),
``task_failed`` rows enter the quality denominator scored 0, and
``task_failed`` is the RESIDUAL class for any error that
``measurement_guards.infra_failure_reason`` does not recognise.

This deterministic, read-only tool:
  1. Scans stored evaluation journals, reports, seeding results, post-E17
     harness filings, post-E17 serving call records, and post-E17 progress
     logs across ``epyc-orchestrator``, ``epyc-inference-research``, and
     ``epyc-root`` (never ``/tmp`` scratch).
  2. Separates strictly post-E17 rows from the full historical corpus while
     reporting both so zero post-E17 rows are missed and historical residual
     evidence is preserved.
  3. Normalizes volatile tokens (URLs, UUIDs, request tags, hex digests,
     paths, ports, PIDs, timestamps, durations, numeric literals) to build a
     reproducible frequency histogram of residual error templates.
  4. Distinguishes genuine platform/infrastructure-caused shapes from
     scorer/dataset defects and genuine agent/model task failures.
  5. Replays every extracted error row through the pre-NIB2-83 baseline
     classifier versus the live ``measurement_guards`` classifier to produce
     exact, auditable before-vs-after reclassification counts.

Zero inference, zero network, strictly read-only over corpus inputs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.autopilot_core.measurement_guards import (  # noqa: E402
    DISPOSITION_INFRA_FAILED,
    DISPOSITION_SCORED,
    DISPOSITION_SCORING_FAILED,
    DISPOSITION_TASK_FAILED,
    INFRA_ERROR_PATTERNS,
    INFRA_FAILURE_REASONS,
    INFRA_PROVENANCE_CLASSES,
    inband_error_text,
    infra_failure_reason,
    measurement_disposition,
)

# ── E17 Era Boundary (orchestration/instrument_eras.yaml) ────────────────────

E17_ERA_ID = "E17-eval-task-failed-scores-zero-quality"
E17_POLICY = "task_failed_scores_zero_v1"
E17_BOUNDARY_ISO = "2026-09-23T21:37:09+00:00"
E17_BOUNDARY_DT = datetime.datetime.fromisoformat(E17_BOUNDARY_ISO)

# ── Frozen pre-NIB2-83 baseline taxonomy (for reproducible before/after diff) ─

PRE_NIB2_83_INFRA_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "connect_error",
        "connect_timeout",
        "read_timeout",
        "write_timeout",
        "pool_timeout",
        "socket_timeout",
        "timeout",
        "request_error",
        "http_status",
        "invalid_json",
        "api_unreachable_after_backoff",
        "deadline_starved",
        "forced_role_fallback",
        "inband_error",
        "empty_response",
        "answer_without_generation",
    }
)

PRE_NIB2_83_INFRA_PROVENANCE_CLASSES: frozenset[str] = frozenset(
    {
        "client_transport_timeout",
        "admission_timeout",
        "admission_denied",
        "placement_timeout",
        "backend_request_rejected",
        "backend_timeout",
        "backend_failure",
        "circuit_open",
        "inband_error",
        "slot_erase_timeout",
    }
)

PRE_NIB2_83_INFRA_ERROR_PATTERNS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "connection",
    "refused",
    "unreachable",
    "502",
    "503",
    "504",
    "connecterror",
    "readtimeout",
    "backend down",
    "server error",
    "server disconnected without sending a response",
    "remoteprotocolerror",
    "connection reset",
    "broken pipe",
    "temporarily unavailable",
    "name or service not known",
    "circuit open",
    "backend unavailable",
    "deadline_starved",
    "forced_role_fallback",
)

_PRE_HTTP_STATUS_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:502|503|504)(?![A-Za-z0-9_.])")
_PRE_HTTP_STATUS_TEXT = frozenset({"502", "503", "504"})

# ── Normalization regexes ────────────────────────────────────────────────────

_URL_RE = re.compile(r"https?://[^\s'\"]+")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_CHAT_TAG_RE = re.compile(r"\bchat-[0-9a-f]{6,16}\b", re.IGNORECASE)
_PASSTHROUGH_TAG_RE = re.compile(r"\bpassthrough-[0-9a-f]{12,48}\b", re.IGNORECASE)
_LONG_HEX_RE = re.compile(r"\b[0-9a-f]{24,64}\b", re.IGNORECASE)
_RAID_PATH_RE = re.compile(r"/mnt/raid0/[^\s'\"]+")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_PID_RE = re.compile(r"\bpid[=:\s]+\d+\b", re.IGNORECASE)
_PORT_KW_RE = re.compile(r"\bport[=:\s]+\d+\b", re.IGNORECASE)
_PORT_COLON_RE = re.compile(r":\d{4,5}\b")
_DUR_FLOAT_RE = re.compile(r"\b\d+\.\d+s\b")
_DUR_INT_RE = re.compile(r"\b\d+s\b")
_FLOAT_RE = re.compile(r"\b\d+\.\d+\b")
_LONG_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_MATH_VERIFY_GOLD_RE = re.compile(
    r"(math_verify extracted nothing from the GOLD/expected answer )'[^']*'(\s*\(dataset/gold defect\))"
)

# ── Semantic taxonomy for residual template triage ───────────────────────────

_SCORER_OR_DATASET_MARKERS: tuple[str, ...] = (
    "math_verify extracted nothing from the gold/expected answer",
    "unknown scoring method:",
    "'>=' not supported between instances of 'int' and 'nonetype'",
    "scoring_unavailable:",
    "scoring_error:",
)

_SCORER_EXACT_TEMPLATES: frozenset[str] = frozenset({"no such group"})

_AGENT_FAILURE_MARKERS: tuple[str, ...] = (
    "[failed: repeated no-progress nudges",
    "[failed: terminal role ",
    "plan rejected by architect review:",
    "no valid file blocks parsed from model output",
    "runtimeerror: functional verifier failed",
    "syntaxerror",
    "assertionerror",
    "model declined the task",
    "model produced nonsense",
    "wrong answer",
    "format violation",
)

_PLATFORM_TEMPLATE_MARKERS: tuple[str, ...] = (
    "eval_backend_drain_unproven",
    "eval_orphan_contamination",
    "eval_batch_failure",
    "eval_no_progress_timeout",
    "eval_cancelled_after_no_progress_timeout",
    "eval_cancelled_after_backend_drain_failure",
    "region admission deadline exceeded",
    "region admission cancelled",
    "region lock deadline exceeded",
    "region lock cancelled",
    "region lock not acquired",
    "lock_unavailable",
    "contention gate denied",
    "contentiondenied",
    "backend queue full",
    "admission_denied",
    "role_parked",
    "no backend configured for role",
    "vision_unavailable",
    "client error '",
    "server error '",
    "429 too many requests",
    "422 unprocessable entity",
    "400 bad request",
    "413 payload too large",
    "httpstatuserror",
    "llama-server http ",
    "chat_completions http ",
    "context overflow",
    "exceeds the available context size",
    "prompt exceeds n_ctx",
    "expecting value: line 1 column 1",
    "remotedisconnected",
    "unexpected eof",
    "out of memory",
    "oom_kill",
    "hip error",
    "hipoutofmemory",
    "ggml_backend_hip",
    "amdkfd",
    "kfd_ioctl",
    "no space left on device",
    "timed out",
    "timeout",
    "connection refused",
    "connection reset",
    "broken pipe",
    "circuit open",
    "backend unavailable",
    "backend down",
)


def normalize_error_template(text: str, *, max_len: int = 220) -> str:
    """Normalize volatile runtime tokens in an error string into a stable template."""
    s = " ".join(str(text or "").split())
    if not s:
        return "<empty_error_text>"
    s = _URL_RE.sub("<URL>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _CHAT_TAG_RE.sub("chat-<ID>", s)
    s = _PASSTHROUGH_TAG_RE.sub("passthrough-<ID>", s)
    s = _LONG_HEX_RE.sub("<HEX>", s)
    s = _RAID_PATH_RE.sub("<PATH>", s)
    s = _ISO_TS_RE.sub("<TS>", s)
    s = _PID_RE.sub("pid=<PID>", s)
    s = _PORT_KW_RE.sub("port=<PORT>", s)
    s = _PORT_COLON_RE.sub(":<PORT>", s)
    s = _DUR_FLOAT_RE.sub("<DUR>s", s)
    s = _DUR_INT_RE.sub("<DUR>s", s)
    s = _FLOAT_RE.sub("<NUM>", s)
    s = _LONG_DIGIT_RE.sub("<DIGITS>", s)
    s = _MATH_VERIFY_GOLD_RE.sub(r"\1'<GOLD>'\2", s)
    return s[:max_len]


def categorize_error_template(template: str) -> str:
    """Categorize a normalized error template for triage reporting.

    Returns one of ``platform_infra``, ``scorer_or_dataset_defect``,
    ``agent_task_failure``, or ``other_residual``.
    """
    low = str(template or "").strip().lower()
    if not low or low == "<empty_error_text>":
        return "other_residual"
    if low in _SCORER_EXACT_TEMPLATES or any(m in low for m in _SCORER_OR_DATASET_MARKERS):
        return "scorer_or_dataset_defect"
    if any(m in low for m in _AGENT_FAILURE_MARKERS):
        return "agent_task_failure"
    if any(m in low for m in _PLATFORM_TEMPLATE_MARKERS) or low.startswith("[error:"):
        return "platform_infra"
    return "other_residual"


def _pre_http_status_of(resp: Mapping[str, Any]) -> int | None:
    for key in ("http_status", "status_code", "error_code"):
        raw = resp.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            code = int(raw)
        except (TypeError, ValueError):
            continue
        if 100 <= code <= 599:
            return code
    return None


def classify_pre_nib2_83_reason(
    resp: Mapping[str, Any] | None = None,
    *,
    error: Any = None,
) -> str | None:
    """Exact replay of ``measurement_guards._infra_failure_reason_base`` before NIB2-83."""
    resp = resp if isinstance(resp, Mapping) else {}
    reason = str(resp.get("failure_reason") or "").strip().lower()
    if reason in PRE_NIB2_83_INFRA_FAILURE_REASONS:
        return reason

    provenance = resp.get("failure_provenance")
    if isinstance(provenance, Mapping):
        klass = str(provenance.get("class") or "").strip().lower()
        if klass in PRE_NIB2_83_INFRA_PROVENANCE_CLASSES:
            return klass

    meta = resp.get("_meta")
    if isinstance(meta, Mapping):
        meta_reason = str(meta.get("reason") or "").strip().lower()
        if meta_reason in PRE_NIB2_83_INFRA_FAILURE_REASONS and not meta.get("clean"):
            return meta_reason

    status = _pre_http_status_of(resp)
    if status is not None and status >= 400:
        return "http_status"

    error_text = "" if error is None else str(error)
    if inband_error_text(error_text) is not None or inband_error_text(resp.get("answer")) is not None:
        return "inband_error"

    if not error_text.strip():
        answer = resp.get("answer")
        answer_text = answer if isinstance(answer, str) else ""
        if "answer" in resp and not answer_text.strip():
            try:
                tokens = int(resp.get("tokens_generated") or 0)
            except (TypeError, ValueError):
                tokens = 0
            if tokens <= 0:
                return "empty_response"
        return None

    lowered = error_text.lower()
    head = lowered.split(":", 1)[0].strip()
    if head in PRE_NIB2_83_INFRA_FAILURE_REASONS:
        return head
    if head == "infra_failed":
        tail = lowered.split(":", 1)[1].strip() if ":" in lowered else ""
        return tail.split()[0] if tail else "infra_failed"

    if _PRE_HTTP_STATUS_RE.search(lowered) or any(
        pattern in lowered
        for pattern in PRE_NIB2_83_INFRA_ERROR_PATTERNS
        if pattern not in _PRE_HTTP_STATUS_TEXT
    ):
        return "legacy_error_text_match"
    return None


def classify_pre_nib2_83_disposition(
    resp: Mapping[str, Any] | None = None,
    *,
    error: Any = None,
    scoring_failed: bool = False,
) -> str:
    """Exact replay of ``measurement_guards.measurement_disposition`` before NIB2-83."""
    if scoring_failed:
        return DISPOSITION_SCORING_FAILED
    if classify_pre_nib2_83_reason(resp, error=error) is not None:
        return DISPOSITION_INFRA_FAILED
    if error is not None and str(error).strip():
        return DISPOSITION_TASK_FAILED
    return DISPOSITION_SCORED


def parse_timestamp_utc(value: Any) -> datetime.datetime | None:
    """Parse ISO-8601 string or Unix epoch seconds into an aware UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if 1_000_000_000 < float(value) < 20_000_000_000:
            return datetime.datetime.fromtimestamp(float(value), datetime.timezone.utc)
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    return None


def _unwrap_inband_text(text: str) -> str | None:
    """Strip an ``[ERROR: ...]`` banner (and nested ``[ERROR: ...]``) to test bare text."""
    stripped = text.lstrip()
    if not stripped.startswith("[ERROR:"):
        return None
    inner = stripped[len("[ERROR:") :].strip()
    if inner.endswith("]"):
        inner = inner[:-1].strip()
    if inner.startswith("[ERROR:"):
        inner = inner[len("[ERROR:") :].strip()
    return inner or None


def _extract_error_text(row: Mapping[str, Any]) -> str:
    ed = row.get("error_detail")
    if isinstance(ed, str) and ed.strip():
        return ed.strip()
    err = row.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    if isinstance(err, Mapping):
        msg = str(err.get("message") or "").strip()
        typ = str(err.get("type") or "").strip()
        if typ and msg:
            return f"{typ}: {msg}"
        return msg or typ
    msg = row.get("error_message")
    if isinstance(msg, str) and msg.strip():
        return msg.strip()
    return ""


@dataclass(frozen=True)
class ExtractedErrorRow:
    """One extracted error-bearing eval/serving/progress row."""

    source_kind: str
    source_file: str
    is_post_e17: bool
    era_signal: str
    error_text: str
    bare_error_text: str | None
    template: str
    category: str
    stored_disposition: str | None
    pre_disposition: str
    post_disposition: str
    pre_reason: str | None
    post_reason: str | None
    pre_bare_disposition: str | None
    post_bare_disposition: str | None


def discover_default_sources(
    *,
    orch_root: Path,
    research_root: Path,
    workspace_root: Path,
) -> list[tuple[str, Path]]:
    """Discover all canonical stored eval/journal/serving/progress corpus files."""
    sources: list[tuple[str, Path]] = []

    for fn in ("autopilot_journal.jsonl", "autopilot_journal_1.jsonl"):
        p = orch_root / "orchestration" / fn
        if p.is_file():
            sources.append(("autopilot_journal", p))

    reports_dir = orch_root / "orchestration" / "reports"
    if reports_dir.is_dir():
        for p in sorted(reports_dir.rglob("*.jsonl")):
            if p.is_file() and p.stat().st_size < 50_000_000:
                sources.append(("orch_report", p))

    orch_bench_dir = orch_root / "benchmarks" / "results"
    if orch_bench_dir.is_dir():
        for p in sorted(orch_bench_dir.rglob("*.jsonl")):
            if p.is_file():
                sources.append(("orch_bench", p))

    eval_band = (
        research_root
        / "data"
        / "eval-tower-bands-2026-08-28"
        / "core_v2_band_ev14a_20260828.jsonl"
    )
    if eval_band.is_file():
        sources.append(("research_eval_band", eval_band))

    research_eval_dir = research_root / "benchmarks" / "results" / "eval"
    if research_eval_dir.is_dir():
        for p in sorted(research_eval_dir.rglob("*.jsonl")):
            if p.is_file() and p.name != "seen_questions.jsonl":
                sources.append(("research_seeding", p))

    serving_calls = orch_root / "logs" / "serving_calls" / "serving_calls.jsonl"
    if serving_calls.is_file():
        sources.append(("serving_calls_post_e17", serving_calls))

    orch_progress = orch_root / "logs" / "progress"
    if orch_progress.is_dir():
        for p in sorted(orch_progress.glob("*.jsonl")):
            if p.is_file() and p.name >= "2026-09-23":
                sources.append(("orch_progress_post_e17", p))

    root_progress = workspace_root / "logs" / "progress"
    if root_progress.is_dir():
        for p in sorted(root_progress.glob("*.jsonl")):
            if p.is_file() and p.name >= "2026-09-23":
                sources.append(("root_progress_post_e17", p))

    harness_filings = workspace_root / "docs" / "reports" / "harness-run-filings-20261104"
    if harness_filings.is_dir():
        for p in sorted(harness_filings.rglob("*.jsonl")):
            if p.is_file():
                sources.append(("harness_filings_post_e17", p))

    return sources


def _evaluate_row(
    *,
    source_kind: str,
    source_file: str,
    row: Mapping[str, Any],
    is_post_e17: bool,
    era_signal: str,
    explicit_bare_text: str | None = None,
) -> ExtractedErrorRow | None:
    err_text = _extract_error_text(row)
    stored_disp = row.get("disposition") or row.get("failure_disposition")
    stored_disp_str = str(stored_disp).strip() if stored_disp else None
    has_err = (
        bool(err_text)
        or (row.get("error") is True)
        or (stored_disp_str in (DISPOSITION_TASK_FAILED, DISPOSITION_INFRA_FAILED, DISPOSITION_SCORING_FAILED))
    )
    if not has_err:
        return None

    # Use bare error text for structural-free resilience check (either explicit
    # inner message without exception prefix, or unwrapped `[ERROR: ...]` body).
    bare_text = explicit_bare_text if explicit_bare_text is not None else _unwrap_inband_text(err_text)

    pre_reason = classify_pre_nib2_83_reason(row, error=err_text or None)
    post_reason = infra_failure_reason(row, error=err_text or None)
    pre_disp = classify_pre_nib2_83_disposition(row, error=err_text or None)
    post_disp = measurement_disposition(row, error=err_text or None)

    pre_bare_disp: str | None = None
    post_bare_disp: str | None = None
    if bare_text:
        pre_bare_disp = classify_pre_nib2_83_disposition(None, error=bare_text)
        post_bare_disp = measurement_disposition(None, error=bare_text)

    tmpl = normalize_error_template(err_text)
    cat = categorize_error_template(tmpl)

    return ExtractedErrorRow(
        source_kind=source_kind,
        source_file=source_file,
        is_post_e17=is_post_e17,
        era_signal=era_signal,
        error_text=err_text,
        bare_error_text=bare_text,
        template=tmpl,
        category=cat,
        stored_disposition=stored_disp_str,
        pre_disposition=pre_disp,
        post_disposition=post_disp,
        pre_reason=pre_reason,
        post_reason=post_reason,
        pre_bare_disposition=pre_bare_disp,
        post_bare_disposition=post_bare_disp,
    )


def scan_sources(
    sources: Iterable[tuple[str, Path]],
    *,
    post_e17_only: bool = False,
) -> dict[str, Any]:
    """Scan all sources and build post-E17 + full-corpus residual histograms."""
    per_source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    extracted: list[ExtractedErrorRow] = []
    files_scanned = 0

    for source_kind, path in sources:
        if not path.is_file():
            continue
        files_scanned += 1
        rel_name = path.name
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for raw_line in text.splitlines():
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            # Dispatch by native record shape
            if "eval_details" in obj and isinstance(obj.get("eval_details"), dict):
                ts = parse_timestamp_utc(obj.get("timestamp") or obj.get("finished_at"))
                ed = obj["eval_details"]
                det = ed.get("details") if isinstance(ed.get("details"), dict) else {}
                pol = det.get("quality_denominator_policy")
                era_id = det.get("eval_quality_era")
                is_post = (
                    pol == E17_POLICY
                    or era_id == E17_ERA_ID
                    or (ts is not None and ts >= E17_BOUNDARY_DT)
                )
                era_sig = (
                    f"policy:{pol}"
                    if pol == E17_POLICY
                    else ("timestamp>=E17" if is_post else "pre_E17")
                )
                qrs = ed.get("question_results")
                if not isinstance(qrs, list):
                    continue
                for qr in qrs:
                    if not isinstance(qr, dict):
                        continue
                    per_source_counts[source_kind]["total_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_rows"] += 1
                    if post_e17_only and not is_post:
                        continue
                    rec = _evaluate_row(
                        source_kind=source_kind,
                        source_file=rel_name,
                        row=qr,
                        is_post_e17=is_post,
                        era_signal=era_sig,
                    )
                    if rec is not None:
                        per_source_counts[source_kind]["error_rows"] += 1
                        if is_post:
                            per_source_counts[source_kind]["post_e17_error_rows"] += 1
                        extracted.append(rec)

            elif source_kind in ("orch_progress_post_e17", "root_progress_post_e17"):
                et = obj.get("event_type")
                if et not in ("task_completed", "task_failed"):
                    continue
                ts = parse_timestamp_utc(obj.get("timestamp"))
                is_post = ts is None or ts >= E17_BOUNDARY_DT
                per_source_counts[source_kind]["total_rows"] += 1
                if is_post:
                    per_source_counts[source_kind]["post_e17_rows"] += 1
                if post_e17_only and not is_post:
                    continue
                if et != "task_failed":
                    continue
                data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
                row = dict(data)
                row.setdefault("disposition", data.get("failure_disposition") or DISPOSITION_TASK_FAILED)
                if not _extract_error_text(row) and data.get("failure_reason"):
                    row["error_detail"] = str(data["failure_reason"])
                rec = _evaluate_row(
                    source_kind=source_kind,
                    source_file=rel_name,
                    row=row,
                    is_post_e17=is_post,
                    era_signal="progress_log_timestamp>=E17" if is_post else "pre_E17",
                )
                if rec is not None:
                    per_source_counts[source_kind]["error_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_error_rows"] += 1
                    extracted.append(rec)

            elif source_kind == "serving_calls_post_e17":
                prov = obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {}
                ts = parse_timestamp_utc(prov.get("started_at") or obj.get("timestamp"))
                # ST1 serving_calls started 2026-10-03 (strictly post-E17).
                is_post = ts is None or ts >= E17_BOUNDARY_DT
                per_source_counts[source_kind]["total_rows"] += 1
                if is_post:
                    per_source_counts[source_kind]["post_e17_rows"] += 1
                if post_e17_only and not is_post:
                    continue
                outcome = str(obj.get("outcome") or "").strip().lower()
                err_obj = obj.get("error")
                res_obj = obj.get("result") if isinstance(obj.get("result"), dict) else {}
                if outcome == "ok" and not err_obj and not res_obj.get("error_message"):
                    continue
                merged = dict(res_obj)
                explicit_bare: str | None = None
                if isinstance(err_obj, dict):
                    merged["error"] = err_obj
                    msg = str(err_obj.get("message") or "").strip()
                    if msg:
                        explicit_bare = msg
                elif isinstance(res_obj.get("error_message"), str) and res_obj["error_message"].strip():
                    explicit_bare = res_obj["error_message"].strip()
                rec = _evaluate_row(
                    source_kind=source_kind,
                    source_file=rel_name,
                    row=merged,
                    is_post_e17=is_post,
                    era_signal="serving_calls_ST1>=E17" if is_post else "pre_E17",
                    explicit_bare_text=explicit_bare,
                )
                if rec is not None:
                    per_source_counts[source_kind]["error_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_error_rows"] += 1
                    extracted.append(rec)

            elif obj.get("row_type") == "question_result" and isinstance(obj.get("result"), dict):
                ts = parse_timestamp_utc(obj.get("ended_at_s") or obj.get("scored_at_s"))
                is_post = ts is not None and ts >= E17_BOUNDARY_DT
                per_source_counts[source_kind]["total_rows"] += 1
                if is_post:
                    per_source_counts[source_kind]["post_e17_rows"] += 1
                if post_e17_only and not is_post:
                    continue
                rec = _evaluate_row(
                    source_kind=source_kind,
                    source_file=rel_name,
                    row=obj["result"],
                    is_post_e17=is_post,
                    era_signal="sidecar_timestamp>=E17" if is_post else "pre_E17",
                )
                if rec is not None:
                    per_source_counts[source_kind]["error_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_error_rows"] += 1
                    extracted.append(rec)

            elif isinstance(obj.get("question_results"), list):
                ts = parse_timestamp_utc(obj.get("timestamp") or obj.get("started_at") or obj.get("ended_at"))
                det = obj.get("details") if isinstance(obj.get("details"), dict) else {}
                pol = det.get("quality_denominator_policy")
                era_id = det.get("eval_quality_era")
                is_post = (
                    pol == E17_POLICY
                    or era_id == E17_ERA_ID
                    or (ts is not None and ts >= E17_BOUNDARY_DT)
                )
                era_sig = (
                    f"policy:{pol}"
                    if pol == E17_POLICY
                    else ("timestamp>=E17" if is_post else "pre_E17")
                )
                for qr in obj["question_results"]:
                    if not isinstance(qr, dict):
                        continue
                    per_source_counts[source_kind]["total_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_rows"] += 1
                    if post_e17_only and not is_post:
                        continue
                    rec = _evaluate_row(
                        source_kind=source_kind,
                        source_file=rel_name,
                        row=qr,
                        is_post_e17=is_post,
                        era_signal=era_sig,
                    )
                    if rec is not None:
                        per_source_counts[source_kind]["error_rows"] += 1
                        if is_post:
                            per_source_counts[source_kind]["post_e17_error_rows"] += 1
                        extracted.append(rec)

            elif isinstance(obj.get("role_results"), dict):
                ts = parse_timestamp_utc(obj.get("timestamp"))
                is_post = ts is not None and ts >= E17_BOUNDARY_DT
                for rr in obj["role_results"].values():
                    if not isinstance(rr, dict):
                        continue
                    per_source_counts[source_kind]["total_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_rows"] += 1
                    if post_e17_only and not is_post:
                        continue
                    rec = _evaluate_row(
                        source_kind=source_kind,
                        source_file=rel_name,
                        row=rr,
                        is_post_e17=is_post,
                        era_signal="seeding_timestamp>=E17" if is_post else "pre_E17",
                    )
                    if rec is not None:
                        per_source_counts[source_kind]["error_rows"] += 1
                        if is_post:
                            per_source_counts[source_kind]["post_e17_error_rows"] += 1
                        extracted.append(rec)

            elif "question_id" in obj or "qid" in obj:
                ts = parse_timestamp_utc(obj.get("timestamp") or obj.get("ended_at_s"))
                is_post = (
                    source_kind == "harness_filings_post_e17"
                    or (ts is not None and ts >= E17_BOUNDARY_DT)
                    or ("replay_scorer_v2" in str(path))
                )
                per_source_counts[source_kind]["total_rows"] += 1
                if is_post:
                    per_source_counts[source_kind]["post_e17_rows"] += 1
                if post_e17_only and not is_post:
                    continue
                rec = _evaluate_row(
                    source_kind=source_kind,
                    source_file=rel_name,
                    row=obj,
                    is_post_e17=is_post,
                    era_signal=(
                        "harness_filing_20261104>=E17"
                        if source_kind == "harness_filings_post_e17"
                        else ("replay_20261124>=E17" if "replay_scorer_v2" in str(path) else ("timestamp>=E17" if is_post else "pre_E17"))
                    ),
                )
                if rec is not None:
                    per_source_counts[source_kind]["error_rows"] += 1
                    if is_post:
                        per_source_counts[source_kind]["post_e17_error_rows"] += 1
                    extracted.append(rec)

    def _summarize_slice(rows: list[ExtractedErrorRow]) -> dict[str, Any]:
        pre_disp_counts: Counter[str] = Counter()
        post_disp_counts: Counter[str] = Counter()
        pre_residual_hist: Counter[str] = Counter()
        post_residual_hist: Counter[str] = Counter()
        reclassified_hist: Counter[str] = Counter()
        reclassified_by_reason: Counter[str] = Counter()
        bare_reclassified_hist: Counter[str] = Counter()
        post_residual_by_category: Counter[str] = Counter()
        pre_residual_by_category: Counter[str] = Counter()
        bare_pre_task_failed = 0
        bare_post_task_failed = 0
        text_bearing_rows = 0
        boolean_error_without_text_rows = 0

        for r in rows:
            if r.error_text:
                text_bearing_rows += 1
            else:
                boolean_error_without_text_rows += 1
            pre_disp_counts[r.pre_disposition] += 1
            post_disp_counts[r.post_disposition] += 1
            if r.pre_disposition == DISPOSITION_TASK_FAILED:
                pre_residual_hist[r.template] += 1
                pre_residual_by_category[r.category] += 1
            if r.post_disposition == DISPOSITION_TASK_FAILED:
                post_residual_hist[r.template] += 1
                post_residual_by_category[r.category] += 1
            if (
                r.pre_disposition == DISPOSITION_TASK_FAILED
                and r.post_disposition == DISPOSITION_INFRA_FAILED
            ):
                reclassified_hist[r.template] += 1
                reclassified_by_reason[r.post_reason or "unknown"] += 1
            if r.bare_error_text is not None:
                if r.pre_bare_disposition == DISPOSITION_TASK_FAILED:
                    bare_pre_task_failed += 1
                if r.post_bare_disposition == DISPOSITION_TASK_FAILED:
                    bare_post_task_failed += 1
                if (
                    r.pre_bare_disposition == DISPOSITION_TASK_FAILED
                    and r.post_bare_disposition == DISPOSITION_INFRA_FAILED
                ):
                    bare_reclassified_hist[normalize_error_template(r.bare_error_text)] += 1

        return {
            "error_rows": len(rows),
            "text_bearing_error_rows": text_bearing_rows,
            "boolean_error_without_text_rows": boolean_error_without_text_rows,
            "pre_nib2_83_dispositions": dict(sorted(pre_disp_counts.items())),
            "post_nib2_83_dispositions": dict(sorted(post_disp_counts.items())),
            "reclassified_task_failed_to_infra_failed": sum(reclassified_hist.values()),
            "reclassified_by_new_reason": dict(sorted(reclassified_by_reason.items())),
            "reclassified_templates": [
                {"template": t, "count": c, "category": categorize_error_template(t)}
                for t, c in reclassified_hist.most_common()
            ],
            "pre_residual_by_category": dict(sorted(pre_residual_by_category.items())),
            "post_residual_by_category": dict(sorted(post_residual_by_category.items())),
            "bare_message_resilience": {
                "pre_nib2_83_bare_task_failed": bare_pre_task_failed,
                "post_nib2_83_bare_task_failed": bare_post_task_failed,
                "bare_reclassified_to_infra_failed": sum(bare_reclassified_hist.values()),
                "bare_reclassified_templates": [
                    {"template": t, "count": c}
                    for t, c in bare_reclassified_hist.most_common()
                ],
            },
            "pre_residual_top_templates": [
                {"template": t, "count": c, "category": categorize_error_template(t)}
                for t, c in pre_residual_hist.most_common(30)
            ],
            "post_residual_top_templates": [
                {"template": t, "count": c, "category": categorize_error_template(t)}
                for t, c in post_residual_hist.most_common(30)
            ],
        }

    post_e17_rows = [r for r in extracted if r.is_post_e17]
    total_rows = sum(c["total_rows"] for c in per_source_counts.values())
    total_post_e17_rows = sum(c["post_e17_rows"] for c in per_source_counts.values())

    return {
        "schema": "epyc.nib2_83_error_histogram.v1",
        "e17_boundary": {
            "era_id": E17_ERA_ID,
            "policy": E17_POLICY,
            "cutover_utc": E17_BOUNDARY_ISO,
        },
        "files_scanned": files_scanned,
        "corpus_totals": {
            "total_rows_scanned": total_rows,
            "post_e17_rows_scanned": total_post_e17_rows,
            "total_error_rows": len(extracted),
            "post_e17_error_rows": len(post_e17_rows),
            "per_source": {k: dict(sorted(v.items())) for k, v in sorted(per_source_counts.items())},
        },
        "post_e17_slice": _summarize_slice(post_e17_rows),
        "full_corpus_slice": _summarize_slice(extracted),
        "taxonomy_delta": {
            "added_infra_failure_reasons": sorted(
                INFRA_FAILURE_REASONS - PRE_NIB2_83_INFRA_FAILURE_REASONS
            ),
            "added_infra_provenance_classes": sorted(
                INFRA_PROVENANCE_CLASSES - PRE_NIB2_83_INFRA_PROVENANCE_CLASSES
            ),
            "added_infra_error_patterns": sorted(
                set(INFRA_ERROR_PATTERNS) - set(PRE_NIB2_83_INFRA_ERROR_PATTERNS)
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orch-root",
        type=Path,
        default=_REPO_ROOT,
        help="Path to epyc-orchestrator root",
    )
    parser.add_argument(
        "--research-root",
        type=Path,
        default=Path("/workspace/repos/epyc-inference-research"),
        help="Path to epyc-inference-research root",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path("/workspace"),
        help="Path to epyc-root workspace",
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=[],
        help="Optional explicit JSONL input file(s) instead of default corpus discovery",
    )
    parser.add_argument(
        "--post-e17-only",
        action="store_true",
        help="Retain only rows at/after the E17 cutover boundary",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--output", type=Path, help="Optional file path to write JSON report")
    args = parser.parse_args(argv)

    if args.input:
        sources = [("custom_input", p) for p in args.input]
    else:
        sources = discover_default_sources(
            orch_root=args.orch_root,
            research_root=args.research_root,
            workspace_root=args.workspace_root,
        )

    report = scan_sources(sources, post_e17_only=args.post_e17_only)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json or args.output is None:
        print(json.dumps(report, indent=2))
    else:
        full = report["full_corpus_slice"]
        post = report["post_e17_slice"]
        print(
            f"Scanned {report['files_scanned']} files "
            f"({report['corpus_totals']['total_rows_scanned']} total rows, "
            f"{report['corpus_totals']['post_e17_rows_scanned']} post-E17 rows)."
        )
        print(
            f"Post-E17: {post['error_rows']} error rows, "
            f"reclassified={post['reclassified_task_failed_to_infra_failed']}, "
            f"bare_reclassified={post['bare_message_resilience']['bare_reclassified_to_infra_failed']}."
        )
        print(
            f"Full corpus: {full['error_rows']} error rows, "
            f"reclassified={full['reclassified_task_failed_to_infra_failed']}, "
            f"bare_reclassified={full['bare_message_resilience']['bare_reclassified_to_infra_failed']}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
