#!/usr/bin/env python3
"""RI-25: Deterministic zero-inference delegation record replay reader.

Reads JSONL records emitted by ``delegate()`` when
``features().ri25_delegation_record_capture`` is enabled (schema
``epyc.ri25.delegation_record.v1``), validates schema, digest, and
cross-turn caller follow-up linkage integrity, and computes per-role
RI-25 fold-candidate metrics:

- ``n_calls``
- ``truncation_rate``
- ``mean_delivered_fraction_of_4000_cap``
- ``role_context_need_rate``
- ``caller_reask_rate``
- ``reask_linkages``
- ``fold_candidate_table``

Never fabricates metrics when a role has 0 records (all rates report ``None``
and ``fold_candidate_status`` reports ``"UNKNOWN"``). Never performs inference.

Usage:
    python3 scripts/analysis/ri25_delegation_replay.py \
        --input logs/delegation_records/delegation_records.jsonl \
        [--output report.json] [--markdown] [--strict]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

INPUT_RECORD_SCHEMA = "epyc.ri25.delegation_record.v1"
REPLAY_REPORT_SCHEMA = "epyc.ri25.delegation_replay.v1"
CORE_RI25_ROLES: tuple[str, ...] = (
    "worker_math",
    "worker_general",
    "worker_summarize",
)

_REQUIRED_CALL_FIELDS: tuple[str, ...] = (
    "schema",
    "record_type",
    "record_id",
    "timestamp_utc",
    "session_id",
    "task_id",
    "turn_index",
    "call_seq_in_session",
    "caller_role",
    "target_role",
    "strategy",
    "handoff_cap_chars",
    "context_full_chars",
    "context_delivered_chars",
    "handoff_truncated",
    "input_full_chars",
    "input_delivered_chars",
    "input_full_sha256",
    "input_delivered_sha256",
    "input_text",
    "answer_text",
    "answer_chars",
    "answer_sha256",
    "outcome",
    "parent_call_id",
    "previous_call_id_for_role",
    "caller_followup_event",
)

_REQUIRED_FOLLOWUP_FIELDS: tuple[str, ...] = (
    "schema",
    "record_type",
    "record_id",
    "timestamp_utc",
    "session_id",
    "task_id",
    "turn_index",
    "caller_role",
    "parent_call_id",
    "caller_followup_event",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _role_context_signals(record: dict[str, Any]) -> list[str]:
    """Return observable structural signals that a call relied on role-isolated context."""
    signals: list[str] = []
    if bool(record.get("persona")):
        signals.append("persona_overlay")
    if bool(record.get("schema_validation")):
        signals.append("schema_contract")
    if bool(record.get("parallel")):
        signals.append("parallel_isolation")
    if bool(record.get("handoff_truncated")):
        signals.append("handoff_truncated_context")
    return signals


def _validate_record_shape(record: Any, locator: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return False, [f"{locator}: record is not a JSON object"]
    schema = record.get("schema")
    if schema != INPUT_RECORD_SCHEMA:
        errors.append(f"{locator}: unexpected schema {schema!r} (expected {INPUT_RECORD_SCHEMA!r})")
    rec_type = record.get("record_type")
    if rec_type == "delegation_call":
        missing = [k for k in _REQUIRED_CALL_FIELDS if k not in record]
        if missing:
            errors.append(f"{locator}: missing delegation_call fields: {', '.join(missing)}")
            return False, errors
        if not isinstance(record["record_id"], str) or not record["record_id"]:
            errors.append(f"{locator}: record_id must be a non-empty string")
        if not isinstance(record["target_role"], str) or not record["target_role"]:
            errors.append(f"{locator}: target_role must be a non-empty string")
        if record["strategy"] != f"delegate:{record['target_role']}":
            errors.append(
                f"{locator}: strategy {record['strategy']!r} != 'delegate:{record['target_role']}'"
            )
        if not isinstance(record["handoff_cap_chars"], int) or record["handoff_cap_chars"] <= 0:
            errors.append(f"{locator}: handoff_cap_chars must be a positive int")
        if not isinstance(record["context_full_chars"], int) or record["context_full_chars"] < 0:
            errors.append(f"{locator}: context_full_chars must be a non-negative int")
        if (
            not isinstance(record["context_delivered_chars"], int)
            or record["context_delivered_chars"] < 0
        ):
            errors.append(f"{locator}: context_delivered_chars must be a non-negative int")
        if not isinstance(record["handoff_truncated"], bool):
            errors.append(f"{locator}: handoff_truncated must be a bool")
        if not isinstance(record["call_seq_in_session"], int) or record["call_seq_in_session"] < 1:
            errors.append(f"{locator}: call_seq_in_session must be an int >= 1")
        if not isinstance(record["input_text"], str):
            errors.append(f"{locator}: input_text must be a string")
        if not isinstance(record["answer_text"], str):
            errors.append(f"{locator}: answer_text must be a string")
    elif rec_type == "caller_followup":
        missing = [k for k in _REQUIRED_FOLLOWUP_FIELDS if k not in record]
        if missing:
            errors.append(f"{locator}: missing caller_followup fields: {', '.join(missing)}")
            return False, errors
        if not isinstance(record.get("caller_followup_event"), dict):
            errors.append(f"{locator}: caller_followup_event must be a dict")
    else:
        errors.append(f"{locator}: unknown record_type {rec_type!r}")
    return not errors, errors


def load_delegation_records(
    paths: Path | str | Sequence[Path | str],
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Load JSONL delegation records from one or more paths.

    Returns ``(parsed_records, parse_errors, total_non_empty_lines)``.
    """
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    total_lines = 0

    for path in path_list:
        if not path.is_file():
            errors.append(f"{path}: file not found")
            continue
        with path.open("r", encoding="utf-8") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_lines += 1
                locator = f"{path.name}:{lineno}"
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f"{locator}: invalid JSON ({exc.msg})")
                    continue
                ok, shape_errors = _validate_record_shape(obj, locator)
                if not ok:
                    errors.extend(shape_errors)
                    continue
                records.append(obj)

    return records, errors, total_lines


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def replay_delegation_records(
    records: Iterable[dict[str, Any]],
    *,
    input_paths: Sequence[str] = (),
    parse_errors: Sequence[str] = (),
    total_lines: int | None = None,
) -> dict[str, Any]:
    """Validate and replay RI-25a delegation records into per-role fold-candidate metrics."""
    raw_list = list(records)
    invalid_line_errors = list(parse_errors)
    valid_records: list[dict[str, Any]] = []

    for idx, rec in enumerate(raw_list, start=1):
        ok, errs = _validate_record_shape(rec, f"record[{idx}]")
        if not ok:
            invalid_line_errors.extend(errs)
            continue
        valid_records.append(rec)

    call_records: list[dict[str, Any]] = []
    followup_records: list[dict[str, Any]] = []

    hash_mismatches: list[str] = []
    length_mismatches: list[str] = []
    dangling_parent_call_ids: list[str] = []
    dangling_previous_role_call_ids: list[str] = []
    dangling_followup_links: list[str] = []
    sequence_anomalies: list[str] = []

    seen_calls_by_id: dict[str, dict[str, Any]] = {}
    session_seen_ids: dict[str, set[str]] = {}
    session_last_seq: dict[str, int] = {}
    role_transitions: Counter[str] = Counter()
    all_reask_linkages: list[dict[str, Any]] = []
    reasked_call_ids_by_role: dict[str, set[str]] = {}
    reask_linkages_by_role: dict[str, list[dict[str, Any]]] = {}
    same_role_repeats_by_role: Counter[str] = Counter()
    escalations_after_by_role: Counter[str] = Counter()
    finals_after_by_role: Counter[str] = Counter()

    for rec in valid_records:
        rec_type = rec["record_type"]
        rec_id = rec["record_id"]
        sess = str(rec["session_id"])
        sess_ids = session_seen_ids.setdefault(sess, set())

        if rec_type == "delegation_call":
            call_records.append(rec)

            # Integrity: lengths, cap invariant, and digests
            if len(rec["input_text"]) != rec["input_delivered_chars"]:
                length_mismatches.append(
                    f"{rec_id}: len(input_text)={len(rec['input_text'])} != input_delivered_chars={rec['input_delivered_chars']}"
                )
            if len(rec["answer_text"]) != rec["answer_chars"]:
                length_mismatches.append(
                    f"{rec_id}: len(answer_text)={len(rec['answer_text'])} != answer_chars={rec['answer_chars']}"
                )
            expected_trunc = rec["context_full_chars"] > rec["handoff_cap_chars"]
            if rec["handoff_truncated"] != expected_trunc:
                length_mismatches.append(
                    f"{rec_id}: handoff_truncated={rec['handoff_truncated']} inconsistent with context_full_chars={rec['context_full_chars']} / cap={rec['handoff_cap_chars']}"
                )
            if rec["context_delivered_chars"] > rec["handoff_cap_chars"]:
                length_mismatches.append(
                    f"{rec_id}: context_delivered_chars={rec['context_delivered_chars']} > handoff_cap_chars={rec['handoff_cap_chars']}"
                )
            if _sha256_text(rec["input_text"]) != rec["input_delivered_sha256"]:
                hash_mismatches.append(f"{rec_id}: input_delivered_sha256 mismatch")
            if _sha256_text(rec["answer_text"]) != rec["answer_sha256"]:
                hash_mismatches.append(f"{rec_id}: answer_sha256 mismatch")

            # Integrity: per-session call_seq monotonicity
            seq = rec["call_seq_in_session"]
            prev_seq = session_last_seq.get(sess, 0)
            if seq <= prev_seq:
                sequence_anomalies.append(
                    f"{rec_id}: session {sess} call_seq_in_session={seq} <= previous {prev_seq}"
                )
            session_last_seq[sess] = max(prev_seq, seq)

            # Integrity: parent_call_id and previous_call_id_for_role
            parent_id = rec["parent_call_id"]
            if parent_id is not None:
                if parent_id not in sess_ids:
                    dangling_parent_call_ids.append(
                        f"{rec_id}: parent_call_id={parent_id} not seen earlier in session {sess}"
                    )
                else:
                    parent_rec = seen_calls_by_id[parent_id]
                    role_transitions[f"{parent_rec['target_role']} -> {rec['target_role']}"] += 1

            prev_role_id = rec["previous_call_id_for_role"]
            if prev_role_id is not None:
                if prev_role_id not in sess_ids:
                    dangling_previous_role_call_ids.append(
                        f"{rec_id}: previous_call_id_for_role={prev_role_id} not seen earlier in session {sess}"
                    )
                else:
                    prev_rec = seen_calls_by_id[prev_role_id]
                    if prev_rec["target_role"] != rec["target_role"]:
                        dangling_previous_role_call_ids.append(
                            f"{rec_id}: previous_call_id_for_role={prev_role_id} has role {prev_rec['target_role']!r} != {rec['target_role']!r}"
                        )
                    else:
                        same_role_repeats_by_role[rec["target_role"]] += 1

            # Inspect caller_followup_event linkage
            fup = rec["caller_followup_event"]
            if isinstance(fup, dict):
                linked_id = fup.get("linked_record_id")
                if not linked_id or linked_id not in sess_ids:
                    dangling_followup_links.append(
                        f"{rec_id}: caller_followup_event.linked_record_id={linked_id!r} not seen earlier in session {sess}"
                    )
                else:
                    linked_rec = seen_calls_by_id[linked_id]
                    linked_role = linked_rec["target_role"]
                    if bool(fup.get("is_reask")):
                        linkage = {
                            "prior_record_id": linked_id,
                            "followup_record_id": rec_id,
                            "followup_record_type": "delegation_call",
                            "prior_target_role": linked_role,
                            "followup_target_role": rec["target_role"],
                            "kind": str(fup.get("kind") or "reask"),
                            "session_id": sess,
                            "task_id": str(rec["task_id"]),
                            "turn_delta": fup.get("turn_delta"),
                            "reask_signals": list(fup.get("reask_signals") or []),
                            "brief_token_jaccard": fup.get("brief_token_jaccard"),
                            "references_prior_answer": bool(fup.get("references_prior_answer")),
                            "prior_outcome": linked_rec["outcome"],
                        }
                        all_reask_linkages.append(linkage)
                        reask_linkages_by_role.setdefault(linked_role, []).append(linkage)
                        reasked_call_ids_by_role.setdefault(linked_role, set()).add(linked_id)

            seen_calls_by_id[rec_id] = rec
            sess_ids.add(rec_id)

        elif rec_type == "caller_followup":
            followup_records.append(rec)
            parent_id = rec["parent_call_id"]
            if parent_id is not None and parent_id not in sess_ids:
                dangling_parent_call_ids.append(
                    f"{rec_id}: caller_followup parent_call_id={parent_id} not seen earlier in session {sess}"
                )
            fup = rec["caller_followup_event"]
            linked_id = fup.get("linked_record_id") if isinstance(fup, dict) else None
            if not linked_id or linked_id not in sess_ids:
                dangling_followup_links.append(
                    f"{rec_id}: caller_followup linked_record_id={linked_id!r} not seen earlier in session {sess}"
                )
            else:
                linked_rec = seen_calls_by_id[linked_id]
                linked_role = linked_rec["target_role"]
                kind = str(fup.get("kind") or "")
                if kind == "caller_escalated_after_delegate":
                    escalations_after_by_role[linked_role] += 1
                elif kind == "caller_final_after_delegate":
                    finals_after_by_role[linked_role] += 1
                if bool(fup.get("is_reask")):
                    linkage = {
                        "prior_record_id": linked_id,
                        "followup_record_id": rec_id,
                        "followup_record_type": "caller_followup",
                        "prior_target_role": linked_role,
                        "followup_target_role": rec.get("escalation_target"),
                        "kind": kind or "caller_followup_reask",
                        "session_id": sess,
                        "task_id": str(rec["task_id"]),
                        "turn_delta": fup.get("turn_delta"),
                        "reask_signals": list(fup.get("reask_signals") or []),
                        "brief_token_jaccard": None,
                        "references_prior_answer": bool(fup.get("references_prior_answer")),
                        "prior_outcome": linked_rec["outcome"],
                    }
                    all_reask_linkages.append(linkage)
                    reask_linkages_by_role.setdefault(linked_role, []).append(linkage)
                    reasked_call_ids_by_role.setdefault(linked_role, set()).add(linked_id)

    calls_by_role: dict[str, list[dict[str, Any]]] = {}
    for rec in call_records:
        calls_by_role.setdefault(rec["target_role"], []).append(rec)

    extra_roles = sorted(r for r in calls_by_role if r not in CORE_RI25_ROLES)
    ordered_roles = list(CORE_RI25_ROLES) + extra_roles

    per_role: dict[str, dict[str, Any]] = {}
    fold_candidate_table: list[dict[str, Any]] = []

    for role in ordered_roles:
        recs = calls_by_role.get(role, [])
        n_calls = len(recs)
        role_reask_links = reask_linkages_by_role.get(role, [])
        reasked_ids = reasked_call_ids_by_role.get(role, set())

        if n_calls == 0:
            row: dict[str, Any] = {
                "role": role,
                "is_core_ri25_role": role in CORE_RI25_ROLES,
                "n_calls": 0,
                "n_ok": 0,
                "n_error": 0,
                "n_schema_invalid": 0,
                "success_rate": None,
                "n_truncated": 0,
                "truncation_rate": None,
                "mean_delivered_fraction_of_4000_cap": None,
                "mean_context_retained_fraction": None,
                "mean_input_delivered_ratio": None,
                "mean_context_full_chars": None,
                "mean_context_delivered_chars": None,
                "mean_input_delivered_chars": None,
                "mean_answer_chars": None,
                "n_role_context_needed": 0,
                "role_context_need_rate": None,
                "role_context_signal_counts": {
                    "persona_overlay": 0,
                    "schema_contract": 0,
                    "parallel_isolation": 0,
                    "handoff_truncated_context": 0,
                },
                "n_calls_reasked": 0,
                "n_reask_events": 0,
                "caller_reask_rate": None,
                "n_same_role_repeats": 0,
                "n_caller_escalations_after": 0,
                "n_caller_finals_after": 0,
                "reask_linkages": [],
                "fold_candidate_status": "UNKNOWN",
                "fold_signal_reasons": ["zero_records_observed"],
                "counterfactual_repeat_eval_required": True,
            }
        else:
            n_ok = sum(1 for r in recs if r["outcome"] == "ok")
            n_error = sum(1 for r in recs if r["outcome"] == "error")
            n_schema_invalid = sum(1 for r in recs if r["outcome"] == "schema_invalid")
            n_truncated = sum(1 for r in recs if r["handoff_truncated"])
            cap_fracs = [
                min(1.0, r["context_delivered_chars"] / float(r["handoff_cap_chars"]))
                for r in recs
            ]
            ctx_retained = [
                r["context_delivered_chars"] / float(r["context_full_chars"])
                for r in recs
                if r["context_full_chars"] > 0
            ]
            input_ratios = [
                r["input_delivered_chars"] / float(r["input_full_chars"])
                for r in recs
                if r["input_full_chars"] > 0
            ]

            sig_counts = {
                "persona_overlay": 0,
                "schema_contract": 0,
                "parallel_isolation": 0,
                "handoff_truncated_context": 0,
            }
            n_role_ctx_needed = 0
            for r in recs:
                sigs = _role_context_signals(r)
                if sigs:
                    n_role_ctx_needed += 1
                    for s in sigs:
                        sig_counts[s] += 1

            n_calls_reasked = len(reasked_ids)
            truncation_rate = round(n_truncated / n_calls, 6)
            role_ctx_need_rate = round(n_role_ctx_needed / n_calls, 6)
            caller_reask_rate = round(n_calls_reasked / n_calls, 6)

            keep_reasons: list[str] = []
            if truncation_rate > 0.0:
                keep_reasons.append("handoff_truncation_observed")
            if role_ctx_need_rate > 0.0:
                keep_reasons.append("role_context_need_observed")
            if caller_reask_rate > 0.0:
                keep_reasons.append("caller_reask_observed")

            if keep_reasons:
                fold_status = "KEEP_SIGNAL_OBSERVED"
                fold_reasons = keep_reasons
            else:
                fold_status = "CANDIDATE_FOR_COUNTERFACTUAL_EVAL"
                fold_reasons = ["zero_truncation_reask_and_role_context_signals"]

            row = {
                "role": role,
                "is_core_ri25_role": role in CORE_RI25_ROLES,
                "n_calls": n_calls,
                "n_ok": n_ok,
                "n_error": n_error,
                "n_schema_invalid": n_schema_invalid,
                "success_rate": round(n_ok / n_calls, 6),
                "n_truncated": n_truncated,
                "truncation_rate": truncation_rate,
                "mean_delivered_fraction_of_4000_cap": _mean_or_none(cap_fracs),
                "mean_context_retained_fraction": _mean_or_none(ctx_retained),
                "mean_input_delivered_ratio": _mean_or_none(input_ratios),
                "mean_context_full_chars": _mean_or_none(
                    [float(r["context_full_chars"]) for r in recs]
                ),
                "mean_context_delivered_chars": _mean_or_none(
                    [float(r["context_delivered_chars"]) for r in recs]
                ),
                "mean_input_delivered_chars": _mean_or_none(
                    [float(r["input_delivered_chars"]) for r in recs]
                ),
                "mean_answer_chars": _mean_or_none([float(r["answer_chars"]) for r in recs]),
                "n_role_context_needed": n_role_ctx_needed,
                "role_context_need_rate": role_ctx_need_rate,
                "role_context_signal_counts": sig_counts,
                "n_calls_reasked": n_calls_reasked,
                "n_reask_events": len(role_reask_links),
                "caller_reask_rate": caller_reask_rate,
                "n_same_role_repeats": same_role_repeats_by_role.get(role, 0),
                "n_caller_escalations_after": escalations_after_by_role.get(role, 0),
                "n_caller_finals_after": finals_after_by_role.get(role, 0),
                "reask_linkages": role_reask_links,
                "fold_candidate_status": fold_status,
                "fold_signal_reasons": fold_reasons,
                "counterfactual_repeat_eval_required": True,
            }

        per_role[role] = row
        fold_candidate_table.append(row)

    # Pooled totals (honest None when 0 calls)
    n_total_calls = len(call_records)
    if n_total_calls == 0:
        totals: dict[str, Any] = {
            "n_sessions": len(session_seen_ids),
            "n_calls": 0,
            "n_followup_events": len(followup_records),
            "n_truncated": 0,
            "truncation_rate": None,
            "mean_delivered_fraction_of_4000_cap": None,
            "n_role_context_needed": 0,
            "role_context_need_rate": None,
            "n_calls_reasked": 0,
            "n_reask_events": 0,
            "caller_reask_rate": None,
        }
    else:
        total_trunc = sum(1 for r in call_records if r["handoff_truncated"])
        total_cap_fracs = [
            min(1.0, r["context_delivered_chars"] / float(r["handoff_cap_chars"]))
            for r in call_records
        ]
        total_role_ctx = sum(1 for r in call_records if _role_context_signals(r))
        all_reasked_ids: set[str] = set()
        for ids in reasked_call_ids_by_role.values():
            all_reasked_ids.update(ids)
        totals = {
            "n_sessions": len(session_seen_ids),
            "n_calls": n_total_calls,
            "n_followup_events": len(followup_records),
            "n_truncated": total_trunc,
            "truncation_rate": round(total_trunc / n_total_calls, 6),
            "mean_delivered_fraction_of_4000_cap": _mean_or_none(total_cap_fracs),
            "n_role_context_needed": total_role_ctx,
            "role_context_need_rate": round(total_role_ctx / n_total_calls, 6),
            "n_calls_reasked": len(all_reasked_ids),
            "n_reask_events": len(all_reask_linkages),
            "caller_reask_rate": round(len(all_reasked_ids) / n_total_calls, 6),
        }

    validation_ok = (
        not invalid_line_errors
        and not hash_mismatches
        and not length_mismatches
        and not dangling_parent_call_ids
        and not dangling_previous_role_call_ids
        and not dangling_followup_links
        and not sequence_anomalies
    )
    validation = {
        "valid": validation_ok,
        "total_lines": total_lines if total_lines is not None else len(raw_list),
        "delegation_call_records": len(call_records),
        "caller_followup_records": len(followup_records),
        "invalid_lines": len(invalid_line_errors),
        "invalid_line_errors": invalid_line_errors,
        "hash_mismatches": hash_mismatches,
        "length_mismatches": length_mismatches,
        "dangling_parent_call_ids": dangling_parent_call_ids,
        "dangling_previous_role_call_ids": dangling_previous_role_call_ids,
        "dangling_followup_links": dangling_followup_links,
        "sequence_anomalies": sequence_anomalies,
    }

    report: dict[str, Any] = {
        "schema": REPLAY_REPORT_SCHEMA,
        "input_schema": INPUT_RECORD_SCHEMA,
        "inputs": list(input_paths),
        "validation": validation,
        "totals": totals,
        "reask_linkages": all_reask_linkages,
        "role_transitions": dict(sorted(role_transitions.items())),
        "per_role": per_role,
        "fold_candidate_table": fold_candidate_table,
    }
    report["markdown_table"] = format_markdown_table(fold_candidate_table)
    return report


def replay_file(paths: Path | str | Sequence[Path | str]) -> dict[str, Any]:
    """Load and replay one or more JSONL delegation record files."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    records, parse_errors, total_lines = load_delegation_records(path_list)
    return replay_delegation_records(
        records,
        input_paths=[str(p) for p in path_list],
        parse_errors=parse_errors,
        total_lines=total_lines,
    )


def _fmt_rate(val: float | None) -> str:
    if val is None:
        return "UNKNOWN"
    return f"{val:.4f}"


def format_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render the RI-25 per-role fold-candidate table as GitHub-flavored Markdown."""
    lines = [
        "| Role | Calls | Truncation rate | Mean cap util (/4000) | Role context need | Caller re-ask rate | Fold screen |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['role']}` | {row['n_calls']} | "
            f"{_fmt_rate(row['truncation_rate'])} | "
            f"{_fmt_rate(row['mean_delivered_fraction_of_4000_cap'])} | "
            f"{_fmt_rate(row['role_context_need_rate'])} | "
            f"{_fmt_rate(row['caller_reask_rate'])} | "
            f"{row['fold_candidate_status']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RI-25 zero-inference replay reader for delegate() JSONL records."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Path to a delegation_records.jsonl file (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON replay report.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print the Markdown fold-candidate table to stdout instead of JSON.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero (2) if any schema, digest, or linkage validation error is found.",
    )
    args = parser.parse_args(argv)

    report = replay_file(args.input)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if args.markdown:
        print(report["markdown_table"])
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))

    if args.strict and not report["validation"]["valid"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
