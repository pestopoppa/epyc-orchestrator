"""Fail-closed data-admission guard for RLVR / distillation training rows.

Pure stdlib. Blocks rows originating from quarantined pools (e.g. UltraTerminal
``coding_baseline``), rows flagged ``quarantine_only`` / ``training_admissible=false``,
and external-dataset rows lacking an explicit ``source_license_spdx``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

BLOCKED_POOLS = frozenset({"coding_baseline"})
BLOCKED_USAGES = frozenset({"quarantine_only"})
PERMITTED_INFERENCE_ADAPTER_LICENSES = frozenset(
    {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}
)

_NESTED_KEYS = ("metadata", "dataset_metadata", "provenance")
_POOL_KEYS = ("pool", "config", "subset", "source_pool", "dataset_pool")
_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}
_SPDX_INVALID = {"unknown", "none", "n/a", "unspecified"}
_PROVENANCE_KEYS = (
    "pool",
    "source_pool",
    "dataset_pool",
    "usage",
    "quarantine_only",
    "training_admissible",
    "source_license_spdx",
    "dataset_source",
    "dataset_name",
)
_PROVENANCE_MARKERS = ("ultraterminal", "coding_baseline", "tasksmith")
_TRAINING_MODES = {"training", "train", "distillation", "distill", "rlvr", "finetune", "fine_tune"}


@dataclass(frozen=True)
class DataAdmissionVerdict:
    admitted: bool
    reasons: tuple[str, ...]
    row_id: str | None = None


class DataAdmissionError(ValueError):
    """Raised when one or more training rows fail data admission."""


def _scopes(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    scopes: list[Mapping[str, Any]] = [row]
    for key in _NESTED_KEYS:
        nested = row.get(key)
        if isinstance(nested, Mapping):
            scopes.append(nested)
    return scopes


def _norm(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _row_id(row: Mapping[str, Any]) -> str | None:
    for scope in _scopes(row):
        for key in ("id", "row_id", "task_id", "qid", "trial_id"):
            value = scope.get(key)
            if value not in (None, ""):
                return str(value)
    return None


def check_training_row_admission(
    row: Mapping[str, Any], *, require_spdx: bool = True
) -> DataAdmissionVerdict:
    reasons: list[str] = []
    scopes = _scopes(row)

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    spdx_ok = False
    for scope in scopes:
        for key in _POOL_KEYS:
            if _norm(scope.get(key)) in BLOCKED_POOLS:
                add("blocked_pool:coding_baseline")
        if _norm(scope.get("usage")) in BLOCKED_USAGES:
            add("quarantine_only")
        if _norm(scope.get("quarantine_only")) in _TRUE:
            add("quarantine_only")
        if _norm(scope.get("training_admissible")) in _FALSE:
            add("training_admissible_false")
        spdx = _norm(scope.get("source_license_spdx"))
        if spdx and spdx not in _SPDX_INVALID:
            spdx_ok = True
    if require_spdx and not spdx_ok:
        add("missing_source_license_spdx")
    return DataAdmissionVerdict(admitted=not reasons, reasons=tuple(reasons), row_id=_row_id(row))


def has_external_dataset_provenance(row: Mapping[str, Any]) -> bool:
    for scope in _scopes(row):
        if any(key in scope for key in _PROVENANCE_KEYS):
            return True
        for key in ("source", "task_id", "dataset_source"):
            text = _norm(scope.get(key))
            if text and any(marker in text for marker in _PROVENANCE_MARKERS):
                return True
    return False


def filter_admissible_training_rows(
    rows: Iterable[Mapping[str, Any]], *, require_spdx: bool = True
) -> tuple[list[dict[str, Any]], list[DataAdmissionVerdict]]:
    admitted: list[dict[str, Any]] = []
    rejected: list[DataAdmissionVerdict] = []
    for row in rows:
        verdict = check_training_row_admission(row, require_spdx=require_spdx)
        if verdict.admitted:
            admitted.append(dict(row))
        else:
            rejected.append(verdict)
    return admitted, rejected


def require_admissible_training_rows(
    rows: Iterable[Mapping[str, Any]], *, require_spdx_always: bool = False
) -> list[dict[str, Any]]:
    admitted: list[dict[str, Any]] = []
    failures: list[str] = []
    for index, row in enumerate(rows):
        spdx = require_spdx_always or has_external_dataset_provenance(row)
        verdict = check_training_row_admission(row, require_spdx=spdx)
        if verdict.admitted:
            admitted.append(dict(row))
        else:
            failures.append(f"[{index}] {','.join(verdict.reasons)}")
    if failures:
        raise DataAdmissionError(
            f"{len(failures)} training row(s) rejected: " + "; ".join(failures)
        )
    return admitted


def check_inference_adapter_admission(adapter_meta: Mapping[str, Any]) -> DataAdmissionVerdict:
    reasons: list[str] = []
    mode = _norm(adapter_meta.get("mode")) or "inference_only"
    if mode != "inference_only":
        reasons.append(
            "training_use_blocked" if mode in _TRAINING_MODES else f"unsupported_mode:{mode}"
        )
    license_id = _norm(adapter_meta.get("license_spdx"))
    if license_id not in PERMITTED_INFERENCE_ADAPTER_LICENSES:
        reasons.append("license_not_permitted")
    row_id = adapter_meta.get("name") or adapter_meta.get("id")
    return DataAdmissionVerdict(
        admitted=not reasons,
        reasons=tuple(reasons),
        row_id=str(row_id) if row_id else None,
    )
