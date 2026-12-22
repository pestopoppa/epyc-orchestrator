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
# Fail-closed SPDX allowlist (lowercase). Anything else (NOASSERTION, NONE,
# LicenseRef-*, WITH-exceptions, unknown ids) is rejected.
SPDX_ALLOWLIST = frozenset(
    {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "cc-by-4.0"}
)
_EVIDENCE_KEYS = ("license_evidence", "license_metadata")
EVIDENCE_EXACT = "exact-release"
EVIDENCE_HEAD = "upstream-head"
_SCOPE_ALIASES = {
    "exact-release": EVIDENCE_EXACT, "exact_release": EVIDENCE_EXACT,
    "upstream-head": EVIDENCE_HEAD, "upstream_head": EVIDENCE_HEAD, "head": EVIDENCE_HEAD,
}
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


def spdx_allowlisted(expr: Any) -> bool:
    """True only if every term of the (possibly compound) SPDX expression is allowlisted."""
    text = _norm(expr)
    if not text:
        return False
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    tokens = text.replace("(", " ").replace(")", " ").split()
    if not tokens or len(tokens) % 2 == 0 or "with" in tokens:
        return False
    return all(
        tokens[i] in SPDX_ALLOWLIST for i in range(0, len(tokens), 2)
    ) and all(tokens[i] in ("and", "or") for i in range(1, len(tokens), 2))


def _check_evidence(scope: Mapping[str, Any], add: Any, required: bool) -> bool:
    """Validate artifact-bound release-scoped license evidence. Returns True if valid."""
    ev = next((scope[k] for k in _EVIDENCE_KEYS if isinstance(scope.get(k), Mapping)), None)
    if ev is None:
        return not required
    kind = _SCOPE_ALIASES.get(_norm(ev.get("evidenceScope", ev.get("evidence_scope"))))
    if kind is None:
        add("license_evidence_scope_invalid")
        return False
    if kind == EVIDENCE_HEAD:
        add("license_evidence_upstream_head_review_required")
        return False
    if not (_norm(ev.get("release")) and _norm(ev.get("artifact_digest", ev.get("artifactDigest")))):
        add("license_evidence_not_artifact_bound")
        return False
    lic = ev.get("license_spdx", ev.get("license"))
    if lic is not None and not spdx_allowlisted(lic):
        add("license_evidence_not_allowlisted")
        return False
    return True


def _row_id(row: Mapping[str, Any]) -> str | None:
    for scope in _scopes(row):
        for key in ("id", "row_id", "task_id", "qid", "trial_id"):
            value = scope.get(key)
            if value not in (None, ""):
                return str(value)
    return None


def check_training_row_admission(
    row: Mapping[str, Any], *, require_spdx: bool = True, require_release_evidence: bool = False
) -> DataAdmissionVerdict:
    reasons: list[str] = []
    scopes = _scopes(row)

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    spdx_ok = False
    spdx_bad = False
    evidence_ok = False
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
        raw = scope.get("source_license_spdx")
        if _norm(raw):
            if spdx_allowlisted(raw):
                spdx_ok = True
            else:
                spdx_bad = True
        if _check_evidence(scope, add, require_release_evidence):
            if any(isinstance(scope.get(k), Mapping) for k in _EVIDENCE_KEYS):
                evidence_ok = True
    if require_release_evidence and not evidence_ok and not any(
        r.startswith("license_evidence") for r in reasons
    ):
        add("license_evidence_missing")
    if require_spdx and (spdx_bad or not spdx_ok):
        add("missing_source_license_spdx")
        if spdx_bad:
            add("license_not_allowlisted")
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
    rows: Iterable[Mapping[str, Any]], *, require_spdx: bool = True,
    require_release_evidence: bool = False,
) -> tuple[list[dict[str, Any]], list[DataAdmissionVerdict]]:
    admitted: list[dict[str, Any]] = []
    rejected: list[DataAdmissionVerdict] = []
    for row in rows:
        verdict = check_training_row_admission(
            row, require_spdx=require_spdx, require_release_evidence=require_release_evidence
        )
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
