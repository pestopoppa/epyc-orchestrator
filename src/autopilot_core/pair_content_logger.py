"""P17.BT-5c: log pairwise-comparison CONTENT, not just candidate ids.

Post-hoc rationales are retrofittable from ``(prompt, chosen, rejected)``; logging ids alone destroys
that option. Every pairwise comparison therefore persists one JSONL row carrying the RTG-02 schema
``(trial_id, winner_candidate_id, loser_candidate_id, winner_text, loser_text, scorer_id, era_id)``
plus SHA-256 digests of both texts (computed on the ORIGINAL text, before redaction/truncation, so
identity survives bounding), byte lengths, truncation/redaction flags and free-form metadata.

Bounds: each text is capped at ``max_text_bytes`` UTF-8 bytes (cut on a character boundary); the
metadata object is capped at ``MAX_METADATA_BYTES`` canonical-JSON bytes. Redaction replaces
secret-shaped spans (API keys, bearer tokens, private-key blocks, ``password=`` style assignments)
with ``[REDACTED]`` before truncation. Pure stdlib; appends are line-atomic (single ``write`` of one
newline-terminated row, ``O_APPEND``). No gate reads this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "p17.bt5c.pair_content.v1"
DEFAULT_MAX_TEXT_BYTES = 64 * 1024
MAX_METADATA_BYTES = 8 * 1024
MAX_ID_LEN = 256
REDACTION_TOKEN = "[REDACTED]"
TRUNCATION_MARKER = "\n[...TRUNCATED...]"

_REQUIRED_STR_FIELDS = (
    "trial_id",
    "winner_candidate_id",
    "loser_candidate_id",
    "scorer_id",
    "era_id",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL
    ),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/]{16,}=*"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|token|access[_-]?key)\b(\s*[:=]\s*)"
        r"[\"']?[^\s\"',;]{4,}[\"']?"
    ),
)


class PairContentSchemaError(ValueError):
    """A pair-content record (input or persisted row) violates the BT-5c schema."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace secret-shaped spans with ``REDACTION_TOKEN``. Returns ``(text, n_redactions)``."""
    total = 0
    for pattern in _SECRET_PATTERNS:
        text, n = pattern.subn(REDACTION_TOKEN, text)
        total += n
    return text, total


def truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    """Cap ``text`` at ``max_bytes`` UTF-8 bytes (marker included) on a character boundary."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    marker = TRUNCATION_MARKER.encode("utf-8")
    budget = max(0, max_bytes - len(marker))
    cut = raw[:budget].decode("utf-8", errors="ignore")
    out = cut + TRUNCATION_MARKER
    if len(out.encode("utf-8")) > max_bytes:  # max_bytes smaller than the marker itself
        out = raw[:max_bytes].decode("utf-8", errors="ignore")
    return out, True


def _check_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PairContentSchemaError(f"{name} must be a non-empty string")
    if len(value) > MAX_ID_LEN:
        raise PairContentSchemaError(f"{name} exceeds {MAX_ID_LEN} chars")
    if any(ch in value for ch in "\n\r\x00"):
        raise PairContentSchemaError(f"{name} contains control characters")
    return value


def _check_json_safe(value: Any, path: str = "metadata") -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PairContentSchemaError(f"{path} contains non-finite float")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_json_safe(item, f"{path}[{i}]")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise PairContentSchemaError(f"{path} has non-string key {k!r}")
            _check_json_safe(v, f"{path}.{k}")
        return
    raise PairContentSchemaError(f"{path} has non-JSON value of type {type(value).__name__}")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class PairComparison:
    """One pairwise comparison outcome with both full candidate texts."""

    trial_id: str
    winner_candidate_id: str
    loser_candidate_id: str
    winner_text: str
    loser_text: str
    scorer_id: str
    era_id: str
    prompt_text: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name in _REQUIRED_STR_FIELDS:
            _check_id(name, getattr(self, name))
        if self.winner_candidate_id == self.loser_candidate_id:
            raise PairContentSchemaError("winner_candidate_id and loser_candidate_id must differ")
        for name in ("winner_text", "loser_text"):
            if not isinstance(getattr(self, name), str):
                raise PairContentSchemaError(f"{name} must be a string")
        if self.prompt_text is not None and not isinstance(self.prompt_text, str):
            raise PairContentSchemaError("prompt_text must be a string or None")
        if not isinstance(self.metadata, Mapping):
            raise PairContentSchemaError("metadata must be a mapping")
        _check_json_safe(self.metadata)
        if len(_canonical(dict(self.metadata)).encode("utf-8")) > MAX_METADATA_BYTES:
            raise PairContentSchemaError(f"metadata exceeds {MAX_METADATA_BYTES} bytes")


def _bounded_text(text: str, *, redact: bool, max_bytes: int) -> dict[str, Any]:
    original_digest = sha256_text(text)
    n_redactions = 0
    if redact:
        text, n_redactions = redact_secrets(text)
    stored, truncated = truncate_utf8(text, max_bytes)
    return {
        "text": stored,
        "sha256": original_digest,
        "stored_sha256": sha256_text(stored),
        "redactions": n_redactions,
        "truncated": truncated,
    }


def build_row(
    comparison: PairComparison,
    *,
    redact: bool = True,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    logged_at: str | None = None,
) -> dict[str, Any]:
    """Validate ``comparison`` and build the bounded, redacted JSONL row (not yet written)."""
    if not isinstance(max_text_bytes, int) or isinstance(max_text_bytes, bool) or max_text_bytes < 1:
        raise ValueError("max_text_bytes must be a positive int")
    comparison.validate()
    w = _bounded_text(comparison.winner_text, redact=redact, max_bytes=max_text_bytes)
    lo = _bounded_text(comparison.loser_text, redact=redact, max_bytes=max_text_bytes)
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "logged_at": logged_at or datetime.now(UTC).isoformat(),
        "trial_id": comparison.trial_id,
        "winner_candidate_id": comparison.winner_candidate_id,
        "loser_candidate_id": comparison.loser_candidate_id,
        "scorer_id": comparison.scorer_id,
        "era_id": comparison.era_id,
        "winner_text": w["text"],
        "loser_text": lo["text"],
        "winner_sha256": w["sha256"],
        "loser_sha256": lo["sha256"],
        "winner_stored_sha256": w["stored_sha256"],
        "loser_stored_sha256": lo["stored_sha256"],
        "winner_original_bytes": len(comparison.winner_text.encode("utf-8")),
        "loser_original_bytes": len(comparison.loser_text.encode("utf-8")),
        "winner_truncated": w["truncated"],
        "loser_truncated": lo["truncated"],
        "redactions": w["redactions"] + lo["redactions"],
        "prompt_text": None,
        "prompt_sha256": None,
        "prompt_truncated": False,
        "metadata": dict(comparison.metadata),
    }
    if comparison.prompt_text is not None:
        p = _bounded_text(comparison.prompt_text, redact=redact, max_bytes=max_text_bytes)
        row["prompt_text"] = p["text"]
        row["prompt_sha256"] = p["sha256"]
        row["prompt_truncated"] = p["truncated"]
        row["redactions"] += p["redactions"]
    row["row_sha256"] = sha256_text(_canonical({k: v for k, v in row.items() if k != "logged_at"}))
    validate_row(row)
    return row


_ROW_TYPES: dict[str, type | tuple[type, ...]] = {
    "schema_version": str,
    "logged_at": str,
    "trial_id": str,
    "winner_candidate_id": str,
    "loser_candidate_id": str,
    "scorer_id": str,
    "era_id": str,
    "winner_text": str,
    "loser_text": str,
    "winner_sha256": str,
    "loser_sha256": str,
    "winner_stored_sha256": str,
    "loser_stored_sha256": str,
    "winner_original_bytes": int,
    "loser_original_bytes": int,
    "winner_truncated": bool,
    "loser_truncated": bool,
    "redactions": int,
    "prompt_text": (str, type(None)),
    "prompt_sha256": (str, type(None)),
    "prompt_truncated": bool,
    "metadata": dict,
    "row_sha256": str,
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def validate_row(row: Mapping[str, Any]) -> None:
    """Fail closed if a persisted row does not match the BT-5c schema (incl. integrity digests)."""
    if not isinstance(row, Mapping):
        raise PairContentSchemaError("row must be a mapping")
    missing = sorted(set(_ROW_TYPES) - set(row))
    if missing:
        raise PairContentSchemaError(f"row missing fields: {missing}")
    extra = sorted(set(row) - set(_ROW_TYPES))
    if extra:
        raise PairContentSchemaError(f"row has unknown fields: {extra}")
    for name, typ in _ROW_TYPES.items():
        value = row[name]
        if typ is int and isinstance(value, bool):
            raise PairContentSchemaError(f"{name} must be int, got bool")
        if not isinstance(value, typ):
            raise PairContentSchemaError(f"{name} has wrong type {type(value).__name__}")
    if row["schema_version"] != SCHEMA_VERSION:
        raise PairContentSchemaError(f"unsupported schema_version {row['schema_version']!r}")
    for name in _REQUIRED_STR_FIELDS:
        _check_id(name, row[name])
    if row["winner_candidate_id"] == row["loser_candidate_id"]:
        raise PairContentSchemaError("winner_candidate_id and loser_candidate_id must differ")
    digest_fields = ["winner_sha256", "loser_sha256", "winner_stored_sha256", "loser_stored_sha256"]
    digest_fields.append("row_sha256")
    if row["prompt_sha256"] is not None:
        digest_fields.append("prompt_sha256")
    for name in digest_fields:
        if not _HEX64.match(row[name]):
            raise PairContentSchemaError(f"{name} is not a lowercase sha256 hex digest")
    if (row["prompt_text"] is None) != (row["prompt_sha256"] is None):
        raise PairContentSchemaError("prompt_text and prompt_sha256 must both be set or both None")
    for side in ("winner", "loser"):
        if sha256_text(row[f"{side}_text"]) != row[f"{side}_stored_sha256"]:
            raise PairContentSchemaError(f"{side}_text does not match {side}_stored_sha256")
        if row[f"{side}_original_bytes"] < 0:
            raise PairContentSchemaError(f"{side}_original_bytes must be >= 0")
        if (
            not row[f"{side}_truncated"]
            and not row["redactions"]
            and sha256_text(row[f"{side}_text"]) != row[f"{side}_sha256"]
        ):
            raise PairContentSchemaError(f"{side}_text does not match {side}_sha256")
    if row["redactions"] < 0:
        raise PairContentSchemaError("redactions must be >= 0")
    expected = sha256_text(_canonical({k: v for k, v in row.items() if k not in ("logged_at", "row_sha256")}))
    if expected != row["row_sha256"]:
        raise PairContentSchemaError("row_sha256 mismatch (row tampered or corrupted)")


class PairContentLogger:
    """Append-only JSONL writer for BT-5c pair-content rows."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        redact: bool = True,
        max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    ) -> None:
        if not isinstance(max_text_bytes, int) or isinstance(max_text_bytes, bool) or max_text_bytes < 1:
            raise ValueError("max_text_bytes must be a positive int")
        self.path = Path(path)
        self.redact = redact
        self.max_text_bytes = max_text_bytes

    def log(self, comparison: PairComparison, *, logged_at: str | None = None) -> dict[str, Any]:
        row = build_row(
            comparison,
            redact=self.redact,
            max_text_bytes=self.max_text_bytes,
            logged_at=logged_at,
        )
        line = (_canonical(row) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        return row

    def log_pair(self, **kwargs: Any) -> dict[str, Any]:
        logged_at = kwargs.pop("logged_at", None)
        return self.log(PairComparison(**kwargs), logged_at=logged_at)


def read_rows(path: str | os.PathLike[str], *, strict: bool = True) -> Iterator[dict[str, Any]]:
    """Yield validated rows. ``strict=False`` skips malformed lines instead of raising."""
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_row(row)
            except (json.JSONDecodeError, PairContentSchemaError) as exc:
                if strict:
                    raise PairContentSchemaError(f"line {lineno}: {exc}") from exc
                continue
            yield row
