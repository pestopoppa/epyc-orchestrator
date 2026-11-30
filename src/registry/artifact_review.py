"""Uploader class + review record gate for tool-bearing roles (SEC-ART-3).

Owner handoff: handoffs/active/model-artifact-integrity.md (epyc-root).

Registry fields on ``roles.<role>.model`` (pass through ``registry_compiler.compile_lean`` unchanged):

  uploader_class: first_party | allowlisted_requantizer | community
  artifact_review:                       # required when a COMMUNITY artifact is tool-bearing
    record: <path to a YAML review record, relative to the orchestrator repo root or absolute>

The review record is a YAML file with:

  reviewed_by: <who>              reviewed_on: <YYYY-MM-DD>
  provenance: <free text; for a repo that presents itself as a copy of an upstream this holds the SEC-ART-9
              LFS-oid comparison and the list of files the upstream lacks>
  base_model_diff: <path to the diff/report>   OR   none_no_base_model   (only when no base exists)
  flag_check:                     # label-vs-function check of EVERY generation-changing launch flag
    <flag-or-knob>: {label: <what it claims>, function: <what it does>, verdict: consistent}

``declared_generation_flags`` is the set the record must cover: every knob the registry declares for that role
that changes generation (chat template file/kwargs, ...). The gate (``check_uploader_review``) runs inside
``registry_validator.validate_all`` (every ``orchestrator_stack.py start``) and the stack-change pipeline's
``artifact_integrity`` step. A community role without a complete record is an ERROR; a tool-bearing role with
no ``uploader_class`` at all is an ERROR in the default strict mode (SEC-ART-1.1, 2026-10-24) and a WARNING only
when ``REGISTRY_ARTIFACT_PINS_STRICT=0``.

Which uploaders count as ``allowlisted_requantizer`` is an OPERATOR policy input; this module never infers it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

UPLOADER_CLASSES = ("first_party", "allowlisted_requantizer", "community")
NO_BASE = "none_no_base_model"
_VERDICT_OK = "consistent"
_REPO_ROOT = Path(__file__).resolve().parents[2]

# ORCH-SPECIAL-TOKEN-DEFANG-1 / SEC-ART-3: Deterministic SHA-256 / HMAC-SHA256
# sealed triage bundles with chained entry digests and non-rewriting citation checks.
TRIAGE_BUNDLE_SCHEMA = "epyc.artifact_triage_bundle.v1"
GENESIS_DIGEST = "0" * 64
ARTIFACT_REVIEW_HMAC_KEY_ENV = "EPYC_ARTIFACT_REVIEW_HMAC_KEY"
_EVIDENCE_ID_RE = re.compile(r"^ev_\d{4,}$")
_EVIDENCE_CITE_RE = re.compile(r"\bev_\d{4,}\b")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding for hashing and HMAC sealing."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_hex(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _hmac_sha256_hex(key: bytes | str, message: str) -> str:
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    return hmac.new(key_bytes, message.encode("ascii"), hashlib.sha256).hexdigest()


def _entry_core(entry: Mapping[str, Any], *, entry_id: str, prev_digest: str) -> dict[str, Any]:
    """Extract canonical fields covered by a triage-bundle entry digest."""
    return {
        "id": entry_id,
        "kind": str(entry.get("kind") or ""),
        "source": str(entry.get("source") or ""),
        "summary": str(entry.get("summary") or ""),
        "payload": entry.get("payload"),
        "prev_digest": prev_digest,
    }


def _bundle_seal_body(
    *,
    schema: str,
    artifact_id: str,
    created_on: str,
    metadata: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": schema,
        "artifact_id": artifact_id,
        "created_on": created_on,
        "metadata": dict(metadata),
        "entries": [dict(e) for e in entries],
    }


def emit_triage_bundle(
    artifact_id: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    created_on: str = "",
    metadata: Mapping[str, Any] | None = None,
    hmac_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Emit a deterministic SHA-256 (and optional HMAC-SHA256) sealed triage bundle.

    Each entry receives a sequential ``ev_NNNN`` identifier (unless an explicit valid
    ``ev_NNNN`` ID is supplied), a ``prev_digest`` chaining from ``GENESIS_DIGEST``,
    and its own canonical SHA-256 ``digest``. The top-level ``bundle_sha256`` seals
    the entire ordered entry chain + metadata, and ``hmac_sha256`` authenticates
    ``bundle_sha256`` when ``hmac_key`` is provided.
    """
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        raise ValueError("artifact_id must be a non-empty string")
    if not entries:
        raise ValueError("entries must be non-empty")

    norm_metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    sealed_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    prev_digest = GENESIS_DIGEST

    for idx, raw in enumerate(entries, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"entry {idx} must be a mapping")
        explicit_id = raw.get("id")
        entry_id = str(explicit_id) if explicit_id is not None else f"ev_{idx:04d}"
        if not _EVIDENCE_ID_RE.match(entry_id):
            raise ValueError(f"invalid evidence entry id {entry_id!r} (expected ev_NNNN)")
        if entry_id in seen_ids:
            raise ValueError(f"duplicate evidence entry id {entry_id!r}")
        seen_ids.add(entry_id)

        kind = str(raw.get("kind") or "").strip()
        if not kind:
            raise ValueError(f"entry {entry_id} missing non-empty kind")

        core = _entry_core(raw, entry_id=entry_id, prev_digest=prev_digest)
        digest = _sha256_hex(core)
        sealed_entry = {**core, "digest": digest}
        sealed_entries.append(sealed_entry)
        prev_digest = digest

    body = _bundle_seal_body(
        schema=TRIAGE_BUNDLE_SCHEMA,
        artifact_id=artifact_id.strip(),
        created_on=str(created_on or ""),
        metadata=norm_metadata,
        entries=sealed_entries,
    )
    bundle_sha256 = _sha256_hex(body)

    bundle: dict[str, Any] = {
        **body,
        "chain_head_sha256": prev_digest,
        "bundle_sha256": bundle_sha256,
        "seal_alg": "sha256",
    }
    if hmac_key is not None:
        key_bytes = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        if not key_bytes:
            raise ValueError("hmac_key must be non-empty when provided")
        bundle["seal_alg"] = "hmac-sha256"
        bundle["hmac_sha256"] = _hmac_sha256_hex(key_bytes, bundle_sha256)
    return bundle


def verify_triage_bundle(
    bundle: Mapping[str, Any],
    *,
    hmac_key: bytes | str | None = None,
    require_hmac: bool = False,
) -> list[str]:
    """Verify a sealed deterministic triage bundle without mutating it.

    Returns a list of deterministic error strings (empty list == valid).
    """
    if not isinstance(bundle, Mapping):
        return ["triage bundle must be a mapping"]

    errors: list[str] = []
    schema = bundle.get("schema")
    if schema != TRIAGE_BUNDLE_SCHEMA:
        errors.append(f"unexpected triage bundle schema {schema!r} (expected {TRIAGE_BUNDLE_SCHEMA!r})")

    artifact_id = bundle.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        errors.append("missing or invalid artifact_id")

    created_on = bundle.get("created_on", "")
    if not isinstance(created_on, str):
        errors.append("created_on must be a string")

    metadata = bundle.get("metadata", {})
    if not isinstance(metadata, Mapping):
        errors.append("metadata must be a mapping")
        metadata = {}

    entries = bundle.get("entries")
    if not isinstance(entries, list) or not entries:
        errors.append("entries must be a non-empty list")
        return errors

    seen_ids: set[str] = set()
    expected_prev = GENESIS_DIGEST
    for idx, entry in enumerate(entries, start=1):
        if not isinstance(entry, Mapping):
            errors.append(f"entry[{idx}] is not a mapping")
            continue
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not _EVIDENCE_ID_RE.match(entry_id):
            errors.append(f"entry[{idx}] has invalid id {entry_id!r}")
            entry_id = f"entry[{idx}]"
        elif entry_id in seen_ids:
            errors.append(f"duplicate evidence id {entry_id!r}")
        else:
            seen_ids.add(entry_id)

        if not str(entry.get("kind") or "").strip():
            errors.append(f"{entry_id}: missing non-empty kind")

        prev_digest = entry.get("prev_digest")
        if not isinstance(prev_digest, str) or not hmac.compare_digest(prev_digest, expected_prev):
            errors.append(
                f"{entry_id}: prev_digest chain mismatch (expected {expected_prev[:12]}...)"
            )

        recorded_digest = entry.get("digest")
        if not isinstance(recorded_digest, str) or not _HEX64_RE.match(recorded_digest):
            errors.append(f"{entry_id}: missing or malformed sha256 digest")
            expected_prev = str(recorded_digest or "")
            continue

        core = _entry_core(entry, entry_id=entry_id, prev_digest=str(prev_digest or ""))
        recomputed_digest = _sha256_hex(core)
        if not hmac.compare_digest(recorded_digest, recomputed_digest):
            errors.append(
                f"{entry_id}: digest mismatch (recorded {recorded_digest[:12]}... != computed {recomputed_digest[:12]}...)"
            )
        expected_prev = recorded_digest

    chain_head = bundle.get("chain_head_sha256")
    if not isinstance(chain_head, str) or not hmac.compare_digest(chain_head, expected_prev):
        errors.append("chain_head_sha256 does not match final entry digest")

    recorded_bundle_sha = bundle.get("bundle_sha256")
    if not isinstance(recorded_bundle_sha, str) or not _HEX64_RE.match(recorded_bundle_sha):
        errors.append("missing or malformed bundle_sha256")
    else:
        body = _bundle_seal_body(
            schema=str(schema or ""),
            artifact_id=str(artifact_id or ""),
            created_on=str(created_on or ""),
            metadata=metadata,
            entries=[e for e in entries if isinstance(e, Mapping)],
        )
        recomputed_bundle_sha = _sha256_hex(body)
        if not hmac.compare_digest(recorded_bundle_sha, recomputed_bundle_sha):
            errors.append(
                f"bundle_sha256 mismatch (recorded {recorded_bundle_sha[:12]}... != computed {recomputed_bundle_sha[:12]}...)"
            )

    seal_alg = bundle.get("seal_alg")
    recorded_hmac = bundle.get("hmac_sha256")
    if seal_alg not in ("sha256", "hmac-sha256"):
        errors.append(f"unsupported seal_alg {seal_alg!r}")

    if require_hmac and hmac_key is None:
        errors.append("require_hmac=True requires an hmac_key")
    if require_hmac and not (isinstance(recorded_hmac, str) and _HEX64_RE.match(recorded_hmac)):
        errors.append("missing or malformed hmac_sha256 (required)")
    elif seal_alg == "hmac-sha256" and not (
        isinstance(recorded_hmac, str) and _HEX64_RE.match(recorded_hmac)
    ):
        errors.append("seal_alg is hmac-sha256 but hmac_sha256 is missing or malformed")

    if hmac_key is not None:
        key_bytes = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        if not key_bytes:
            errors.append("hmac_key must be non-empty")
        elif not isinstance(recorded_hmac, str) or not _HEX64_RE.match(recorded_hmac):
            errors.append("hmac_sha256 missing or malformed for HMAC verification")
        elif isinstance(recorded_bundle_sha, str) and _HEX64_RE.match(recorded_bundle_sha):
            expected_hmac = _hmac_sha256_hex(key_bytes, recorded_bundle_sha)
            if not hmac.compare_digest(recorded_hmac, expected_hmac):
                errors.append("hmac_sha256 verification failed")

    return errors


def write_triage_bundle(path: str | Path, bundle: Mapping[str, Any]) -> Path:
    """Write a deterministic JSON triage bundle to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(bundle, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def load_triage_bundle(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON triage bundle from disk."""
    raw = Path(path).read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"triage bundle at {path} is not a mapping")
    return loaded


def _cited_evidence_ids(rec: Mapping[str, Any]) -> set[str]:
    """Extract all ``ev_NNNN`` citations from provenance and flag_check fields."""
    cited: set[str] = set()
    provenance = rec.get("provenance")
    if isinstance(provenance, str):
        cited.update(_EVIDENCE_CITE_RE.findall(provenance))
    checked = rec.get("flag_check")
    if isinstance(checked, Mapping):
        for entry in checked.values():
            if not isinstance(entry, Mapping):
                continue
            for field in ("label", "function"):
                val = entry.get(field)
                if isinstance(val, str):
                    cited.update(_EVIDENCE_CITE_RE.findall(val))
            ev_ids = entry.get("evidence_ids")
            if isinstance(ev_ids, list):
                for ev in ev_ids:
                    if isinstance(ev, str) and ev.strip():
                        cited.add(ev.strip())
    return cited


def is_tool_bearing(role_cfg: dict[str, Any]) -> bool:
    """A role that can reach tools: any allowed category, or web access, in ``tool_permissions``."""
    perms = role_cfg.get("tool_permissions")
    if not isinstance(perms, dict):
        return False
    return bool(perms.get("web_access") or perms.get("allowed_categories"))


def declared_generation_flags(registry: dict[str, Any], role: str) -> list[str]:
    """Registry-declared knobs that change generation for ``role`` (what a review must label-check)."""
    flags: list[str] = []
    for section in ((registry.get("server_mode") or {}).get(role), (registry.get("roles") or {}).get(role)):
        if not isinstance(section, dict):
            continue
        if section.get("chat_template_file"):
            flags.append("--chat-template-file")
        if isinstance(section.get("chat_template_kwargs"), dict) and section["chat_template_kwargs"]:
            flags.append("chat_template_kwargs")
        for key in ("lora", "lora_path", "control_vector", "override_kv"):
            if section.get(key):
                flags.append(key)
    return sorted(set(flags))


def _resolve(path: str, repo_root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root / p


def _record_errors(role: str, record_ref: Any, required_flags: list[str], repo_root: Path) -> list[str]:
    where = f"roles.{role}.model.artifact_review"
    if not isinstance(record_ref, dict) or not isinstance(record_ref.get("record"), str):
        return [f"{where}.record: a path to the review record is required for a community artifact"]
    path = _resolve(record_ref["record"], repo_root)
    try:
        rec = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        return [f"{where}.record {record_ref['record']}: unreadable ({exc})"]
    if not isinstance(rec, dict):
        return [f"{where}.record {record_ref['record']}: not a mapping"]
    errs: list[str] = []
    for key in ("reviewed_by", "reviewed_on", "provenance"):
        if not rec.get(key):
            errs.append(f"{where}.record: missing {key}")
    diff = rec.get("base_model_diff")
    if not diff:
        errs.append(f"{where}.record: missing base_model_diff (a path, or {NO_BASE})")
    elif diff != NO_BASE and not _resolve(str(diff), repo_root).exists():
        errs.append(f"{where}.record: base_model_diff {diff} does not exist")
    checked = rec.get("flag_check")
    if not isinstance(checked, dict):
        errs.append(f"{where}.record: missing flag_check mapping")
        checked = {}
    for flag in required_flags:
        entry = checked.get(flag)
        if not (isinstance(entry, dict) and entry.get("label") and entry.get("function")
                and entry.get("verdict") == _VERDICT_OK):
            errs.append(
                f"{where}.record: flag_check lacks a consistent label-vs-function entry for {flag}"
            )
    if "triage_pack" in rec and rec["triage_pack"] is not None:
        raw_pack = rec["triage_pack"]
        bundle: Mapping[str, Any] | None = None
        if isinstance(raw_pack, str):
            pack_path = _resolve(raw_pack, repo_root)
            try:
                bundle = load_triage_bundle(pack_path)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                errs.append(f"{where}.record.triage_pack {raw_pack}: unreadable ({exc})")
        elif isinstance(raw_pack, Mapping):
            bundle = raw_pack
        else:
            errs.append(f"{where}.record.triage_pack: must be a mapping or file path")
        if bundle is not None:
            hmac_key = os.environ.get(ARTIFACT_REVIEW_HMAC_KEY_ENV) or None
            for berr in verify_triage_bundle(bundle, hmac_key=hmac_key):
                errs.append(f"{where}.record.triage_pack: {berr}")
            known_ids = {
                str(e.get("id"))
                for e in (bundle.get("entries") or [])
                if isinstance(e, Mapping) and e.get("id")
            }
            for cited in sorted(_cited_evidence_ids(rec)):
                if cited not in known_ids:
                    errs.append(
                        f"{where}.record: cites unknown triage_pack evidence id {cited!r}"
                    )
    return errs


def check_uploader_review(
    registry: dict[str, Any], *, strict: bool = False, repo_root: Path = _REPO_ROOT
) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)`` over every lineup role with a ``.gguf`` model."""
    errors: list[str] = []
    warnings: list[str] = []
    for role, cfg in sorted((registry.get("roles") or {}).items()):
        model = cfg.get("model") if isinstance(cfg, dict) else None
        if not isinstance(model, dict):
            continue
        path = model.get("path") or model.get("full_path")
        if not (isinstance(path, str) and path.endswith(".gguf")):
            continue
        klass = model.get("uploader_class")
        if klass is not None and klass not in UPLOADER_CLASSES:
            errors.append(f"roles.{role}.model.uploader_class={klass!r} not one of {UPLOADER_CLASSES}")
            continue
        if not is_tool_bearing(cfg):
            continue
        if klass is None:
            msg = f"roles.{role} is tool-bearing but roles.{role}.model.uploader_class is unset"
            (errors if strict else warnings).append(msg)
            continue
        if klass == "community":
            errors += _record_errors(
                role, model.get("artifact_review"), declared_generation_flags(registry, role), repo_root
            )
    return errors, warnings
