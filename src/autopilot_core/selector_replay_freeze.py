"""AP-DGM-PROV: freeze the shared EPYC selector-replay package (offline, fail-closed).

Snapshots AutoPilot journal bytes plus any supplied candidate-graph / cached-proposal /
outcome artifacts into a write-once package directory, derives the decision table and
task order from the journal ``lineage`` captures (``selection_menu`` /
``planner_proposal_menu``), and seals a deterministic manifest and a ``VB-DGM-1``
receipt with SHA-256 digests over every byte. ``verify_package`` recomputes everything
and reports any tamper, missing or unlisted file.

Nothing here selects, scores, generates candidates, fetches an external benchmark or
infers missing provenance: a menu, decoding identity or holdout that the source bytes do
not record is listed under ``missing_fields`` and the package is ``not_evaluable``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PACKAGE_SCHEMA = "epyc.autopilot.selector_replay_package.v1"
RECEIPT_SCHEMA = "VB-DGM-1"
MANIFEST_NAME = "manifest.json"
RECEIPT_NAME = "receipt.vb-dgm-1.json"
TASK_ORDER_NAME = "task-order.json"
DECISIONS_NAME = "decisions.jsonl"
ARTIFACT_DIR = "artifacts"

REQUIRED_IDENTITIES = (
    "policy_revision",
    "scorer_revision",
    "selector_id",
    "archive_id",
    "endpoint_id",
    "model_id",
    "decoding_id",
)
BUDGET_KEYS = ("evaluator_calls", "proposer_tokens", "proposer_cost", "wall_seconds")
TIE_BREAK_KEYS = ("archive", "endpoint")
UNRESOLVED_VALUES = frozenset({"", "unresolved", "unknown", "none", "null"})
EVALUABLE = "evaluable"
NOT_EVALUABLE = "not_evaluable"

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


class SelectorReplayFreezeError(ValueError):
    """The supplied inputs cannot be frozen into a provenance-complete package."""


class ProvenanceMismatchError(SelectorReplayFreezeError):
    """A frozen package no longer matches its sealed digests."""


def canonical_json_bytes(value: Any) -> bytes:
    """Deterministic JSON bytes (sorted keys, compact, NaN/inf refused)."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise SelectorReplayFreezeError(f"value is not canonical JSON: {exc}") from exc


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_utc(value: Any, context: str) -> datetime:
    """Parse an ISO-8601 timestamp that carries an explicit UTC offset."""
    if not isinstance(value, str) or not value.strip():
        raise SelectorReplayFreezeError(f"{context} requires a UTC timestamp")
    try:
        stamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise SelectorReplayFreezeError(f"{context} requires a UTC timestamp") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timezone.utc.utcoffset(stamp):
        raise SelectorReplayFreezeError(f"{context} requires a UTC timestamp")
    return stamp


def _is_unresolved(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in UNRESOLVED_VALUES)


def _check_name(name: str, context: str) -> str:
    if not isinstance(name, str) or not _SAFE_NAME.match(name) or ".." in name:
        raise SelectorReplayFreezeError(f"unsafe {context} name: {name!r}")
    return name


@dataclass(frozen=True)
class HoldoutSpec:
    """Predeclared time/task holdout. Never inferred from the data."""

    holdout_id: str
    declared_at: str
    split_from: str | None = None
    task_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        if _is_unresolved(self.holdout_id):
            raise SelectorReplayFreezeError("holdout.holdout_id is required")
        parse_utc(self.declared_at, "holdout.declared_at")
        if self.split_from is not None:
            parse_utc(self.split_from, "holdout.split_from")
        if self.split_from is None and not self.task_ids:
            raise SelectorReplayFreezeError("holdout needs split_from or task_ids")

    def as_dict(self) -> dict[str, Any]:
        return {
            "holdout_id": self.holdout_id,
            "declared_at": self.declared_at,
            "split_from": self.split_from,
            "task_ids": sorted(set(self.task_ids)),
        }


@dataclass(frozen=True)
class FreezeInputs:
    """Everything the package snapshots. Paths are read once, bytes are copied verbatim."""

    journals: Mapping[str, Path]
    identities: Mapping[str, Any]
    budgets: Mapping[str, Any]
    incumbent_policy: str
    tie_breaks: Mapping[str, str]
    holdout: HoldoutSpec | None = None
    extra_artifacts: Mapping[str, Path] = field(default_factory=dict)


def parse_journal_bytes(raw: bytes, name: str = "journal") -> list[dict[str, Any]]:
    """Strict JSONL parse; blank lines are skipped, any corrupt line refuses the freeze."""
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise SelectorReplayFreezeError(f"{name}:{lineno} corrupt JSON line") from exc
        if not isinstance(row, dict):
            raise SelectorReplayFreezeError(f"{name}:{lineno} is not a JSON object")
        rows.append(row)
    return rows


def _trial_id(row: Mapping[str, Any]) -> int | None:
    value = row.get("trial_id")
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _candidate_ids(menu: Mapping[str, Any]) -> list[int] | None:
    raw = menu.get("eligible_candidates")
    if not isinstance(raw, list):
        return None
    out: list[int] = []
    for item in raw:
        cid = _trial_id(item) if isinstance(item, Mapping) else None
        if cid is None:
            return None
        out.append(cid)
    return out


def extract_decisions(
    rows: Sequence[Mapping[str, Any]], *, source: str = "journal"
) -> list[dict[str, Any]]:
    """One decision record per journal row that carries a ``lineage`` capture.

    The eligible menu is taken verbatim from ``lineage.selection_menu``; it is never
    reconstructed. Rows without lineage are not decisions. Records are not yet ordered.
    """
    decisions: list[dict[str, Any]] = []
    for row in rows:
        lineage = row.get("lineage")
        if not isinstance(lineage, Mapping) or not lineage:
            continue
        tid = _trial_id(row)
        if tid is None:
            raise SelectorReplayFreezeError(f"{source}: lineage row without a valid trial_id")
        timestamp = row.get("timestamp")
        parse_utc(timestamp, f"{source}: trial {tid} timestamp")
        menu = lineage.get("selection_menu")
        menu = menu if isinstance(menu, Mapping) else {}
        proposals = lineage.get("planner_proposal_menu")
        holdout = menu.get("holdout") if isinstance(menu.get("holdout"), Mapping) else {}
        candidates = _candidate_ids(menu) if menu else None
        parent = lineage.get("parent_trial_id")
        parent_id = None if parent is None else _trial_id({"trial_id": parent})
        missing: list[str] = []
        if candidates is None:
            missing.append("eligible_candidates")
        for key in ("selector_revision", "eligibility_tie_break", "decoding_id"):
            if _is_unresolved(menu.get(key)):
                missing.append(key)
        if not holdout.get("declared"):
            missing.append("holdout")
        if parent_id is not None and candidates is not None and parent_id not in candidates:
            missing.append("parent_not_in_menu")
        decisions.append({
            "decision_id": f"trial-{tid}",
            "trial_id": tid,
            "timestamp": timestamp,
            "task_id": str(lineage.get("species") or row.get("species") or ""),
            "parent_trial_id": parent_id,
            "selector_rule": lineage.get("rule"),
            "menu_kind": menu.get("menu_kind"),
            "eligible_candidates": candidates,
            "selector_revision": menu.get("selector_revision"),
            "eligibility_tie_break": menu.get("eligibility_tie_break"),
            "decoding_id": menu.get("decoding_id"),
            "holdout_id": holdout.get("holdout_id"),
            "planner_proposal_menu_sha256": (
                sha256_hex(canonical_json_bytes(proposals))
                if isinstance(proposals, Mapping) else None
            ),
            "missing_fields": missing,
            "source": source,
        })
    return decisions


def _merge_decisions(groups: Sequence[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Dedupe identical repeats across shards; conflicting repeats refuse the freeze."""
    by_id: dict[int, dict[str, Any]] = {}
    for group in groups:
        for record in group:
            tid = record["trial_id"]
            key = {k: v for k, v in record.items() if k != "source"}
            prior = by_id.get(tid)
            if prior is None:
                by_id[tid] = record
            elif {k: v for k, v in prior.items() if k != "source"} != key:
                raise SelectorReplayFreezeError(f"conflicting lineage rows for trial {tid}")
    return sorted(
        by_id.values(),
        key=lambda d: (parse_utc(d["timestamp"], "timestamp"), d["trial_id"]),
    )


def _assign_splits(decisions: list[dict[str, Any]], holdout: HoldoutSpec | None) -> None:
    cutoff = parse_utc(holdout.split_from, "split_from") if holdout and holdout.split_from else None
    tasks = set(holdout.task_ids) if holdout else set()
    for d in decisions:
        if holdout is None:
            d["split"] = "unassigned"
            continue
        in_time = cutoff is not None and parse_utc(d["timestamp"], "timestamp") >= cutoff
        d["split"] = "holdout" if in_time or d["task_id"] in tasks else "train"


def audit_missing_fields(
    inputs: FreezeInputs, decisions: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Package-level provenance gaps. Empty means the package is replay-evaluable."""
    missing: list[str] = []
    for key in REQUIRED_IDENTITIES:
        if _is_unresolved(inputs.identities.get(key)):
            missing.append(f"identity.{key}")
    for key in BUDGET_KEYS:
        if key not in inputs.budgets:
            missing.append(f"budget.{key}")
    for key in TIE_BREAK_KEYS:
        if _is_unresolved(inputs.tie_breaks.get(key)):
            missing.append(f"tie_break.{key}")
    if _is_unresolved(inputs.incumbent_policy):
        missing.append("incumbent_policy")
    if not decisions:
        missing.append("decisions.none_recorded")
    holdout = inputs.holdout
    if holdout is None:
        missing.append("holdout.undeclared")
    elif decisions:
        first = parse_utc(decisions[0]["timestamp"], "timestamp")
        if parse_utc(holdout.declared_at, "holdout.declared_at") > first:
            missing.append("holdout.declared_after_first_decision")
        if not any(d.get("split") == "holdout" for d in decisions):
            missing.append("holdout.empty")
        if not any(d.get("split") == "train" for d in decisions):
            missing.append("holdout.no_train_decisions")
        if any(d.get("holdout_id") not in (None, holdout.holdout_id) for d in decisions):
            missing.append("holdout.row_id_mismatch")
    decoding = inputs.identities.get("decoding_id")
    if decoding is not None and any(
        d.get("decoding_id") not in (None, decoding) for d in decisions
    ):
        missing.append("identity.decoding_id_row_mismatch")
    per_field: dict[str, int] = {}
    for d in decisions:
        for name in d.get("missing_fields", ()):
            per_field[name] = per_field.get(name, 0) + 1
    missing.extend(f"decision.{name}[{count}]" for name, count in sorted(per_field.items()))
    return sorted(set(missing))


def _validate_inputs(inputs: FreezeInputs) -> None:
    if not inputs.journals:
        raise SelectorReplayFreezeError("at least one journal is required")
    names = [_check_name(n, "journal") for n in inputs.journals]
    names += [_check_name(n, "artifact") for n in inputs.extra_artifacts]
    if len(set(names)) != len(names):
        raise SelectorReplayFreezeError("journal and artifact names must be unique")
    for key, value in inputs.budgets.items():
        if key not in BUDGET_KEYS:
            raise SelectorReplayFreezeError(f"unknown budget key: {key}")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise SelectorReplayFreezeError(f"budget.{key} must be finite and >= 0")
    canonical_json_bytes(dict(inputs.identities))
    canonical_json_bytes(dict(inputs.tie_breaks))
    if inputs.holdout is not None:
        inputs.holdout.validate()


def _read(path: Path, context: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise SelectorReplayFreezeError(f"unreadable {context}: {path}") from exc


def build_package(inputs: FreezeInputs) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Pure build: return ``(manifest, {relative_path: bytes})`` for every package file."""
    _validate_inputs(inputs)
    files: dict[str, bytes] = {}
    artifacts: dict[str, dict[str, Any]] = {}
    groups: list[list[dict[str, Any]]] = []
    journal_rows = 0
    for name in sorted(inputs.journals):
        raw = _read(inputs.journals[name], f"journal {name}")
        rows = parse_journal_bytes(raw, name)
        journal_rows += len(rows)
        groups.append(extract_decisions(rows, source=name))
        rel = f"{ARTIFACT_DIR}/journal-{name}.jsonl"
        files[rel] = raw
        artifacts[rel] = {"role": "journal", "name": name, "bytes": len(raw),
                          "sha256": sha256_hex(raw), "rows": len(rows)}
    for name in sorted(inputs.extra_artifacts):
        src = Path(inputs.extra_artifacts[name])
        raw = _read(src, f"artifact {name}")
        rel = f"{ARTIFACT_DIR}/extra-{name}{src.suffix}"
        files[rel] = raw
        artifacts[rel] = {"role": "extra", "name": name, "bytes": len(raw),
                          "sha256": sha256_hex(raw)}
    decisions = _merge_decisions(groups)
    _assign_splits(decisions, inputs.holdout)
    order = [{k: d[k] for k in ("decision_id", "timestamp", "task_id", "split")}
             for d in decisions]
    order_bytes = canonical_json_bytes(order) + b"\n"
    decision_bytes = b"".join(canonical_json_bytes(d) + b"\n" for d in decisions)
    files[TASK_ORDER_NAME] = order_bytes
    files[DECISIONS_NAME] = decision_bytes
    missing = audit_missing_fields(inputs, decisions)
    manifest: dict[str, Any] = {
        "schema": PACKAGE_SCHEMA,
        "box": "AP-DGM-PROV",
        "observe_only": True,
        "external_benchmark_fetched": False,
        "artifacts": artifacts,
        "task_order_sha256": sha256_hex(order_bytes),
        "decisions_sha256": sha256_hex(decision_bytes),
        "decision_count": len(decisions),
        "holdout_decision_ids": [d["decision_id"] for d in decisions if d["split"] == "holdout"],
        "journal_rows": journal_rows,
        "identities": {k: inputs.identities[k] for k in sorted(inputs.identities)},
        "budgets": {k: inputs.budgets[k] for k in sorted(inputs.budgets)},
        "incumbent_policy": inputs.incumbent_policy,
        "tie_breaks": {k: inputs.tie_breaks[k] for k in sorted(inputs.tie_breaks)},
        "holdout": inputs.holdout.as_dict() if inputs.holdout else None,
        "missing_fields": missing,
        "disposition": NOT_EVALUABLE if missing else EVALUABLE,
    }
    manifest["manifest_sha256"] = sha256_hex(canonical_json_bytes(manifest))
    manifest_bytes = canonical_json_bytes(manifest) + b"\n"
    files[MANIFEST_NAME] = manifest_bytes
    files[RECEIPT_NAME] = canonical_json_bytes(build_receipt(manifest, manifest_bytes)) + b"\n"
    return manifest, files


def build_receipt(manifest: Mapping[str, Any], manifest_bytes: bytes) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "package_schema": manifest["schema"],
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_file_sha256": sha256_hex(manifest_bytes),
        "artifact_digests": sorted(
            [rel, meta["sha256"]] for rel, meta in manifest["artifacts"].items()
        ),
        "task_order_sha256": manifest["task_order_sha256"],
        "decisions_sha256": manifest["decisions_sha256"],
        "disposition": manifest["disposition"],
        "missing_fields": list(manifest["missing_fields"]),
    }
    receipt["receipt_sha256"] = sha256_hex(canonical_json_bytes(receipt))
    return receipt


def _write_once(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise SelectorReplayFreezeError(f"immutable package file would change: {path}")
        return
    with path.open("xb") as stream:
        stream.write(raw)


def freeze_package(inputs: FreezeInputs, out_dir: Path) -> dict[str, Any]:
    """Write the package write-once (idempotent for identical inputs) and return the manifest."""
    manifest, files = build_package(inputs)
    out = Path(out_dir)
    # Refuse before writing anything if any existing file would change.
    for rel, raw in files.items():
        target = out / rel
        if target.exists() and target.read_bytes() != raw:
            raise SelectorReplayFreezeError(f"immutable package file would change: {target}")
    for rel in sorted(files, key=lambda r: (r in (MANIFEST_NAME, RECEIPT_NAME), r)):
        _write_once(out / rel, files[rel])
    return manifest


def _load_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        errors.append(f"unreadable: {path.name}")
        return None
    if not isinstance(value, dict):
        errors.append(f"not an object: {path.name}")
        return None
    return value


def verify_package(package_dir: Path, *, strict: bool = False) -> dict[str, Any]:
    """Recompute every digest in a frozen package; ``strict`` raises on any mismatch."""
    root = Path(package_dir)
    errors: list[str] = []
    manifest = _load_json(root / MANIFEST_NAME, errors)
    receipt = _load_json(root / RECEIPT_NAME, errors)
    if manifest is not None:
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        try:
            body_digest = sha256_hex(canonical_json_bytes(body))
        except SelectorReplayFreezeError:
            body_digest = ""
        if manifest.get("schema") != PACKAGE_SCHEMA:
            errors.append("manifest schema mismatch")
        if body_digest != manifest.get("manifest_sha256"):
            errors.append("manifest self-digest mismatch")
        listed = {MANIFEST_NAME, RECEIPT_NAME, TASK_ORDER_NAME, DECISIONS_NAME}
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            errors.append("manifest artifacts missing")
            artifacts = {}
        for rel, meta in sorted(artifacts.items()):
            listed.add(rel)
            path = root / rel
            if ".." in Path(rel).parts or not path.is_file():
                errors.append(f"missing artifact: {rel}")
                continue
            raw = path.read_bytes()
            if not isinstance(meta, dict) or sha256_hex(raw) != meta.get("sha256"):
                errors.append(f"artifact digest mismatch: {rel}")
            elif len(raw) != meta.get("bytes"):
                errors.append(f"artifact size mismatch: {rel}")
        for rel, key in ((TASK_ORDER_NAME, "task_order_sha256"),
                         (DECISIONS_NAME, "decisions_sha256")):
            path = root / rel
            if not path.is_file():
                errors.append(f"missing: {rel}")
            elif sha256_hex(path.read_bytes()) != manifest.get(key):
                errors.append(f"digest mismatch: {rel}")
        present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        errors.extend(f"unlisted file: {rel}" for rel in sorted(present - listed))
        if receipt is not None and (root / MANIFEST_NAME).is_file():
            try:
                expected = build_receipt(manifest, (root / MANIFEST_NAME).read_bytes())
            except (KeyError, TypeError, AttributeError, SelectorReplayFreezeError):
                expected = None
            if expected != receipt:
                errors.append("VB-DGM-1 receipt mismatch")
    result = {
        "ok": not errors,
        "errors": errors,
        "manifest_sha256": manifest.get("manifest_sha256") if manifest else None,
        "disposition": manifest.get("disposition") if manifest else None,
    }
    if strict and errors:
        raise ProvenanceMismatchError("; ".join(errors))
    return result
