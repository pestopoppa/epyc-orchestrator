#!/usr/bin/env python3
"""RTG-RETRAIN-1: Manifest-validated, reproducible routing classifier builder.

Modes:
    --validate-manifest  Validate manifest against orchestration/model_descriptors.yaml.
    --dry-run            Validate manifest, compute input SHA-256 provenance, and print plan.
    --train              Train deterministic model-keyed .npz weights + provenance sidecar.

Safety invariants:
    - Label set must be strictly physical ``model_id`` values from ``model_descriptors.yaml``.
      Any retired role or role-keyed label fails closed.
    - Embedder is pinned to ``embeddinggemma2@256`` (``embedding_dim=256``, ``input_dim=263``).
    - Overwriting live weights requires ``--apply``, a ratified ``era_window``, and exact
      input SHA-256 matches against the manifest.
    - Default-OFF ``semantic_classifiers`` / ``routing_classifier`` runtime flags are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("rebuild_routing_classifiers")

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "orchestration" / "routing_classifier_manifest.yaml"
DEFAULT_DESCRIPTORS_PATH = PROJECT_ROOT / "orchestration" / "model_descriptors.yaml"
DEFAULT_LIVE_WEIGHTS_PATH = (
    PROJECT_ROOT / "orchestration" / "repl_memory" / "routing_classifier_weights.npz"
)
PROVENANCE_SIDECAR_SCHEMA = "epyc.routing_classifier_provenance.v1"
EXPECTED_MANIFEST_SCHEMA = "epyc.routing_classifier_manifest.v1"
EXPECTED_EMBEDDER_ID = "embeddinggemma2@256"
EXPECTED_EMBEDDING_DIM = 256
EXPECTED_ENGINEERED_FEATURES_DIM = 7
EXPECTED_INPUT_DIM = EXPECTED_EMBEDDING_DIM + EXPECTED_ENGINEERED_FEATURES_DIM


@dataclass
class ValidationReport:
    """Result of validating a routing classifier manifest against model descriptors."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    valid_model_ids: tuple[str, ...] = ()
    forbidden_role_labels: tuple[str, ...] = ()
    label_map: dict[int, str] = field(default_factory=dict)
    apply_ready: bool = False
    apply_blockers: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _git_head_sha(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except Exception:
        pass
    return None


def _resolve_repo_path(raw_path: str | Path, repo_root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (repo_root / p)


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML file and ensure its top level is a mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"YAML file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return dict(raw)


def collect_descriptor_identities(
    descriptors: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    """Extract valid physical model IDs and bound role names from model_descriptors.yaml."""
    models = descriptors.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("model_descriptors.yaml missing non-empty 'models' list")

    model_ids: set[str] = set()
    role_names: set[str] = set()
    for entry in models:
        if not isinstance(entry, Mapping):
            continue
        mid = str(entry.get("model_id") or "").strip()
        if mid:
            model_ids.add(mid)
        rb = entry.get("role_bindings")
        if isinstance(rb, Mapping):
            for key in ("roles", "server_roles", "runtime_aliases"):
                vals = rb.get(key)
                if isinstance(vals, list):
                    for r in vals:
                        rs = str(r or "").strip()
                        if rs:
                            role_names.add(rs)
    return model_ids, role_names


def collect_forbidden_role_labels(descriptor_roles: set[str]) -> set[str]:
    """Collect known role names (retired + live) that must never appear in model-keyed labels."""
    forbidden: set[str] = set(descriptor_roles)
    try:
        from src.roles import Role

        for member in Role:
            forbidden.add(str(member.value))
    except Exception:
        pass
    try:
        from scripts.validate.stack_change_guard import retired_live_roles

        forbidden.update(retired_live_roles())
    except Exception:
        pass
    return forbidden


def _parse_label_map(raw_label_map: Any) -> tuple[dict[int, str], list[str]]:
    errors: list[str] = []
    if not isinstance(raw_label_map, Mapping) or not raw_label_map:
        return {}, ["label_map must be a non-empty mapping of integer class index -> model_id"]

    parsed: dict[int, str] = {}
    for raw_k, raw_v in raw_label_map.items():
        try:
            idx = int(raw_k)
        except (TypeError, ValueError):
            errors.append(f"label_map key {raw_k!r} is not an integer")
            continue
        if idx in parsed:
            errors.append(f"duplicate label_map index {idx}")
            continue
        label = str(raw_v or "").strip()
        if not label:
            errors.append(f"label_map[{idx}] is empty")
            continue
        parsed[idx] = label

    if parsed:
        expected_keys = list(range(len(parsed)))
        if sorted(parsed.keys()) != expected_keys:
            errors.append(
                f"label_map keys must be contiguous 0..{len(parsed) - 1}, got {sorted(parsed.keys())}"
            )
    if len(set(parsed.values())) != len(parsed):
        errors.append("label_map contains duplicate model_id values")
    return parsed, errors


def compute_input_provenance(
    manifest: Mapping[str, Any],
    *,
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, dict[str, Any]]:
    """Compute SHA-256 provenance for every input entry declared in the manifest."""
    inputs = manifest.get("inputs")
    if not isinstance(inputs, Mapping):
        return {}
    provenance: dict[str, dict[str, Any]] = {}
    for name, spec in inputs.items():
        if not isinstance(spec, Mapping):
            continue
        raw_path = spec.get("path")
        expected_sha = spec.get("sha256")
        required = bool(spec.get("required", True))
        if not raw_path:
            provenance[str(name)] = {
                "path": None,
                "exists": False,
                "expected_sha256": expected_sha,
                "actual_sha256": None,
                "matches_expected": False,
                "required": required,
            }
            continue
        resolved = _resolve_repo_path(str(raw_path), repo_root)
        exists = resolved.is_file()
        actual_sha = sha256_file(resolved) if exists else None
        matches = (
            expected_sha is not None
            and actual_sha is not None
            and str(expected_sha).strip().lower() == actual_sha.lower()
        )
        provenance[str(name)] = {
            "path": str(raw_path),
            "resolved_path": str(resolved),
            "exists": exists,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "matches_expected": matches,
            "required": required,
        }
    return provenance


def validate_manifest(
    manifest: Mapping[str, Any],
    descriptors: Mapping[str, Any],
    *,
    repo_root: Path = PROJECT_ROOT,
    descriptors_path: Path | None = None,
) -> ValidationReport:
    """Validate manifest schema, embedder pin, physical model labels, and apply readiness."""
    errors: list[str] = []
    warnings: list[str] = []
    apply_blockers: list[str] = []

    if manifest.get("schema") != EXPECTED_MANIFEST_SCHEMA:
        errors.append(
            f"manifest schema must be {EXPECTED_MANIFEST_SCHEMA!r}, got {manifest.get('schema')!r}"
        )
    if manifest.get("label_keying") != "descriptor_v3_model_id":
        errors.append(
            "label_keying must be 'descriptor_v3_model_id' (role-keyed classifiers are retired)"
        )

    valid_model_ids, descriptor_roles = collect_descriptor_identities(descriptors)
    forbidden_roles = collect_forbidden_role_labels(descriptor_roles) - valid_model_ids

    # Check descriptor source SHA-256 if path exists
    desc_src = manifest.get("descriptors_source")
    if isinstance(desc_src, Mapping) and desc_src.get("sha256") and descriptors_path is not None:
        if descriptors_path.is_file():
            actual_desc_sha = sha256_file(descriptors_path)
            if str(desc_src["sha256"]).lower() != actual_desc_sha.lower():
                errors.append(
                    "descriptors_source.sha256 mismatch: "
                    f"manifest={desc_src['sha256']} actual={actual_desc_sha}"
                )

    # Validate label_map strictly against physical model_ids
    label_map, label_errors = _parse_label_map(manifest.get("label_map"))
    errors.extend(label_errors)
    for idx, label in sorted(label_map.items()):
        if label in forbidden_roles:
            errors.append(
                f"label_map[{idx}]={label!r} is a retired/role label; "
                "must be a physical model_id from model_descriptors.yaml"
            )
        elif label not in valid_model_ids:
            errors.append(
                f"label_map[{idx}]={label!r} is missing from model_descriptors.yaml "
                f"(known: {sorted(valid_model_ids)})"
            )

    # Validate embedder pin (RTG-EG2-1)
    embedder = manifest.get("embedder")
    if not isinstance(embedder, Mapping):
        errors.append("embedder section is required")
    else:
        if embedder.get("id") != EXPECTED_EMBEDDER_ID:
            errors.append(
                f"embedder.id must be {EXPECTED_EMBEDDER_ID!r}, got {embedder.get('id')!r}"
            )
        if embedder.get("embedding_dim") != EXPECTED_EMBEDDING_DIM:
            errors.append(
                f"embedder.embedding_dim must be {EXPECTED_EMBEDDING_DIM}, "
                f"got {embedder.get('embedding_dim')!r}"
            )
        if embedder.get("feature_dim") != EXPECTED_INPUT_DIM:
            errors.append(
                f"embedder.feature_dim must be {EXPECTED_INPUT_DIM}, "
                f"got {embedder.get('feature_dim')!r}"
            )

    # Validate hyperparameters & seed
    hparams = manifest.get("hyperparameters")
    if not isinstance(hparams, Mapping):
        errors.append("hyperparameters section is required")
    else:
        if hparams.get("input_dim") != EXPECTED_INPUT_DIM:
            errors.append(
                f"hyperparameters.input_dim must be {EXPECTED_INPUT_DIM}, "
                f"got {hparams.get('input_dim')!r}"
            )
        for int_key in ("hidden1", "hidden2", "epochs", "patience", "batch_size"):
            val = hparams.get(int_key)
            if not isinstance(val, int) or val <= 0:
                errors.append(f"hyperparameters.{int_key} must be a positive integer, got {val!r}")
        lr = hparams.get("lr")
        if not isinstance(lr, (int, float)) or lr <= 0:
            errors.append(f"hyperparameters.lr must be > 0, got {lr!r}")
        val_split = hparams.get("val_split")
        if not isinstance(val_split, (int, float)) or not (0.0 < float(val_split) < 1.0):
            errors.append(f"hyperparameters.val_split must be in (0, 1), got {val_split!r}")

    seed = manifest.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        errors.append(f"seed must be an integer, got {seed!r}")

    # Validate era_window schema + apply readiness
    era_window = manifest.get("era_window")
    if not isinstance(era_window, Mapping):
        errors.append("era_window section is required")
    else:
        for req_key in ("era_fence_id", "window_status", "start_utc", "end_utc"):
            if req_key not in era_window:
                errors.append(f"era_window missing required key {req_key!r}")
        if not era_window.get("era_fence_id"):
            errors.append("era_window.era_fence_id must be non-empty")
        if era_window.get("window_status") != "ratified":
            apply_blockers.append(
                f"era_window.window_status is {era_window.get('window_status')!r} (must be 'ratified')"
            )
        if not era_window.get("start_utc") or not era_window.get("end_utc"):
            apply_blockers.append("era_window start_utc/end_utc are null (awaiting operator window)")

    # Validate output_artifact schema
    out_art = manifest.get("output_artifact")
    if not isinstance(out_art, Mapping):
        errors.append("output_artifact section is required")
    else:
        if not out_art.get("weights_path"):
            errors.append("output_artifact.weights_path is required")
        if out_art.get("format") != "npz":
            errors.append(f"output_artifact.format must be 'npz', got {out_art.get('format')!r}")

    # Validate input provenance for apply readiness
    provenance = compute_input_provenance(manifest, repo_root=repo_root)
    if not provenance:
        errors.append("inputs section must declare at least one input")
    for name, info in provenance.items():
        if info["expected_sha256"] is not None and info["exists"] and not info["matches_expected"]:
            errors.append(
                f"input {name!r} SHA-256 mismatch: expected={info['expected_sha256']} "
                f"actual={info['actual_sha256']}"
            )
        if info["required"]:
            if not info["exists"]:
                apply_blockers.append(f"required input {name!r} missing on disk: {info['path']}")
            if info["expected_sha256"] is None:
                apply_blockers.append(f"required input {name!r} sha256 is null in manifest")
            elif info["exists"] and not info["matches_expected"]:
                apply_blockers.append(f"required input {name!r} sha256 mismatch")

    apply_ready = not errors and not apply_blockers
    return ValidationReport(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        valid_model_ids=tuple(sorted(valid_model_ids)),
        forbidden_role_labels=tuple(sorted(forbidden_roles)),
        label_map=label_map,
        apply_ready=apply_ready,
        apply_blockers=apply_blockers,
    )


def _is_live_weights_target(
    output_path: Path,
    manifest: Mapping[str, Any],
    *,
    repo_root: Path = PROJECT_ROOT,
) -> bool:
    resolved = output_path.resolve()
    out_art = manifest.get("output_artifact") or {}
    manifest_target = out_art.get("weights_path")
    candidates = [DEFAULT_LIVE_WEIGHTS_PATH.resolve()]
    if manifest_target:
        candidates.append(_resolve_repo_path(str(manifest_target), repo_root).resolve())
    return resolved in candidates


def _load_and_validate_training_npz(
    data_path: Path,
    *,
    expected_input_dim: int,
    manifest_label_map: dict[int, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str]]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data .npz not found: {data_path}")
    with np.load(data_path, allow_pickle=True) as npz:
        for required_key in ("X", "y", "q_weights", "label_map"):
            if required_key not in npz.files:
                raise ValueError(f"Training .npz missing required array {required_key!r}")
        X = np.asarray(npz["X"], dtype=np.float32)
        y = np.asarray(npz["y"], dtype=np.int64)
        q_weights = np.asarray(npz["q_weights"], dtype=np.float32)
        label_map_raw = npz["label_map"]

    if X.ndim != 2 or X.shape[1] != expected_input_dim:
        raise ValueError(
            f"Expected X shape (N, {expected_input_dim}) for EG2@256 features, got {X.shape}"
        )
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"y shape {y.shape} does not match X rows {X.shape[0]}")
    if q_weights.ndim != 1 or len(q_weights) != X.shape[0]:
        raise ValueError(f"q_weights shape {q_weights.shape} does not match X rows {X.shape[0]}")
    if X.shape[0] < 2:
        raise ValueError(f"Need at least 2 training samples, got {X.shape[0]}")

    data_label_map = {int(row[0]): str(row[1]).strip() for row in label_map_raw}
    if data_label_map != manifest_label_map:
        raise ValueError(
            f"Training data label_map {data_label_map} does not match manifest "
            f"model-keyed label_map {manifest_label_map}"
        )

    valid_indices = set(manifest_label_map.keys())
    bad_y = sorted({int(v) for v in y.tolist()} - valid_indices)
    if bad_y:
        raise ValueError(f"Training labels y contain indices outside label_map: {bad_y}")

    return X, y, q_weights, data_label_map


def build_classifier_from_manifest(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    descriptors_path: Path = DEFAULT_DESCRIPTORS_PATH,
    data_path: Path | None = None,
    output_path: Path | None = None,
    sidecar_path: Path | None = None,
    expected_data_sha256: str | None = None,
    apply: bool = False,
    dry_run: bool = False,
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate manifest, check input provenance, and optionally train + write weights/sidecar."""
    manifest = load_yaml_mapping(manifest_path)
    descriptors = load_yaml_mapping(descriptors_path)
    report = validate_manifest(
        manifest,
        descriptors,
        repo_root=repo_root,
        descriptors_path=descriptors_path,
    )
    if not report.valid:
        raise ValueError("Manifest validation failed:\n- " + "\n- ".join(report.errors))

    provenance = compute_input_provenance(manifest, repo_root=repo_root)
    out_art = manifest["output_artifact"]
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else _resolve_repo_path(str(out_art["weights_path"]), repo_root)
    )
    suffix = str(out_art.get("provenance_sidecar_suffix") or ".provenance.json")
    resolved_sidecar = (
        Path(sidecar_path)
        if sidecar_path is not None
        else Path(f"{resolved_output}{suffix}")
    )

    manifest_data_rel = (manifest.get("inputs") or {}).get("training_data", {}).get("path")
    resolved_data = (
        Path(data_path)
        if data_path is not None
        else (
            _resolve_repo_path(str(manifest_data_rel), repo_root)
            if manifest_data_rel
            else None
        )
    )

    if dry_run:
        if apply and not report.apply_ready:
            raise PermissionError(
                "Refusing --apply: manifest is not apply-ready:\n- "
                + "\n- ".join(report.apply_blockers)
            )
        return {
            "mode": "dry_run",
            "manifest_valid": True,
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "label_map": report.label_map,
            "embedder": manifest["embedder"]["id"],
            "input_dim": manifest["hyperparameters"]["input_dim"],
            "seed": manifest["seed"],
            "apply_ready": report.apply_ready,
            "apply_blockers": report.apply_blockers,
            "input_provenance": provenance,
            "target_weights_path": str(resolved_output),
            "target_sidecar_path": str(resolved_sidecar),
        }

    # Guard live weights overwrites strictly
    is_live = _is_live_weights_target(resolved_output, manifest, repo_root=repo_root)
    if is_live:
        if not apply:
            raise PermissionError(
                f"Refusing to overwrite live weights at {resolved_output} without --apply"
            )
        if not report.apply_ready:
            raise PermissionError(
                "Refusing --apply on live weights; unresolved blockers:\n- "
                + "\n- ".join(report.apply_blockers)
            )

    if resolved_data is None:
        raise ValueError("No training data path specified (--data or manifest inputs.training_data)")
    if not resolved_data.is_file():
        raise FileNotFoundError(f"Training data file not found: {resolved_data}")

    actual_data_sha = sha256_file(resolved_data)
    manifest_expected_data_sha = (
        (manifest.get("inputs") or {}).get("training_data", {}).get("sha256")
    )
    effective_expected_sha = expected_data_sha256 or manifest_expected_data_sha
    if effective_expected_sha is not None:
        if actual_data_sha.lower() != str(effective_expected_sha).strip().lower():
            raise ValueError(
                f"Training data SHA-256 mismatch for {resolved_data}: "
                f"expected={effective_expected_sha} actual={actual_data_sha}"
            )
    elif is_live:
        raise PermissionError(
            "Refusing --apply: manifest inputs.training_data.sha256 must be pinned"
        )

    hparams = manifest["hyperparameters"]
    seed = int(manifest["seed"])
    input_dim = int(hparams["input_dim"])
    X, y, q_weights, label_map = _load_and_validate_training_npz(
        resolved_data,
        expected_input_dim=input_dim,
        manifest_label_map=report.label_map,
    )

    from orchestration.repl_memory.routing_classifier import (
        RoutingClassifier,
        _compute_payload_sha256,
    )

    clf = RoutingClassifier(
        input_dim=input_dim,
        hidden1=int(hparams["hidden1"]),
        hidden2=int(hparams["hidden2"]),
        n_actions=len(label_map),
        label_map=label_map,
        seed=seed,
    )
    history = clf.train(
        X,
        y,
        q_weights,
        epochs=int(hparams["epochs"]),
        lr=float(hparams["lr"]),
        val_split=float(hparams["val_split"]),
        patience=int(hparams["patience"]),
        batch_size=int(hparams["batch_size"]),
        seed=seed,
    )

    # Deterministic validation split using the same seed as RoutingClassifier.train()
    rng = np.random.default_rng(seed)
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)
    n_val = max(1, int(X.shape[0] * float(hparams["val_split"])))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_val, y_val = X[val_idx], y[val_idx]
    probs_train, _ = clf.forward(X[train_idx])
    train_acc = float((np.argmax(probs_train, axis=1) == y[train_idx]).mean())
    probs_val, _ = clf.forward(X_val)
    val_acc = float((np.argmax(probs_val, axis=1) == y_val).mean())

    clf.calibrate_thresholds(
        X_val,
        y_val,
        target_precision=float(hparams.get("target_precision", 0.9)),
        min_samples=int(hparams.get("min_calibration_samples", 10)),
    )

    generation = int(out_art.get("generation") or 1)
    clf.save(resolved_output, generation=generation)

    weights_sha256 = sha256_file(resolved_output)
    with np.load(resolved_output, allow_pickle=True) as saved_npz:
        payload_dict = {k: saved_npz[k] for k in saved_npz.files}
        payload_sha256 = _compute_payload_sha256(payload_dict)

    reloaded = RoutingClassifier.load(resolved_output)
    if reloaded is None:
        raise RuntimeError(f"Round-trip RoutingClassifier.load failed on {resolved_output}")

    per_model_counts = {
        model_id: int((y == idx).sum()) for idx, model_id in sorted(label_map.items())
    }
    input_sha256s = {
        name: info["actual_sha256"] for name, info in provenance.items()
    }
    input_sha256s["training_data"] = actual_data_sha

    sidecar = {
        "schema": PROVENANCE_SIDECAR_SCHEMA,
        "task_id": manifest.get("task_id", "RTG-RETRAIN-1"),
        "manifest_schema": manifest.get("schema"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "descriptors_sha256": sha256_file(descriptors_path),
        "git_commit": _git_head_sha(repo_root),
        "embedder": manifest["embedder"]["id"],
        "embedding_dim": int(manifest["embedder"]["embedding_dim"]),
        "input_dim": input_dim,
        "label_keying": manifest["label_keying"],
        "label_map": {str(k): v for k, v in sorted(label_map.items())},
        "era_window": dict(manifest["era_window"]),
        "seed": seed,
        "hyperparameters": dict(hparams),
        "input_sha256s": input_sha256s,
        "weights_path": str(resolved_output),
        "weights_sha256": weights_sha256,
        "payload_sha256": payload_sha256,
        "generation": generation,
        "applied_to_live": bool(apply and is_live),
        "sample_count": int(X.shape[0]),
        "per_model_sample_counts": per_model_counts,
        "epochs_completed": len(history.get("val_loss", [])),
        "train_accuracy": round(train_acc, 6),
        "val_accuracy": round(val_acc, 6),
        "class_thresholds": {
            str(k): round(float(v), 6) for k, v in sorted(clf.class_thresholds.items())
        },
    }
    _atomic_write_text(resolved_sidecar, json.dumps(sidecar, indent=2, sort_keys=True) + "\n")

    return {
        "mode": "train",
        "weights_path": str(resolved_output),
        "sidecar_path": str(resolved_sidecar),
        "weights_sha256": weights_sha256,
        "payload_sha256": payload_sha256,
        "data_sha256": actual_data_sha,
        "train_accuracy": round(train_acc, 6),
        "val_accuracy": round(val_acc, 6),
        "per_model_sample_counts": per_model_counts,
        "applied_to_live": bool(apply and is_live),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate routing classifier manifest and rebuild model-keyed .npz weights."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validate-manifest",
        action="store_true",
        help="Validate manifest against model_descriptors.yaml and exit.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, compute input SHA-256 provenance, and print build plan.",
    )
    mode.add_argument(
        "--train",
        action="store_true",
        help="Train deterministic model-keyed .npz weights and write provenance sidecar.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--descriptors", type=Path, default=DEFAULT_DESCRIPTORS_PATH)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--expected-data-sha256", type=str, default=None)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Allow overwriting live weights when era_window is ratified and all input SHA-256s match.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        if args.validate_manifest:
            manifest = load_yaml_mapping(args.manifest)
            descriptors = load_yaml_mapping(args.descriptors)
            report = validate_manifest(
                manifest,
                descriptors,
                repo_root=PROJECT_ROOT,
                descriptors_path=args.descriptors,
            )
            payload = {
                "mode": "validate_manifest",
                "valid": report.valid,
                "errors": report.errors,
                "warnings": report.warnings,
                "valid_model_ids": list(report.valid_model_ids),
                "label_map": {str(k): v for k, v in sorted(report.label_map.items())},
                "apply_ready": report.apply_ready,
                "apply_blockers": report.apply_blockers,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0 if report.valid else 2

        result = build_classifier_from_manifest(
            manifest_path=args.manifest,
            descriptors_path=args.descriptors,
            data_path=args.data,
            output_path=args.output,
            sidecar_path=args.sidecar,
            expected_data_sha256=args.expected_data_sha256,
            apply=args.apply,
            dry_run=bool(args.dry_run),
            repo_root=PROJECT_ROOT,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        logger.error("rebuild_routing_classifiers failed: %s", exc)
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
