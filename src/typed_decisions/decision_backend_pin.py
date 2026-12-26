"""Capture a local llama-server decision backend for a calibration receipt.

The opt-in direct transport checks listener, executable, model and process identity
before and after each request. The native executable reports its commit, which may
be abbreviated. This JSON /completion path does not assert decision-head scaling.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import urllib.request
import urllib.error
import json
from collections.abc import Iterable, Mapping
from typing import TypeVar
from urllib.parse import urlsplit

_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_FLAGS = {
    "-np": "np",
    "--parallel": "np",
    "-b": "batch",
    "--batch-size": "batch",
    "-ub": "ubatch",
    "--ubatch-size": "ubatch",
}
_NONCAUSAL_FLAGS = {
    "--ctx-checkpoints": "ctx_checkpoints",
    "--cache-ram": "cache_ram",
}
FORBIDDEN_SERVER_FLAGS = frozenset(
    {
        "--override-kv",
        "--lora",
        "--lora-scaled",
        "--control-vector",
        "--control-vector-scaled",
        "--models-dir",
        "--model-url",
        "--hf-repo",
    }
)
# Known folded-RMSNorm calibration temperatures baked into weights (w' = (1 + w) / T - 1).
# The backend pin requires identity external T for weights with a folded RMSNorm.
KNOWLINE_FOLDED_NORM_TEMPERATURES: dict[str, float] = {
    "knowline-4b-gen5.5": 1.50,
    "knowline-4b-gen5": 1.50,
    "knowline-35b-a3b-gen1.5": 1.20,
    "knowline-35b-a3b-gen1": 1.20,
}
_FOLDED_TEMP_TOL = 1e-6

# EIR@d04dbf51a, COLAB-KNOWLINE-LAPLACE-EKFAC-1, final_holdout (58 clusters per edge).
KNOWLINE_PER_EDGE_SCALAR_TEMPERATURES: dict[str, dict[str, float]] = {
    "knowline-4b-gen5.5": {
        "pre_routing/route_tier": 2.29,
        "pre_routing/thinking_tier": 11.31,
        "post_frontdoor/decision": 1.50,
        "post_specialist/decision": 1.50,
        "fast_worker_gate/decision": 1.50,
    },
}
KNOWLINE_PER_EDGE_TEMP_PROVENANCE = {
    "source": "EIR@d04dbf51a",
    "artifact": "COLAB-KNOWLINE-LAPLACE-EKFAC-1",
    "split": "final_holdout",
    "clusters_per_edge": 58,
    "edges": {
        # Metric pairs are (folded T=1.50, refitted scalar). Accuracy was unchanged.
        "pre_routing/route_tier": {
            "ece": (0.1660492767615067, 0.136631067339547),
            "nll": (1.3125895223452495, 1.3113637556652775),
            "reason": "Adopted refit with lower ECE and NLL.",
        },
        "pre_routing/thinking_tier": {
            "ece": (0.2103979022246955, 0.16278927251617042),
            "nll": (1.070741791955044, 1.0646740598178948),
            "reason": "Adopted refit with lower ECE and NLL.",
        },
        "post_frontdoor/decision": {
            "ece": (0.035726308022885435, 0.06802062938900705),
            "nll": (0.6761479446743787, 0.6925633390347944),
            "reason": "Retained folded T because the exp(4.0) boundary fit worsened ECE and NLL.",
        },
        "post_specialist/decision": {
            "ece": (0.12264984683287805, 0.08721839333403222),
            "nll": (0.7192114492983432, 0.6937235333410272),
            "reason": "Retained folded T because the binary fit hit exp(4.0) at 41.38% accuracy.",
        },
        "fast_worker_gate/decision": {
            "ece": (0.20946859107765942, 0.19020039752561865),
            "nll": (0.7100045020133074, 0.693577384605718),
            "reason": "Retained folded T because the binary fit hit exp(4.0) at 31.03% accuracy.",
        },
    },
}


def validate_knowline_edge_temperature(value: float) -> float:
    """Reject scalar fits outside the deployment range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 20.0:
        raise ValueError("KnowLine edge temperature must be in (0, 20]")
    return float(value)


def resolve_knowline_edge_temperature(
    model_name: str, edge_family: str, *, folded_norm_applied: bool = True
) -> float:
    """Resolve the residual divisor for folded logits, or the full target for raw logits."""
    folded = KNOWLINE_FOLDED_NORM_TEMPERATURES.get(model_name, 1.0)
    edges = KNOWLINE_PER_EDGE_SCALAR_TEMPERATURES.get(model_name)
    target = folded if edges is None else edges.get(edge_family, folded)
    target = validate_knowline_edge_temperature(target)
    return target / folded if folded_norm_applied else target


def apply_knowline_edge_temperature(
    logits: Mapping[str, float],
    model_name: str,
    edge_family: str | None,
    *,
    folded_norm_applied: bool = True,
) -> dict[str, float]:
    """Softmax finite candidate logits, with identity scaling when no edge is supplied."""
    if not logits or not all(math.isfinite(logit) for logit in logits.values()):
        raise ValueError("KnowLine logits must be non-empty and finite")
    temperature = (
        1.0
        if edge_family is None
        else resolve_knowline_edge_temperature(
            model_name, edge_family, folded_norm_applied=folded_norm_applied
        )
    )
    winner = max(logits, key=logits.__getitem__)
    peak = logits[winner]
    weights = {label: math.exp((logit - peak) / temperature) for label, logit in logits.items()}
    total = sum(weights.values())
    probabilities = {label: weight / total for label, weight in weights.items()}
    # A near-tie can round to equal probabilities. Keep the original argmax in that case.
    if max(probabilities, key=probabilities.__getitem__) != winner:
        return {winner: probabilities[winner], **probabilities}
    return probabilities


def _ekfac_row_key(row: object) -> tuple[str, str]:
    if not isinstance(row, Mapping):
        raise ValueError("EK-FAC row must be an object with task_id and edge")
    task_id, edge = row.get("task_id"), row.get("edge")
    if (
        not isinstance(task_id, str)
        or not task_id
        or task_id != task_id.strip()
        or not isinstance(edge, str)
        or not edge
        or edge != edge.strip()
    ):
        raise ValueError("EK-FAC task_id and edge must be non-empty, trimmed strings")
    return task_id, edge


def validate_ekfac_prune_manifest(manifest: object) -> frozenset[tuple[str, str]]:
    """Compile a DM-LoRA v4 manifest (minimal ``{"exclusions": ...}`` or ``epyc.dm_lora_v4.ekfac_prune_manifest.v1``)."""
    if not isinstance(manifest, Mapping):
        raise ValueError("EK-FAC manifest must be a mapping")
    if set(manifest) == {"exclusions"}:
        exclusions = manifest["exclusions"]
    elif (
        manifest.get("schema") == "epyc.dm_lora_v4.ekfac_prune_manifest.v1"
        and "prune_keys" in manifest
    ):
        exclusions = manifest["prune_keys"]
    else:
        raise ValueError("EK-FAC manifest must contain exactly an exclusions field or v1 prune_keys schema")
    if not isinstance(exclusions, list):
        raise ValueError("EK-FAC exclusions must be a list")
    keys = set()
    for entry in exclusions:
        key = _ekfac_row_key(entry)
        if set(entry) != {"task_id", "edge"} or key in keys:
            raise ValueError("EK-FAC exclusions must be unique task_id and edge pairs")
        keys.add(key)
    return frozenset(keys)


_TrainingRow = TypeVar("_TrainingRow", bound=Mapping[str, object])


def filter_rows_with_ekfac_manifest(
    rows: Iterable[_TrainingRow], manifest: object
) -> list[_TrainingRow]:
    """Apply validated exclusions while preserving survivor order and duplicates."""
    exclusions = validate_ekfac_prune_manifest(manifest)
    return [row for row in rows if _ekfac_row_key(row) not in exclusions]


# Phase 1 (#40a) damped Forward-Euler latent loop env var parsed by qwen35.cpp
# (commits 858ab4376 / 59536262b): "<start>:<end>:<K>:<mode>:<cd_omega>:<kv_mode>".
EULER_LOOP_ENV = "LLAMA_QWEN35_EULER_LOOP"
_EULER_LOOP_MODES = frozenset({"block", "layer"})
_EULER_LOOP_KV_MODES = frozenset({"first", "overwrite"})
_EULER_LOOP_MAX_CD_OMEGA = 0.5  # RFC guardrail: omega >= 0.6 collapses calibration


def parse_euler_loop_spec(raw):
    """Parse and validate a ``LLAMA_QWEN35_EULER_LOOP`` spec string.

    Format: ``<start>:<end>:<K>:<mode>:<cd_omega>:<kv_mode>``, e.g.
    ``14:18:2:block:0.0:overwrite`` (elephant-1) or ``12:16:2:block:0.0:overwrite``
    (KnowLine-4B-Gen5.5). Rejects ``kv_mode=none`` and ``cd_omega > 0.5``
    (fail-closed against known divergence regimes in RFC-LOOPED-QWEN35-ELEPHANT1).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid {EULER_LOOP_ENV}: expected non-empty string")
    parts = raw.strip().split(":")
    if len(parts) != 6:
        raise ValueError(
            f"invalid {EULER_LOOP_ENV}={raw!r}: expected 6 colon-separated fields "
            "'start:end:K:mode:cd_omega:kv_mode'"
        )
    start_s, end_s, k_s, mode, omega_s, kv_mode = parts
    try:
        start = int(start_s)
        end = int(end_s)
        k = int(k_s)
    except ValueError as exc:
        raise ValueError(f"invalid {EULER_LOOP_ENV}={raw!r}: start/end/K must be ints") from exc
    if start < 0 or end <= start:
        raise ValueError(
            f"invalid {EULER_LOOP_ENV}={raw!r}: require 0 <= start < end, got [{start}:{end})"
        )
    if k < 1:
        raise ValueError(f"invalid {EULER_LOOP_ENV}={raw!r}: K must be >= 1, got {k}")
    if mode not in _EULER_LOOP_MODES:
        raise ValueError(
            f"invalid {EULER_LOOP_ENV}={raw!r}: mode must be one of {sorted(_EULER_LOOP_MODES)}"
        )
    try:
        cd_omega = float(omega_s)
    except ValueError as exc:
        raise ValueError(f"invalid {EULER_LOOP_ENV}={raw!r}: cd_omega must be float") from exc
    if not math.isfinite(cd_omega) or cd_omega < 0.0 or cd_omega > _EULER_LOOP_MAX_CD_OMEGA:
        raise ValueError(
            f"invalid {EULER_LOOP_ENV}={raw!r}: cd_omega must be in [0.0, {_EULER_LOOP_MAX_CD_OMEGA}]"
        )
    if kv_mode not in _EULER_LOOP_KV_MODES:
        raise ValueError(
            f"invalid {EULER_LOOP_ENV}={raw!r}: kv_mode must be one of {sorted(_EULER_LOOP_KV_MODES)} "
            "(kv_mode='none' is forbidden)"
        )
    canonical = f"{start}:{end}:{k}:{mode}:{cd_omega}:{kv_mode}"
    return {
        "raw": raw.strip(),
        "canonical": canonical,
        "start_layer": start,
        "end_layer": end,
        "k": k,
        "mode": mode,
        "cd_omega": cd_omega,
        "kv_mode": kv_mode,
    }


def _exact(f, n):
    value = f.read(n)
    if len(value) != n:
        raise ValueError("truncated GGUF metadata")
    return value


def _number(f, fmt):
    return struct.unpack("<" + fmt, _exact(f, struct.calcsize(fmt)))[0]


def _string(f):
    n = _number(f, "Q")
    if n > 16 * 1024 * 1024:
        raise ValueError("GGUF string exceeds metadata bound")
    return _exact(f, n).decode("utf-8")


def _value(f, kind, depth=0, *, capture_string_array=False):
    if kind in _SCALARS:
        return _number(f, _SCALARS[kind])
    if kind == 8:
        return _string(f)
    if kind == 9 and depth == 0:
        element, count = _number(f, "I"), _number(f, "Q")
        if count > 100_000_000:
            raise ValueError("GGUF array exceeds metadata bound")
        if element in _SCALARS:
            size = struct.calcsize(_SCALARS[element]) * count
            f.seek(size, os.SEEK_CUR)
            return None
        if capture_string_array and element == 8 and count <= 1024:
            return [_string(f) for _ in range(count)]
        for _ in range(count):
            _value(f, element, depth + 1)
        return None
    raise ValueError("unknown or nested GGUF metadata type")


def _parse_positive_temperature(value, *, label="decision temperature metadata"):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"invalid {label}")
    try:
        temp = float(value)
    except ValueError as exc:
        raise ValueError(f"invalid {label}") from exc
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError(f"invalid {label}")
    return temp


def detect_folded_norm_temperature(metadata, *, model_path=None, explicit_folded_temperature=None):
    """Resolve weight-folded RMSNorm calibration temperature, if any.

    Priority:
      1. Explicit caller-supplied ``explicit_folded_temperature``.
      2. Explicit GGUF metadata key (``<arch>.decision.folded_temperature``,
         ``decision.folded_temperature``, or ``knowline.folded_temperature``).
      3. Known KnowLine folded-RMSNorm model family in ``general.name``,
         ``general.basename``, or ``model_path`` filename.
    """
    if explicit_folded_temperature is not None:
        return _parse_positive_temperature(
            explicit_folded_temperature, label="folded RMSNorm temperature"
        )
    arch = metadata.get("general.architecture")
    meta_keys = []
    if isinstance(arch, str) and arch:
        meta_keys.append(f"{arch}.decision.folded_temperature")
    meta_keys.extend(("decision.folded_temperature", "knowline.folded_temperature"))
    for key in meta_keys:
        if key in metadata:
            return _parse_positive_temperature(
                metadata[key], label="folded RMSNorm temperature"
            )
    candidates = []
    for key in ("general.name", "general.basename"):
        raw = metadata.get(key)
        if isinstance(raw, str) and raw:
            candidates.append(raw.lower())
    if model_path is not None:
        candidates.append(Path(model_path).name.lower())
    # Match longer family keys first (e.g. gen5.5 before gen5).
    for family, folded_t in sorted(
        KNOWLINE_FOLDED_NORM_TEMPERATURES.items(), key=lambda item: -len(item[0])
    ):
        for candidate in candidates:
            normalized = candidate.replace("_", "-")
            if family in normalized:
                return folded_t
    return None


def guard_folded_norm_temperature(
    folded_norm_temperature,
    decision_temperatures=None,
    *,
    external_temperature=None,
    external_temperatures=None,
    tol=_FOLDED_TEMP_TOL,
):
    """Fail closed if a folded-RMSNorm model would be double-scaled by an external T != 1.0.

    KnowLine-4B-Gen5/5.5 (T=1.50) and KnowLine-35B-A3B-Gen1/1.5 (T=1.20) fold their
    calibration temperature directly into ``model.language_model.norm.weight`` via
    ``w' = (1 + w) / T - 1``. Any external temperature other than identity (1.0)
    produces ``T_eff = T_folded * T_external`` and corrupts calibrated probabilities.
    """
    if folded_norm_temperature is None:
        if external_temperature is not None:
            _parse_positive_temperature(external_temperature, label="external temperature")
        if external_temperatures is not None:
            for key, val in external_temperatures.items():
                _parse_positive_temperature(val, label=f"external temperature {key!r}")
        return 1.0 if external_temperature is None else float(external_temperature)

    folded_t = _parse_positive_temperature(
        folded_norm_temperature, label="folded RMSNorm temperature"
    )
    is_folded = abs(folded_t - 1.0) > tol

    if decision_temperatures:
        for key, value in decision_temperatures.items():
            temp = _parse_positive_temperature(value, label="decision temperature metadata")
            if is_folded and abs(temp - 1.0) > tol:
                raise ValueError(
                    f"double-scaling KnowLine folded-RMSNorm temperature refused: "
                    f"weights already fold T={folded_t:.4g}, but GGUF key {key!r} sets T={temp:.4g} "
                    f"(must be 1.0)"
                )

    if external_temperature is not None:
        ext_t = _parse_positive_temperature(external_temperature, label="external temperature")
        if is_folded and abs(ext_t - 1.0) > tol:
            raise ValueError(
                f"double-scaling KnowLine folded-RMSNorm temperature refused: "
                f"weights already fold T={folded_t:.4g}, external temperature T={ext_t:.4g} != 1.0"
            )

    if external_temperatures is not None:
        for key, value in external_temperatures.items():
            ext_t = _parse_positive_temperature(value, label=f"external temperature {key!r}")
            if is_folded and abs(ext_t - 1.0) > tol:
                raise ValueError(
                    f"double-scaling KnowLine folded-RMSNorm temperature refused: "
                    f"weights already fold T={folded_t:.4g}, external temperature {key!r}={ext_t:.4g} != 1.0"
                )

    return 1.0 if external_temperature is None else float(external_temperature)


def read_decision_metadata(path):
    """Read architecture, temperatures, causal attention flag, and decision metadata from GGUF."""
    with open(path, "rb") as f:
        if _exact(f, 4) != b"GGUF" or _number(f, "I") not in (2, 3):
            raise ValueError("unsupported GGUF header")
        _number(f, "Q")  # tensor count
        count = _number(f, "Q")
        if count > 1_000_000:
            raise ValueError("GGUF metadata count exceeds bound")
        metadata = {}
        for _ in range(count):
            key = _string(f)
            if key in metadata:
                raise ValueError("duplicate GGUF metadata key")
            kind = _number(f, "I")
            metadata[key] = _value(
                f, kind, capture_string_array=(key == "tokenizer.chat_templates")
            )
        if f.tell() > os.fstat(f.fileno()).st_size:
            raise ValueError("truncated GGUF metadata")
    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError("GGUF missing architecture")
    prefix = arch + ".decision.temperature."
    temperatures = {}
    for key, value in metadata.items():
        marker = "decision.temperature."
        if key.startswith(marker) or "." + marker in key:
            if not key.split(marker, 1)[1]:
                raise ValueError("invalid decision temperature metadata")
            _parse_positive_temperature(value, label="decision temperature metadata")
            temperatures[key] = value

    causal_key = arch + ".attention.causal"
    attention_causal = None
    if causal_key in metadata:
        raw_causal = metadata[causal_key]
        if not isinstance(raw_causal, bool):
            raise ValueError(f"invalid {causal_key} metadata: expected bool")
        attention_causal = raw_causal

    other_attention_causal = {}
    for key, value in metadata.items():
        if key != causal_key and (key == "attention.causal" or key.endswith(".attention.causal")):
            if not isinstance(value, bool):
                raise ValueError(f"invalid {key} metadata: expected bool")
            other_attention_causal[key] = value

    decision_type_key = arch + ".decision.type"
    decision_type = None
    if decision_type_key in metadata:
        raw_dt = metadata[decision_type_key]
        if not isinstance(raw_dt, str) or not raw_dt.strip():
            raise ValueError(f"invalid {decision_type_key} metadata: expected non-empty string")
        decision_type = raw_dt

    enable_thinking_key = arch + ".decision.enable_thinking"
    decision_enable_thinking = None
    if enable_thinking_key in metadata:
        raw_et = metadata[enable_thinking_key]
        if not isinstance(raw_et, bool):
            raise ValueError(f"invalid {enable_thinking_key} metadata: expected bool")
        decision_enable_thinking = raw_et

    systemone_template = metadata.get("tokenizer.chat_template.systemone")
    if systemone_template is not None and not isinstance(systemone_template, str):
        raise ValueError("invalid tokenizer.chat_template.systemone metadata: expected string")
    systemone_sha256 = (
        hashlib.sha256(systemone_template.encode("utf-8")).hexdigest()
        if isinstance(systemone_template, str)
        else None
    )

    chat_templates = metadata.get("tokenizer.chat_templates")
    if chat_templates is not None and (
        not isinstance(chat_templates, list)
        or not all(isinstance(item, str) for item in chat_templates)
    ):
        raise ValueError("invalid tokenizer.chat_templates metadata: expected string array")

    folded_norm_temperature = detect_folded_norm_temperature(metadata, model_path=path)

    return {
        "architecture": arch,
        "native_temperature_prefix": prefix,
        "decision_temperatures": temperatures,
        "attention_causal_key": causal_key,
        "attention_causal": attention_causal,
        "other_attention_causal": other_attention_causal,
        "decision_type": decision_type,
        "decision_enable_thinking": decision_enable_thinking,
        "systemone_template": systemone_template,
        "systemone_template_sha256": systemone_sha256,
        "chat_templates": chat_templates,
        "folded_norm_temperature": folded_norm_temperature,
        "general_name": metadata.get("general.name") if isinstance(metadata.get("general.name"), str) else None,
        "file_type": metadata.get("general.file_type") if isinstance(metadata.get("general.file_type"), int) and not isinstance(metadata.get("general.file_type"), bool) else None,
    }


def read_decision_temperatures(path):
    info = read_decision_metadata(path)
    return (
        info["architecture"],
        info["native_temperature_prefix"],
        info["decision_temperatures"],
    )


def assert_no_forbidden_server_flags(argv):
    """Reject ``--override-kv`` and unsupported runtime model override/adapter flags."""
    for arg in argv[1:]:
        flag = arg.split("=", 1)[0]
        if flag in FORBIDDEN_SERVER_FLAGS:
            raise ValueError(
                f"server uses unsupported model override, adapter or router: {flag}"
            )


def parse_noncausal_safety_flags(argv):
    """Parse optional non-causal v10 safety flags (``--ctx-checkpoints``, ``--cache-ram``)."""
    assert_no_forbidden_server_flags(argv)
    result = {}
    i = 1
    while i < len(argv):
        token = argv[i]
        key, sep, value = token.partition("=")
        if key in _NONCAUSAL_FLAGS:
            name = _NONCAUSAL_FLAGS[key]
            if name in result:
                raise ValueError("duplicate server flag: " + name)
            if not sep:
                i += 1
                if i >= len(argv):
                    raise ValueError("missing server flag value: " + key)
                value = argv[i]
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError("invalid server flag: " + key)
            result[name] = int(value)
        i += 1
    return result


def parse_process_flags(argv):
    """Read explicit flags, including aliases and '='; reject forbidden & duplicate flags."""
    assert_no_forbidden_server_flags(argv)
    result = {}
    i = 1
    while i < len(argv):
        token = argv[i]
        key, sep, value = token.partition("=")
        if key in _FLAGS:
            name = _FLAGS[key]
            if name in result:
                raise ValueError("duplicate server flag: " + name)
            if not sep:
                i += 1
                if i >= len(argv):
                    raise ValueError("missing server flag value: " + key)
                value = argv[i]
            if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
                raise ValueError("invalid server flag: " + key)
            result[name] = int(value)
        i += 1
    if set(result) != {"np", "batch", "ubatch"}:
        raise ValueError("explicit np, batch and ubatch flags are required")
    return result


def capture_decision_backend_pin(
    model_path,
    argv,
    server_build_commit,
    *,
    expected_attention_causal=None,
    folded_norm_temperature=None,
    external_temperature=None,
    external_temperatures=None,
    max_block_tokens=None,
    euler_loop_spec=None,
    expected_euler_loop_spec=None,
):
    """Capture from a file and argv. Caller must bind them to the serving process.

    Enforces:
      - ``--override-kv`` and adapter/router flags are strictly banned.
      - ``<arch>.attention.causal`` is read and pinned (and fail-closed checked
        against ``expected_attention_causal`` when supplied).
      - KnowLine folded-RMSNorm temperature guard refuses double-scaling with
        any non-identity GGUF or external temperature.
      - For non-causal (``attention.causal == False``) GGUFs, rejects active
        ``--ctx-checkpoints > 0`` and ``ubatch < max_block_tokens`` when checked.
      - When ``euler_loop_spec`` / ``expected_euler_loop_spec`` are supplied,
        validates ``LLAMA_QWEN35_EULER_LOOP`` and fails closed on mismatch.
    """
    if not isinstance(server_build_commit, str) or not re.fullmatch(
        r"[0-9a-f]{7,40}", server_build_commit
    ):
        raise ValueError(
            "reported server build commit must be 7–40 lowercase hex characters"
        )
    if expected_attention_causal is not None and not isinstance(expected_attention_causal, bool):
        raise ValueError("expected_attention_causal must be a bool or None")
    if max_block_tokens is not None and (
        isinstance(max_block_tokens, bool)
        or not isinstance(max_block_tokens, int)
        or max_block_tokens < 1
    ):
        raise ValueError("max_block_tokens must be a positive int or None")

    parsed_euler = parse_euler_loop_spec(euler_loop_spec) if euler_loop_spec is not None else None
    parsed_expected_euler = (
        parse_euler_loop_spec(expected_euler_loop_spec)
        if expected_euler_loop_spec is not None
        else None
    )
    if parsed_expected_euler is not None:
        if parsed_euler is None:
            raise ValueError(
                f"{EULER_LOOP_ENV} mismatch: expected {parsed_expected_euler['canonical']!r}, "
                "observed unset"
            )
        if parsed_euler["canonical"] != parsed_expected_euler["canonical"]:
            raise ValueError(
                f"{EULER_LOOP_ENV} mismatch: expected {parsed_expected_euler['canonical']!r}, "
                f"observed {parsed_euler['canonical']!r}"
            )

    flags = parse_process_flags(argv)
    noncausal_flags = parse_noncausal_safety_flags(argv)
    path = Path(model_path)
    before = path.stat()
    meta = read_decision_metadata(path)
    architecture = meta["architecture"]
    native_prefix = meta["native_temperature_prefix"]
    temperatures = meta["decision_temperatures"]
    attention_causal = meta["attention_causal"]

    if expected_attention_causal is not None and attention_causal is not expected_attention_causal:
        raise ValueError(
            f"GGUF {meta['attention_causal_key']} mismatch: expected "
            f"{expected_attention_causal!r}, observed {attention_causal!r} "
            "(graft header rather than using banned --override-kv)"
        )

    if attention_causal is False:
        if max_block_tokens is not None and flags["ubatch"] < max_block_tokens:
            raise ValueError(
                f"non-causal GGUF requires ubatch >= max_block_tokens "
                f"({flags['ubatch']} < {max_block_tokens}; llama-context.cpp:2071 assert)"
            )
        if noncausal_flags.get("ctx_checkpoints", 0) > 0:
            raise ValueError(
                f"non-causal GGUF requires --ctx-checkpoints 0, got "
                f"{noncausal_flags['ctx_checkpoints']} (server-context.cpp:3655 4-token split trap)"
            )

    resolved_folded_t = (
        _parse_positive_temperature(folded_norm_temperature, label="folded RMSNorm temperature")
        if folded_norm_temperature is not None
        else meta["folded_norm_temperature"]
    )
    guard_folded_norm_temperature(
        resolved_folded_t,
        temperatures,
        external_temperature=external_temperature,
        external_temperatures=external_temperatures,
    )

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        opened = os.fstat(f.fileno())
    after = path.stat()

    def identity(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    if identity(before) != identity(opened) or identity(before) != identity(after):
        raise ValueError("GGUF changed during capture")
    pin = {
        "schema": "typed_decisions.llama_decision_backend.v1",
        "model_identity": list(identity(before)),
        "gguf_sha256": digest.hexdigest(),
        "model_architecture": architecture,
        "native_temperature_prefix": native_prefix,
        "decision_temperatures": temperatures,
        "attention_causal_key": meta["attention_causal_key"],
        "attention_causal": attention_causal,
        "decision_type": meta["decision_type"],
        "decision_enable_thinking": meta["decision_enable_thinking"],
        "systemone_template_sha256": meta["systemone_template_sha256"],
        "weight_folded_temperature": resolved_folded_t,
        "folded_norm_guard": (
            "identity_only"
            if resolved_folded_t is not None and abs(resolved_folded_t - 1.0) > _FOLDED_TEMP_TOL
            else "none"
        ),
        "override_kv_banned": True,
        "server_build_commit": server_build_commit,
        "server_argv_flags": flags,
        "noncausal_argv_flags": noncausal_flags,
        "server_build_commit_custody": "input",
    }
    if parsed_euler is not None:
        pin["euler_loop_env_key"] = EULER_LOOP_ENV
        pin["euler_loop_spec"] = parsed_euler["canonical"]
        pin["euler_loop_parsed"] = parsed_euler
    return pin


def listener_inode(pid, base_url):
    """Bind a localhost HTTP URL to the exact process holding its LISTEN socket."""
    url = urlsplit(base_url)
    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "localhost")
        or not url.port
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or url.username
        or url.password
    ):
        raise ValueError("backend must be a direct localhost HTTP origin")
    port = url.port
    if (
        os.stat("/proc/self/ns/net").st_ino != os.stat(f"/proc/{pid}/ns/net").st_ino
        or os.stat("/proc/self/ns/mnt").st_ino != os.stat(f"/proc/{pid}/ns/mnt").st_ino
    ):
        raise ValueError("server namespaces do not match client")
    owned = set()
    for entry in (Path("/proc") / str(pid) / "fd").iterdir():
        try:
            link = os.readlink(entry)
        except FileNotFoundError:
            continue
        match = re.fullmatch(r"socket:\[(\d+)\]", link)
        if match:
            owned.add(match.group(1))
    matches = []
    for line in (Path("/proc") / str(pid) / "net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        addr, hex_port = fields[1].split(":")
        if (
            fields[3] == "0A"
            and addr in ("0100007F", "00000000")
            and int(hex_port, 16) == port
        ):
            matches.append(fields[9])
    if len(matches) != 1 or matches[0] not in owned:
        raise ValueError("process does not uniquely own localhost listener")
    return matches[0]


class PinnedCompletionClient:
    """Direct JSON /completion transport with listener checks for each attempt."""

    def __init__(self, pid, base_url, pin):
        self.pid, self.pin = pid, pin
        self.base_url = f"http://127.0.0.1:{urlsplit(base_url).port}"
        self.calls = 0
        self.requests = []

    def _check(self):
        proc = Path("/proc") / str(self.pid)
        stat = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        args = [
            os.fsdecode(x) for x in (proc / "cmdline").read_bytes().split(b"\0")[:-1]
        ]
        argv_sha256 = hashlib.sha256(
            json.dumps(args, ensure_ascii=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            int(stat[19]) != self.pin["process"]["start_ticks"]
            or argv_sha256 != self.pin["process"]["argv_sha256"]
        ):
            raise ValueError("server process changed during calibration")
        if listener_inode(self.pid, self.base_url) != self.pin["socket_inode"]:
            raise ValueError("server listener changed during calibration")
        exe = (proc / "exe").stat()
        if (exe.st_dev, exe.st_ino) != tuple(self.pin["process"]["exe_identity"]):
            raise ValueError("server executable changed during calibration")
        model = Path(self.pin["model_path"]).stat()
        if (
            model.st_dev,
            model.st_ino,
            model.st_size,
            model.st_mtime_ns,
            model.st_ctime_ns,
        ) != tuple(self.pin["model_identity"]):
            raise ValueError("server model changed during calibration")

    def llm_call(self, prompt, *, role, n_tokens, json_schema, temperature, seed):
        self._check()
        payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": n_tokens,
                "json_schema": json_schema,
                "temperature": temperature,
                "seed": seed,
                "stream": False,
            }
        ).encode()
        request = urllib.request.Request(
            self.base_url + "/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        with opener.open(request, timeout=300) as response:
            data = json.load(response)
        self._check()
        self.calls += 1
        self.requests.append(
            {
                "n_predict": n_tokens,
                "temperature": temperature,
                "seed": seed,
                "stream": False,
                "stop": "server_default_not_requested",
                "other_sampling": "server_default_not_requested",
                "json_schema_sha256": hashlib.sha256(
                    json.dumps(
                        json_schema, sort_keys=True, separators=(",", ":")
                    ).encode()
                ).hexdigest(),
            }
        )
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("content"), str)
            or data.get("truncated")
        ):
            raise ValueError("invalid or truncated llama completion response")
        return data["content"]


def capture_running_backend_pin(
    pid,
    model_path,
    base_url,
    *,
    expected_attention_causal=None,
    folded_norm_temperature=None,
    external_temperature=None,
    external_temperatures=None,
    max_block_tokens=None,
    expected_euler_loop_spec=None,
):
    """Bind live process, model, listener and executable-reported build commit."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("invalid process id")
    proc = Path("/proc") / str(pid)
    pidfd = os.pidfd_open(pid)
    try:

        def snapshot():
            # starttime distinguishes PID reuse, even if /proc changes during capture.
            stat = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if not args or args[-1] != b"":
                raise ValueError("unreadable process argv")
            return (
                stat[19],
                [os.fsdecode(x) for x in args[:-1]],
                os.readlink(proc / "exe"),
                os.readlink(proc / "cwd"),
            )

        before = snapshot()
        argv = before[1]
        models = []
        assert_no_forbidden_server_flags(argv)
        for i, arg in enumerate(argv[1:], 1):
            key, sep, val = arg.partition("=")
            if key in ("-m", "--model"):
                if not sep:
                    if i + 1 >= len(argv):
                        raise ValueError("missing model argument")
                    val = argv[i + 1]
                models.append(val)
        if len(models) != 1:
            raise ValueError("exactly one explicit model argument required")
        actual = Path(models[0])
        if not actual.is_absolute():
            actual = Path(before[3]) / actual
        if not os.path.samefile(actual, model_path):
            raise ValueError("process model differs from captured GGUF")
        socket_inode = listener_inode(pid, base_url)
        exe_path = Path(before[2])
        exe_stat = exe_path.stat()
        proc_exe_stat = (proc / "exe").stat()
        if (exe_stat.st_dev, exe_stat.st_ino) != (
            proc_exe_stat.st_dev,
            proc_exe_stat.st_ino,
        ):
            raise ValueError("running executable no longer matches its path")
        # The executable is queried directly, using its own library path, never
        # a git checkout whose source may not correspond to the serving binary.
        environ = (proc / "environ").read_bytes().split(b"\0")
        env = os.environ.copy()
        observed_euler_loop_spec = None
        euler_prefix = (EULER_LOOP_ENV + "=").encode("ascii")
        for item in environ:
            if item.startswith(b"LD_LIBRARY_PATH="):
                env["LD_LIBRARY_PATH"] = os.fsdecode(item.split(b"=", 1)[1])
            elif item.startswith(euler_prefix):
                raw_euler = os.fsdecode(item.split(b"=", 1)[1]).strip()
                observed_euler_loop_spec = raw_euler or None
        try:
            version = subprocess.run(
                [str(exe_path), "--version"],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except subprocess.SubprocessError as exc:
            raise ValueError("server executable --version failed") from exc
        version_text = (version.stdout + "\n" + version.stderr).strip()
        match = re.search(
            r"(?im)^version:.*?\bcommit\s+([0-9a-f]{7,40})\)", version_text
        ) or re.search(r"(?im)^version:\s*\d+\s*\(([0-9a-f]{7,40})\)", version_text)
        if not match:
            raise ValueError("executable did not report a commit in --version")
        result = capture_decision_backend_pin(
            model_path,
            argv,
            match.group(1),
            expected_attention_causal=expected_attention_causal,
            folded_norm_temperature=folded_norm_temperature,
            external_temperature=external_temperature,
            external_temperatures=external_temperatures,
            max_block_tokens=max_block_tokens,
            euler_loop_spec=observed_euler_loop_spec,
            expected_euler_loop_spec=expected_euler_loop_spec,
        )
        if before != snapshot() or socket_inode != listener_inode(pid, base_url):
            raise ValueError("process changed during capture")
        model_stat = Path(model_path).stat()
        if [
            model_stat.st_dev,
            model_stat.st_ino,
            model_stat.st_size,
            model_stat.st_mtime_ns,
            model_stat.st_ctime_ns,
        ] != result["model_identity"]:
            raise ValueError("GGUF changed after hashing")
        if (exe_path.stat().st_dev, exe_path.stat().st_ino) != (
            exe_stat.st_dev,
            exe_stat.st_ino,
        ):
            raise ValueError("executable changed after version query")
        result["model_path"] = str(Path(model_path).resolve())
        result["model_identity"] = [
            model_stat.st_dev,
            model_stat.st_ino,
            model_stat.st_size,
            model_stat.st_mtime_ns,
            model_stat.st_ctime_ns,
        ]
        argv_sha256 = hashlib.sha256(
            json.dumps(argv, ensure_ascii=True, separators=(",", ":")).encode()
        ).hexdigest()
        result["process"] = {
            "pid": pid,
            "start_ticks": int(before[0]),
            "exe": before[2],
            "argv_sha256": argv_sha256,
            "exe_identity": [exe_stat.st_dev, exe_stat.st_ino],
        }
        result["argv_custody"] = "proc_observed"
        result["socket_inode"] = socket_inode
        result["endpoint"] = base_url.rstrip("/") + "/completion"
        result["endpoint_kind"] = "llama_completion_json"
        result["transport_method"] = "direct_local_completion_v1"
        result["decision_temperature_scaling"] = "not_asserted_for_json"
        result["server_version"] = version_text
        result["server_build_commit_custody"] = "executable_version"
        return result
    finally:
        os.close(pidfd)
