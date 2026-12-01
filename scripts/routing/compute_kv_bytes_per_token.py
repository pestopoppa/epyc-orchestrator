#!/usr/bin/env python3
"""Exact GGUF-metadata KV bytes-per-token calculator for TB-6 admission control.

Reads GGUF headers with stdlib ``struct`` (no model load, zero inference) and
computes exact ``kv_bytes_per_token`` across ``f16``, ``q8_0``, and ``q4_0`` using
the same per-layer allocation semantics as ``llama.cpp``:

* Hybrid GDN/SSM models (``qwen35``, ``qwen35moe``, ``qwen4exp``): only full-attention
  trunk layers (``(block_count - nextn_predict_layers) // full_attention_interval``)
  allocate unbounded token-growing KV cache.
* ``qwen4exp`` QSA sparse-attention indexer (``llama_memory_hybrid_idx``): allocates an
  additional MQA indexer KV cache per full-attention layer (1 KV head, K width
  ``attention.indexer.key_length`` and V width ``attention.value_length``).
* Looped hybrid SWA + full-attention models (``inkling2_loop``): expands the loop
  core ``[loop.start, loop.end)`` across ``loop.count`` passes and counts ONLY the
  non-SWA (``sliding_window_pattern[il] == False``) visit slots for unbounded
  token-growing KV cache; SWA layers are bounded at ``attention.sliding_window``.
* All-SWA drafters (``dflash`` with all ``sliding_window_pattern`` entries ``True``):
  allocate 0 unbounded token-growing KV layers (bounded by ``attention.sliding_window``).
* Dense / standard MoE models (``qwen3vlmoe``, etc.): all non-nextn layers allocate
  token-growing KV cache.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Exact GGML block byte sizes (ggml/src/ggml-common.h & scripts/server/stack_manifest.py):
#   f32  = 4.0 B/elem
#   f16  = 2.0 B/elem
#   bf16 = 2.0 B/elem
#   q8_0 = 34 / 32 = 1.0625 B/elem (2B fp16 scale + 32B int8)
#   q5_1 = 24 / 32 = 0.75 B/elem
#   q5_0 = 22 / 32 = 0.6875 B/elem
#   q4_1 = 20 / 32 = 0.625 B/elem
#   q4_0 = 18 / 32 = 0.5625 B/elem
GGML_KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _read_gguf_str(fh: Any) -> str:
    length = struct.unpack("<Q", fh.read(8))[0]
    return fh.read(length).decode("utf-8", errors="replace")


def _read_gguf_val(fh: Any, val_type: int, *, skip_large_arrays: bool = True) -> Any:
    if val_type in _SCALAR_STRUCT:
        fmt, size = _SCALAR_STRUCT[val_type]
        return struct.unpack(fmt, fh.read(size))[0]
    if val_type == 8:
        return _read_gguf_str(fh)
    if val_type == 9:
        elem_type = struct.unpack("<I", fh.read(4))[0]
        count = struct.unpack("<Q", fh.read(8))[0]
        if skip_large_arrays and count > 256:
            if elem_type == 8:
                for _ in range(count):
                    n = struct.unpack("<Q", fh.read(8))[0]
                    fh.seek(n, 1)
                return None
            if elem_type in _SCALAR_STRUCT:
                _, size = _SCALAR_STRUCT[elem_type]
                fh.seek(size * count, 1)
                return None
        return [_read_gguf_val(fh, elem_type, skip_large_arrays=skip_large_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {val_type}")


def read_gguf_metadata(gguf_path: Path | str) -> dict[str, Any]:
    """Read non-tokenizer GGUF KV metadata from a GGUF v2/v3 header."""
    path = Path(gguf_path)
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            val_type = struct.unpack("<I", fh.read(4))[0]
            skip_large = key.startswith("tokenizer.")
            val = _read_gguf_val(fh, val_type, skip_large_arrays=skip_large)
            if not key.startswith("tokenizer."):
                meta[key] = val
        return meta


def _arch_key(meta: Mapping[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    return meta.get(f"{arch}.{suffix}", default)


def _int_bytes(elements: float, dtype: str) -> int:
    width = GGML_KV_BYTES_PER_ELEMENT.get(dtype.lower())
    if width is None:
        raise ValueError(f"Unsupported KV cache dtype {dtype!r}")
    exact = elements * width
    rounded = int(round(exact))
    if abs(exact - rounded) > 1e-9:
        raise ValueError(f"Non-integer KV bytes for elements={elements}, dtype={dtype}: {exact}")
    return rounded


def _head_count_kv_value(raw_kv: Any) -> int:
    if isinstance(raw_kv, list):
        if not raw_kv:
            raise ValueError("Empty head_count_kv array")
        if len(set(raw_kv)) != 1:
            raise ValueError(f"Non-uniform head_count_kv across layers: {raw_kv!r}")
        return int(raw_kv[0])
    return int(raw_kv)


@dataclass(frozen=True)
class GgufKvSpec:
    """Exact GGUF-derived KV cache geometry and bytes-per-token constants."""

    path: str
    architecture: str
    block_count: int
    nextn_predict_layers: int
    trunk_layers: int
    expanded_visit_layers: int
    full_attention_layers: int
    swa_layers: int
    sliding_window: int
    full_attention_interval: int | None
    head_count_kv: int
    key_length: int
    value_length: int
    indexer_key_length: int
    trunk_k_elements_per_token: int
    trunk_v_elements_per_token: int
    indexer_k_elements_per_token: int
    indexer_v_elements_per_token: int
    total_elements_per_token: int
    kv_bytes_per_token_f16: int
    kv_bytes_per_token_q8_0: int
    kv_bytes_per_token_q4_0: int
    trunk_kv_bytes_per_token_f16: int
    trunk_kv_bytes_per_token_q8_0: int
    trunk_kv_bytes_per_token_q4_0: int
    indexer_kv_bytes_per_token_f16: int
    indexer_kv_bytes_per_token_q8_0: int
    indexer_kv_bytes_per_token_q4_0: int

    def bytes_per_token(self, kv_k: str = "f16", kv_v: str = "f16") -> int:
        """Return exact KV bytes/token for an arbitrary ``(kv_k, kv_v)`` dtype pair."""
        k_elems = self.trunk_k_elements_per_token + self.indexer_k_elements_per_token
        v_elems = self.trunk_v_elements_per_token + self.indexer_v_elements_per_token
        return _int_bytes(k_elems, kv_k) + _int_bytes(v_elems, kv_v)


def compute_kv_spec_from_metadata(meta: Mapping[str, Any], path: str = "<memory>") -> GgufKvSpec:
    """Compute exact KV cache geometry and bytes/token from parsed GGUF metadata."""
    arch = str(meta.get("general.architecture") or "").strip()
    if not arch:
        raise ValueError(f"{path}: missing general.architecture")

    block_count = int(_arch_key(meta, arch, "block_count", 0))
    if block_count <= 0:
        raise ValueError(f"{path}: invalid {arch}.block_count={block_count}")

    nextn_layers = int(_arch_key(meta, arch, "nextn_predict_layers", 0) or 0)
    trunk_layers = block_count - nextn_layers if nextn_layers > 0 else block_count

    head_count_kv = _head_count_kv_value(_arch_key(meta, arch, "attention.head_count_kv"))
    embd = int(_arch_key(meta, arch, "embedding_length", 0) or 0)
    head_count_raw = _arch_key(meta, arch, "attention.head_count", 0)
    head_count = int(head_count_raw[0] if isinstance(head_count_raw, list) else (head_count_raw or 0))
    fallback_head_dim = embd // head_count if (embd > 0 and head_count > 0) else 0
    key_length = int(_arch_key(meta, arch, "attention.key_length", fallback_head_dim) or fallback_head_dim)
    value_length = int(_arch_key(meta, arch, "attention.value_length", key_length) or key_length)
    if key_length <= 0 or value_length <= 0:
        raise ValueError(f"{path}: invalid key/value lengths ({key_length}, {value_length})")

    full_attn_interval_raw = _arch_key(meta, arch, "full_attention_interval")
    full_attn_interval = int(full_attn_interval_raw) if full_attn_interval_raw is not None else None
    sliding_window = int(_arch_key(meta, arch, "attention.sliding_window", 0) or 0)
    swa_pattern = _arch_key(meta, arch, "attention.sliding_window_pattern")

    # Determine expanded visit layers (inkling2_loop repeats [loop.start, loop.end) loop.count times).
    expanded_visit_layers = trunk_layers
    is_swa_slots: list[bool] | None = None
    if isinstance(swa_pattern, list) and len(swa_pattern) >= trunk_layers:
        base_swa = [bool(x) for x in swa_pattern[:trunk_layers]]
        loop_start = int(_arch_key(meta, arch, "loop.start", 0) or 0)
        loop_end = int(_arch_key(meta, arch, "loop.end", 0) or 0)
        loop_count = int(_arch_key(meta, arch, "loop.count", 1) or 1)
        if loop_count > 1 and loop_end > loop_start:
            core_swa = base_swa[loop_start:loop_end]
            is_swa_slots = list(base_swa) + core_swa * (loop_count - 1)
            expanded_visit_layers = len(is_swa_slots)
        else:
            is_swa_slots = base_swa

    if is_swa_slots is not None:
        swa_layers = sum(1 for x in is_swa_slots if x)
        full_attention_layers = sum(1 for x in is_swa_slots if not x)
    elif full_attn_interval is not None and full_attn_interval > 1:
        # Hybrid GDN/SSM (qwen35, qwen35moe, qwen4exp): every N-th trunk layer is full attention.
        full_attention_layers = trunk_layers // full_attn_interval
        swa_layers = 0
    else:
        full_attention_layers = trunk_layers
        swa_layers = 0

    trunk_k_elems = full_attention_layers * head_count_kv * key_length
    trunk_v_elems = full_attention_layers * head_count_kv * value_length

    # qwen4exp QSA sparse-attention indexer cache (llama_memory_hybrid_idx):
    # 1 KV head per full-attention layer with K dim = indexer.key_length, V dim = value_length.
    indexer_k_len = int(_arch_key(meta, arch, "attention.indexer.key_length", 0) or 0)
    if arch == "qwen4exp" and indexer_k_len > 0:
        indexer_k_elems = full_attention_layers * 1 * indexer_k_len
        indexer_v_elems = full_attention_layers * 1 * value_length
    else:
        indexer_k_elems = 0
        indexer_v_elems = 0

    trunk_elems = trunk_k_elems + trunk_v_elems
    indexer_elems = indexer_k_elems + indexer_v_elems
    total_elems = trunk_elems + indexer_elems

    return GgufKvSpec(
        path=str(path),
        architecture=arch,
        block_count=block_count,
        nextn_predict_layers=nextn_layers,
        trunk_layers=trunk_layers,
        expanded_visit_layers=expanded_visit_layers,
        full_attention_layers=full_attention_layers,
        swa_layers=swa_layers,
        sliding_window=sliding_window,
        full_attention_interval=full_attn_interval,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        indexer_key_length=indexer_k_len,
        trunk_k_elements_per_token=trunk_k_elems,
        trunk_v_elements_per_token=trunk_v_elems,
        indexer_k_elements_per_token=indexer_k_elems,
        indexer_v_elements_per_token=indexer_v_elems,
        total_elements_per_token=total_elems,
        kv_bytes_per_token_f16=_int_bytes(total_elems, "f16"),
        kv_bytes_per_token_q8_0=_int_bytes(total_elems, "q8_0"),
        kv_bytes_per_token_q4_0=_int_bytes(total_elems, "q4_0"),
        trunk_kv_bytes_per_token_f16=_int_bytes(trunk_elems, "f16"),
        trunk_kv_bytes_per_token_q8_0=_int_bytes(trunk_elems, "q8_0"),
        trunk_kv_bytes_per_token_q4_0=_int_bytes(trunk_elems, "q4_0"),
        indexer_kv_bytes_per_token_f16=_int_bytes(indexer_elems, "f16"),
        indexer_kv_bytes_per_token_q8_0=_int_bytes(indexer_elems, "q8_0"),
        indexer_kv_bytes_per_token_q4_0=_int_bytes(indexer_elems, "q4_0"),
    )


def compute_kv_spec_from_gguf(gguf_path: Path | str) -> GgufKvSpec:
    """Read a GGUF file header and return its exact ``GgufKvSpec``."""
    meta = read_gguf_metadata(gguf_path)
    return compute_kv_spec_from_metadata(meta, path=str(gguf_path))


DEFAULT_MODEL_GGUFS: tuple[tuple[str, str], ...] = (
    ("qwen38_27b_q8", "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"),
    (
        "qwen38_27b_dflash2_fc",
        "/mnt/raid0/llm/models/dflash/df2-11-20261101/Qwen3.8-27B-DFlash2-fc-Q8_0-rest-Q4_K_M.gguf",
    ),
    ("qwen38_27b_dflash2_q8", "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"),
    (
        "inkling2_mini_iq3s",
        "/mnt/raid0/llm/tmp/c26-campaign-20261130/Inkling-2-Mini-GSQ-RCO-IQ3_S-hip100.gguf",
    ),
    (
        "qwen38_flash_next_ud_iq4xs",
        "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
    ),
    ("qwen36_35b_a3b_mtp_q8", "/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf"),
    (
        "qwen3_vl_30b_a3b_q4km",
        "/mnt/raid0/llm/models/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF/Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf",
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute exact GGUF kv_bytes_per_token constants.")
    parser.add_argument("paths", nargs="*", help="GGUF paths (defaults to active fleet models)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    targets: list[tuple[str, str]]
    if args.paths:
        targets = [(Path(p).stem, p) for p in args.paths]
    else:
        targets = list(DEFAULT_MODEL_GGUFS)

    results: dict[str, Any] = {}
    for label, path in targets:
        p = Path(path)
        if not p.exists():
            results[label] = {"path": str(p), "missing": True}
            continue
        spec = compute_kv_spec_from_gguf(p)
        results[label] = asdict(spec)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for label, row in results.items():
            if row.get("missing"):
                print(f"{label}: MISSING ({row['path']})")
                continue
            print(
                f"{label} ({row['architecture']}, full_attn={row['full_attention_layers']}/"
                f"visit={row['expanded_visit_layers']}, swa={row['swa_layers']}): "
                f"f16={row['kv_bytes_per_token_f16']} "
                f"q8_0={row['kv_bytes_per_token_q8_0']} "
                f"q4_0={row['kv_bytes_per_token_q4_0']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
