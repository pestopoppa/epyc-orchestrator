"""MIT GGUF decision-metadata & non-causal header grafting (TD19-PROVENANCE-AND-GRAFT-1).

Vendors the zero-requantization MIT GGUF header grafting recipe from
``waseigo/elephant-1-decision-GGUF`` (``graft_decision_metadata.py``,
``graft_noncausal.py``, ``systemone.jinja``) in pure Python (no external
``gguf`` wheel required), pinned strictly to ``enable_thinking=False`` and
compatible with ``src/typed_decisions/decision_backend_pin.py``.

Design invariants:
  * Header grafting replaces ``--override-kv`` (banned by
    ``decision_backend_pin.py``) so ``<arch>.attention.causal``,
    ``<arch>.decision.*``, and ``tokenizer.chat_template.systemone`` are
    cryptographically bound to the GGUF SHA-256.
  * Strictly pinned to ``enable_thinking=False`` (never enables chain-of-thought
    thinking in grafted decision metadata or templates).
  * Never adopts ROCmFPX / ROCmFP4 custom quantization types: only stock
    ``llama.cpp`` GGML tensor types are permitted.
  * Never requantizes or mutates tensor bytes: tensor info entries and raw
    tensor payloads are copied verbatim with SHA-256 verification.
  * Enforces KnowLine folded-RMSNorm temperature guards: a folded-norm model
    may never be grafted with non-identity external decision temperatures.

License: MIT (grafting logic and ``systemone.jinja`` vendored from MIT-licensed
``waseigo/elephant-1-decision-GGUF`` and ``baselabs/elephant-1``).
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from src.typed_decisions.decision_backend_pin import (
    detect_folded_norm_temperature,
    guard_folded_norm_temperature,
    read_decision_metadata,
)
from src.typed_decisions.native import canonicalize_json_utf8

__all__ = [
    "ENABLE_THINKING_FALSE_SYSTEMONE_TEMPLATE",
    "FORBIDDEN_QUANT_MARKERS",
    "GGUF_DEFAULT_ALIGNMENT",
    "GRAFTED_HEADER_PARITY_MAX_DELTA",
    "STANDARD_GGML_TENSOR_TYPES",
    "WASEIGO_SYSTEMONE_TEMPLATE",
    "GGUFHeader",
    "GGUFMetadataEntry",
    "GGUFTensorInfo",
    "GGUFValueType",
    "GraftReceipt",
    "ParityCheckResult",
    "UnsupportedQuantTypeError",
    "graft_decision_gguf",
    "pin_chat_template_enable_thinking_false",
    "read_gguf_header",
    "render_systemone_template",
    "verify_grafted_header_parity",
    "write_synthetic_gguf",
]

GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = (2, 3)
GGUF_DEFAULT_ALIGNMENT = 32
GRAFTED_HEADER_PARITY_MAX_DELTA = 0.004
_COPY_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_STRING_BYTES = 16 * 1024 * 1024
_MAX_KV_COUNT = 1_000_000
_MAX_TENSOR_COUNT = 1_000_000
_MAX_ARRAY_COUNT = 100_000_000


class GGUFValueType(IntEnum):
    """Canonical GGUF metadata value type IDs (llama.cpp ``gguf.h``)."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_SCALAR_FORMATS: dict[int, str] = {
    GGUFValueType.UINT8: "B",
    GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H",
    GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I",
    GGUFValueType.INT32: "i",
    GGUFValueType.FLOAT32: "f",
    GGUFValueType.BOOL: "?",
    GGUFValueType.UINT64: "Q",
    GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT64: "d",
}

# Stock llama.cpp GGMLQuantizationType IDs (production-consolidated-v10 gguf/constants.py).
# Custom fork types (e.g., ROCmFPX / ROCmFP4) outside this table are refused.
STANDARD_GGML_TENSOR_TYPES: frozenset[int] = frozenset(
    {
        0,   # F32
        1,   # F16
        2,   # Q4_0
        3,   # Q4_1
        6,   # Q5_0
        7,   # Q5_1
        8,   # Q8_0
        9,   # Q8_1
        10,  # Q2_K
        11,  # Q3_K
        12,  # Q4_K
        13,  # Q5_K
        14,  # Q6_K
        15,  # Q8_K
        16,  # IQ2_XXS
        17,  # IQ2_XS
        18,  # IQ3_XXS
        19,  # IQ1_S
        20,  # IQ4_NL
        21,  # IQ3_S
        22,  # IQ2_S
        23,  # IQ4_XS
        24,  # I8
        25,  # I16
        26,  # I32
        27,  # I64
        28,  # F64
        29,  # IQ1_M
        30,  # BF16
        34,  # TQ1_0
        35,  # TQ2_0
        39,  # MXFP4
        40,  # NVFP4
        41,  # Q1_0
        42,  # Q2_0
    }
)

FORBIDDEN_QUANT_MARKERS: tuple[str, ...] = (
    "rocmfpx",
    "rocmfp4",
    "q4_0_rocmfp4",
    "q6_0_rocmfpx",
    "q8_0_rocmfpx",
    "q3_0_rocmfpx",
)

# Byte-exact MIT template vendored from waseigo/elephant-1-decision-GGUF/systemone.jinja.
# Synthesizes A-Z/a-z option letters locally (OPENJEV does not pass o.label) and emits
# explicit {{ '\n' }} newlines for llama.cpp minja parity.
WASEIGO_SYSTEMONE_TEMPLATE = (
    "{% set letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' %}<|im_start|>system\n"
    "Apply the question to the state. Choose exactly one of the listed options. Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>\n"
    "<|im_start|>user\n"
    "{% for image in images %}{{ image }}{% endfor %}<state>\n"
    "{{ state if state is string else state | tojson(indent=2) }}\n"
    "</state>{{ '\\n\\n' }}{% if type == 'score' %}Rate the state:{% else %}Question:{% endif %} "
    "{% if instructions %}{{ instructions }}{% elif type == 'score' %}Which level describes the state?"
    "{% elif type == 'noul' %}Is the statement true, or is the answer to the question yes?"
    "{% else %}Which option applies to the state?{% endif %}{{ '\\n\\n' }}Options:{{ '\\n' }}"
    "{% for o in options %}{{ letters[loop.index0] }}. {% if type == 'score' %}level {{ o.key }}"
    "{% if o.description %}: {{ o.description }}{% endif %}{% elif type == 'noul' %}"
    "{% if o.key == 'true' %}yes{% else %}no{% endif %}: {% if o.description %}{{ o.description }}"
    "{% elif o.key == 'true' %}the statement is true / the answer is yes"
    "{% else %}the statement is false / the answer is no{% endif %}{% else %}{{ o.key }}"
    "{% if o.description %}: {{ o.description }}{% endif %}{% endif %}{{ '\\n' }}{% endfor %}{{ '\\n' }}"
    "Answer with one {% if options|length <= 26 %}letter{% else %}label{% endif %}: "
    "{% for o in options %}{{ letters[loop.index0] }}{% if not loop.last %}, {% endif %}{% endfor %}.<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>{{ '\\n' }}\n"
)

# MIT systemone template explicitly pinned to enable_thinking=false (closed empty <think> block,
# matching Qwen3.5 chat_template.jinja when enable_thinking is false).
ENABLE_THINKING_FALSE_SYSTEMONE_TEMPLATE = (
    "{% set enable_thinking = false %}"
    "{% set letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz' %}<|im_start|>system\n"
    "Apply the question to the state. Choose exactly one of the listed options. Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>\n"
    "<|im_start|>user\n"
    "{% for image in images %}{{ image }}{% endfor %}<state>\n"
    "{{ state if state is string else state | tojson(indent=2) }}\n"
    "</state>{{ '\\n\\n' }}{% if type == 'score' %}Rate the state:{% else %}Question:{% endif %} "
    "{% if instructions %}{{ instructions }}{% elif type == 'score' %}Which level describes the state?"
    "{% elif type == 'noul' %}Is the statement true, or is the answer to the question yes?"
    "{% else %}Which option applies to the state?{% endif %}{{ '\\n\\n' }}Options:{{ '\\n' }}"
    "{% for o in options %}{{ letters[loop.index0] }}. {% if type == 'score' %}level {{ o.key }}"
    "{% if o.description %}: {{ o.description }}{% endif %}{% elif type == 'noul' %}"
    "{% if o.key == 'true' %}yes{% else %}no{% endif %}: {% if o.description %}{{ o.description }}"
    "{% elif o.key == 'true' %}the statement is true / the answer is yes"
    "{% else %}the statement is false / the answer is no{% endif %}{% else %}{{ o.key }}"
    "{% if o.description %}: {{ o.description }}{% endif %}{% endif %}{{ '\\n' }}{% endfor %}{{ '\\n' }}"
    "Answer with one {% if options|length <= 26 %}letter{% else %}label{% endif %}: "
    "{% for o in options %}{{ letters[loop.index0] }}{% if not loop.last %}, {% endif %}{% endfor %}.<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>{{ '\\n\\n' }}</think>{{ '\\n\\n' }}"
)


class UnsupportedQuantTypeError(ValueError):
    """Raised when a GGUF carries non-standard or ROCmFPX custom quantization types."""


@dataclass(frozen=True)
class GGUFMetadataEntry:
    """One parsed GGUF KV metadata entry plus its exact serialized value bytes."""

    key: str
    value_type: int
    value: Any
    raw_value_bytes: bytes


@dataclass(frozen=True)
class GGUFTensorInfo:
    """One GGUF tensor table entry."""

    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass(frozen=True)
class GGUFHeader:
    """Parsed GGUF v2/v3 file header, metadata, tensor table, and data offsets."""

    version: int
    alignment: int
    metadata: tuple[GGUFMetadataEntry, ...]
    tensors: tuple[GGUFTensorInfo, ...]
    tensor_data_offset: int
    file_size: int

    def metadata_map(self) -> dict[str, Any]:
        return {entry.key: entry.value for entry in self.metadata}


@dataclass(frozen=True)
class GraftReceipt:
    """Cryptographic provenance receipt for a lossless GGUF header graft."""

    src_path: str
    out_path: str
    architecture: str
    attention_causal: bool
    decision_type: str
    enable_thinking: bool
    temperatures: Mapping[str, float]
    folded_norm_temperature: float | None
    systemone_template_sha256: str
    tensor_count: int
    tensor_data_sha256: str
    src_sha256: str
    out_sha256: str
    header_delta_bytes: int


@dataclass(frozen=True)
class ParityCheckResult:
    """Result of comparing reference vs grafted-header decision probabilities."""

    passed: bool
    max_abs_delta: float
    threshold: float
    per_key_delta: Mapping[str, float]


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError("truncated GGUF file")
    return buf


def _read_fmt(f, fmt: str) -> Any:
    return struct.unpack("<" + fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def _pack_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _read_string(f) -> str:
    n = _read_fmt(f, "Q")
    if n > _MAX_STRING_BYTES:
        raise ValueError("GGUF string exceeds metadata bound")
    return _read_exact(f, n).decode("utf-8")


def _encode_value(value: Any, value_type: int, element_type: int | None = None) -> bytes:
    """Serialize a typed GGUF KV value."""
    if value_type in _SCALAR_FORMATS:
        fmt = _SCALAR_FORMATS[value_type]
        if value_type == GGUFValueType.BOOL:
            if not isinstance(value, bool):
                raise ValueError(f"GGUF BOOL value must be bool, got {type(value).__name__}")
        elif value_type in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"GGUF float value must be finite number, got {value!r}")
            value = float(value)
        else:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"GGUF integer value must be int, got {value!r}")
        return struct.pack("<" + fmt, value)
    if value_type == GGUFValueType.STRING:
        if not isinstance(value, str):
            raise ValueError(f"GGUF STRING value must be str, got {type(value).__name__}")
        return _pack_string(value)
    if value_type == GGUFValueType.ARRAY:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
            raise ValueError("GGUF ARRAY value must be a sequence")
        if element_type is None:
            if not value:
                raise ValueError("element_type is required for empty GGUF ARRAY")
            first = value[0]
            if isinstance(first, str):
                element_type = GGUFValueType.STRING
            elif isinstance(first, bool):
                element_type = GGUFValueType.BOOL
            elif isinstance(first, int):
                element_type = GGUFValueType.INT32
            elif isinstance(first, float):
                element_type = GGUFValueType.FLOAT32
            else:
                raise ValueError(f"unsupported GGUF array element type: {type(first).__name__}")
        parts = [struct.pack("<IQ", int(element_type), len(value))]
        for item in value:
            parts.append(_encode_value(item, int(element_type)))
        return b"".join(parts)
    raise ValueError(f"unsupported GGUF value type: {value_type!r}")


def _read_value_with_raw(f, kind: int, depth: int = 0) -> tuple[Any, bytes]:
    start = f.tell()
    if kind in _SCALAR_FORMATS:
        fmt = _SCALAR_FORMATS[kind]
        raw = _read_exact(f, struct.calcsize(fmt))
        return struct.unpack("<" + fmt, raw)[0], raw
    if kind == GGUFValueType.STRING:
        raw_len = _read_exact(f, 8)
        n = struct.unpack("<Q", raw_len)[0]
        if n > _MAX_STRING_BYTES:
            raise ValueError("GGUF string exceeds metadata bound")
        raw_str = _read_exact(f, n)
        return raw_str.decode("utf-8"), raw_len + raw_str
    if kind == GGUFValueType.ARRAY and depth < 4:
        elem_kind = _read_fmt(f, "I")
        count = _read_fmt(f, "Q")
        if count > _MAX_ARRAY_COUNT:
            raise ValueError("GGUF array exceeds metadata bound")
        if elem_kind in _SCALAR_FORMATS:
            elem_size = struct.calcsize(_SCALAR_FORMATS[elem_kind])
            total_bytes = elem_size * count
            f.seek(total_bytes, os.SEEK_CUR)
            end = f.tell()
            f.seek(start)
            raw = _read_exact(f, end - start)
            parsed: Any = None
            if count <= 1024:
                parsed = [
                    struct.unpack_from("<" + _SCALAR_FORMATS[elem_kind], raw, 12 + i * elem_size)[0]
                    for i in range(count)
                ]
            return parsed, raw
        items: list[Any] = []
        keep_items = elem_kind == GGUFValueType.STRING and count <= 1024
        for _ in range(count):
            val, _ = _read_value_with_raw(f, elem_kind, depth + 1)
            if keep_items:
                items.append(val)
        end = f.tell()
        f.seek(start)
        raw = _read_exact(f, end - start)
        return (items if keep_items else None), raw
    raise ValueError(f"unknown or excessively nested GGUF metadata type: {kind}")


def read_gguf_header(path: str | Path) -> GGUFHeader:
    """Parse a GGUF v2/v3 header, metadata KV table, and tensor info table."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as f:
        if _read_exact(f, 4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        version = _read_fmt(f, "I")
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count = _read_fmt(f, "Q")
        kv_count = _read_fmt(f, "Q")
        if tensor_count > _MAX_TENSOR_COUNT:
            raise ValueError("GGUF tensor count exceeds bound")
        if kv_count > _MAX_KV_COUNT:
            raise ValueError("GGUF metadata count exceeds bound")

        seen_keys: set[str] = set()
        entries: list[GGUFMetadataEntry] = []
        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(kv_count):
            key = _read_string(f)
            if key in seen_keys:
                raise ValueError(f"duplicate GGUF metadata key: {key!r}")
            seen_keys.add(key)
            vtype = _read_fmt(f, "I")
            val, raw = _read_value_with_raw(f, vtype)
            entries.append(GGUFMetadataEntry(key=key, value_type=vtype, value=val, raw_value_bytes=raw))
            if key == "general.alignment" and isinstance(val, int) and not isinstance(val, bool):
                if val <= 0 or (val & (val - 1)) != 0:
                    raise ValueError(f"invalid general.alignment: {val}")
                alignment = val

        tensors: list[GGUFTensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = _read_fmt(f, "I")
            if n_dims > 8:
                raise ValueError(f"tensor {name!r} has excessive n_dims={n_dims}")
            dims = tuple(_read_fmt(f, "Q") for _ in range(n_dims))
            ggml_type = _read_fmt(f, "I")
            offset = _read_fmt(f, "Q")
            tensors.append(GGUFTensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))

        header_end = f.tell()
        if header_end > file_size:
            raise ValueError("truncated GGUF header")
        aligned_end = _align_up(header_end, alignment)
        tensor_data_offset = aligned_end if aligned_end <= file_size else header_end

    return GGUFHeader(
        version=version,
        alignment=alignment,
        metadata=tuple(entries),
        tensors=tuple(tensors),
        tensor_data_offset=tensor_data_offset,
        file_size=file_size,
    )


def _reject_rocmfpx_quant_types(header: GGUFHeader, src_path: Path) -> None:
    """Refuse ROCmFPX / ROCmFP4 custom quant types (non-goal guard)."""
    lower_name = src_path.name.lower()
    for marker in FORBIDDEN_QUANT_MARKERS:
        if marker in lower_name:
            raise UnsupportedQuantTypeError(
                f"ROCmFPX custom quant GGUFs are not supported: {src_path.name!r}"
            )
    for entry in header.metadata:
        if isinstance(entry.value, str):
            val_lower = entry.value.lower()
            for marker in FORBIDDEN_QUANT_MARKERS:
                if marker in val_lower:
                    raise UnsupportedQuantTypeError(
                        f"ROCmFPX custom quant marker {marker!r} found in metadata {entry.key!r}"
                    )
    for tensor in header.tensors:
        if tensor.ggml_type not in STANDARD_GGML_TENSOR_TYPES:
            raise UnsupportedQuantTypeError(
                f"tensor {tensor.name!r} uses non-standard / custom GGML quant type id "
                f"{tensor.ggml_type} (ROCmFPX / custom quant types are refused)"
            )


def pin_chat_template_enable_thinking_false(template: str) -> str:
    """Pin an existing Jinja chat template to ``enable_thinking = false``."""
    pin_prefix = "{%- set enable_thinking = false -%}"
    if template.startswith(pin_prefix) or "{% set enable_thinking = false %}" in template:
        return template
    return pin_prefix + template


def write_synthetic_gguf(
    path: str | Path,
    metadata: Sequence[tuple[str, int, Any]] | Mapping[str, tuple[int, Any]],
    tensors: Sequence[tuple[str, Sequence[int], int, bytes]] = (),
    *,
    version: int = 3,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a spec-compliant GGUF v2/v3 file (for fixtures and unit tests).

    Args:
        path: Output file path.
        metadata: Sequence of ``(key, GGUFValueType, value)`` or dict ``key -> (type, value)``.
        tensors: Sequence of ``(name, dims, ggml_type, raw_bytes)`` aligned to ``alignment``.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, int, Any]] = (
        [(k, v[0], v[1]) for k, v in metadata.items()]
        if isinstance(metadata, Mapping)
        else list(metadata)
    )
    tensor_blobs: list[bytes] = []
    tensor_infos: list[tuple[str, tuple[int, ...], int, int]] = []
    rel_offset = 0
    for name, dims, ggml_type, payload in tensors:
        rel_offset = _align_up(rel_offset, alignment)
        tensor_infos.append((name, tuple(int(d) for d in dims), int(ggml_type), rel_offset))
        pad = _align_up(len(payload), alignment) - len(payload)
        tensor_blobs.append(payload + (b"\x00" * pad))
        rel_offset += len(payload) + pad

    with out.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", int(version), len(tensor_infos), len(items)))
        for key, vtype, val in items:
            f.write(_pack_string(key))
            f.write(struct.pack("<I", int(vtype)))
            if int(vtype) == GGUFValueType.ARRAY and isinstance(val, tuple) and len(val) == 2:
                elem_type, seq = val
                f.write(_encode_value(seq, GGUFValueType.ARRAY, element_type=int(elem_type)))
            else:
                f.write(_encode_value(val, int(vtype)))
        for name, dims, ggml_type, offset in tensor_infos:
            f.write(_pack_string(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ggml_type, offset))
        if tensor_blobs:
            pad_hdr = _align_up(f.tell(), alignment) - f.tell()
            if pad_hdr:
                f.write(b"\x00" * pad_hdr)
            for blob in tensor_blobs:
                f.write(blob)
    return out


def graft_decision_gguf(
    src_path: str | Path,
    out_path: str | Path,
    *,
    arch: str | None = None,
    attention_causal: bool = False,
    decision_type: str = "openjev",
    temperatures: Mapping[str, float] | None = None,
    folded_norm_temperature: float | None = None,
    template: str | None = None,
    template_profile: str = "enable_thinking_false",
    enable_thinking: bool = False,
    pin_base_chat_template: bool = True,
) -> GraftReceipt:
    """Losslessly graft decision metadata and ``<arch>.attention.causal`` onto a GGUF.

    Strictly pinned to ``enable_thinking=False``: passing ``enable_thinking=True``
    fails closed. Refuses ROCmFPX custom quant types and folded-RMSNorm double
    scaling. Copies all tensor bytes verbatim with SHA-256 verification.
    """
    if enable_thinking is not False:
        raise ValueError(
            "GGUF decision header grafting is strictly pinned to enable_thinking=False"
        )
    if not isinstance(attention_causal, bool):
        raise ValueError("attention_causal must be a bool")
    if not isinstance(decision_type, str) or not decision_type.strip():
        raise ValueError("decision_type must be a non-empty string")

    src = Path(src_path)
    out = Path(out_path)
    if src.resolve() == out.resolve():
        raise ValueError("out_path must be distinct from src_path for atomic lossless grafting")

    header = read_gguf_header(src)
    _reject_rocmfpx_quant_types(header, src)
    meta_map = header.metadata_map()

    detected_arch = meta_map.get("general.architecture")
    if not isinstance(detected_arch, str) or not detected_arch:
        raise ValueError("source GGUF missing general.architecture")
    target_arch = detected_arch if arch is None else arch
    if not isinstance(target_arch, str) or not target_arch:
        raise ValueError("arch must be a non-empty string")

    if template is not None:
        systemone_template = template
    elif template_profile == "enable_thinking_false":
        systemone_template = ENABLE_THINKING_FALSE_SYSTEMONE_TEMPLATE
    elif template_profile == "waseigo_openjev":
        systemone_template = WASEIGO_SYSTEMONE_TEMPLATE
    else:
        raise ValueError(
            f"unknown template_profile {template_profile!r}; expected 'enable_thinking_false' or 'waseigo_openjev'"
        )

    if "enable_thinking = true" in systemone_template.lower() or "enable_thinking=true" in systemone_template.lower():
        raise ValueError("grafted template must not set enable_thinking=true")

    temps = {"choice": 1.0, "score": 1.0, "noul": 1.0}
    if temperatures is not None:
        for qtype, val in temperatures.items():
            if qtype not in ("choice", "score", "noul"):
                raise ValueError(f"unsupported decision temperature kind: {qtype!r}")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0:
                raise ValueError(f"invalid temperature for {qtype!r}: {val!r}")
            temps[qtype] = float(val)

    resolved_folded_t = detect_folded_norm_temperature(
        meta_map, model_path=src, explicit_folded_temperature=folded_norm_temperature
    )
    decision_temp_kv = {f"{target_arch}.decision.temperature.{k}": v for k, v in temps.items()}
    guard_folded_norm_temperature(resolved_folded_t, decision_temp_kv)

    existing_named = meta_map.get("tokenizer.chat_templates")
    named_templates = (
        list(existing_named)
        if isinstance(existing_named, list) and all(isinstance(x, str) for x in existing_named)
        else []
    )
    if "systemone" not in named_templates:
        named_templates.append("systemone")

    graft_entries: dict[str, tuple[int, bytes]] = {
        "general.architecture": (
            GGUFValueType.STRING,
            _encode_value(target_arch, GGUFValueType.STRING),
        ),
        f"{target_arch}.attention.causal": (
            GGUFValueType.BOOL,
            _encode_value(attention_causal, GGUFValueType.BOOL),
        ),
        f"{target_arch}.decision.type": (
            GGUFValueType.STRING,
            _encode_value(decision_type, GGUFValueType.STRING),
        ),
        f"{target_arch}.decision.enable_thinking": (
            GGUFValueType.BOOL,
            _encode_value(False, GGUFValueType.BOOL),
        ),
        "tokenizer.chat_templates": (
            GGUFValueType.ARRAY,
            _encode_value(named_templates, GGUFValueType.ARRAY, element_type=GGUFValueType.STRING),
        ),
        "tokenizer.chat_template.systemone": (
            GGUFValueType.STRING,
            _encode_value(systemone_template, GGUFValueType.STRING),
        ),
    }
    for qtype, temp_val in temps.items():
        graft_entries[f"{target_arch}.decision.temperature.{qtype}"] = (
            GGUFValueType.FLOAT32,
            _encode_value(temp_val, GGUFValueType.FLOAT32),
        )
    if resolved_folded_t is not None:
        graft_entries[f"{target_arch}.decision.folded_temperature"] = (
            GGUFValueType.FLOAT32,
            _encode_value(resolved_folded_t, GGUFValueType.FLOAT32),
        )
    if pin_base_chat_template and isinstance(meta_map.get("tokenizer.chat_template"), str):
        pinned_base = pin_chat_template_enable_thinking_false(meta_map["tokenizer.chat_template"])
        graft_entries["tokenizer.chat_template"] = (
            GGUFValueType.STRING,
            _encode_value(pinned_base, GGUFValueType.STRING),
        )

    out_kv: list[tuple[str, int, bytes]] = []
    written_keys: set[str] = set()
    for entry in header.metadata:
        if entry.key in graft_entries:
            vtype, raw = graft_entries[entry.key]
            out_kv.append((entry.key, vtype, raw))
            written_keys.add(entry.key)
        else:
            out_kv.append((entry.key, entry.value_type, entry.raw_value_bytes))
            written_keys.add(entry.key)
    for key, (vtype, raw) in graft_entries.items():
        if key not in written_keys:
            out_kv.append((key, vtype, raw))

    src_file_hasher = hashlib.sha256()
    with src.open("rb") as f_src:
        for block in iter(lambda: f_src.read(_COPY_CHUNK_BYTES), b""):
            src_file_hasher.update(block)

    out.parent.mkdir(parents=True, exist_ok=True)
    src_tensor_hasher = hashlib.sha256()
    dst_tensor_hasher = hashlib.sha256()
    tensor_bytes_len = max(0, header.file_size - header.tensor_data_offset)

    with src.open("rb") as f_src, out.open("wb") as f_out:
        f_out.write(GGUF_MAGIC)
        f_out.write(struct.pack("<IQQ", header.version, len(header.tensors), len(out_kv)))
        for key, vtype, raw_val in out_kv:
            f_out.write(_pack_string(key))
            f_out.write(struct.pack("<I", int(vtype)))
            f_out.write(raw_val)
        for tensor in header.tensors:
            f_out.write(_pack_string(tensor.name))
            f_out.write(struct.pack("<I", len(tensor.dims)))
            for d in tensor.dims:
                f_out.write(struct.pack("<Q", d))
            f_out.write(struct.pack("<IQ", tensor.ggml_type, tensor.offset))

        if tensor_bytes_len > 0:
            pad_len = _align_up(f_out.tell(), header.alignment) - f_out.tell()
            if pad_len:
                f_out.write(b"\x00" * pad_len)
            f_src.seek(header.tensor_data_offset)
            remaining = tensor_bytes_len
            while remaining > 0:
                chunk = f_src.read(min(_COPY_CHUNK_BYTES, remaining))
                if not chunk:
                    raise ValueError("unexpected EOF while copying GGUF tensor payload")
                src_tensor_hasher.update(chunk)
                f_out.write(chunk)
                dst_tensor_hasher.update(chunk)
                remaining -= len(chunk)

    assert src_tensor_hasher.hexdigest() == dst_tensor_hasher.hexdigest()

    # Post-write round-trip verification via both gguf_graft and decision_backend_pin.
    check_header = read_gguf_header(out)
    if [t.name for t in check_header.tensors] != [t.name for t in header.tensors]:
        raise ValueError("grafted GGUF tensor list diverged from source")
    if [t.ggml_type for t in check_header.tensors] != [t.ggml_type for t in header.tensors]:
        raise ValueError("grafted GGUF tensor quant types diverged from source")
    check_pin = read_decision_metadata(out)
    if check_pin["attention_causal"] is not attention_causal:
        raise ValueError("grafted GGUF attention.causal failed round-trip verification")
    if check_pin["decision_enable_thinking"] is not False:
        raise ValueError("grafted GGUF decision.enable_thinking=False failed round-trip verification")
    if check_pin["decision_type"] != decision_type:
        raise ValueError("grafted GGUF decision.type failed round-trip verification")

    out_file_hasher = hashlib.sha256()
    with out.open("rb") as f_out_read:
        for block in iter(lambda: f_out_read.read(_COPY_CHUNK_BYTES), b""):
            out_file_hasher.update(block)

    return GraftReceipt(
        src_path=str(src.resolve()),
        out_path=str(out.resolve()),
        architecture=target_arch,
        attention_causal=attention_causal,
        decision_type=decision_type,
        enable_thinking=False,
        temperatures=dict(temps),
        folded_norm_temperature=resolved_folded_t,
        systemone_template_sha256=hashlib.sha256(systemone_template.encode("utf-8")).hexdigest(),
        tensor_count=len(check_header.tensors),
        tensor_data_sha256=dst_tensor_hasher.hexdigest(),
        src_sha256=src_file_hasher.hexdigest(),
        out_sha256=out_file_hasher.hexdigest(),
        header_delta_bytes=out.stat().st_size - src.stat().st_size,
    )


def render_systemone_template(
    template: str,
    *,
    state: str | Mapping[str, Any] | Sequence[Any],
    question_type: str,
    instructions: str | None = None,
    options: Sequence[Mapping[str, Any]] = (),
    images: Sequence[str] = (),
) -> str:
    """Render a ``systemone.jinja`` template with UTF-8 ordered JSON ``tojson`` filter."""
    import jinja2

    env = jinja2.Environment(
        autoescape=False,
        trim_blocks=False,
        lstrip_blocks=False,
    )
    env.filters["tojson"] = lambda val, indent=None: canonicalize_json_utf8(val, indent=indent)
    compiled = env.from_string(template)
    return compiled.render(
        state=state,
        type=question_type,
        instructions=instructions or "",
        options=list(options),
        images=list(images),
    )


def verify_grafted_header_parity(
    reference_probs: Mapping[str, float],
    grafted_probs: Mapping[str, float],
    *,
    max_delta: float = GRAFTED_HEADER_PARITY_MAX_DELTA,
) -> ParityCheckResult:
    """Verify grafted-header probability parity against a reference distribution.

    Checks exact candidate key equality, finiteness, and
    ``max_k |p_graft[k] - p_ref[k]| <= max_delta`` (default ``0.004``).
    """
    if isinstance(max_delta, bool) or not isinstance(max_delta, (int, float)) or not math.isfinite(float(max_delta)) or float(max_delta) < 0:
        raise ValueError(f"max_delta must be finite and >= 0, got {max_delta!r}")
    ref_keys = set(reference_probs)
    graft_keys = set(grafted_probs)
    if not ref_keys or ref_keys != graft_keys:
        raise ValueError(
            f"parity key mismatch: reference={sorted(ref_keys)} vs grafted={sorted(graft_keys)}"
        )
    deltas: dict[str, float] = {}
    for key in sorted(ref_keys):
        r_val = float(reference_probs[key])
        g_val = float(grafted_probs[key])
        if not (math.isfinite(r_val) and math.isfinite(g_val)):
            raise ValueError(f"non-finite probability for key {key!r}")
        deltas[key] = abs(g_val - r_val)
    max_abs = max(deltas.values())
    return ParityCheckResult(
        passed=max_abs <= float(max_delta),
        max_abs_delta=max_abs,
        threshold=float(max_delta),
        per_key_delta=deltas,
    )
