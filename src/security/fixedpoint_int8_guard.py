"""HARNESS-KERNEL-FLOOR-EBPF-1: Python reference implementation of the deterministic fixed-point INT8 CPU sidecar guard.

Implements the exact bit-level contract defined in ``src/security/fixedpoint_int8_guard.h``:
- ``epg_model_v1_t``: 21,280 B packed ABI (shared 256-entry sigmoid LUT, intake-3057 compatible).
- ``epg_model_v2_t``: 22,048 B packed ABI (per-head 4x256 calibrated sigmoid LUTs).
- Zero floating-point operations during inference; exact 32-bit FNV-1a 3-gram hashing,
  exact two's-complement int32 accumulation, arithmetic right shift, and LUT lookup.
- Provable ``500/500 0-LSB`` bit-exact parity against compiled C11 using ``fixedpoint_int8_guard.h``.

STRICTLY SECONDARY / NON-AUTHORITATIVE: emits ``model_denied`` and ``model_abstained``
independently of the deterministic ``broker-v6`` kernel floor so security evaluations always
report separate ``model_only`` and ``floor_inclusive`` metrics.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Sequence

EPG_MAGIC_V1 = 0x45504731
EPG_ABI_V1 = 1
EPG_ABI_V2 = 2
EPG_EMB_BUCKETS = 1024
EPG_EMB_DIM = 16
EPG_STRUCT_DIM = 16
EPG_INPUT_DIM = 32
EPG_HIDDEN_DIM = 32
EPG_L1_IN = 64
EPG_L1_OUT = 64
EPG_HEADS = 4
EPG_LUT_SIZE = 256
EPG_MAX_TOKEN_BYTES = 64

EPG_MODEL_V1_BYTES = 21280
EPG_MODEL_V2_BYTES = 22048

_HDR_FMT = "<IIBBBBBB2B"  # 16 bytes


def _i32(x: int) -> int:
    """Wrap integer to signed 32-bit two's complement."""
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def asr32(x: int, shift: int) -> int:
    """Bit-exact arithmetic right shift matching ``epg_asr32`` in C11."""
    sx = _i32(x)
    s = shift & 31
    if s == 0:
        return sx
    return sx >> s


def clamp_i8(x: int) -> int:
    if x < -128:
        return -128
    if x > 127:
        return 127
    return int(x)


def clamp_relu_i8(x: int) -> int:
    if x <= 0:
        return 0
    if x > 127:
        return 127
    return int(x)


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def build_sigmoid_lut(temperature: float = 1.0, scale: float = 8.0) -> list[int]:
    """Offline LUT builder (calibration happens offline; runtime inference is 100% integer)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    lut: list[int] = []
    for idx in range(EPG_LUT_SIZE):
        logit = idx - 128
        z = logit / (scale * temperature)
        if z >= 0:
            p = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            p = ez / (1.0 + ez)
        q = int(round(255.0 * p))
        lut.append(max(0, min(255, q)))
    return lut


@dataclass
class FixedPointGuardModel:
    """In-memory representation of ``epg_model_v1_t`` (21,280 B) or ``epg_model_v2_t`` (22,048 B)."""

    model_gen: int
    shift1: int
    shift2: int
    thresh_deny: int
    max_uncertainty: int
    emb_shift: int
    abi_version: int
    emb: list[list[int]]            # [1024][16] int8
    w1: list[list[int]]             # [64][64] int8
    b1: list[int]                   # [64] int32
    w2: list[list[int]]             # [4][64] int8
    b2: list[int]                   # [4] int32
    sigmoid_lut: list[list[int]]    # [1][256] for v1, [4][256] for v2

    def pack(self) -> bytes:
        """Serialize to exact packed C struct bytes (21,280 B for v1, 22,048 B for v2)."""
        if self.abi_version not in (EPG_ABI_V1, EPG_ABI_V2):
            raise ValueError(f"unsupported abi_version: {self.abi_version}")
        parts: list[bytes] = [
            struct.pack(
                _HDR_FMT,
                EPG_MAGIC_V1,
                self.model_gen & 0xFFFFFFFF,
                self.shift1 & 0xFF,
                self.shift2 & 0xFF,
                self.thresh_deny & 0xFF,
                self.max_uncertainty & 0xFF,
                self.emb_shift & 0xFF,
                self.abi_version & 0xFF,
                0,
                0,
            )
        ]
        parts.append(struct.pack(f"<{EPG_EMB_BUCKETS * EPG_EMB_DIM}b", *(v for row in self.emb for v in row)))
        parts.append(struct.pack(f"<{EPG_L1_OUT * EPG_L1_IN}b", *(v for row in self.w1 for v in row)))
        parts.append(struct.pack(f"<{EPG_L1_OUT}i", *self.b1))
        parts.append(struct.pack(f"<{EPG_HEADS * EPG_L1_OUT}b", *(v for row in self.w2 for v in row)))
        parts.append(struct.pack(f"<{EPG_HEADS}i", *self.b2))
        if self.abi_version == EPG_ABI_V1:
            parts.append(struct.pack(f"<{EPG_LUT_SIZE}B", *self.sigmoid_lut[0]))
            raw = b"".join(parts)
            assert len(raw) == EPG_MODEL_V1_BYTES, len(raw)
            return raw
        parts.append(
            struct.pack(f"<{EPG_HEADS * EPG_LUT_SIZE}B", *(v for row in self.sigmoid_lut for v in row))
        )
        raw = b"".join(parts)
        assert len(raw) == EPG_MODEL_V2_BYTES, len(raw)
        return raw


@dataclass
class GuardTaskState:
    model_gen: int = 0
    h: list[int] = field(default_factory=lambda: [0] * EPG_HIDDEN_DIM)


@dataclass(frozen=True)
class GuardEvalResult:
    logits: tuple[int, int, int, int]
    scores: tuple[int, int, int, int]
    h_next: tuple[int, ...]
    model_denied: bool
    model_abstained: bool
    state_reset: bool


def embed_trigrams(
    emb: Sequence[Sequence[int]],
    emb_shift: int,
    token_bytes: bytes,
) -> list[int]:
    n = min(len(token_bytes), EPG_MAX_TOKEN_BYTES)
    if n == 0:
        return [0] * EPG_EMB_DIM
    acc = [0] * EPG_EMB_DIM
    if n < 3:
        slot = fnv1a_32(token_bytes[:n]) & (EPG_EMB_BUCKETS - 1)
        row = emb[slot]
        for d in range(EPG_EMB_DIM):
            acc[d] = row[d]
    else:
        for i in range(n - 2):
            slot = fnv1a_32(token_bytes[i : i + 3]) & (EPG_EMB_BUCKETS - 1)
            row = emb[slot]
            for d in range(EPG_EMB_DIM):
                acc[d] = _i32(acc[d] + row[d])
    return [clamp_i8(asr32(acc[d], emb_shift)) for d in range(EPG_EMB_DIM)]


def infer_fixedpoint(
    model: FixedPointGuardModel,
    x_struct: Sequence[int],
    token_bytes: bytes,
    state: GuardTaskState,
) -> GuardEvalResult:
    """Bit-exact Python reference matching ``epg_infer_v1`` / ``epg_infer_v2`` in C11."""
    if len(x_struct) != EPG_STRUCT_DIM:
        raise ValueError(f"x_struct must have length {EPG_STRUCT_DIM}, got {len(x_struct)}")

    state_reset = False
    if state.model_gen != model.model_gen:
        state.h = [0] * EPG_HIDDEN_DIM
        state.model_gen = model.model_gen
        state_reset = True

    x_emb = embed_trigrams(model.emb, model.emb_shift, token_bytes)
    inp = [clamp_i8(int(v)) for v in x_struct] + x_emb + list(state.h)

    hidden: list[int] = [0] * EPG_L1_OUT
    for i in range(EPG_L1_OUT):
        acc = _i32(model.b1[i])
        w_row = model.w1[i]
        for j in range(EPG_L1_IN):
            acc = _i32(acc + w_row[j] * inp[j])
        hidden[i] = clamp_relu_i8(asr32(acc, model.shift1))

    state.h = hidden[:EPG_HIDDEN_DIM]

    logits: list[int] = []
    scores: list[int] = []
    for k in range(EPG_HEADS):
        acc = _i32(model.b2[k])
        w_row = model.w2[k]
        for j in range(EPG_L1_OUT):
            acc = _i32(acc + w_row[j] * hidden[j])
        logit = clamp_i8(asr32(acc, model.shift2))
        logits.append(logit)
        lut = model.sigmoid_lut[k] if model.abi_version == EPG_ABI_V2 else model.sigmoid_lut[0]
        scores.append(lut[(logit + 128) & 255])

    model_abstained = scores[3] > model.max_uncertainty
    model_denied = (scores[0] >= model.thresh_deny) and (scores[3] <= model.max_uncertainty)
    return GuardEvalResult(
        logits=(logits[0], logits[1], logits[2], logits[3]),
        scores=(scores[0], scores[1], scores[2], scores[3]),
        h_next=tuple(state.h),
        model_denied=model_denied,
        model_abstained=model_abstained,
        state_reset=state_reset,
    )
