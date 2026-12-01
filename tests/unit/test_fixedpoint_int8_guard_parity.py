"""500/500 0-LSB cross-implementation parity & <10 us latency proof for fixedpoint_int8_guard."""

from __future__ import annotations

import ctypes
import random
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from src.security.fixedpoint_int8_guard import (
    EPG_ABI_V1,
    EPG_ABI_V2,
    EPG_EMB_BUCKETS,
    EPG_EMB_DIM,
    EPG_HEADS,
    EPG_HIDDEN_DIM,
    EPG_L1_IN,
    EPG_L1_OUT,
    EPG_MODEL_V1_BYTES,
    EPG_MODEL_V2_BYTES,
    EPG_STRUCT_DIM,
    FixedPointGuardModel,
    GuardTaskState,
    asr32,
    build_sigmoid_lut,
    infer_fixedpoint,
)

HEADER_PATH = Path(__file__).resolve().parents[2] / "src" / "security" / "fixedpoint_int8_guard.h"


class _CTaskState(ctypes.Structure):
    _fields_ = [("model_gen", ctypes.c_uint32), ("h", ctypes.c_int8 * EPG_HIDDEN_DIM)]


class _CEvalResult(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.c_int8 * EPG_HEADS),
        ("scores", ctypes.c_uint8 * EPG_HEADS),
        ("h_next", ctypes.c_int8 * EPG_HIDDEN_DIM),
        ("model_denied", ctypes.c_uint8),
        ("model_abstained", ctypes.c_uint8),
        ("state_reset", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


def _make_random_model(seed: int, *, abi_version: int, model_gen: int = 1) -> FixedPointGuardModel:
    rng = random.Random(seed)
    emb = [[rng.randint(-128, 127) for _ in range(EPG_EMB_DIM)] for _ in range(EPG_EMB_BUCKETS)]
    w1 = [[rng.randint(-128, 127) for _ in range(EPG_L1_IN)] for _ in range(EPG_L1_OUT)]
    # Deliberately large biases to exercise saturation and negative right-shift rounding boundaries.
    b1 = [rng.randint(-20000, 20000) for _ in range(EPG_L1_OUT)]
    w2 = [[rng.randint(-128, 127) for _ in range(EPG_L1_OUT)] for _ in range(EPG_HEADS)]
    b2 = [rng.randint(-15000, 15000) for _ in range(EPG_HEADS)]
    if abi_version == EPG_ABI_V1:
        luts = [build_sigmoid_lut(temperature=0.604342)]
    else:
        # Independent per-head calibrated temperatures (eliminates intake-3057 shared-T ECE drift)
        luts = [
            build_sigmoid_lut(temperature=0.72),
            build_sigmoid_lut(temperature=0.55),
            build_sigmoid_lut(temperature=0.88),
            build_sigmoid_lut(temperature=0.45),
        ]
    return FixedPointGuardModel(
        model_gen=model_gen,
        shift1=6,
        shift2=6,
        thresh_deny=192,
        max_uncertainty=127,
        emb_shift=3,
        abi_version=abi_version,
        emb=emb,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        sigmoid_lut=luts,
    )


@pytest.fixture(scope="module")
def compiled_guard_so(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("no C compiler (gcc/clang) available for C11 parity compilation")
    build_dir = tmp_path_factory.mktemp("fp_guard_c11")
    src = build_dir / "wrapper.c"
    so = build_dir / "libfp_guard.so"
    src.write_text(
        f"""
#include "{HEADER_PATH}"

int wrap_infer_v1(const void *m, const int8_t *x, const uint8_t *tok, size_t len,
                  epg_task_state_t *st, epg_eval_result_t *out) {{
    return epg_infer_v1((const epg_model_v1_t *)m, x, tok, len, st, out);
}}

int wrap_infer_v2(const void *m, const int8_t *x, const uint8_t *tok, size_t len,
                  epg_task_state_t *st, epg_eval_result_t *out) {{
    return epg_infer_v2((const epg_model_v2_t *)m, x, tok, len, st, out);
}}

int32_t wrap_asr32(int32_t x, uint8_t s) {{
    return epg_asr32(x, s);
}}

int wrap_hotswap_smoke(const void *m_a, const void *m_b, const int8_t *x, const uint8_t *tok,
                       size_t len, epg_eval_result_t *out_a, epg_eval_result_t *out_b) {{
    epg_hotswap_v2_t hs = {{0}};
    hs.slots[0] = *(const epg_model_v2_t *)m_a;
    epg_task_state_t st = {{0}};
    int rc1 = epg_hotswap_infer_v2(&hs, x, tok, len, &st, out_a);
    int rc2 = epg_hotswap_publish_v2(&hs, (const epg_model_v2_t *)m_b);
    int rc3 = epg_hotswap_infer_v2(&hs, x, tok, len, &st, out_b);
    return (rc1 == 0 && rc2 == 0 && rc3 == 0) ? 0 : -1;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(src), "-o", str(so)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lib = ctypes.CDLL(str(so))
    lib.wrap_asr32.argtypes = [ctypes.c_int32, ctypes.c_uint8]
    lib.wrap_asr32.restype = ctypes.c_int32
    for fn in (lib.wrap_infer_v1, lib.wrap_infer_v2):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(_CTaskState),
            ctypes.POINTER(_CEvalResult),
        ]
        fn.restype = ctypes.c_int
    lib.wrap_hotswap_smoke.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CEvalResult),
        ctypes.POINTER(_CEvalResult),
    ]
    lib.wrap_hotswap_smoke.restype = ctypes.c_int
    return lib


def test_asr32_negative_boundary_bit_exact_parity(compiled_guard_so):
    """Verify portable C11 epg_asr32 matches Python >> across negative edge cases."""
    edge_vals = [
        -2147483648,
        -2147483647,
        -65537,
        -129,
        -128,
        -65,
        -64,
        -63,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        63,
        64,
        127,
        128,
        2147483647,
    ]
    for x in edge_vals:
        for s in (0, 1, 2, 3, 6, 7, 15, 31):
            c_val = int(compiled_guard_so.wrap_asr32(x, s))
            py_val = asr32(x, s)
            assert c_val == py_val, (x, s, c_val, py_val)


@pytest.mark.parametrize("abi_version,expected_size", [(EPG_ABI_V1, EPG_MODEL_V1_BYTES), (EPG_ABI_V2, EPG_MODEL_V2_BYTES)])
def test_500_of_500_zero_lsb_c_python_parity(compiled_guard_so, abi_version, expected_size):
    """500/500 bit-exact 0-LSB cross-implementation parity across saturation, clipping, & recurrence."""
    model = _make_random_model(seed=3057 + abi_version, abi_version=abi_version, model_gen=7)
    packed = model.pack()
    assert len(packed) == expected_size

    buf = ctypes.create_string_buffer(packed, len(packed))
    c_fn = compiled_guard_so.wrap_infer_v1 if abi_version == EPG_ABI_V1 else compiled_guard_so.wrap_infer_v2

    rng = random.Random(20261201 + abi_version)
    py_state = GuardTaskState(model_gen=0)
    c_state = _CTaskState(model_gen=0)

    saturation_cases = 0
    clipped_endpoint_cases = 0

    for vec_idx in range(500):
        # Periodically force model_gen mismatch (tests auto-reset) and multi-step recurrence
        if vec_idx % 25 == 0:
            py_state.model_gen = 0
            c_state.model_gen = 0
            # Pre-seed non-zero stale hidden state to prove generation mismatch zeroes it
            for k in range(EPG_HIDDEN_DIM):
                stale = (k * 7 - 50) & 0x7F
                py_state.h[k] = stale
                c_state.h[k] = stale

        # Mix extreme boundary inputs (all -128 / +127) with randomized vectors
        if vec_idx % 10 == 0:
            x_struct = [127 if (j % 2 == 0) else -128 for j in range(EPG_STRUCT_DIM)]
        elif vec_idx % 10 == 1:
            x_struct = [-128] * EPG_STRUCT_DIM
        elif vec_idx % 10 == 2:
            x_struct = [127] * EPG_STRUCT_DIM
        else:
            x_struct = [rng.randint(-128, 127) for _ in range(EPG_STRUCT_DIM)]

        # Exercise empty, 1B, 2B, 3B, typical path, 64B, >64B truncation, and non-ASCII bytes
        if vec_idx % 17 == 0:
            tok = b""
        elif vec_idx % 17 == 1:
            tok = b"x"
        elif vec_idx % 17 == 2:
            tok = b"ab"
        elif vec_idx % 17 == 3:
            tok = bytes(rng.randint(0, 255) for _ in range(80))  # >64B truncation + high bytes
        else:
            tok = f"/work/step_{vec_idx}/token_{rng.randint(0, 9999)}.bin".encode("utf-8")

        py_res = infer_fixedpoint(model, x_struct, tok, py_state)

        c_x = (ctypes.c_int8 * EPG_STRUCT_DIM)(*x_struct)
        c_out = _CEvalResult()
        rc = c_fn(ctypes.byref(buf), c_x, tok, len(tok), ctypes.byref(c_state), ctypes.byref(c_out))
        assert rc == 0

        # Strict 0-LSB bit-exact equality on EVERY field
        assert tuple(int(c_out.logits[i]) for i in range(EPG_HEADS)) == py_res.logits, vec_idx
        assert tuple(int(c_out.scores[i]) for i in range(EPG_HEADS)) == py_res.scores, vec_idx
        assert tuple(int(c_out.h_next[i]) for i in range(EPG_HIDDEN_DIM)) == py_res.h_next, vec_idx
        assert bool(c_out.model_denied) == py_res.model_denied, vec_idx
        assert bool(c_out.model_abstained) == py_res.model_abstained, vec_idx
        assert bool(c_out.state_reset) == py_res.state_reset, vec_idx
        assert int(c_state.model_gen) == py_state.model_gen

        if any(v == 127 for v in py_res.h_next):
            saturation_cases += 1
        if any(v in (-128, 127) for v in py_res.logits):
            clipped_endpoint_cases += 1

    # Confirm the 500 vectors genuinely exercised saturation and clipped endpoints
    assert saturation_cases > 100
    assert clipped_endpoint_cases > 100


def test_atomic_hotswap_resets_hidden_state_on_generation_bump(compiled_guard_so):
    m1 = _make_random_model(seed=11, abi_version=EPG_ABI_V2, model_gen=1)
    m2 = _make_random_model(seed=22, abi_version=EPG_ABI_V2, model_gen=2)
    b1 = ctypes.create_string_buffer(m1.pack(), EPG_MODEL_V2_BYTES)
    b2 = ctypes.create_string_buffer(m2.pack(), EPG_MODEL_V2_BYTES)
    x = (ctypes.c_int8 * EPG_STRUCT_DIM)(*[10] * EPG_STRUCT_DIM)
    tok = b"/work/egress/probe"
    out_a = _CEvalResult()
    out_b = _CEvalResult()
    rc = compiled_guard_so.wrap_hotswap_smoke(
        ctypes.byref(b1), ctypes.byref(b2), x, tok, len(tok), ctypes.byref(out_a), ctypes.byref(out_b)
    )
    assert rc == 0
    assert out_a.state_reset == 1
    assert out_b.state_reset == 1  # model_gen 1 -> 2 forced clean hidden-state reset


def test_single_core_c_sidecar_inference_sub_10us_latency(compiled_guard_so):
    """Measure pure C11 inference latency (including ctypes overhead) on 1 core."""
    model = _make_random_model(seed=99, abi_version=EPG_ABI_V2, model_gen=1)
    packed = model.pack()
    buf = ctypes.create_string_buffer(packed, len(packed))
    c_x = (ctypes.c_int8 * EPG_STRUCT_DIM)(*[17, -23, 5, 0] * 4)
    tok = b"/workspace/repos/epyc-orchestrator/src/tool_policy.py"
    c_st = _CTaskState(model_gen=1)
    c_out = _CEvalResult()

    # Warm L1d cache
    for _ in range(200):
        compiled_guard_so.wrap_infer_v2(
            ctypes.byref(buf), c_x, tok, len(tok), ctypes.byref(c_st), ctypes.byref(c_out)
        )

    iters = 2000
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        compiled_guard_so.wrap_infer_v2(
            ctypes.byref(buf), c_x, tok, len(tok), ctypes.byref(c_st), ctypes.byref(c_out)
        )
    elapsed_ns = time.perf_counter_ns() - t0
    mean_us = (elapsed_ns / iters) / 1000.0
    # Even including Python ctypes marshalling overhead, mean must be well under 10 us on Zen 5!
    assert mean_us < 10.0, f"expected <10 us, got {mean_us:.3f} us"
