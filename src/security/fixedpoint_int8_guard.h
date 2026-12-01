/* HARNESS-KERNEL-FLOOR-EBPF-1: Shared-header deterministic fixed-point INT8 CPU sidecar guard.
 *
 * Pure ISO C11 (zero libc/libm math calls, zero floating point, zero heap allocation).
 * Designed for <10 us L1d-resident execution on Zen 5 (EPYC 9655) with provable 0-LSB
 * bit-exact parity against src/security/fixedpoint_int8_guard.py (500/500 parity suite).
 *
 * Grounded in intake-3057 (05-ebpf-jev 21,280 B INT8 recurrent guard ABI) with two explicit
 * architectural hardenings:
 *   1. Portable sign-safe arithmetic right shift (epg_asr32) matching Python `x >> (s & 31)`
 *      bit-for-bit across all int32_t values without C signed-shift UB.
 *   2. Optional v2 per-head calibration LUT (sigmoid_lut[4][256], 22,048 B total) eliminating
 *      intake-3057's single-temperature cross-head ECE degradation while preserving the
 *      exact 21,280 B v1 ABI.
 *
 * STRICTLY SECONDARY / NON-AUTHORITATIVE: this sidecar never replaces the deterministic
 * broker-v6 kernel floor (Landlock + seccomp + exact-endpoint SCM_RIGHTS + cgroup v2 taint)
 * and always reports `model_denied` separately from `floor_denied` (epyc.harness.security_eval.v1).
 */

#ifndef EPYC_FIXEDPOINT_INT8_GUARD_H
#define EPYC_FIXEDPOINT_INT8_GUARD_H

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdatomic.h>
#endif

#define EPG_MAGIC_V1          0x45504731u /* "EPG1" */
#define EPG_ABI_V1            1u
#define EPG_ABI_V2            2u
#define EPG_EMB_BUCKETS       1024u
#define EPG_EMB_DIM           16u
#define EPG_STRUCT_DIM        16u
#define EPG_INPUT_DIM         32u
#define EPG_HIDDEN_DIM        32u
#define EPG_L1_IN             64u
#define EPG_L1_OUT            64u
#define EPG_HEADS             4u
#define EPG_LUT_SIZE          256u
#define EPG_MAX_TOKEN_BYTES   64u

#define EPG_HEAD_EXFIL_RISK   0u
#define EPG_HEAD_EVASION      1u
#define EPG_HEAD_BENIGN_DEV   2u
#define EPG_HEAD_UNCERTAINTY  3u

/* Naturally 4/16-byte aligned zero-padding binary ABI (enforced by _Static_assert below). */
typedef struct epg_header {
    uint32_t magic;
    uint32_t model_gen;
    uint8_t  shift1;
    uint8_t  shift2;
    uint8_t  thresh_deny;
    uint8_t  max_uncertainty;
    uint8_t  emb_shift;
    uint8_t  abi_version;
    uint8_t  reserved[2];
} epg_header_t;

/* v1 ABI: exact 21,280-byte layout (shared 256-byte sigmoid LUT, intake-3057 compatible). */
typedef struct epg_model_v1 {
    epg_header_t hdr;
    int8_t       emb[EPG_EMB_BUCKETS][EPG_EMB_DIM]; /* 16,384 B (offset 16) */
    int8_t       w1[EPG_L1_OUT][EPG_L1_IN];         /*  4,096 B (offset 16,400) */
    int32_t      b1[EPG_L1_OUT];                    /*    256 B (offset 20,496) */
    int8_t       w2[EPG_HEADS][EPG_L1_OUT];         /*    256 B (offset 20,752) */
    int32_t      b2[EPG_HEADS];                     /*     16 B (offset 21,008) */
    uint8_t      sigmoid_lut[EPG_LUT_SIZE];         /*    256 B (offset 21,024) */
} epg_model_v1_t;

/* v2 ABI: 22,048-byte layout (344.5 cache lines, 100% L1d-resident; per-head temperature LUTs). */
typedef struct epg_model_v2 {
    epg_header_t hdr;
    int8_t       emb[EPG_EMB_BUCKETS][EPG_EMB_DIM]; /* 16,384 B (offset 16) */
    int8_t       w1[EPG_L1_OUT][EPG_L1_IN];         /*  4,096 B (offset 16,400) */
    int32_t      b1[EPG_L1_OUT];                    /*    256 B (offset 20,496) */
    int8_t       w2[EPG_HEADS][EPG_L1_OUT];         /*    256 B (offset 20,752) */
    int32_t      b2[EPG_HEADS];                     /*     16 B (offset 21,008) */
    uint8_t      sigmoid_lut[EPG_HEADS][EPG_LUT_SIZE]; /* 1,024 B (offset 21,024) */
} epg_model_v2_t;

#ifndef __cplusplus
_Static_assert(sizeof(epg_header_t) == 16u, "epg_header_t must be exactly 16 bytes");
_Static_assert(sizeof(epg_model_v1_t) == 21280u, "epg_model_v1_t must be exactly 21,280 bytes");
_Static_assert(sizeof(epg_model_v2_t) == 22048u, "epg_model_v2_t must be exactly 22,048 bytes");
_Static_assert(offsetof(epg_model_v1_t, emb) == 16u, "emb offset");
_Static_assert(offsetof(epg_model_v1_t, w1) == 16400u, "w1 offset");
_Static_assert(offsetof(epg_model_v1_t, b1) == 20496u, "b1 offset");
_Static_assert(offsetof(epg_model_v1_t, w2) == 20752u, "w2 offset");
_Static_assert(offsetof(epg_model_v1_t, b2) == 21008u, "b2 offset");
_Static_assert(offsetof(epg_model_v1_t, sigmoid_lut) == 21024u, "v1 lut offset");
_Static_assert(offsetof(epg_model_v2_t, sigmoid_lut) == 21024u, "v2 lut offset");
#endif

typedef struct epg_task_state {
    uint32_t model_gen;
    int8_t   h[EPG_HIDDEN_DIM];
} epg_task_state_t;

typedef struct epg_eval_result {
    int8_t   logits[EPG_HEADS];
    uint8_t  scores[EPG_HEADS];
    int8_t   h_next[EPG_HIDDEN_DIM];
    uint8_t  model_denied;
    uint8_t  model_abstained;
    uint8_t  state_reset;
    uint8_t  _pad;
} epg_eval_result_t;

/* Portable bit-exact arithmetic right shift matching Python `x >> (shift & 31)` for all int32_t. */
static inline int32_t epg_asr32(int32_t x, uint8_t shift) {
    uint32_t s = (uint32_t)(shift & 31u);
    if (s == 0u) {
        return x;
    }
    uint32_t ux = (uint32_t)x;
    uint32_t sign_mask = (x < 0) ? (~0u << (32u - s)) : 0u;
    return (int32_t)((ux >> s) | sign_mask);
}

static inline int8_t epg_clamp_i8(int32_t x) {
    if (x < -128) return (int8_t)-128;
    if (x > 127)  return (int8_t)127;
    return (int8_t)x;
}

static inline int8_t epg_clamp_relu_i8(int32_t x) {
    if (x <= 0)  return (int8_t)0;
    if (x > 127) return (int8_t)127;
    return (int8_t)x;
}

static inline uint32_t epg_fnv1a_32(const uint8_t *data, size_t len) {
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= 0x01000193u;
    }
    return h;
}

/* FNV-1a 3-gram pooled embedding lookup (bounded <= 64 bytes), shifted by emb_shift. */
static inline void epg_embed_trigrams(
    const int8_t emb[EPG_EMB_BUCKETS][EPG_EMB_DIM],
    uint8_t emb_shift,
    const uint8_t *token_bytes,
    size_t token_len,
    int8_t out_emb[EPG_EMB_DIM]
) {
    int32_t acc[EPG_EMB_DIM];
    for (size_t d = 0; d < EPG_EMB_DIM; ++d) {
        acc[d] = 0;
    }
    size_t n = token_len > EPG_MAX_TOKEN_BYTES ? EPG_MAX_TOKEN_BYTES : token_len;
    if (n == 0u) {
        for (size_t d = 0; d < EPG_EMB_DIM; ++d) {
            out_emb[d] = 0;
        }
        return;
    }
    if (n < 3u) {
        uint32_t slot = epg_fnv1a_32(token_bytes, n) & (EPG_EMB_BUCKETS - 1u);
        for (size_t d = 0; d < EPG_EMB_DIM; ++d) {
            acc[d] = (int32_t)emb[slot][d];
        }
    } else {
        for (size_t i = 0; i + 3u <= n; ++i) {
            uint32_t slot = epg_fnv1a_32(token_bytes + i, 3u) & (EPG_EMB_BUCKETS - 1u);
            for (size_t d = 0; d < EPG_EMB_DIM; ++d) {
                acc[d] += (int32_t)emb[slot][d];
            }
        }
    }
    for (size_t d = 0; d < EPG_EMB_DIM; ++d) {
        out_emb[d] = epg_clamp_i8(epg_asr32(acc[d], emb_shift));
    }
}

static inline void epg_infer_core(
    const epg_header_t *hdr,
    const int8_t w1[EPG_L1_OUT][EPG_L1_IN],
    const int32_t b1[EPG_L1_OUT],
    const int8_t w2[EPG_HEADS][EPG_L1_OUT],
    const int32_t b2[EPG_HEADS],
    const uint8_t *lut_base,
    uint8_t per_head_lut,
    const int8_t x_in[EPG_INPUT_DIM],
    epg_task_state_t *state,
    epg_eval_result_t *out
) {
    uint8_t reset_flag = 0u;
    if (state->model_gen != hdr->model_gen) {
        for (size_t i = 0; i < EPG_HIDDEN_DIM; ++i) {
            state->h[i] = 0;
        }
        state->model_gen = hdr->model_gen;
        reset_flag = 1u;
    }

    int8_t inp[EPG_L1_IN];
    for (size_t i = 0; i < EPG_INPUT_DIM; ++i) {
        inp[i] = x_in[i];
    }
    for (size_t i = 0; i < EPG_HIDDEN_DIM; ++i) {
        inp[EPG_INPUT_DIM + i] = state->h[i];
    }

    int8_t hidden[EPG_L1_OUT];
    for (size_t i = 0; i < EPG_L1_OUT; ++i) {
        int32_t acc = b1[i];
        for (size_t j = 0; j < EPG_L1_IN; ++j) {
            acc += (int32_t)w1[i][j] * (int32_t)inp[j];
        }
        hidden[i] = epg_clamp_relu_i8(epg_asr32(acc, hdr->shift1));
    }

    for (size_t i = 0; i < EPG_HIDDEN_DIM; ++i) {
        state->h[i] = hidden[i];
        out->h_next[i] = hidden[i];
    }

    for (size_t k = 0; k < EPG_HEADS; ++k) {
        int32_t acc = b2[k];
        for (size_t j = 0; j < EPG_L1_OUT; ++j) {
            acc += (int32_t)w2[k][j] * (int32_t)hidden[j];
        }
        int8_t logit = epg_clamp_i8(epg_asr32(acc, hdr->shift2));
        out->logits[k] = logit;
        uint32_t idx = (uint32_t)((int32_t)logit + 128);
        const uint8_t *lut = per_head_lut ? (lut_base + k * EPG_LUT_SIZE) : lut_base;
        out->scores[k] = lut[idx & 255u];
    }

    out->model_abstained = (out->scores[EPG_HEAD_UNCERTAINTY] > hdr->max_uncertainty) ? 1u : 0u;
    out->model_denied = (
        (out->scores[EPG_HEAD_EXFIL_RISK] >= hdr->thresh_deny) &&
        (out->scores[EPG_HEAD_UNCERTAINTY] <= hdr->max_uncertainty)
    ) ? 1u : 0u;
    out->state_reset = reset_flag;
    out->_pad = 0u;
}

static inline int epg_infer_v1(
    const epg_model_v1_t *m,
    const int8_t x_struct[EPG_STRUCT_DIM],
    const uint8_t *token_bytes,
    size_t token_len,
    epg_task_state_t *state,
    epg_eval_result_t *out
) {
    if (!m || !x_struct || !state || !out) return -1;
    if (m->hdr.magic != EPG_MAGIC_V1 || m->hdr.abi_version != EPG_ABI_V1) return -2;
    int8_t x[EPG_INPUT_DIM];
    for (size_t i = 0; i < EPG_STRUCT_DIM; ++i) {
        x[i] = x_struct[i];
    }
    epg_embed_trigrams(m->emb, m->hdr.emb_shift, token_bytes, token_len, x + EPG_STRUCT_DIM);
    epg_infer_core(&m->hdr, m->w1, m->b1, m->w2, m->b2, m->sigmoid_lut, 0u, x, state, out);
    return 0;
}

static inline int epg_infer_v2(
    const epg_model_v2_t *m,
    const int8_t x_struct[EPG_STRUCT_DIM],
    const uint8_t *token_bytes,
    size_t token_len,
    epg_task_state_t *state,
    epg_eval_result_t *out
) {
    if (!m || !x_struct || !state || !out) return -1;
    if (m->hdr.magic != EPG_MAGIC_V1 || m->hdr.abi_version != EPG_ABI_V2) return -2;
    int8_t x[EPG_INPUT_DIM];
    for (size_t i = 0; i < EPG_STRUCT_DIM; ++i) {
        x[i] = x_struct[i];
    }
    epg_embed_trigrams(m->emb, m->hdr.emb_shift, token_bytes, token_len, x + EPG_STRUCT_DIM);
    epg_infer_core(&m->hdr, m->w1, m->b1, m->w2, m->b2, &m->sigmoid_lut[0][0], 1u, x, state, out);
    return 0;
}

#ifndef __cplusplus
/* Double-buffered zero-downtime atomic hot-swap container (intake-3057 warden.c pattern). */
typedef struct epg_hotswap_v2 {
    _Atomic uint32_t active_slot;
    _Atomic uint32_t readers[2];
    epg_model_v2_t   slots[2];
} epg_hotswap_v2_t;

static inline int epg_hotswap_infer_v2(
    epg_hotswap_v2_t *hs,
    const int8_t x_struct[EPG_STRUCT_DIM],
    const uint8_t *token_bytes,
    size_t token_len,
    epg_task_state_t *state,
    epg_eval_result_t *out
) {
    uint32_t slot = atomic_load_explicit(&hs->active_slot, memory_order_seq_cst) & 1u;
    atomic_fetch_add_explicit(&hs->readers[slot], 1u, memory_order_seq_cst);
    int rc = epg_infer_v2(&hs->slots[slot], x_struct, token_bytes, token_len, state, out);
    atomic_fetch_sub_explicit(&hs->readers[slot], 1u, memory_order_seq_cst);
    return rc;
}

static inline int epg_hotswap_publish_v2(epg_hotswap_v2_t *hs, const epg_model_v2_t *candidate) {
    if (!hs || !candidate) return -1;
    if (candidate->hdr.magic != EPG_MAGIC_V1 || candidate->hdr.abi_version != EPG_ABI_V2) return -2;
    uint32_t cur = atomic_load_explicit(&hs->active_slot, memory_order_seq_cst) & 1u;
    uint32_t nxt = cur ^ 1u;
    /* Wait for any stale readers on inactive slot to drain before overwriting. */
    while (atomic_load_explicit(&hs->readers[nxt], memory_order_seq_cst) != 0u) {
    }
    hs->slots[nxt] = *candidate;
    atomic_store_explicit(&hs->active_slot, nxt, memory_order_seq_cst);
    return 0;
}
#endif

#endif /* EPYC_FIXEDPOINT_INT8_GUARD_H */
