"""GPU concurrency admission control and np x reasoning_budget surface (TB-6-ROUTER).

Implements the non-inference GPU admission & concurrency-policy layer specified in
``handoffs/active/context-and-token-economy.md:251-283``:

1. Frozen ``GpuServingSurface`` catalog carrying verified MI210 ``C27-r5`` serving
   numbers alongside ``TB-6-exec`` surfaces for:
   - ``architect_critic`` (``Qwen3.8-27B-Q8_0``, ``:8083``, dense)
   - ``inkling2_mini`` (``Inkling-2-Mini-GSQ-RCO-IQ3_S``, MoE, ``forbidden_nps=(2,)``)
   - ``q38fn_hybrid`` (``Qwen3.8-Flash-Next-UD-IQ4_XS``, ``:8074``, MoE, ``forbidden_nps=(2,)``)
   - ``frontdoor_mi210_vram`` (``Qwen3.6-35B-A3B-MTP-Q8_0``, MI210 100% VRAM, MoE,
     ``forbidden_nps=(2,)``, ``draft_p_min=0.0``; C27-r6 Wave 8 bare receipts)
2. Pure lookup ``lookup_np_policy(model_id, reasoning_budget_tokens)`` returning
   ``(optimal_np, expected_agg_tps, expected_per_req_tps, np_ceiling)``.
3. Thread-safe ``GpuConcurrencyAdmissionController`` tracking active slot KV load
   ``Sigma(budget_i * kv_bytes_per_token)`` against BOTH ``vram_cap_gib`` AND
   ``bw_collapse_budget_gib``, enforcing ``np_ceiling(budget)`` and MoE ``np=2``
   exclusions, and emitting typed ``AdmissionDecision`` (``ADMIT`` | ``QUEUE`` |
   ``SHED_BUDGET`` | ``ROUTE_CPU``).
4. Pure cross-model helper ``select_best_gpu_arm(budget_tokens, active_load, candidates=...)``
   choosing which GPU arm sustains the highest throughput at ``(budget, load)`` without
   breaching np ceilings, VRAM/BW KV budgets, or forbidden MoE ``np=2`` operating points.
5. Strictly gated behind ``features().gpu_np_budget_admission`` (default ``False``):
   when OFF, admission returns unconditional ``ADMIT`` pass-through with zero live
   behavior change.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import yaml

logger = logging.getLogger(__name__)

_GIB_BYTES = 1024 * 1024 * 1024
DEFAULT_MODEL_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "orchestration" / "model_registry.yaml"
)

ACTION_ADMIT = "ADMIT"
ACTION_QUEUE = "QUEUE"
ACTION_SHED_BUDGET = "SHED_BUDGET"
ACTION_ROUTE_CPU = "ROUTE_CPU"
VALID_ADMISSION_ACTIONS: frozenset[str] = frozenset(
    {ACTION_ADMIT, ACTION_QUEUE, ACTION_SHED_BUDGET, ACTION_ROUTE_CPU}
)


def gpu_np_budget_admission_enabled() -> bool:
    """Return True iff ``features().gpu_np_budget_admission`` is enabled."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().gpu_np_budget_admission)
    except Exception:  # noqa: BLE001 - fail closed when features unavailable
        return False


@dataclass(frozen=True)
class SurfacePoint:
    """Single measured ``(budget_tokens, np)`` operating point on a GPU surface."""

    budget_tokens: int
    np: int
    agg_tps: float
    per_req_tps: float
    vram_gib: float | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if int(self.budget_tokens) <= 0:
            raise ValueError(f"budget_tokens must be > 0, got {self.budget_tokens!r}")
        if int(self.np) <= 0:
            raise ValueError(f"np must be > 0, got {self.np!r}")
        if float(self.agg_tps) <= 0.0 or float(self.per_req_tps) <= 0.0:
            raise ValueError("agg_tps and per_req_tps must be positive")


@dataclass(frozen=True)
class GpuServingSurface:
    """Frozen ``optimal_gpu_serving`` surface for one GPU-resident model."""

    model_id: str
    role: str
    port: int
    is_moe: bool
    kv_bytes_per_token: int
    vram_cap_gib: float
    bw_collapse_budget_gib: float
    np_ceiling_by_budget: Mapping[int, int]
    surface_points: tuple[SurfacePoint, ...]
    forbidden_nps: tuple[int, ...] = ()
    cpu_fallback_role: str = ""
    aliases: tuple[str, ...] = ()
    draft_p_min: float | None = None
    kv_dtype: str | None = None

    def __post_init__(self) -> None:
        if not str(self.model_id or "").strip():
            raise ValueError("model_id must be non-empty")
        if int(self.kv_bytes_per_token) <= 0:
            raise ValueError("kv_bytes_per_token must be > 0")
        if float(self.vram_cap_gib) <= 0.0:
            raise ValueError("vram_cap_gib must be > 0")
        if float(self.bw_collapse_budget_gib) <= 0.0:
            raise ValueError("bw_collapse_budget_gib must be > 0")
        if not self.np_ceiling_by_budget:
            raise ValueError("np_ceiling_by_budget must be non-empty")
        if not self.surface_points:
            raise ValueError("surface_points must be non-empty")
        sorted_ceilings = {
            int(k): int(v)
            for k, v in sorted(self.np_ceiling_by_budget.items(), key=lambda kv: int(kv[0]))
        }
        for k, v in sorted_ceilings.items():
            if k <= 0 or v <= 0:
                raise ValueError(f"np_ceiling_by_budget entries must be positive, got {k}: {v}")
        object.__setattr__(self, "np_ceiling_by_budget", MappingProxyType(sorted_ceilings))
        object.__setattr__(self, "surface_points", tuple(self.surface_points))
        object.__setattr__(self, "forbidden_nps", tuple(int(x) for x in self.forbidden_nps))
        object.__setattr__(self, "aliases", tuple(str(a) for a in self.aliases))

    def np_ceiling(self, reasoning_budget_tokens: int) -> int:
        """Return concurrency ceiling ``np_ceiling(budget)`` for the given budget."""
        budget = int(reasoning_budget_tokens)
        if budget < 0:
            raise ValueError(f"reasoning_budget_tokens must be >= 0, got {budget}")
        buckets = sorted(self.np_ceiling_by_budget.keys())
        for bucket in buckets:
            if budget <= bucket:
                return self.np_ceiling_by_budget[bucket]
        return self.np_ceiling_by_budget[buckets[-1]]


def _build_default_catalog() -> dict[str, GpuServingSurface]:
    """Build the verified C27-r5 + TB-6-exec GPU serving surface catalog."""
    # 1. architect_critic: Qwen3.8-27B-Q8_0 on MI210 (:8083)
    # KV geometry (qwen35 27B): 16 full-attn layers * 2(K+V) * 4 kv_heads * 256 dim * (34/32) B = 34,816 B/tok (q8_0 KV)
    # Dynamic KV VRAM cap: 24.0 GiB (64 GiB MI210 minus ~27.05 GiB weights + DFlash2 + compute reserve).
    # Bandwidth-collapse knee: 4.25 GiB (131,072 active KV tokens * 34,816 B/tok), well below VRAM cap.
    # C27-r5 verified points: np1 63.89, np2 77.67 (38.48 GiB), np4 93.19 (46.78 GiB), np8 112.89 (46.07 GiB).
    # TB-6-exec A3 dense surface: L2k np16 152.9, L8k np16 104.0, L16k np8 100.4; np_ceiling: 16 @<=8k, 8 @16k, 1 @>=32k.
    architect_critic = GpuServingSurface(
        model_id="Qwen3.8-27B-Q8_0",
        role="architect_critic",
        port=8083,
        is_moe=False,
        kv_bytes_per_token=34816,
        vram_cap_gib=24.0,
        bw_collapse_budget_gib=4.25,
        np_ceiling_by_budget={2048: 16, 8192: 16, 16384: 8, 32768: 1},
        surface_points=(
            SurfacePoint(2048, 1, 63.89, 63.89, source="C27-r5:stage3_27b_served.np1_df2"),
            SurfacePoint(
                2048, 2, 77.67, 38.835, 38.48, "C27-r5:stage4_serving_np_matrix.27b_df2_np2"
            ),
            SurfacePoint(2048, 4, 93.19, 23.2975, 46.78, "C27-r5:stage3_27b_served.np4_kvq8_262k"),
            SurfacePoint(
                2048, 8, 112.89, 14.11125, 46.07, "C27-r5:stage4_serving_np_matrix.27b_df2_np8"
            ),
            SurfacePoint(2048, 16, 152.9, 9.55625, source="TB-6-exec:A3_L2k"),
            SurfacePoint(8192, 1, 63.89, 63.89, source="C27-r5:stage3_27b_served.np1_df2"),
            SurfacePoint(
                8192, 2, 77.67, 38.835, 38.48, "C27-r5:stage4_serving_np_matrix.27b_df2_np2"
            ),
            SurfacePoint(8192, 4, 93.19, 23.2975, 46.78, "C27-r5:stage3_27b_served.np4_kvq8_262k"),
            SurfacePoint(
                8192, 8, 112.89, 14.11125, 46.07, "C27-r5:stage4_serving_np_matrix.27b_df2_np8"
            ),
            SurfacePoint(8192, 16, 104.0, 6.5, source="TB-6-exec:A3_L8k"),
            SurfacePoint(16384, 1, 41.4, 41.4, source="TB-6-exec:A3_L16k"),
            SurfacePoint(16384, 2, 64.0, 32.0, source="TB-6-exec:A3_L16k"),
            SurfacePoint(16384, 4, 90.8, 22.7, source="TB-6-exec:A3_L16k"),
            SurfacePoint(16384, 8, 100.4, 12.55, source="TB-6-exec:A3_L16k"),
            SurfacePoint(32768, 1, 63.89, 63.89, source="C27-r5:stage3_27b_served.np1_df2"),
        ),
        forbidden_nps=(),
        cpu_fallback_role="architect_general",
        aliases=(
            "architect_critic",
            "coder_escalation",
            "ingest_long_context",
            "qwen3.8-27b-q8_0",
            "qwen38_27b_q8_local",
            ":8083",
        ),
    )

    # 2. inkling2_mini: Inkling-2-Mini-GSQ-RCO-IQ3_S on MI210 (MoE, forbidden np=2)
    # Architecture: 8 full-attn visit caches (16,384 elems/tok -> 32,768 B/tok at f16 KV),
    # 40 SWA visit caches (window=1024, fixed), 10.91 GiB weights.
    # C27-r5 verified points: np1 88.75 (17.61 GiB), np4 113.12 (19.39 GiB),
    # np8 217.79 (13.05 GiB), np16 252.57 (13.93 GiB), np32 316.74 (15.55 GiB),
    # np64 379.33 (18.83 GiB), d32768 np1 44.83.
    inkling2_mini = GpuServingSurface(
        model_id="Inkling-2-Mini-GSQ-RCO-IQ3_S",
        role="inkling2_mini",
        port=0,
        is_moe=True,
        kv_bytes_per_token=32768,
        vram_cap_gib=48.0,
        bw_collapse_budget_gib=8.0,
        np_ceiling_by_budget={2048: 64, 8192: 32, 16384: 16, 32768: 4},
        surface_points=(
            SurfacePoint(2048, 1, 88.75, 88.75, 17.61, "C27-r5:stage4_ink2_served.np1_dspark"),
            SurfacePoint(2048, 4, 113.12, 28.28, 19.39, "C27-r5:stage4_ink2_served.np4_dspark"),
            SurfacePoint(
                2048, 8, 217.79, 27.22375, 13.05, "C27-r5:stage4_serving_np_matrix.ink2_plain_np8"
            ),
            SurfacePoint(
                2048,
                16,
                252.57,
                15.785625,
                13.93,
                "C27-r5:stage4_serving_np_matrix.ink2_plain_np16",
            ),
            SurfacePoint(
                2048, 32, 316.74, 9.898125, 15.55, "C27-r5:stage4_serving_np_matrix.ink2_plain_np32"
            ),
            SurfacePoint(
                2048, 64, 379.33, 5.927031, 18.83, "C27-r5:stage4_ink2_served.np64_plain_wpr1"
            ),
            SurfacePoint(8192, 1, 88.75, 88.75, 17.61, "C27-r5:stage4_ink2_served.np1_dspark"),
            SurfacePoint(8192, 4, 113.12, 28.28, 19.39, "C27-r5:stage4_ink2_served.np4_dspark"),
            SurfacePoint(
                8192, 8, 217.79, 27.22375, 13.05, "C27-r5:stage4_serving_np_matrix.ink2_plain_np8"
            ),
            SurfacePoint(
                8192,
                16,
                252.57,
                15.785625,
                13.93,
                "C27-r5:stage4_serving_np_matrix.ink2_plain_np16",
            ),
            SurfacePoint(
                8192, 32, 316.74, 9.898125, 15.55, "C27-r5:stage4_serving_np_matrix.ink2_plain_np32"
            ),
            SurfacePoint(16384, 1, 88.75, 88.75, 17.61, "C27-r5:stage4_ink2_served.np1_dspark"),
            SurfacePoint(16384, 4, 113.12, 28.28, 19.39, "C27-r5:stage4_ink2_served.np4_dspark"),
            SurfacePoint(
                16384, 8, 217.79, 27.22375, 13.05, "C27-r5:stage4_serving_np_matrix.ink2_plain_np8"
            ),
            SurfacePoint(
                16384,
                16,
                252.57,
                15.785625,
                13.93,
                "C27-r5:stage4_serving_np_matrix.ink2_plain_np16",
            ),
            SurfacePoint(32768, 1, 44.83, 44.83, source="C27-r5:stage3_ink2_32k_summary.n_gen16"),
            SurfacePoint(32768, 4, 113.12, 28.28, 19.39, "C27-r5:stage4_ink2_served.np4_dspark"),
        ),
        forbidden_nps=(2,),
        cpu_fallback_role="worker_general",
        aliases=(
            "inkling2_mini",
            "inkling-2-mini",
            "inkling-2-mini-gsq-rco-iq3_s",
            "ink2_iq3s",
        ),
    )

    # 3. q38fn_hybrid: Qwen3.8-Flash-Next-UD-IQ4_XS hybrid MI210+16T (:8074, MoE, forbidden np=2)
    # KV geometry (qwen4exp, q8_0/q8_0): 12 full-attn trunk layers (13,056 B/tok) +
    # 12 QSA indexer layers (4,896 B/tok) = 17,952 B/tok (f16 = 33,792 B/tok).
    # C27-r5 MTP verified points: d1k 52.48, d16k 45.14, d32k 45.45, d45k 38.76 (61.05-61.06 GiB VRAM).
    # Concurrent np2/np4 (Q38FN-HYBRID-MI210-CONCURRENT-NP2-NP4.json):
    #   np2 d1k 46.78 (dip below np1 52.48 -> forbidden), np4 d1k 55.01 (61.73 GiB),
    #   np2 d4k 25.13, np4 d4k 26.79 (collapses below np1 -> np_ceiling=1 at >=8k).
    q38fn_hybrid = GpuServingSurface(
        model_id="Qwen3.8-Flash-Next-UD-IQ4_XS",
        role="architect_general",
        port=8074,
        is_moe=True,
        kv_bytes_per_token=17952,
        vram_cap_gib=2.8,
        bw_collapse_budget_gib=1.5,
        np_ceiling_by_budget={2048: 4, 8192: 1, 16384: 1, 32768: 1},
        surface_points=(
            SurfacePoint(2048, 1, 52.48, 52.48, 61.05, "C27-r5:stage6_q38fn_hybrid_c27r5.mtp.d1k"),
            SurfacePoint(
                2048, 2, 46.78, 23.39, 60.93, "Q38FN-HYBRID-MI210-CONCURRENT-NP2-NP4:np2.d1k"
            ),
            SurfacePoint(
                2048, 4, 55.01, 13.7525, 61.73, "Q38FN-HYBRID-MI210-CONCURRENT-NP2-NP4:np4.d1k"
            ),
            SurfacePoint(8192, 1, 52.48, 52.48, 61.05, "C27-r5:stage6_q38fn_hybrid_c27r5.mtp.d1k"),
            SurfacePoint(
                8192, 2, 25.13, 12.565, 60.93, "Q38FN-HYBRID-MI210-CONCURRENT-NP2-NP4:np2.d4k"
            ),
            SurfacePoint(
                8192, 4, 26.79, 6.6975, 61.73, "Q38FN-HYBRID-MI210-CONCURRENT-NP2-NP4:np4.d4k"
            ),
            SurfacePoint(
                16384, 1, 45.14, 45.14, 61.05, "C27-r5:stage6_q38fn_hybrid_c27r5.mtp.d16k"
            ),
            SurfacePoint(
                32768, 1, 45.45, 45.45, 61.06, "C27-r5:stage6_q38fn_hybrid_c27r5.mtp.d32k"
            ),
            SurfacePoint(
                45000, 1, 38.76, 38.76, 61.06, "C27-r5:stage6_q38fn_hybrid_c27r5.mtp.d45k"
            ),
        ),
        forbidden_nps=(2,),
        cpu_fallback_role="architect_general_cpu_48t",
        aliases=(
            "q38fn_hybrid",
            "architect_general",
            "architect_general_hybrid",
            "qwen3.8-flash-next-ud-iq4_xs",
            "qwen3.8-flash-next",
            "qwen38_flash_next_ud_iq4xs_local",
            ":8074",
        ),
    )

    # 4. frontdoor_mi210_vram: Qwen3.6-35B-A3B-MTP-Q8_0 on MI210 100% VRAM (MoE, forbidden np=2)
    # KV geometry (qwen35moe GGUF): 40 layers, full_attention_interval=4 -> 10 full-attn layers *
    # 2(K+V) * 2 kv_heads * 256 dim * (34/32) B = 10,880 B/tok (q8_0 KV; f16 = 20,480 B/tok).
    # Config c27r5-35b-a3b-mi210-vram (C27-R5-CANONICAL-SERVING-CONFIGS.json): fa=on, q8_0/q8_0 KV,
    # spec_type=draft-mtp, draft_max=3, draft_p_min=0.0 (p_min>0 -> variable-length drafts -> -53% HIP-graph
    # cliff), n_ctx_by_np {1: 4096, 4: 6144, 8: 12288, 16: 24576} -> 1536 tok/slot for np>=4.
    # Wave 8 bare receipts (commit 66962c18f), sum_slot_tps (agg_tps in source tag):
    #   np1 153.561769 (WAVE8-BARE-DEFAULTS-AND-KVQ-KMEAN-MI210), np4 306.750106 (same),
    #   np8 273.575763 / agg 167.486982, np16 334.768163 / agg 194.46494 (WAVE8-BARE-EXTENDED-PEAKS-MI210),
    #   d32k 151.585489, d64k 121.313331 (WAVE8-BARE-35B-A3B-LONGCTX-MI210, np=1).
    # np8 < np4 sum (non-monotone); lookup still picks the max-agg non-forbidden point (np16 at <=1536).
    # Long-ctx measured at np=1 only -> np_ceiling=1 above 4096 tok. vram_cap/bw budgets are conservative
    # policy values (not measured knees): 64k tok * 10,880 B = 0.66 GiB; 1.0 GiB BW budget ~ 98.7k tok.
    frontdoor_mi210_vram = GpuServingSurface(
        model_id="Qwen3.6-35B-A3B-MTP-Q8_0",
        role="frontdoor_mi210_vram",
        port=0,
        is_moe=True,
        kv_bytes_per_token=10880,
        vram_cap_gib=24.0,
        bw_collapse_budget_gib=1.0,
        np_ceiling_by_budget={1536: 16, 4096: 1, 32768: 1, 65536: 1},
        surface_points=(
            SurfacePoint(
                1536,
                1,
                153.561769,
                153.561769,
                36.788006,
                "WAVE8-BARE-DEFAULTS-AND-KVQ-KMEAN-MI210:35B_A3B_MTP_bare_np1",
            ),
            SurfacePoint(
                1536,
                4,
                306.750106,
                76.6875265,
                37.644615,
                "WAVE8-BARE-DEFAULTS-AND-KVQ-KMEAN-MI210:35B_A3B_MTP_bare_np4",
            ),
            SurfacePoint(
                1536,
                8,
                273.575763,
                34.19697,
                38.73571,
                "WAVE8-BARE-EXTENDED-PEAKS-MI210:a3b_mtp_bare.np8(agg=167.486982)",
            ),
            SurfacePoint(
                1536,
                16,
                334.768163,
                20.92301,
                41.01289,
                "WAVE8-BARE-EXTENDED-PEAKS-MI210:a3b_mtp_bare.np16(agg=194.46494)",
            ),
            SurfacePoint(
                4096,
                1,
                153.561769,
                153.561769,
                36.788006,
                "WAVE8-BARE-DEFAULTS-AND-KVQ-KMEAN-MI210:35B_A3B_MTP_bare_np1",
            ),
            SurfacePoint(
                32768, 1, 151.585489, 151.585489, source="WAVE8-BARE-35B-A3B-LONGCTX-MI210:d32k"
            ),
            SurfacePoint(
                65536, 1, 121.313331, 121.313331, source="WAVE8-BARE-35B-A3B-LONGCTX-MI210:d64k"
            ),
        ),
        forbidden_nps=(2,),
        cpu_fallback_role="frontdoor",
        aliases=(
            "frontdoor_mi210_vram",
            "c27r5-35b-a3b-mi210-vram",
            "coder_moe_35b_a3b_mi210",
            "qwen3.6-35b-a3b-mtp-q8_0",
            "qwen36_35b_a3b_mtp_q8_local",
        ),
        draft_p_min=0.0,
        kv_dtype="q8_0",
    )

    return {
        "architect_critic": architect_critic,
        "inkling2_mini": inkling2_mini,
        "q38fn_hybrid": q38fn_hybrid,
        "frontdoor_mi210_vram": frontdoor_mi210_vram,
    }


def _normalize_key(identifier: str) -> str:
    return str(identifier or "").strip().lower()


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        iv = int(value)
        if iv > 0 and iv == value:
            return iv
    return None


def _extract_kv_bytes_from_block(block: Any, *, kv_dtype: str | None = None) -> int | None:
    if not isinstance(block, Mapping):
        return None
    if kv_dtype:
        by_dtype = block.get("kv_bytes_per_token_by_dtype")
        if isinstance(by_dtype, Mapping):
            matched = _positive_int(by_dtype.get(kv_dtype))
            if matched is not None:
                return matched
    direct = _positive_int(block.get("kv_bytes_per_token"))
    if direct is not None:
        return direct
    return None


def _is_gpu_server_entry(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    dev = str(entry.get("device") or "").strip().lower()
    return any(tok in dev for tok in ("rocm", "cuda", "gpu"))


def resolve_registry_kv_bytes_per_token(
    registry_doc: Mapping[str, Any],
    surface: GpuServingSurface,
) -> int | None:
    """Resolve ``kv_bytes_per_token`` for a ``GpuServingSurface`` from parsed registry YAML."""
    server_mode = registry_doc.get("server_mode")
    if not isinstance(server_mode, Mapping):
        server_mode = {}
    roles = registry_doc.get("roles")
    if not isinstance(roles, Mapping):
        roles = {}

    sm_entry = server_mode.get(surface.role)
    if not isinstance(sm_entry, Mapping):
        sm_entry = {}

    # Candidate role keys in `roles:` (model_role first, then surface.role, then aliases / model.name match)
    role_keys: list[str] = []
    model_role = sm_entry.get("model_role")
    if isinstance(model_role, str) and model_role.strip():
        role_keys.append(model_role.strip())
    for candidate in (surface.role, *surface.aliases):
        if isinstance(candidate, str) and candidate in roles and candidate not in role_keys:
            role_keys.append(candidate)
    needle_model = _normalize_key(surface.model_id)
    for rkey, rval in roles.items():
        if not isinstance(rval, Mapping):
            continue
        rmodel = rval.get("model")
        if isinstance(rmodel, Mapping) and _normalize_key(rmodel.get("name", "")) == needle_model:
            if str(rkey) not in role_keys:
                role_keys.append(str(rkey))

    gpu_candidates: list[Any] = []
    shape_candidates: list[Any] = []

    if _is_gpu_server_entry(sm_entry):
        shape_candidates.append(sm_entry.get("serving_shape"))
    gpu_candidates.append(sm_entry.get("optimal_gpu_serving"))

    for rkey in role_keys:
        rval = roles.get(rkey)
        if not isinstance(rval, Mapping):
            continue
        accel = rval.get("acceleration")
        if isinstance(accel, Mapping):
            gpu_candidates.append(accel.get("optimal_gpu_serving"))
        gpu_candidates.append(rval.get("optimal_gpu_serving"))
        gpu_candidates.append(rval.get("serving_shape"))

    # Fallback: `server_mode.<role>.serving_shape` even when device is omitted (e.g. minimal YAML)
    if sm_entry.get("serving_shape") not in shape_candidates:
        shape_candidates.append(sm_entry.get("serving_shape"))

    ordered = (
        shape_candidates + gpu_candidates
        if _is_gpu_server_entry(sm_entry)
        else gpu_candidates + shape_candidates
    )
    for block in ordered:
        val = _extract_kv_bytes_from_block(block, kv_dtype=surface.kv_dtype)
        if val is not None:
            return val
    return None


def load_gpu_serving_catalog_from_registry(
    registry_path: Path | str | None = None,
    *,
    base_catalog: Mapping[str, GpuServingSurface] | None = None,
) -> dict[str, GpuServingSurface]:
    """Load the GPU serving catalog, overriding ``kv_bytes_per_token`` from ``model_registry.yaml``.

    Falls back cleanly to the built-in GGUF-verified catalog when the registry file
    is absent, unreadable, or omits an experimental GPU model row.
    """
    catalog = dict(base_catalog) if base_catalog is not None else _build_default_catalog()
    path = Path(registry_path) if registry_path is not None else DEFAULT_MODEL_REGISTRY_PATH
    try:
        if not path.is_file():
            return catalog
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - fail safe to verified built-in catalog
        logger.warning(
            "Failed reading %s for GPU KV constants (%s); using built-in catalog", path, exc
        )
        return catalog

    if not isinstance(doc, Mapping):
        return catalog

    for key, surface in list(catalog.items()):
        reg_kv = resolve_registry_kv_bytes_per_token(doc, surface)
        if reg_kv is not None and reg_kv != surface.kv_bytes_per_token:
            catalog[key] = dataclasses.replace(surface, kv_bytes_per_token=reg_kv)
    return catalog


def read_registry_kv_bytes_per_token(
    role_or_model: str,
    registry_path: Path | str | None = None,
) -> int | None:
    """Read ``kv_bytes_per_token`` directly for a registry role or GPU catalog entry."""
    path = Path(registry_path) if registry_path is not None else DEFAULT_MODEL_REGISTRY_PATH
    if path.is_file():
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                needle = str(role_or_model or "").strip()
                server_mode = doc.get("server_mode")
                if isinstance(server_mode, Mapping) and needle in server_mode:
                    sm_entry = server_mode[needle]
                    if isinstance(sm_entry, Mapping):
                        val = _extract_kv_bytes_from_block(sm_entry.get("serving_shape"))
                        if val is not None:
                            return val
                roles = doc.get("roles")
                if isinstance(roles, Mapping) and needle in roles:
                    r_entry = roles[needle]
                    if isinstance(r_entry, Mapping):
                        accel = r_entry.get("acceleration")
                        if isinstance(accel, Mapping):
                            val = _extract_kv_bytes_from_block(accel.get("optimal_gpu_serving"))
                            if val is not None:
                                return val
        except Exception:  # noqa: BLE001
            pass
    surface = find_gpu_serving_surface(role_or_model)
    return surface.kv_bytes_per_token if surface is not None else None


OPTIMAL_GPU_SERVING_CATALOG: Mapping[str, GpuServingSurface] = MappingProxyType(
    load_gpu_serving_catalog_from_registry()
)


def find_gpu_serving_surface(
    model_or_role: str,
    *,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> GpuServingSurface | None:
    """Resolve a model ID, catalog key, role, or port alias to a ``GpuServingSurface``."""
    needle = _normalize_key(model_or_role)
    if not needle:
        return None
    cat = catalog if catalog is not None else OPTIMAL_GPU_SERVING_CATALOG

    # Direct key match (case-insensitive)
    for key, surface in cat.items():
        if _normalize_key(key) == needle:
            return surface

    # Model ID, role, port, or alias match
    for surface in cat.values():
        if needle == _normalize_key(surface.model_id) or needle == _normalize_key(surface.role):
            return surface
        if surface.port and (needle == str(surface.port) or needle == f":{surface.port}"):
            return surface
        if any(needle == _normalize_key(alias) for alias in surface.aliases):
            return surface
    return None


def get_gpu_serving_surface(
    model_or_role: str,
    *,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> GpuServingSurface:
    """Resolve ``model_or_role`` or raise ``KeyError`` if absent from the GPU catalog."""
    surface = find_gpu_serving_surface(model_or_role, catalog=catalog)
    if surface is None:
        raise KeyError(f"Unknown GPU serving surface: {model_or_role!r}")
    return surface


def lookup_np_policy(
    model_id: str,
    reasoning_budget_tokens: int,
    *,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> tuple[int, float, float, int]:
    """Pure lookup ``(model_id, reasoning_budget_tokens) -> (optimal_np, expected_agg_tps, expected_per_req_tps, np_ceiling)``."""
    budget = int(reasoning_budget_tokens)
    if budget < 0:
        raise ValueError(f"reasoning_budget_tokens must be >= 0, got {budget}")

    surface = get_gpu_serving_surface(model_id, catalog=catalog)
    np_ceiling = surface.np_ceiling(budget)
    forbidden = set(surface.forbidden_nps)

    # Pick the smallest measured budget bucket >= requested budget (or largest available).
    available_buckets = sorted({sp.budget_tokens for sp in surface.surface_points})
    target_bucket = available_buckets[-1]
    for b in available_buckets:
        if budget <= b:
            target_bucket = b
            break

    bucket_candidates = [
        sp
        for sp in surface.surface_points
        if sp.budget_tokens == target_bucket and sp.np <= np_ceiling and sp.np not in forbidden
    ]
    if not bucket_candidates:
        bucket_candidates = [
            sp for sp in surface.surface_points if sp.np <= np_ceiling and sp.np not in forbidden
        ]
    if not bucket_candidates:
        raise ValueError(
            f"No valid non-forbidden operating point <= np_ceiling={np_ceiling} "
            f"for {surface.model_id!r} at budget={budget}"
        )

    best = max(bucket_candidates, key=lambda sp: (sp.agg_tps, sp.per_req_tps, -sp.np))
    return (best.np, best.agg_tps, best.per_req_tps, np_ceiling)


@dataclass(frozen=True)
class GpuArmCandidateEval:
    """Per-candidate feasibility record produced by ``select_best_gpu_arm``."""

    role: str
    model_id: str
    feasible: bool
    reason: str
    projected_np: int = 0
    operating_np: int = 0
    expected_agg_tps: float = 0.0
    expected_per_req_tps: float = 0.0


@dataclass(frozen=True)
class GpuArmSelection:
    """Winning GPU arm for ``(budget_tokens, active_load)`` plus all candidate evaluations."""

    role: str
    model_id: str
    budget_tokens: int
    active_load: int
    projected_np: int
    operating_np: int
    expected_agg_tps: float
    expected_per_req_tps: float
    evaluations: tuple[GpuArmCandidateEval, ...]


def _evaluate_arm(surface: GpuServingSurface, budget: int, active_load: int) -> GpuArmCandidateEval:
    def _no(reason: str, projected: int = 0) -> GpuArmCandidateEval:
        return GpuArmCandidateEval(surface.role, surface.model_id, False, reason, projected)

    projected = active_load + 1
    ceiling = surface.np_ceiling(budget)
    if projected > ceiling:
        return _no("np_ceiling", projected)
    if projected in surface.forbidden_nps:
        return _no("forbidden_np", projected)
    projected_gib = projected * budget * surface.kv_bytes_per_token / _GIB_BYTES
    if projected_gib > surface.vram_cap_gib:
        return _no("vram_cap", projected)
    if projected_gib > surface.bw_collapse_budget_gib:
        return _no("bw_collapse", projected)

    buckets = sorted({sp.budget_tokens for sp in surface.surface_points})
    target_bucket = next((b for b in buckets if budget <= b), buckets[-1])
    forbidden = set(surface.forbidden_nps)
    points = [
        sp
        for sp in surface.surface_points
        if sp.budget_tokens == target_bucket
        and projected <= sp.np <= ceiling
        and sp.np not in forbidden
    ]
    if not points:
        return _no("no_measured_point", projected)
    # Smallest measured np able to host the projected concurrency.
    pt = min(points, key=lambda sp: sp.np)
    return GpuArmCandidateEval(
        surface.role,
        surface.model_id,
        True,
        "feasible",
        projected,
        pt.np,
        pt.agg_tps,
        pt.per_req_tps,
    )


def select_best_gpu_arm(
    budget_tokens: int,
    active_load: int,
    candidates: Sequence[str] | None = None,
    *,
    catalog: Mapping[str, GpuServingSurface] | None = None,
) -> GpuArmSelection | None:
    """Pick the GPU arm with the highest sustained throughput at ``(budget, load)``.

    Pure lookup (no inference, no flag dependency): ``active_load`` is the number of
    requests already in flight on each candidate arm, so the new request runs at
    ``np = active_load + 1``. An arm is infeasible when that np exceeds its
    ``np_ceiling(budget)``, hits a forbidden operating point (MoE ``np=2``), or the
    projected KV footprint breaches ``vram_cap_gib`` / ``bw_collapse_budget_gib``.
    Feasible arms rank by ``(agg_tps, per_req_tps)`` descending; ties keep candidate
    order. Returns ``None`` when no candidate is feasible. ``candidates=None`` means
    the whole catalog; unknown candidate names raise ``KeyError``.
    """
    budget = int(budget_tokens)
    load = int(active_load)
    if budget < 0:
        raise ValueError(f"budget_tokens must be >= 0, got {budget}")
    if load < 0:
        raise ValueError(f"active_load must be >= 0, got {load}")
    cat = catalog if catalog is not None else OPTIMAL_GPU_SERVING_CATALOG
    if candidates is None:
        surfaces = list(cat.values())
    else:
        surfaces = [get_gpu_serving_surface(c, catalog=cat) for c in candidates]

    evals = tuple(_evaluate_arm(sf, budget, load) for sf in surfaces)
    feasible = [e for e in evals if e.feasible]
    if not feasible:
        return None
    best = max(feasible, key=lambda e: (e.expected_agg_tps, e.expected_per_req_tps))
    # max() returns the first maximal element, preserving candidate order on ties.
    return GpuArmSelection(
        role=best.role,
        model_id=best.model_id,
        budget_tokens=budget,
        active_load=load,
        projected_np=best.projected_np,
        operating_np=best.operating_np,
        expected_agg_tps=best.expected_agg_tps,
        expected_per_req_tps=best.expected_per_req_tps,
        evaluations=evals,
    )


KV_TIME_SLOT_S = 0.5


@dataclass(frozen=True)
class KvGrowthProfile:
    """Historical decode rate and modal request latency for a serving role."""

    decode_tps: float
    modal_latency_s: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.decode_tps) or self.decode_tps < 0:
            raise ValueError("decode_tps must be finite and nonnegative")
        if not math.isfinite(self.modal_latency_s) or self.modal_latency_s <= 0:
            raise ValueError("modal_latency_s must be finite and positive")


@dataclass(frozen=True)
class _KvGrowth:
    profile: KvGrowthProfile
    prompt_tokens: int
    start_s: float

    def tokens_at(self, elapsed_s: float) -> int:
        return self.prompt_tokens + math.ceil(self.profile.decode_tps * elapsed_s)


def _peak_kv_bytes(slots: Sequence[ActiveGpuSlot], now: float, bytes_per_token: int) -> int:
    static_bytes = sum(slot.kv_bytes for slot in slots if slot.growth is None)
    projected = [
        (slot.growth, now - slot.growth.start_s) for slot in slots if slot.growth is not None
    ]
    horizon = max((growth.profile.modal_latency_s - age for growth, age in projected), default=0.0)
    peak = static_bytes
    for index in range(math.ceil(horizon / KV_TIME_SLOT_S)):
        start = index * KV_TIME_SLOT_S
        end = start + KV_TIME_SLOT_S
        # Charge each request's maximum growth within the slot, including partial slots.
        occupied = sum(
            growth.tokens_at(min(age + end, growth.profile.modal_latency_s))
            for growth, age in projected
            if age + start < growth.profile.modal_latency_s
        )
        peak = max(peak, static_bytes + occupied * bytes_per_token)
    return peak


@dataclass(frozen=True)
class ActiveGpuSlot:
    """One active request reservation counted against GPU VRAM and HBM bandwidth."""

    slot_id: str
    model_id: str
    budget_tokens: int
    kv_bytes: int
    np_ceiling: int
    growth: _KvGrowth | None = None


@dataclass(frozen=True)
class AdmissionDecision:
    """Typed decision emitted by ``GpuConcurrencyAdmissionController``."""

    action: str
    admitted: bool
    model_id: str
    role: str
    requested_budget_tokens: int
    granted_budget_tokens: int
    optimal_np: int
    expected_agg_tps: float
    expected_per_req_tps: float
    np_ceiling: int
    active_slots: int
    active_kv_gib: float
    projected_kv_gib: float
    vram_cap_gib: float
    bw_collapse_budget_gib: float
    binding_constraint: str
    reason: str
    fallback_target: str | None = None
    slot_id: str | None = None

    def __post_init__(self) -> None:
        if self.action not in VALID_ADMISSION_ACTIONS:
            raise ValueError(f"Unsupported admission action {self.action!r}")


class GpuConcurrencyAdmissionController:
    """Track GPU KV reservations against VRAM and bandwidth limits.

    Opt-in time-slot admission uses the role profile and request prompt size when
    both are available. Each profile ends at its modeled latency, while actual
    slot ownership and concurrency accounting last until release.
    """

    def __init__(
        self,
        catalog: Mapping[str, GpuServingSurface] | None = None,
        *,
        registry_path: Path | str | None = None,
        timeslot_kv_enabled: bool = False,
        role_kv_profiles: Mapping[str, KvGrowthProfile] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        base = (
            dict(catalog)
            if catalog is not None
            else load_gpu_serving_catalog_from_registry(registry_path)
        )
        self._timeslot_kv_enabled = timeslot_kv_enabled
        self._role_kv_profiles = dict(role_kv_profiles or {})
        self._clock = clock
        self._catalog: dict[str, GpuServingSurface] = base
        self._lock = threading.RLock()
        self._slots: dict[str, dict[str, ActiveGpuSlot]] = {}

    def active_slots(self, model_id: str) -> tuple[ActiveGpuSlot, ...]:
        surface = get_gpu_serving_surface(model_id, catalog=self._catalog)
        with self._lock:
            return tuple(self._slots.get(surface.model_id, {}).values())

    def active_kv_gib(self, model_id: str) -> float:
        surface = get_gpu_serving_surface(model_id, catalog=self._catalog)
        with self._lock:
            slots = self._slots.get(surface.model_id, {}).values()
            total_bytes = sum(s.kv_bytes for s in slots)
        return round(total_bytes / _GIB_BYTES, 6)

    def release_slot(self, model_id: str, slot_id: str) -> bool:
        surface = find_gpu_serving_surface(model_id, catalog=self._catalog)
        key = surface.model_id if surface is not None else str(model_id)
        with self._lock:
            bucket = self._slots.get(key)
            if not bucket:
                return False
            removed = bucket.pop(slot_id, None)
            if not bucket:
                self._slots.pop(key, None)
            return removed is not None

    def clear(self, model_id: str | None = None) -> None:
        with self._lock:
            if model_id is None:
                self._slots.clear()
                return
            surface = find_gpu_serving_surface(model_id, catalog=self._catalog)
            key = surface.model_id if surface is not None else str(model_id)
            self._slots.pop(key, None)

    def status_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            snap: dict[str, dict[str, Any]] = {}
            for key, surface in self._catalog.items():
                slots = self._slots.get(surface.model_id, {}).values()
                active_bytes = sum(s.kv_bytes for s in slots)
                snap[key] = {
                    "model_id": surface.model_id,
                    "role": surface.role,
                    "port": surface.port,
                    "active_slots": len(slots),
                    "active_kv_gib": round(active_bytes / _GIB_BYTES, 6),
                    "vram_cap_gib": surface.vram_cap_gib,
                    "bw_collapse_budget_gib": surface.bw_collapse_budget_gib,
                }
            return snap

    def _reject_or_fallback_action(
        self,
        surface: GpuServingSurface,
        *,
        prefer_cpu_fallback: bool,
    ) -> tuple[str, str | None]:
        if prefer_cpu_fallback and surface.cpu_fallback_role:
            return ACTION_ROUTE_CPU, surface.cpu_fallback_role
        return ACTION_QUEUE, None

    def evaluate_admission(
        self,
        model_id: str,
        reasoning_budget_tokens: int,
        *,
        target_np: int | None = None,
        allow_budget_shed: bool = True,
        min_budget_tokens: int = 1024,
        prefer_cpu_fallback: bool = True,
        acquire: bool = False,
        slot_id: str | None = None,
        enabled: bool | None = None,
        prompt_tokens: int | None = None,
    ) -> AdmissionDecision:
        """Evaluate GPU admission for a request with ``reasoning_budget_tokens``."""
        budget = max(0, int(reasoning_budget_tokens))
        active = gpu_np_budget_admission_enabled() if enabled is None else bool(enabled)

        surface = find_gpu_serving_surface(model_id, catalog=self._catalog)
        if not active:
            resolved_id = surface.model_id if surface is not None else str(model_id)
            resolved_role = surface.role if surface is not None else str(model_id)
            return AdmissionDecision(
                action=ACTION_ADMIT,
                admitted=True,
                model_id=resolved_id,
                role=resolved_role,
                requested_budget_tokens=budget,
                granted_budget_tokens=budget,
                optimal_np=0,
                expected_agg_tps=0.0,
                expected_per_req_tps=0.0,
                np_ceiling=0,
                active_slots=0,
                active_kv_gib=0.0,
                projected_kv_gib=0.0,
                vram_cap_gib=surface.vram_cap_gib if surface is not None else 0.0,
                bw_collapse_budget_gib=(
                    surface.bw_collapse_budget_gib if surface is not None else 0.0
                ),
                binding_constraint="flag_off",
                reason="flag_off",
            )

        if surface is None:
            return AdmissionDecision(
                action=ACTION_ADMIT,
                admitted=True,
                model_id=str(model_id),
                role=str(model_id),
                requested_budget_tokens=budget,
                granted_budget_tokens=budget,
                optimal_np=0,
                expected_agg_tps=0.0,
                expected_per_req_tps=0.0,
                np_ceiling=0,
                active_slots=0,
                active_kv_gib=0.0,
                projected_kv_gib=0.0,
                vram_cap_gib=0.0,
                bw_collapse_budget_gib=0.0,
                binding_constraint="non_gpu_surface",
                reason="model_not_in_gpu_catalog",
            )

        optimal_np, agg_tps, per_req_tps, np_ceiling = lookup_np_policy(
            surface.model_id, budget, catalog=self._catalog
        )

        with self._lock:
            slots_map = self._slots.setdefault(surface.model_id, {})
            live_slots = list(slots_map.values())
            active_count = len(live_slots)
            active_kv_bytes = sum(s.kv_bytes for s in live_slots)
            active_kv_gib = round(active_kv_bytes / _GIB_BYTES, 6)
            req_kv_bytes = budget * surface.kv_bytes_per_token
            candidate_growth = None
            active_peak_bytes = active_kv_bytes
            projected_kv_bytes = active_kv_bytes + req_kv_bytes
            if self._timeslot_kv_enabled:
                now = self._clock()
                profile = self._role_kv_profiles.get(surface.role)
                if profile is not None and prompt_tokens is not None:
                    if prompt_tokens < 0:
                        raise ValueError("prompt_tokens must be nonnegative")
                    candidate_growth = _KvGrowth(profile, prompt_tokens, now)
                    req_kv_bytes = (
                        candidate_growth.tokens_at(profile.modal_latency_s)
                        * surface.kv_bytes_per_token
                    )
                candidate = ActiveGpuSlot(
                    "", surface.model_id, budget, req_kv_bytes, np_ceiling, candidate_growth
                )
                projected_kv_bytes = _peak_kv_bytes(
                    [*live_slots, candidate], now, surface.kv_bytes_per_token
                )
                if candidate_growth is None:
                    active_peak_bytes = projected_kv_bytes - req_kv_bytes
            projected_kv_gib = round(projected_kv_bytes / _GIB_BYTES, 6)

            effective_np_ceiling = min([np_ceiling, *(s.np_ceiling for s in live_slots)])
            projected_slots = active_count + 1

            # 1. Forbidden operating point guard (e.g. MoE np=2 universal dip).
            if target_np is not None and int(target_np) in surface.forbidden_nps:
                action, fallback = self._reject_or_fallback_action(
                    surface, prefer_cpu_fallback=prefer_cpu_fallback
                )
                return AdmissionDecision(
                    action=action,
                    admitted=False,
                    model_id=surface.model_id,
                    role=surface.role,
                    requested_budget_tokens=budget,
                    granted_budget_tokens=0,
                    optimal_np=optimal_np,
                    expected_agg_tps=agg_tps,
                    expected_per_req_tps=per_req_tps,
                    np_ceiling=np_ceiling,
                    active_slots=active_count,
                    active_kv_gib=active_kv_gib,
                    projected_kv_gib=projected_kv_gib,
                    vram_cap_gib=surface.vram_cap_gib,
                    bw_collapse_budget_gib=surface.bw_collapse_budget_gib,
                    binding_constraint="forbidden_np",
                    reason=f"forbidden_np={int(target_np)} for {surface.model_id}",
                    fallback_target=fallback,
                )

            # 2. Per-budget concurrency ceiling enforcement.
            if projected_slots > effective_np_ceiling or (
                target_np is not None and int(target_np) > np_ceiling
            ):
                action, fallback = self._reject_or_fallback_action(
                    surface, prefer_cpu_fallback=prefer_cpu_fallback
                )
                return AdmissionDecision(
                    action=action,
                    admitted=False,
                    model_id=surface.model_id,
                    role=surface.role,
                    requested_budget_tokens=budget,
                    granted_budget_tokens=0,
                    optimal_np=optimal_np,
                    expected_agg_tps=agg_tps,
                    expected_per_req_tps=per_req_tps,
                    np_ceiling=effective_np_ceiling,
                    active_slots=active_count,
                    active_kv_gib=active_kv_gib,
                    projected_kv_gib=projected_kv_gib,
                    vram_cap_gib=surface.vram_cap_gib,
                    bw_collapse_budget_gib=surface.bw_collapse_budget_gib,
                    binding_constraint="np_ceiling",
                    reason=(
                        f"projected_slots={projected_slots} exceeds "
                        f"np_ceiling={effective_np_ceiling} at budget={budget}"
                    ),
                    fallback_target=fallback,
                )

            # 3. Dual capacity check: BOTH VRAM cap AND bandwidth-collapse ceiling.
            comparison_gib = (
                projected_kv_bytes / _GIB_BYTES if self._timeslot_kv_enabled else projected_kv_gib
            )
            vram_exceeded = comparison_gib > surface.vram_cap_gib
            bw_exceeded = comparison_gib > surface.bw_collapse_budget_gib
            if vram_exceeded or bw_exceeded:
                constraint = "vram_cap" if vram_exceeded else "bw_collapse"
                effective_cap_gib = min(surface.vram_cap_gib, surface.bw_collapse_budget_gib)
                remaining_bytes = max(0, int(effective_cap_gib * _GIB_BYTES) - active_peak_bytes)
                shed_tokens = remaining_bytes // surface.kv_bytes_per_token
                min_floor = max(1, int(min_budget_tokens))
                if (
                    allow_budget_shed
                    # A smaller reasoning grant cannot change the measured growth profile.
                    and candidate_growth is None
                    and shed_tokens >= min_floor
                    and shed_tokens < budget
                    and projected_slots <= surface.np_ceiling(shed_tokens)
                ):
                    shed_kv_bytes = shed_tokens * surface.kv_bytes_per_token
                    shed_proj_gib = round((active_peak_bytes + shed_kv_bytes) / _GIB_BYTES, 6)
                    reserved_id: str | None = None
                    if acquire:
                        reserved_id = slot_id or f"gpu-{uuid.uuid4().hex[:12]}"
                        slots_map[reserved_id] = ActiveGpuSlot(
                            slot_id=reserved_id,
                            model_id=surface.model_id,
                            budget_tokens=shed_tokens,
                            kv_bytes=shed_kv_bytes,
                            np_ceiling=surface.np_ceiling(shed_tokens),
                        )
                    s_opt_np, s_agg, s_per_req, s_ceil = lookup_np_policy(
                        surface.model_id, shed_tokens, catalog=self._catalog
                    )
                    return AdmissionDecision(
                        action=ACTION_SHED_BUDGET,
                        admitted=True,
                        model_id=surface.model_id,
                        role=surface.role,
                        requested_budget_tokens=budget,
                        granted_budget_tokens=shed_tokens,
                        optimal_np=s_opt_np,
                        expected_agg_tps=s_agg,
                        expected_per_req_tps=s_per_req,
                        np_ceiling=s_ceil,
                        active_slots=active_count + (1 if acquire else 0),
                        active_kv_gib=active_kv_gib,
                        projected_kv_gib=shed_proj_gib,
                        vram_cap_gib=surface.vram_cap_gib,
                        bw_collapse_budget_gib=surface.bw_collapse_budget_gib,
                        binding_constraint=constraint,
                        reason=(
                            f"shed_budget {budget}->{shed_tokens} under {constraint} "
                            f"(projected={projected_kv_gib:.4f} GiB)"
                        ),
                        slot_id=reserved_id,
                    )

                action, fallback = self._reject_or_fallback_action(
                    surface, prefer_cpu_fallback=prefer_cpu_fallback
                )
                return AdmissionDecision(
                    action=action,
                    admitted=False,
                    model_id=surface.model_id,
                    role=surface.role,
                    requested_budget_tokens=budget,
                    granted_budget_tokens=0,
                    optimal_np=optimal_np,
                    expected_agg_tps=agg_tps,
                    expected_per_req_tps=per_req_tps,
                    np_ceiling=np_ceiling,
                    active_slots=active_count,
                    active_kv_gib=active_kv_gib,
                    projected_kv_gib=projected_kv_gib,
                    vram_cap_gib=surface.vram_cap_gib,
                    bw_collapse_budget_gib=surface.bw_collapse_budget_gib,
                    binding_constraint=constraint,
                    reason=(
                        f"{constraint} exceeded: projected={projected_kv_gib:.4f} GiB "
                        f"(vram_cap={surface.vram_cap_gib}, "
                        f"bw_collapse={surface.bw_collapse_budget_gib})"
                    ),
                    fallback_target=fallback,
                )

            reserved_id = None
            if acquire:
                reserved_id = slot_id or f"gpu-{uuid.uuid4().hex[:12]}"
                slots_map[reserved_id] = ActiveGpuSlot(
                    slot_id=reserved_id,
                    model_id=surface.model_id,
                    budget_tokens=budget,
                    kv_bytes=req_kv_bytes,
                    np_ceiling=np_ceiling,
                    growth=candidate_growth,
                )
            return AdmissionDecision(
                action=ACTION_ADMIT,
                admitted=True,
                model_id=surface.model_id,
                role=surface.role,
                requested_budget_tokens=budget,
                granted_budget_tokens=budget,
                optimal_np=optimal_np,
                expected_agg_tps=agg_tps,
                expected_per_req_tps=per_req_tps,
                np_ceiling=np_ceiling,
                active_slots=active_count + (1 if acquire else 0),
                active_kv_gib=active_kv_gib,
                projected_kv_gib=projected_kv_gib,
                vram_cap_gib=surface.vram_cap_gib,
                bw_collapse_budget_gib=surface.bw_collapse_budget_gib,
                binding_constraint="",
                reason="admitted",
                slot_id=reserved_id,
            )

    def acquire_slot(
        self,
        model_id: str,
        reasoning_budget_tokens: int,
        *,
        slot_id: str | None = None,
        target_np: int | None = None,
        allow_budget_shed: bool = True,
        min_budget_tokens: int = 1024,
        prefer_cpu_fallback: bool = True,
        enabled: bool | None = None,
        prompt_tokens: int | None = None,
    ) -> AdmissionDecision:
        """Evaluate and, if admitted, reserve an active slot until ``release_slot``."""
        return self.evaluate_admission(
            model_id,
            reasoning_budget_tokens,
            target_np=target_np,
            allow_budget_shed=allow_budget_shed,
            min_budget_tokens=min_budget_tokens,
            prefer_cpu_fallback=prefer_cpu_fallback,
            acquire=True,
            slot_id=slot_id,
            enabled=enabled,
            prompt_tokens=prompt_tokens,
        )


_controller_lock = threading.Lock()
_default_controller: GpuConcurrencyAdmissionController | None = None


def get_gpu_admission_controller() -> GpuConcurrencyAdmissionController:
    """Return the process-wide ``GpuConcurrencyAdmissionController`` singleton."""
    global _default_controller
    with _controller_lock:
        if _default_controller is None:
            _default_controller = GpuConcurrencyAdmissionController()
        return _default_controller


def reset_gpu_admission_controller() -> None:
    """Reset the singleton controller (primarily for unit tests)."""
    global _default_controller
    with _controller_lock:
        _default_controller = None


def evaluate_gpu_concurrency_admission(
    role_or_model: str,
    reasoning_budget_tokens: int | None = None,
    *,
    target_np: int | None = None,
    allow_budget_shed: bool = True,
    min_budget_tokens: int = 1024,
    prefer_cpu_fallback: bool = True,
    acquire: bool = False,
    slot_id: str | None = None,
    controller: GpuConcurrencyAdmissionController | None = None,
    enabled: bool | None = None,
    prompt_tokens: int | None = None,
) -> AdmissionDecision:
    """Thin routing/admission hook; unconditional ADMIT pass-through when flag is off."""
    budget = 8192 if reasoning_budget_tokens is None else max(0, int(reasoning_budget_tokens))
    ctrl = controller or get_gpu_admission_controller()
    return ctrl.evaluate_admission(
        role_or_model,
        budget,
        target_np=target_np,
        allow_budget_shed=allow_budget_shed,
        min_budget_tokens=min_budget_tokens,
        prefer_cpu_fallback=prefer_cpu_fallback,
        acquire=acquire,
        slot_id=slot_id,
        enabled=enabled,
        prompt_tokens=prompt_tokens,
    )


__all__ = [
    "ACTION_ADMIT",
    "ACTION_QUEUE",
    "ACTION_ROUTE_CPU",
    "ACTION_SHED_BUDGET",
    "ActiveGpuSlot",
    "KvGrowthProfile",
    "AdmissionDecision",
    "DEFAULT_MODEL_REGISTRY_PATH",
    "GpuArmCandidateEval",
    "GpuArmSelection",
    "GpuConcurrencyAdmissionController",
    "GpuServingSurface",
    "OPTIMAL_GPU_SERVING_CATALOG",
    "SurfacePoint",
    "VALID_ADMISSION_ACTIONS",
    "evaluate_gpu_concurrency_admission",
    "find_gpu_serving_surface",
    "get_gpu_admission_controller",
    "get_gpu_serving_surface",
    "gpu_np_budget_admission_enabled",
    "load_gpu_serving_catalog_from_registry",
    "lookup_np_policy",
    "read_registry_kv_bytes_per_token",
    "reset_gpu_admission_controller",
    "resolve_registry_kv_bytes_per_token",
    "select_best_gpu_arm",
]
