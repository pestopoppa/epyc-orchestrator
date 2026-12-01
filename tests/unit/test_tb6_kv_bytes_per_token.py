"""Unit tests for GGUF-derived kv_bytes_per_token constants and TB-6 registry wiring."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
import yaml

from scripts.routing.compute_kv_bytes_per_token import (
    DEFAULT_MODEL_GGUFS,
    compute_kv_spec_from_gguf,
    compute_kv_spec_from_metadata,
)
from src.routing.gpu_concurrency_admission import (
    ACTION_ADMIT,
    ACTION_ROUTE_CPU,
    ACTION_SHED_BUDGET,
    OPTIMAL_GPU_SERVING_CATALOG,
    GpuConcurrencyAdmissionController,
    load_gpu_serving_catalog_from_registry,
    read_registry_kv_bytes_per_token,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_REGISTRY_PATH = REPO_ROOT / "orchestration" / "model_registry.yaml"


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path, kv_items: list[tuple[str, str, object]]) -> None:
    """Write a minimal valid GGUF v3 header with given typed KV entries."""
    chunks = [struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kv_items))]
    for key, kind, val in kv_items:
        chunks.append(_pack_gguf_str(key))
        if kind == "str":
            chunks.append(struct.pack("<I", 8))
            chunks.append(_pack_gguf_str(str(val)))
        elif kind == "u32":
            chunks.append(struct.pack("<II", 4, int(val)))
        elif kind == "bool":
            chunks.append(struct.pack("<I?", 7, bool(val)))
        elif kind == "bool_arr":
            arr = list(val)  # type: ignore[arg-type]
            chunks.append(struct.pack("<IIQ", 9, 7, len(arr)))
            chunks.extend(struct.pack("<?", bool(x)) for x in arr)
        elif kind == "u32_arr":
            arr = list(val)  # type: ignore[arg-type]
            chunks.append(struct.pack("<IIQ", 9, 4, len(arr)))
            chunks.extend(struct.pack("<I", int(x)) for x in arr)
        else:
            raise ValueError(kind)
    path.write_bytes(b"".join(chunks))


class TestSyntheticGgufHeaderCalculation:
    def test_hybrid_qwen35_excludes_nextn_and_ssm_layers(self, tmp_path: Path) -> None:
        gguf = tmp_path / "qwen35.gguf"
        _write_synthetic_gguf(
            gguf,
            [
                ("general.architecture", "str", "qwen35"),
                ("qwen35.block_count", "u32", 65),
                ("qwen35.nextn_predict_layers", "u32", 1),
                ("qwen35.full_attention_interval", "u32", 4),
                ("qwen35.attention.head_count", "u32", 24),
                ("qwen35.attention.head_count_kv", "u32", 4),
                ("qwen35.attention.key_length", "u32", 256),
                ("qwen35.attention.value_length", "u32", 256),
            ],
        )
        spec = compute_kv_spec_from_gguf(gguf)
        assert spec.trunk_layers == 64
        assert spec.full_attention_layers == 16
        assert spec.kv_bytes_per_token_f16 == 65536
        assert spec.kv_bytes_per_token_q8_0 == 34816
        assert spec.kv_bytes_per_token_q4_0 == 18432
        assert spec.bytes_per_token("q4_0", "f16") == 16384 * 18 // 32 + 16384 * 2

    def test_looped_inkling2_counts_full_attention_visit_slots_only(self, tmp_path: Path) -> None:
        gguf = tmp_path / "ink2.gguf"
        pattern = [i % 6 != 5 for i in range(24)]
        _write_synthetic_gguf(
            gguf,
            [
                ("general.architecture", "str", "inkling2_loop"),
                ("inkling2_loop.block_count", "u32", 24),
                ("inkling2_loop.attention.head_count_kv", "u32_arr", [8] * 24),
                ("inkling2_loop.attention.key_length", "u32", 128),
                ("inkling2_loop.attention.value_length", "u32", 128),
                ("inkling2_loop.attention.sliding_window", "u32", 1024),
                ("inkling2_loop.attention.sliding_window_pattern", "bool_arr", pattern),
                ("inkling2_loop.loop.start", "u32", 6),
                ("inkling2_loop.loop.end", "u32", 18),
                ("inkling2_loop.loop.count", "u32", 3),
            ],
        )
        spec = compute_kv_spec_from_gguf(gguf)
        assert spec.expanded_visit_layers == 48
        assert spec.full_attention_layers == 8
        assert spec.swa_layers == 40
        assert spec.kv_bytes_per_token_f16 == 32768
        assert spec.kv_bytes_per_token_q8_0 == 17408
        assert spec.kv_bytes_per_token_q4_0 == 9216

    def test_qwen4exp_includes_trunk_and_qsa_indexer(self) -> None:
        spec = compute_kv_spec_from_metadata(
            {
                "general.architecture": "qwen4exp",
                "qwen4exp.block_count": 48,
                "qwen4exp.full_attention_interval": 4,
                "qwen4exp.attention.head_count": 24,
                "qwen4exp.attention.head_count_kv": 2,
                "qwen4exp.attention.key_length": 256,
                "qwen4exp.attention.value_length": 256,
                "qwen4exp.attention.indexer.key_length": 128,
            }
        )
        assert spec.full_attention_layers == 12
        assert spec.trunk_kv_bytes_per_token_f16 == 24576
        assert spec.indexer_kv_bytes_per_token_f16 == 9216
        assert spec.kv_bytes_per_token_f16 == 33792
        assert spec.kv_bytes_per_token_q8_0 == 17952
        assert spec.kv_bytes_per_token_q4_0 == 9504

    def test_all_swa_dflash_has_zero_unbounded_kv(self) -> None:
        spec = compute_kv_spec_from_metadata(
            {
                "general.architecture": "dflash",
                "dflash.block_count": 5,
                "dflash.attention.head_count": 32,
                "dflash.attention.head_count_kv": 8,
                "dflash.attention.key_length": 128,
                "dflash.attention.value_length": 128,
                "dflash.attention.sliding_window": 2048,
                "dflash.attention.sliding_window_pattern": [True] * 5,
            }
        )
        assert spec.full_attention_layers == 0
        assert spec.swa_layers == 5
        assert spec.kv_bytes_per_token_f16 == 0
        assert spec.kv_bytes_per_token_q8_0 == 0
        assert spec.kv_bytes_per_token_q4_0 == 0


class TestRealHostGgufsAndRegistrySync:
    @pytest.mark.parametrize(
        "label,expected_arch,expected_full_attn,expected_f16,expected_q8,expected_q4",
        [
            ("qwen38_27b_q8", "qwen35", 16, 65536, 34816, 18432),
            ("qwen38_27b_dflash2_fc", "dflash", 0, 0, 0, 0),
            ("qwen38_27b_dflash2_q8", "dflash", 0, 0, 0, 0),
            ("inkling2_mini_iq3s", "inkling2_loop", 8, 32768, 17408, 9216),
            ("qwen38_flash_next_ud_iq4xs", "qwen4exp", 12, 33792, 17952, 9504),
            ("qwen36_35b_a3b_mtp_q8", "qwen35moe", 10, 20480, 10880, 5760),
            ("qwen3_vl_30b_a3b_q4km", "qwen3vlmoe", 48, 98304, 52224, 27648),
        ],
    )
    def test_real_gguf_headers_match_exact_constants(
        self,
        label: str,
        expected_arch: str,
        expected_full_attn: int,
        expected_f16: int,
        expected_q8: int,
        expected_q4: int,
    ) -> None:
        gguf_map = dict(DEFAULT_MODEL_GGUFS)
        gguf_path = Path(gguf_map[label])
        if not gguf_path.exists():
            pytest.skip(f"GGUF absent on host: {gguf_path}")

        spec = compute_kv_spec_from_gguf(gguf_path)
        assert spec.architecture == expected_arch
        assert spec.full_attention_layers == expected_full_attn
        assert spec.kv_bytes_per_token_f16 == expected_f16
        assert spec.kv_bytes_per_token_q8_0 == expected_q8
        assert spec.kv_bytes_per_token_q4_0 == expected_q4

    def test_live_model_registry_carries_exact_kv_bytes_constants(self) -> None:
        doc = yaml.safe_load(LIVE_REGISTRY_PATH.read_text(encoding="utf-8"))
        sm = doc["server_mode"]
        roles = doc["roles"]

        # :8083 Qwen3.8-27B Q8 + DFlash2 (q8_0/q8_0)
        assert sm["architect_critic"]["serving_shape"]["kv_bytes_per_token"] == 34816
        assert (
            sm["architect_critic"]["serving_shape"]["kv_bytes_per_token_by_dtype"]["f16"]
            == 65536
        )
        assert (
            roles["qwen38_27b_q8_local"]["acceleration"]["optimal_gpu_serving"][
                "kv_bytes_per_token"
            ]
            == 34816
        )

        # :8086 Qwen3-VL-30B-A3B Q4_K_M (q8_0/q8_0)
        assert sm["worker_vision"]["serving_shape"]["kv_bytes_per_token"] == 52224
        assert (
            sm["worker_vision"]["serving_shape"]["kv_bytes_per_token_by_dtype"]["f16"]
            == 98304
        )

        # :8074 Qwen3.8-Flash-Next (f16/f16 CPU serving shape vs q8_0/q8_0 C27-r5 GPU hybrid)
        assert sm["architect_general"]["serving_shape"]["kv_bytes_per_token"] == 33792
        assert (
            roles["qwen38_flash_next_ud_iq4xs_local"]["acceleration"]["optimal_gpu_serving"][
                "kv_bytes_per_token"
            ]
            == 17952
        )

        # :8070 Qwen3.6-35B-A3B-MTP Q8 (q8_0/q8_0 CPU serving shape vs f16/f16 GPU bench)
        assert sm["frontdoor"]["serving_shape"]["kv_bytes_per_token"] == 10880
        assert (
            roles["qwen36_35b_a3b_mtp_q8_local"]["acceleration"]["optimal_gpu_serving"][
                "kv_bytes_per_token"
            ]
            == 20480
        )

        assert read_registry_kv_bytes_per_token("architect_critic") == 34816
        assert read_registry_kv_bytes_per_token("worker_vision") == 52224
        assert read_registry_kv_bytes_per_token("frontdoor") == 10880
        assert read_registry_kv_bytes_per_token("architect_general") == 33792

    def test_tb6_catalog_reads_constants_from_registry_and_reacts_to_override(
        self, tmp_path: Path
    ) -> None:
        # Live catalog aligns with model_registry.yaml + exact GGUF constants
        assert OPTIMAL_GPU_SERVING_CATALOG["architect_critic"].kv_bytes_per_token == 34816
        assert OPTIMAL_GPU_SERVING_CATALOG["inkling2_mini"].kv_bytes_per_token == 32768
        assert OPTIMAL_GPU_SERVING_CATALOG["q38fn_hybrid"].kv_bytes_per_token == 17952

        # Missing registry falls back safely to built-in catalog
        fallback_cat = load_gpu_serving_catalog_from_registry(tmp_path / "missing.yaml")
        assert fallback_cat["architect_critic"].kv_bytes_per_token == 34816
        assert fallback_cat["inkling2_mini"].kv_bytes_per_token == 32768
        assert fallback_cat["q38fn_hybrid"].kv_bytes_per_token == 17952

        # Mutated registry dynamically overrides TB-6 admission math
        override_yaml = tmp_path / "override_registry.yaml"
        override_yaml.write_text(
            yaml.safe_dump(
                {
                    "server_mode": {
                        "architect_critic": {
                            "device": "ROCm0",
                            "serving_shape": {"kv_bytes_per_token": 65536},
                        }
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        ctrl = GpuConcurrencyAdmissionController(registry_path=override_yaml)
        assert ctrl.status_snapshot()["architect_critic"] is not None
        # At 65536 B/tok (f16), 81920 tokens = 5.0 GiB > bw_collapse_budget_gib (4.25 GiB)
        shed = ctrl.evaluate_admission(
            "architect_critic",
            81920,
            allow_budget_shed=True,
            min_budget_tokens=1024,
            enabled=True,
        )
        assert shed.action == ACTION_SHED_BUDGET
        assert shed.binding_constraint == "bw_collapse"
        assert shed.granted_budget_tokens < 81920

        # Whereas at q8_0 (34816 B/tok), 81920 tokens = 2.65625 GiB <= 4.25 GiB -> ADMIT!
        live_ctrl = GpuConcurrencyAdmissionController(registry_path=LIVE_REGISTRY_PATH)
        admit = live_ctrl.evaluate_admission(
            "architect_critic",
            81920,
            allow_budget_shed=True,
            enabled=True,
        )
        assert admit.action == ACTION_ADMIT
        assert admit.admitted is True

        # Reject path under override when shedding disabled
        rejected = ctrl.evaluate_admission(
            "architect_critic",
            81920,
            allow_budget_shed=False,
            prefer_cpu_fallback=True,
            enabled=True,
        )
        assert rejected.action == ACTION_ROUTE_CPU
        assert rejected.binding_constraint == "bw_collapse"
