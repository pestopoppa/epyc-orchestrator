"""RTG-VAR-2 tests: descriptor v3 variant sub-entries, quant normalization, SEC-ART pin reuse."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.registry import migrate_descriptor_variants as migrate_cli
from src.registry import artifact_integrity
from src.registry.model_descriptors import (
    DEFAULT_DESCRIPTOR_OUTPUT,
    DEFAULT_LEAN_REGISTRY,
    VARIANT_POLICY,
    VARIANT_REQUIRED_FIELDS,
    DescriptorVariantError,
    VariantRecord,
    compile_model_descriptors,
    load_yaml_mapping,
    make_variant_id,
    migrate_descriptors_add_variants,
    normalize_backend_label,
    normalize_device_label,
    normalize_quant_label,
    validate_descriptor_variants,
    validate_variant_record,
    write_model_descriptors,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STACK_PRIORS_PATH = REPO_ROOT / "orchestration" / "derived" / "stack_priors.yaml"

PIN_SHA_A = "a" * 64
PIN_SHA_B = "b" * 64
PIN_SHA_SHARD2 = "c" * 64
PIN_SHA_SHARD3 = "d" * 64


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Quant, device, and backend normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   \t\n ", None),
        ("Q8_0", "Q8_0"),
        ("q8_0", "Q8_0"),
        ("  q8-0  ", "Q8_0"),
        ("Q4_K_M", "Q4_K_M"),
        ("q4_k_m", "Q4_K_M"),
        ("q4-k-m", "Q4_K_M"),
        ("Q4 K M", "Q4_K_M"),
        ("q4km", "Q4_K_M"),
        ("q4k_m", "Q4_K_M"),
        ("q4_km", "Q4_K_M"),
        ("q4_k_s", "Q4_K_S"),
        ("q4kxl", "Q4_K_XL"),
        ("q6k", "Q6_K"),
        ("UD-IQ4_XS", "UD-IQ4_XS"),
        ("ud-iq4_xs", "UD-IQ4_XS"),
        ("UD_IQ4_XS", "UD-IQ4_XS"),
        ("  ud  iq4-xs ", "UD-IQ4_XS"),
        ("ud-iq4xs", "UD-IQ4_XS"),
        ("ud_q4_k_xl", "UD-Q4_K_XL"),
        ("ud-q4kxl", "UD-Q4_K_XL"),
        ("ud-iq2_m", "UD-IQ2_M"),
        ("i1-IQ2_M", "I1-IQ2_M"),
        ("IQ3_S", "IQ3_S"),
        ("iq3_s", "IQ3_S"),
        ("iq3-s", "IQ3_S"),
        ("iq3s", "IQ3_S"),
        ("iq4nl", "IQ4_NL"),
        ("MXFP4", "MXFP4"),
        ("  mxfp4 ", "MXFP4"),
        ("mxfp4-moe", "MXFP4_MOE"),
        ("f16", "F16"),
        ("fp16", "F16"),
        ("FP16", "F16"),
        ("bf16", "BF16"),
        ("bfloat16", "BF16"),
        ("f16_upcast", "F16_UPCAST"),
        ("fp16-upcast", "F16_UPCAST"),
        ("Q2_g64", "Q2_G64"),
        ("tq3", "TQ3"),
        ("tq2-0", "TQ2_0"),
        (
            "mixed_q4kexperts_f16hc_f16compressor_f16indexer_q8attn_q8shared_q8out",
            "MIXED_Q4KEXPERTS_F16HC_F16COMPRESSOR_F16INDEXER_Q8ATTN_Q8SHARED_Q8OUT",
        ),
    ],
)
def test_normalize_quant_label_fleet_formats_and_idempotence(
    raw: str | None, expected: str | None
) -> None:
    normalized = normalize_quant_label(raw)
    assert normalized == expected
    assert normalize_quant_label(normalized) == normalized


def test_normalize_quant_label_idempotent_over_live_registry_quants() -> None:
    registry = load_yaml_mapping(DEFAULT_LEAN_REGISTRY)
    quants = [
        cfg["model"]["quant"]
        for cfg in (registry.get("roles") or {}).values()
        if isinstance(cfg, dict)
        and isinstance(cfg.get("model"), dict)
        and cfg["model"].get("quant") is not None
    ]
    assert quants, "expected at least one quant declaration in live lean registry"
    for raw in quants:
        norm = normalize_quant_label(str(raw))
        assert isinstance(norm, str) and norm
        assert normalize_quant_label(norm) == norm


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "cpu"),
        ("", "cpu"),
        ("none", "cpu"),
        ("NONE", "cpu"),
        ("cpu", "cpu"),
        ("CPU", "cpu"),
        ("ROCm0", "ROCm0"),
        ("rocm0", "ROCm0"),
        ("rocm:1", "ROCm1"),
        ("cuda:0", "CUDA0"),
        ("vulkan0", "Vulkan0"),
    ],
)
def test_normalize_device_label(raw: str | None, expected: str) -> None:
    assert normalize_device_label(raw) == expected


def test_normalize_backend_label_and_variant_id() -> None:
    assert normalize_backend_label(None) == "llama.cpp"
    assert normalize_backend_label("  Llama.CPP  ") == "llama.cpp"
    assert normalize_backend_label("IK-PR1744") == "ik-pr1744"
    assert (
        make_variant_id("qwen3.8-27b-q8_0", "llama.cpp", "ROCm0")
        == "qwen3.8-27b-q8_0::llama.cpp::rocm0"
    )
    assert (
        make_variant_id("qwen3.8-27b-q8_0", "llama.cpp", "cpu", disambiguator="AltPath")
        == "qwen3.8-27b-q8_0::llama.cpp::cpu::altpath"
    )


# ---------------------------------------------------------------------------
# 2. Live descriptor v3 migration + SEC-ART pin reuse + zero GGUF hashing
# ---------------------------------------------------------------------------


def test_live_descriptors_migrate_every_physical_model_without_gguf_hashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every existing (model, quant) record in orchestration/model_descriptors.yaml
    resolves to >= 1 validated variant reusing SEC-ART pins with zero file hashing.
    """

    def _forbid_hash(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("RTG-VAR-2 migration must NEVER hash GGUF files on disk")

    monkeypatch.setattr(artifact_integrity, "sha256_file", _forbid_hash)
    monkeypatch.setattr(artifact_integrity, "register_gguf", _forbid_hash)
    monkeypatch.setattr(hashlib, "sha256", _forbid_hash)

    live_descriptors = load_yaml_mapping(DEFAULT_DESCRIPTOR_OUTPUT)
    original_snapshot = copy.deepcopy(live_descriptors)
    live_registry = load_yaml_mapping(DEFAULT_LEAN_REGISTRY)

    migrated = migrate_descriptors_add_variants(
        live_descriptors,
        lean_registry=live_registry,
    )

    # Pure / non-mutating on the caller's dict.
    assert live_descriptors == original_snapshot
    assert migrated["descriptor_version"] == 3
    assert migrated["variant_policy"] == VARIANT_POLICY
    assert migrated["model_id_policy"]["invariant"].endswith("never by role name")
    assert validate_descriptor_variants(migrated, require_variants=True) == []

    # Idempotent: migrating an already-migrated document is a fixed point.
    assert (
        migrate_descriptors_add_variants(migrated, lean_registry=live_registry) == migrated
    )

    original_by_id = {m["model_id"]: m for m in original_snapshot["models"]}
    migrated_by_id = {m["model_id"]: m for m in migrated["models"]}
    assert set(migrated_by_id) == set(original_by_id)
    assert len(migrated_by_id) == 4

    pins = artifact_integrity.pin_index(live_registry)
    expected_devices = {
        "qwen3-vl-30b-a3b-q4_k_m": "cpu",
        "qwen3.6-35b-a3b-mtp-q8_0": "cpu",
        "qwen3.8-27b-q8_0": "ROCm0",
        "qwen3.8-flash-next-ud-iq4_xs": "cpu",
    }

    for model_id, model in migrated_by_id.items():
        # Per-(model, quant) identity & role_bindings preserved verbatim.
        assert model["role_bindings"] == original_by_id[model_id]["role_bindings"]
        variants = model["variants"]
        assert len(variants) == 1, f"expected 1 deduplicated variant for {model_id}, got {variants}"

        variant = variants[0]
        assert set(VARIANT_REQUIRED_FIELDS) <= set(variant)
        assert VariantRecord.from_dict(variant).to_dict() == variant
        assert variant["backend"] == "llama.cpp"
        assert variant["device"] == expected_devices[model_id]
        assert variant["quant_normalized"] == normalize_quant_label(original_by_id[model_id]["quant"])
        assert variant["sha256_provenance"] == "sec_art_registry_pin"
        assert isinstance(variant["path"], str) and variant["path"].endswith(".gguf")

        # SHA-256 matches SEC-ART pin_index verbatim (never re-hashed).
        real_path = str(Path(variant["path"]).resolve())
        assert real_path in pins
        assert variant["sha256"] == pins[real_path].sha256

        # Zero invented throughput: matches descriptor speed evidence verbatim.
        source_tps = original_by_id[model_id]["speed"]["measured"][0]["value_tps"]
        assert variant["measured_tps"] == source_tps
        assert isinstance(variant["quality_ref"], str) and variant["quality_ref"]

    # Vision model reuses explicit tracked evidence file path from quality.measured.
    vl_variant = migrated_by_id["qwen3-vl-30b-a3b-q4_k_m"]["variants"][0]
    assert vl_variant["quality_ref"] == "data/vision_mmmu_cutover_20260731/results.json"

    # Multi-shard GGUF reuses both sibling shard pins from SEC-ART.
    fn_variant = migrated_by_id["qwen3.8-flash-next-ud-iq4_xs"]["variants"][0]
    assert len(fn_variant["shard_sha256"]) == 2
    assert set(fn_variant["shard_sha256"]) == {
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf",
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf",
    }


def test_live_model_descriptors_hash_pin_in_stack_priors_remains_intact() -> None:
    """Confirm RTG-VAR-2 did not break the hash pin in orchestration/derived/stack_priors.yaml."""
    priors = load_yaml_mapping(STACK_PRIORS_PATH)
    pinned_sha = priors["source_artifacts"]["descriptors"]["sha256"]
    actual_sha = hashlib.sha256(DEFAULT_DESCRIPTOR_OUTPUT.read_bytes()).hexdigest()
    assert actual_sha == pinned_sha


# ---------------------------------------------------------------------------
# 3. Unpinned / ledger fallback / zero invented measurements / multi-device
# ---------------------------------------------------------------------------


def test_unpinned_and_unmeasured_model_never_invents_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        artifact_integrity,
        "sha256_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not hash")),
    )

    unpinned_path = str(tmp_path / "models" / "synthetic-q4.gguf")
    registry = {
        "server_mode": {
            "draft_lane": {
                "port": 8199,
                "model_path": unpinned_path,
                "model_role": "draft_lane",
            }
        },
        "roles": {
            "draft_lane": {
                "model": {
                    "name": "Synthetic-7B",
                    "path": unpinned_path,
                    "quant": "  q4-k-m ",
                    "architecture": "dense",
                    "size_gb": 4.2,
                }
            }
        },
    }
    descriptors = {
        "descriptor_version": 3,
        "model_id_policy": {
            "canonical_shape": "family-params-active-quant",
            "invariant": "model records are keyed by physical model identity, never by role name",
        },
        "models": [
            {
                "model_id": "synthetic-7b-q4_k_m",
                "quant": "  q4-k-m ",
                "role_bindings": {
                    "roles": ["draft_lane"],
                    "server_roles": ["draft_lane"],
                    "runtime_aliases": [],
                    "shared_mmap": True,
                },
                "quality": {
                    "suite_vector": {},
                    "source": "orchestration/model_registry.yaml",
                    "eval_protocol": "MEASUREMENT.md#canonical-quality",
                    "measured": [],
                },
                "speed": {
                    "solo_96t_tps": None,
                    "quarter_48t_tps": None,
                    "prefill_tps": None,
                    "optimized_tps": None,
                    "source": "orchestration/model_registry.yaml",
                    "measured": [],
                },
                "serving": {"binary": "llama.cpp", "server_role": "draft_lane", "ports": [8199]},
                "known_gaps": [],
            }
        ],
    }

    migrated = migrate_descriptors_add_variants(descriptors, lean_registry=registry)
    model = migrated["models"][0]
    assert model["quant"] == "Q4_K_M"
    assert len(model["variants"]) == 1
    variant = model["variants"][0]
    assert variant["quant_normalized"] == "Q4_K_M"
    assert variant["sha256"] is None
    assert variant["sha256_provenance"] == "unpinned"
    assert variant["measured_tps"] is None
    assert variant["quality_ref"] is None

    # Optional read-only SEC-ART ledger fallback populates sha256 without hashing file.
    ledger_file = tmp_path / "ledger.json"
    real_unpinned = str(Path(unpinned_path).resolve())
    ledger_file.write_text(
        json.dumps({"schema": 1, "entries": {real_unpinned: {"sha256": PIN_SHA_B}}}),
        encoding="utf-8",
    )
    migrated_with_ledger = migrate_descriptors_add_variants(
        descriptors, lean_registry=registry, ledger_path=ledger_file
    )
    lv = migrated_with_ledger["models"][0]["variants"][0]
    assert lv["sha256"] == PIN_SHA_B
    assert lv["sha256_provenance"] == "sec_art_ledger_unpinned"

    # Descriptor-only migration (no registry) still yields >= 1 valid variant.
    migrated_no_reg = migrate_descriptors_add_variants(descriptors, lean_registry=None)
    nv = migrated_no_reg["models"][0]["variants"][0]
    assert nv["path"] is None
    assert nv["sha256"] is None
    assert nv["sha256_provenance"] == "path_missing"
    assert nv["measured_tps"] is None
    assert nv["quality_ref"] is None


def test_multi_device_physical_model_emits_distinct_variants_without_tps_bleed(
    tmp_path: Path,
) -> None:
    """One (model, quant) served on both CPU and ROCm0 emits 2 sub-entries under
    the single model record, with role_bindings staying on the model and zero TPS bleed.
    """
    model_path = str(tmp_path / "models" / "Qwen3.8-27B-Q8_0.gguf")
    registry = {
        "server_mode": {
            "lane_cpu": {
                "port": 8070,
                "model_path": model_path,
                "model_role": "shared_27b",
                "device": "none",
                "throughput": 21.5,
            },
            "lane_gpu": {
                "port": 8083,
                "model_path": model_path,
                "model_role": "shared_27b",
                "device": "ROCm0",
                # Deliberately unmeasured on GPU: must stay None, never copy 21.5!
                "throughput": None,
            },
            "lane_gpu_alias": {
                "port": 8083,
                "alias_of": "lane_gpu",
                "model_role": "shared_27b",
            },
        },
        "roles": {
            "shared_27b": {
                "model": {
                    "name": "Qwen3.8-27B-Q8_0",
                    "path": model_path,
                    "quant": "q8_0",
                    "sha256": PIN_SHA_A,
                    "architecture": "qwen35",
                    "size_gb": 27.05,
                }
            }
        },
    }
    descriptors = {
        "descriptor_version": 3,
        "models": [
            {
                "model_id": "qwen3.8-27b-q8_0",
                "quant": "q8_0",
                "role_bindings": {
                    "roles": ["lane_cpu", "lane_gpu", "lane_gpu_alias", "shared_27b"],
                    "server_roles": ["lane_cpu", "lane_gpu", "lane_gpu_alias"],
                    "runtime_aliases": [],
                    "shared_mmap": True,
                },
                "quality": {
                    "suite_vector": {"math": 0.85},
                    "source": "orchestration/model_registry.yaml",
                    "eval_protocol": "MEASUREMENT.md#canonical-quality",
                    "measured": [],
                },
                "speed": {
                    "solo_96t_tps": 21.5,
                    "quarter_48t_tps": None,
                    "prefill_tps": None,
                    "optimized_tps": 21.5,
                    "source": "orchestration/model_registry.yaml",
                    "measured": [{"protocol": "server_mode throughput", "value_tps": 21.5}],
                },
                "serving": {"binary": "llama.cpp", "server_role": "lane_cpu", "ports": [8070, 8083]},
                "known_gaps": [],
            }
        ],
    }

    migrated = migrate_descriptors_add_variants(descriptors, lean_registry=registry)
    assert len(migrated["models"]) == 1
    model = migrated["models"][0]
    assert model["role_bindings"]["roles"] == ["lane_cpu", "lane_gpu", "lane_gpu_alias", "shared_27b"]

    variants_by_dev = {v["device"]: v for v in model["variants"]}
    assert set(variants_by_dev) == {"cpu", "ROCm0"}
    assert variants_by_dev["cpu"]["variant_id"] == "qwen3.8-27b-q8_0::llama.cpp::cpu"
    assert variants_by_dev["cpu"]["measured_tps"] == 21.5
    assert variants_by_dev["cpu"]["sha256"] == PIN_SHA_A
    assert variants_by_dev["ROCm0"]["variant_id"] == "qwen3.8-27b-q8_0::llama.cpp::rocm0"
    assert variants_by_dev["ROCm0"]["measured_tps"] is None
    assert variants_by_dev["ROCm0"]["sha256"] == PIN_SHA_A


# ---------------------------------------------------------------------------
# 4. Strict schema & role_bindings invariant validation
# ---------------------------------------------------------------------------


def _minimal_valid_migrated() -> dict[str, Any]:
    return {
        "descriptor_version": 3,
        "variant_policy": copy.deepcopy(VARIANT_POLICY),
        "models": [
            {
                "model_id": "demo-7b-q4_k_m",
                "quant": "Q4_K_M",
                "role_bindings": {
                    "roles": ["worker_general"],
                    "server_roles": ["worker"],
                    "runtime_aliases": [],
                    "shared_mmap": True,
                },
                "variants": [
                    {
                        "variant_id": "demo-7b-q4_k_m::llama.cpp::cpu",
                        "backend": "llama.cpp",
                        "device": "cpu",
                        "quant_normalized": "Q4_K_M",
                        "path": "/models/demo-7b-q4_k_m.gguf",
                        "sha256": PIN_SHA_A,
                        "sha256_provenance": "sec_art_registry_pin",
                        "measured_tps": 32.5,
                        "quality_ref": "orchestration/model_registry.yaml#demo-7b-q4_k_m",
                    }
                ],
            }
        ],
    }


def test_validator_rejects_variant_keyed_role_bindings() -> None:
    base = _minimal_valid_migrated()
    assert validate_descriptor_variants(base, require_variants=True) == []

    # Case 1: variant_id inside role_bindings.roles
    bad_roles = copy.deepcopy(base)
    bad_roles["models"][0]["role_bindings"]["roles"].append("demo-7b-q4_k_m::llama.cpp::cpu")
    errs = validate_descriptor_variants(bad_roles, require_variants=True)
    assert any("targets a variant" in e for e in errs)

    # Case 2: forbidden variant_id key inside role_bindings
    bad_key = copy.deepcopy(base)
    bad_key["models"][0]["role_bindings"]["variant_id"] = "demo-7b-q4_k_m::llama.cpp::cpu"
    errs = validate_descriptor_variants(bad_key, require_variants=True)
    assert any("forbidden keys" in e for e in errs)

    # Case 3: role_bindings placed inside a variant sub-entry
    bad_nested = copy.deepcopy(base)
    bad_nested["models"][0]["variants"][0]["role_bindings"] = {"roles": ["worker_general"]}
    errs = validate_descriptor_variants(bad_nested, require_variants=True)
    assert any("must never carry role_bindings" in e for e in errs)

    # Case 4: variant syntax inside alias_overrides
    bad_override = copy.deepcopy(base)
    bad_override["models"][0]["role_bindings"]["alias_overrides"] = [
        {"role": "worker_math", "served_by": "demo-7b-q4_k_m::llama.cpp::cpu"}
    ]
    errs = validate_descriptor_variants(bad_override, require_variants=True)
    assert any("alias_overrides.served_by" in e for e in errs)


def test_validator_rejects_malformed_variant_fields() -> None:
    base = _minimal_valid_migrated()

    # Empty variants list rejected when required
    empty_variants = copy.deepcopy(base)
    empty_variants["models"][0]["variants"] = []
    assert any("empty" in e for e in validate_descriptor_variants(empty_variants, require_variants=True))

    # Non-canonical quant_normalized rejected
    bad_quant = copy.deepcopy(base["models"][0]["variants"][0])
    bad_quant["quant_normalized"] = "q4_k_m"
    assert any("not canonical" in e for e in validate_variant_record(bad_quant, model_id="demo-7b-q4_k_m"))

    # Quant mismatch vs parent model rejected
    mismatch_quant = copy.deepcopy(base["models"][0]["variants"][0])
    mismatch_quant["quant_normalized"] = "Q8_0"
    assert any(
        "disagrees with parent" in e
        for e in validate_variant_record(
            mismatch_quant, model_id="demo-7b-q4_k_m", expected_quant="Q4_K_M"
        )
    )

    # Pin provenance without valid 64-hex sha256 rejected
    bad_pin = copy.deepcopy(base["models"][0]["variants"][0])
    bad_pin["sha256"] = None
    assert any("requires a 64-hex sha256" in e for e in validate_variant_record(bad_pin))

    # Unpinned provenance with non-null sha256 rejected
    bad_unpinned = copy.deepcopy(base["models"][0]["variants"][0])
    bad_unpinned["sha256_provenance"] = "unpinned"
    assert any("must pair with sha256=null" in e for e in validate_variant_record(bad_unpinned))

    # Non-positive / NaN / bool measured_tps rejected
    for bad_val in (0, -1.5, math.nan, math.inf, True):
        bad_tps = copy.deepcopy(base["models"][0]["variants"][0])
        bad_tps["measured_tps"] = bad_val
        assert any("measured_tps" in e for e in validate_variant_record(bad_tps))

    # Duplicate variant_id rejected
    dup = copy.deepcopy(base)
    dup["models"][0]["variants"].append(copy.deepcopy(dup["models"][0]["variants"][0]))
    assert any("duplicate variant_id" in e for e in validate_descriptor_variants(dup))

    # migrate_descriptors_add_variants raises DescriptorVariantError on broken models list
    with pytest.raises(DescriptorVariantError):
        migrate_descriptors_add_variants({"models": "not-a-list"})


# ---------------------------------------------------------------------------
# 5. Compiler integration (opt-in default parity + include_variants=True)
# ---------------------------------------------------------------------------


def test_compile_model_descriptors_include_variants_opt_in_and_default_parity(
    tmp_path: Path,
) -> None:
    model_path = str(tmp_path / "models" / "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")
    lean_path = _write_yaml(
        tmp_path / "model_registry.yaml",
        {
            "server_mode": {
                "architect_general": {
                    "port": 8074,
                    "model": model_path,
                    "model_role": "architect_general",
                    "throughput": 52.7,
                    "numa_instances": 1,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            },
            "roles": {
                "architect_general": {
                    "model": {
                        "name": "Qwen3.8-Flash-Next-UD-IQ4_XS",
                        "path": model_path,
                        "quant": "  ud-iq4-xs  ",
                        "sha256": PIN_SHA_A,
                        "shard_sha256": {
                            "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf": PIN_SHA_SHARD2,
                            "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf": PIN_SHA_SHARD3,
                        },
                        "architecture": "qwen4exp",
                        "size_gb": 87.25,
                        "ctx_max": 262144,
                    },
                    "performance": {
                        "quality_pct": 80,
                        "baseline_tps": 27.9,
                        "optimized_tps": 43.3,
                    },
                    "memory": {"pinned": True},
                }
            },
        },
    )

    # Default compile stays byte-identical (opt-in, like RTG-VAR-1 host_capabilities).
    default_compiled = compile_model_descriptors(
        lean_registry_path=lean_path,
        research_registry_path=None,
        active_roles={"architect_general"},
    )
    assert "variant_policy" not in default_compiled
    assert "variants" not in default_compiled["models"][0]

    # Opt-in include_variants=True emits validated variants + normalized quant + SEC-ART pins.
    out_path = tmp_path / "model_descriptors.yaml"
    with_variants = write_model_descriptors(
        out_path,
        lean_registry_path=lean_path,
        research_registry_path=None,
        active_roles={"architect_general"},
        include_variants=True,
    )
    loaded = load_yaml_mapping(out_path)
    assert loaded == with_variants
    assert loaded["variant_policy"] == VARIANT_POLICY
    assert validate_descriptor_variants(loaded, require_variants=True) == []

    model = loaded["models"][0]
    assert model["quant"] == "UD-IQ4_XS"
    assert len(model["variants"]) == 1
    variant = model["variants"][0]
    assert variant["quant_normalized"] == "UD-IQ4_XS"
    assert variant["device"] == "cpu"
    assert variant["backend"] == "llama.cpp"
    assert variant["sha256"] == PIN_SHA_A
    assert variant["sha256_provenance"] == "sec_art_registry_pin"
    assert variant["shard_sha256"] == {
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf": PIN_SHA_SHARD2,
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf": PIN_SHA_SHARD3,
    }
    assert variant["measured_tps"] == 52.7


# ---------------------------------------------------------------------------
# 6. CLI dry-run, json-summary, write, and check mode
# ---------------------------------------------------------------------------


def test_migrate_cli_dry_run_json_summary_and_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # --json-summary against the real checked-in descriptors
    rc = migrate_cli.main(["--json-summary"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["model_count"] == 4
    assert summary["variant_count"] == 4
    assert summary["sec_art_registry_pinned_variants"] == 4
    assert summary["sec_art_shard_pins_reused"] == 2

    # --dry-run prints valid migrated YAML without modifying the input file
    before_bytes = DEFAULT_DESCRIPTOR_OUTPUT.read_bytes()
    rc = migrate_cli.main(["--dry-run"])
    assert rc == 0
    rendered = yaml.safe_load(capsys.readouterr().out)
    assert validate_descriptor_variants(rendered, require_variants=True) == []
    assert DEFAULT_DESCRIPTOR_OUTPUT.read_bytes() == before_bytes

    # --check returns 1 on unmigrated live file, 0 on freshly migrated output copy
    assert migrate_cli.main(["--check"]) == 1
    _ = capsys.readouterr()

    out_copy = tmp_path / "model_descriptors_migrated.yaml"
    assert migrate_cli.main(["--output", str(out_copy)]) == 0
    _ = capsys.readouterr()
    assert migrate_cli.main(["--descriptors", str(out_copy), "--check"]) == 0
