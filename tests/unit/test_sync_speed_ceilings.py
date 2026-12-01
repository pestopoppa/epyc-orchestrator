"""Unit tests for scripts/autopilot/sync_speed_ceilings.py (AP-72 C27-r5 / E22 sync)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.autopilot.sync_speed_ceilings import (
    CANONICAL_ACTIVE_MODELS,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_OUTPUT_PATH,
    MissingModelError,
    build_speed_ceilings_payload,
    compute_ceiling_tps,
    compute_tpot_floor_ms,
    compute_ttft_floor_ms,
    get_latency_floors,
    main,
    render_yaml,
)


def _synthetic_manifest(*, include_vl: bool = True) -> dict[str, Any]:
    servers: list[dict[str, Any]] = [
        {
            "server_mode": "architect_critic",
            "model": "Qwen3.8-27B-Q8_0",
            "optimal": {"config": {"n_parallel": 4}},
            "ap72_metrics": {
                "roofline_tps": 64.0,
                "slots": 4,
                "peak_single_slot_tps": 156.0,
                "peak_pp_tps": 970.0,
            },
        },
        {
            "server_mode": "coder_moe_35b_a3b",
            "model": "Qwen3.6-35B-A3B-MTP-Q8_0",
            "ap72_metrics": {
                "roofline_tps": 52.23,
                "slots": 4,
                "peak_single_slot_tps": 150.37,
                "peak_pp_tps": 2550.0,
            },
        },
        {
            "server_mode": "architect_general_hybrid",
            "model": "Qwen3.8-Flash-Next-UD-IQ4_XS",
            "ap72_metrics": {
                "roofline_tps": 83.88,
                "slots": 1,
                "peak_single_slot_tps": 83.88,
                "peak_pp_tps": 1136.0,
            },
        },
        {
            "server_mode": "inkling2_mini",
            "model": "Inkling-2-Mini-GSQ-RCO-IQ3_S",
            "ap72_metrics": {
                "roofline_tps": 88.75,
                "slots": 4,
                "peak_single_slot_tps": 112.18,
                "peak_pp_tps": 1178.0,
            },
        },
        {
            "server_mode": "deepseek_v4_1_flash_hybrid",
            "model": "DeepSeek-V4.1-Flash-MXFP4",
            "ap72_metrics": {
                "roofline_tps": 25.62,
                "slots": 4,
                "peak_single_slot_tps": 25.62,
                "peak_pp_tps": 203.0,
            },
        },
        {
            "server_mode": "routing_decider_domain_cpu",
            "model": "elephant-1.Q8_0.gguf",
            "ap72_metrics": {
                "roofline_tps": 0.83,
                "slots": 1,
                "peak_single_slot_tps": 0.83,
                "peak_pp_tps": 850.0,
            },
        },
        {
            "server_mode": "routing_decider_priority_cpu",
            "model": "KnowLine-4B-Gen5.5.Q8_0.gguf",
            "ap72_metrics": {
                "roofline_tps": 1.24,
                "slots": 1,
                "peak_single_slot_tps": 1.24,
                "peak_pp_tps": 1270.0,
            },
        },
    ]
    if include_vl:
        servers.append(
            {
                "server_mode": "worker_vision",
                "model": "Qwen3-VL-30B-A3B-Q4_K_M",
                "ap72_metrics": {
                    "roofline_tps": 112.2,
                    "slots": 1,
                    "peak_single_slot_tps": 112.2,
                    "peak_pp_tps": 1356.95,
                },
            }
        )
    return {
        "schema": "epyc.champion.serving_config.v1",
        "champion": "C27-r5",
        "generated_utc": "2026-12-01T18:02:00Z",
        "short_sha": "857d70ad1",
        "llama_version": 10855,
        "era": "E22-cpu-membw-ddr5-5600-20261129",
        "servers": servers,
    }


def test_real_c27r5_manifest_ingestion_covers_all_eight_models() -> None:
    if not DEFAULT_MANIFEST_PATH.is_file():
        pytest.skip("C27-r5.serving-config.json not present in environment")
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    payload = build_speed_ceilings_payload(manifest, mode="full")
    assert payload["bound_enabled_default"] is False
    assert payload["margin"] == 0.10
    models = payload["models"]
    assert tuple(models.keys()) == CANONICAL_ACTIVE_MODELS
    for mid, entry in models.items():
        assert entry["manifest_commit"] == "857d70ad1", mid
        assert entry["llama_version"] == 10855, mid
        assert entry["era"] == "E22-cpu-membw-ddr5-5600-20261129", mid
        assert entry["source_artifact"], mid
        assert entry["tpot_floor_ms"] > 0.0 and math.isfinite(entry["tpot_floor_ms"]), mid
        assert entry["ttft_floor_ms"] > 0.0 and math.isfinite(entry["ttft_floor_ms"]), mid
        assert entry["ceiling_tps"] == pytest.approx(
            entry["roofline_tps"] * entry["slots"] * 1.10, rel=1e-5
        ), mid


def test_manifest_only_fallback_without_companion_jsons() -> None:
    if not DEFAULT_MANIFEST_PATH.is_file():
        pytest.skip("C27-r5.serving-config.json not present in environment")
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    payload = build_speed_ceilings_payload(
        manifest, mode="full", workspace_root=Path("/nonexistent-workspace-root")
    )
    assert set(payload["models"].keys()) == set(CANONICAL_ACTIVE_MODELS)
    for mid, entry in payload["models"].items():
        assert entry["ceiling_tps"] > 0.0, mid
        assert entry["tpot_floor_ms"] > 0.0, mid
        assert entry["ttft_floor_ms"] > 0.0, mid


def test_floor_positivity_and_monotonicity() -> None:
    tpot_slow = compute_tpot_floor_ms(20.0, margin=0.10)
    tpot_mid = compute_tpot_floor_ms(50.0, margin=0.10)
    tpot_fast = compute_tpot_floor_ms(150.0, margin=0.10)
    assert tpot_slow > tpot_mid > tpot_fast > 0.0
    assert tpot_mid == pytest.approx(1000.0 / (50.0 * 1.10), rel=1e-6)

    ttft_slow_pp = compute_ttft_floor_ms(200.0, ref_prompt_tokens=1024, margin=0.10)
    ttft_fast_pp = compute_ttft_floor_ms(1000.0, ref_prompt_tokens=1024, margin=0.10)
    assert ttft_slow_pp > ttft_fast_pp > 0.0

    ttft_short = compute_ttft_floor_ms(1000.0, ref_prompt_tokens=512, margin=0.10)
    ttft_long = compute_ttft_floor_ms(1000.0, ref_prompt_tokens=2048, margin=0.10)
    assert ttft_long > ttft_fast_pp > ttft_short > 0.0

    with pytest.raises(ValueError):
        compute_tpot_floor_ms(0.0)
    with pytest.raises(ValueError):
        compute_tpot_floor_ms(math.nan)
    with pytest.raises(ValueError):
        compute_ttft_floor_ms(100.0, ref_prompt_tokens=0)
    with pytest.raises(ValueError):
        compute_ceiling_tps(10.0, slots=0)


def test_missing_model_refusal(tmp_path: Path) -> None:
    manifest = _synthetic_manifest(include_vl=True)
    # Remove Inkling-2-Mini from servers
    manifest["servers"] = [
        s for s in manifest["servers"] if s["server_mode"] != "inkling2_mini"
    ]
    manifest_path = tmp_path / "manifest_missing.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out_path = tmp_path / "ceilings.yaml"

    with pytest.raises(MissingModelError, match="inkling-2-mini-gsq-rco-iq3_s"):
        build_speed_ceilings_payload(
            manifest,
            mode="full",
            workspace_root=tmp_path,
            descriptors_path=tmp_path / "nonexistent_descriptors.yaml",
        )

    rc = main(
        [
            "--manifest",
            str(manifest_path),
            "--output",
            str(out_path),
            "--descriptors",
            str(tmp_path / "nonexistent_descriptors.yaml"),
            "--workspace-root",
            str(tmp_path),
            "--mode",
            "full",
            "--write",
        ]
    )
    assert rc == 2
    assert not out_path.exists()


def test_cli_write_check_drift_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _synthetic_manifest(include_vl=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out_path = tmp_path / "autopilot_speed_ceilings.yaml"

    common_args = [
        "--manifest",
        str(manifest_path),
        "--output",
        str(out_path),
        "--descriptors",
        str(tmp_path / "none.yaml"),
        "--workspace-root",
        str(tmp_path),
        "--mode",
        "full",
    ]

    # Dry-run must not write the output file
    assert main([*common_args, "--dry-run", "--json"]) == 0
    assert not out_path.exists()
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["in_sync"] is False
    assert len(dry_out["c27r5_models"]) == 8

    # --check before write detects missing target (exit 1)
    assert main([*common_args, "--check"]) == 1
    capsys.readouterr()

    # --write persists YAML; subsequent --check exits 0
    assert main([*common_args, "--write"]) == 0
    assert out_path.is_file()
    assert main([*common_args, "--check"]) == 0
    capsys.readouterr()

    # Introduce drift in YAML -> --check exits 1 without modifying file
    drifted = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    drifted["models"]["elephant-1"]["tpot_floor_ms"] = 123.456
    out_path.write_text(yaml.safe_dump(drifted, sort_keys=False), encoding="utf-8")
    before_bytes = out_path.read_bytes()
    assert main([*common_args, "--check"]) == 1
    assert out_path.read_bytes() == before_bytes


def test_roundtrip_yaml_and_latency_floor_accessor() -> None:
    manifest = _synthetic_manifest(include_vl=True)
    payload = build_speed_ceilings_payload(manifest, mode="full")
    roundtrip = yaml.safe_load(render_yaml(payload))
    assert roundtrip == payload
    assert roundtrip["bound_enabled_default"] is False

    for mid in CANONICAL_ACTIVE_MODELS:
        floors = get_latency_floors(mid, table=roundtrip)
        assert floors is not None, mid
        assert floors["tpot_floor_ms"] == pytest.approx(
            1000.0 / (floors["peak_single_slot_tps"] * 1.10), rel=1e-5
        )
        assert floors["ttft_floor_ms"] == pytest.approx(
            1000.0 * floors["ref_prompt_tokens"] / (floors["peak_pp_tps"] * 1.10), rel=1e-5
        )
        assert floors["manifest_commit"] == "857d70ad1"
        assert floors["era"] == "E22-cpu-membw-ddr5-5600-20261129"

    # Alias resolution + fail-open on unknown model
    assert get_latency_floors("elephant-1.Q8_0.gguf", table=roundtrip)["model_id"] == "elephant-1"
    assert get_latency_floors("KnowLine-4B-Gen5.5.Q8_0.gguf", table=roundtrip)["model_id"] == "knowline-4b"
    assert get_latency_floors("unknown-model-99b", table=roundtrip) is None


def test_repo_autopilot_speed_ceilings_is_synced_and_bound_off() -> None:
    if not DEFAULT_MANIFEST_PATH.is_file() or not DEFAULT_OUTPUT_PATH.is_file():
        pytest.skip("Repo manifest or autopilot_speed_ceilings.yaml missing")
    rc = main(["--check"])
    assert rc == 0
    table = yaml.safe_load(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert table["bound_enabled_default"] is False
    assert set(table["c27r5_models"].keys()) == set(CANONICAL_ACTIVE_MODELS)
    for mid, entry in table["models"].items():
        assert entry["tpot_floor_ms"] > 0.0, mid
        assert entry["ttft_floor_ms"] > 0.0, mid
    # Verify deep copy additive mode preserves legacy ceilings
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    regenerated = build_speed_ceilings_payload(
        manifest, existing_table=copy.deepcopy(table), mode="additive"
    )
    assert regenerated["c27r5_models"] == table["c27r5_models"]
