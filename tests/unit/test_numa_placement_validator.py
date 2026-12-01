"""Unit tests for scripts/audit/numa_placement_validator.py (INF-45 / E22)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.audit.numa_placement_validator import (
    E22_ERA_ID,
    PlacementEntry,
    audit_repo,
    find_hygiene_violations,
    fold_physical_cores,
    main,
    nodes_for_cpus,
    parse_cpu_list,
    parse_numactl_policy,
    run_self_tests,
    validate_era_freshness,
    validate_placement_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_parse_cpu_list_and_smt_folding() -> None:
    cpus = parse_cpu_list("40-47,136-143")
    assert cpus == set(range(40, 48)) | set(range(136, 144))
    assert fold_physical_cores(cpus) == set(range(40, 48))
    assert nodes_for_cpus(cpus) == (1,)

    with pytest.raises(ValueError):
        parse_cpu_list("47-40")
    with pytest.raises(ValueError):
        parse_cpu_list("192")
    with pytest.raises(ValueError):
        parse_cpu_list("abc")


def test_valid_e22_four_partition_placement() -> None:
    entries = [
        PlacementEntry(
            role="q0_35b",
            cpu_list="0-23",
            threads=24,
            numactl_policy="numactl --cpunodebind=0 --membind=0 taskset -c 0-23",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            device="cpu",
            ngl=0,
            mmap=False,
        ),
        PlacementEntry(
            role="q1_35b",
            cpu_list="24-47",
            threads=24,
            numactl_policy="numactl --cpunodebind=1 --membind=1 taskset -c 24-47",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            device="cpu",
            ngl=0,
            mmap=False,
        ),
        PlacementEntry(
            role="q2_35b",
            cpu_list="48-71",
            threads=24,
            numactl_policy="numactl --cpunodebind=2 --membind=2 taskset -c 48-71",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            device="cpu",
            ngl=0,
            mmap=False,
        ),
        PlacementEntry(
            role="q3_35b",
            cpu_list="72-95",
            threads=24,
            numactl_policy="numactl --cpunodebind=3 --membind=3 taskset -c 72-95",
            model="Qwen3.6-35B-A3B-MTP-Q8_0",
            device="cpu",
            ngl=0,
            mmap=False,
        ),
    ]
    res = validate_placement_plan(
        entries,
        era=E22_ERA_ID,
        measured_at="2026-12-01T19:00:00Z",
        assumed_membw_gbs=124.8,
        assumed_scope="24t_node",
        memory_speed_mts=5600,
        df_channel_interleave=True,
    )
    assert res["valid"] is True
    assert res["error_count"] == 0
    assert res["summary"]["allocated_physical_cores"] == 96
    assert res["summary"]["allocated_numa_nodes"] == [0, 1, 2, 3]


def test_valid_e22_hybrid_mi210_0_15_plus_27b_q1_plus_48t_half() -> None:
    entries = [
        PlacementEntry(
            role="architect_general_hybrid",
            cpu_list="0-15",
            threads=16,
            numactl_policy="numactl --cpunodebind=0 --membind=0 taskset -c 0-15",
            model="Qwen3.8-Flash-Next-UD-IQ4_XS",
            device="ROCm0",
            ngl=99,
            mmap=False,
            surface="HYBRID_MI210_PLUS_16T_NODE0",
        ),
        PlacementEntry(
            role="architect_critic",
            cpu_list="24-47",
            threads=24,
            numactl_policy="numactl --cpunodebind=1 --membind=1 taskset -c 24-47",
            model="Qwen3.8-27B-Q8_0",
            device="ROCm0",
            ngl=99,
            mmap=False,
            gpu_host_lane=True,
            spec_type="draft-dflash",
            surface="MI210_100PCT_VRAM",
        ),
        PlacementEntry(
            role="worker_vision_cpu",
            cpu_list="48-95",
            threads=48,
            numactl_policy="numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 --no-mmap",
            model="Qwen3-VL-30B-A3B-Q4_K_M",
            device="cpu",
            ngl=0,
            mmap=False,
            surface="CPU_48T_HALF_SOCKET",
        ),
    ]
    res = validate_placement_plan(entries, era=E22_ERA_ID, measured_at="2026-12-01T19:30:00Z")
    assert res["valid"] is True
    assert res["error_count"] == 0
    assert res["warning_count"] == 0


def test_cross_numa_overlap_rejected() -> None:
    entries = [
        PlacementEntry("half_a", "0-47", 48, "interleave=0,1", mmap=False),
        PlacementEntry("straddler", "24-71", 48, "interleave=1,2", mmap=False),
    ]
    res = validate_placement_plan(entries, era=E22_ERA_ID)
    codes = {f["code"] for f in res["findings"]}
    assert res["valid"] is False
    assert "CONCURRENT_LOGICAL_CPU_OVERLAP" in codes
    assert "CONCURRENT_NUMA_NODE_OVERLAP" in codes


def test_disjoint_cores_on_same_numa_node_flagged() -> None:
    entries = [
        PlacementEntry("mi210_hybrid", "0-15", 16, "membind=0", device="ROCm0", ngl=99, mmap=False),
        PlacementEntry("aux_node0", "16-23", 8, "membind=0", device="cpu", ngl=0, mmap=False),
    ]
    res = validate_placement_plan(entries, era=E22_ERA_ID, require_disjoint_numa_nodes=True)
    codes = {f["code"] for f in res["findings"]}
    assert res["valid"] is False
    assert "CONCURRENT_NUMA_NODE_OVERLAP" in codes
    assert "CONCURRENT_LOGICAL_CPU_OVERLAP" not in codes


def test_smt_sibling_collision_rejected() -> None:
    entries = [
        PlacementEntry("cpu_q3", "72-95", 24, "membind=3", mmap=False),
        PlacementEntry(
            "gpu_host_legacy",
            "184-191",
            8,
            "membind=3",
            device="ROCm0",
            ngl="all",
            gpu_host_lane=True,
        ),
    ]
    res = validate_placement_plan(entries, era=E22_ERA_ID)
    codes = {f["code"] for f in res["findings"]}
    assert res["valid"] is False
    assert "SMT_SIBLING_COLLISION" in codes
    assert "CONCURRENT_LOGICAL_CPU_OVERLAP" not in codes


def test_27b_df2_on_cpu_refused() -> None:
    for bad_device, bad_ngl, bad_surface in (
        ("cpu", 0, "CPU_48T_HALF_SOCKET"),
        ("none", 0, "CPU_24T_LOCAL_QUARTER"),
        ("ROCm0", 0, "MI210_100PCT_VRAM"),
    ):
        res = validate_placement_plan(
            [
                PlacementEntry(
                    role="architect_critic",
                    cpu_list="24-47",
                    threads=24,
                    numactl_policy="membind=1",
                    model="Qwen3.8-27B-Q8_0",
                    device=bad_device,
                    ngl=bad_ngl,
                    mmap=False,
                    spec_type="draft-dflash",
                    surface=bad_surface,
                )
            ],
            era=E22_ERA_ID,
        )
        codes = {f["code"] for f in res["findings"]}
        assert res["valid"] is False
        assert "GPU_ONLY_MODEL_ON_CPU" in codes


def test_membind_and_interleave_consistency_rules() -> None:
    # 1. --interleave=all on 24T quarter is rejected
    r_q = validate_placement_plan(
        [PlacementEntry("q0", "0-23", 24, "interleave=all", mmap=False)],
        era=E22_ERA_ID,
    )
    assert not r_q["valid"]
    assert "INTERLEAVE_ALL_ON_QUARTER" in {f["code"] for f in r_q["findings"]}

    # 2. --interleave=all on 48T half rejected unless explicit opt-in with --no-mmap
    r_h = validate_placement_plan(
        [PlacementEntry("h1", "48-95", 48, "interleave=all", mmap=False)],
        era=E22_ERA_ID,
    )
    assert not r_h["valid"]
    assert "INTERLEAVE_ALL_ON_HALF" in {f["code"] for f in r_h["findings"]}

    r_h_opt = validate_placement_plan(
        [
            PlacementEntry(
                "h1",
                "48-95",
                48,
                "cpunodebind=2,3 --interleave=all",
                mmap=False,
                cross_node_interleave_opt_in=True,
            )
        ],
        era=E22_ERA_ID,
    )
    assert r_h_opt["valid"] is True
    assert "HALF_INTERLEAVE_ALL_OPT_IN" in {f["code"] for f in r_h_opt["findings"]}

    # 3. Single-node membind on 2-node half is rejected
    r_partial = validate_placement_plan(
        [PlacementEntry("h1", "48-95", 48, "membind=2", mmap=False)],
        era=E22_ERA_ID,
    )
    assert not r_partial["valid"]
    assert "NUMA_POLICY_PARTIAL_NODE_BIND" in {f["code"] for f in r_partial["findings"]}

    # 4. Partial policy on 96T full socket is rejected
    r_full = validate_placement_plan(
        [PlacementEntry("full", "0-95", 96, "interleave=0,1", mmap=False)],
        era=E22_ERA_ID,
    )
    assert not r_full["valid"]
    assert "PARTIAL_POLICY_ON_FULL_SOCKET" in {f["code"] for f in r_full["findings"]}

    # 5. mmap=True on sub-full CPU quarter/half is rejected
    r_mmap = validate_placement_plan(
        [PlacementEntry("q0", "0-23", 24, "membind=0", mmap=True)],
        era=E22_ERA_ID,
    )
    assert not r_mmap["valid"]
    assert "MMAP_DEFEATS_NUMA_POLICY" in {f["code"] for f in r_mmap["findings"]}

    # 6. SMT oversubscription (threads != physical cores) is rejected
    r_smt = validate_placement_plan(
        [PlacementEntry("q0", "0-23,96-119", 48, "membind=0", mmap=False)],
        era=E22_ERA_ID,
    )
    assert not r_smt["valid"]
    assert "THREAD_COUNT_CORE_MISMATCH" in {f["code"] for f in r_smt["findings"]}

    # 7. Parse CLI prefix forms cleanly
    pol = parse_numactl_policy("numactl --cpunodebind=2,3 --interleave=2,3 taskset -c 48-95 --no-mmap")
    assert pol.cpunodebind_nodes == (2, 3)
    assert pol.interleave_nodes == (2, 3)
    assert pol.taskset_cpus == "48-95"
    assert pol.no_mmap_flag is True


def test_mi210_0_15_isolation_enforcement() -> None:
    res = validate_placement_plan(
        [
            PlacementEntry(
                role="architect_general_hybrid",
                cpu_list="0-15",
                threads=16,
                numactl_policy="cpunodebind=0 --membind=0",
                model="Qwen3.8-Flash-Next-UD-IQ4_XS",
                device="ROCm0",
                ngl=99,
                mmap=False,
                surface="HYBRID_MI210_PLUS_16T_NODE0",
            ),
            PlacementEntry(
                role="whisper",
                cpu_list="96-111",
                threads=16,
                numactl_policy="membind=0",
                device="cpu",
                ngl=0,
                mmap=False,
            ),
        ],
        era=E22_ERA_ID,
    )
    codes = {f["code"] for f in res["findings"]}
    assert res["valid"] is False
    assert "MI210_HOST_ISOLATION_VIOLATION" in codes
    assert "SMT_SIBLING_COLLISION" in codes


def test_pre_e22_era_and_bandwidth_staleness_flagged() -> None:
    findings = validate_era_freshness(
        era="E20-ddr5-4800",
        measured_at="2026-11-29T19:59:59Z",
        assumed_membw_gbs=36.3,
        assumed_scope="24t_quarter",
        memory_speed_mts=4800,
        df_channel_interleave=False,
        notes="Uses RECIPE-NUMA-1 and hsmp.py",
    )
    codes = {f.code for f in findings}
    assert "STALE_PRE_E22_ERA" in codes
    assert "STALE_PRE_E22_TIMESTAMP" in codes
    assert "STALE_PRE_E22_BANDWIDTH_ASSUMPTION" in codes
    assert "STALE_PRE_E22_POLICY_REFERENCE" in codes

    # Fresh E22 passes with zero findings
    fresh = validate_era_freshness(
        era=E22_ERA_ID,
        measured_at="2026-11-29T20:00:00Z",
        assumed_membw_gbs=124.8,
        assumed_scope="24t_quarter",
        memory_speed_mts=5600,
        df_channel_interleave=True,
    )
    assert fresh == []


def test_read_only_repo_audit_smoke() -> None:
    audit = audit_repo(REPO_ROOT)
    assert audit["contention_matrix"]["exists"] is True
    assert audit["contention_matrix"]["e22_fresh"] is False
    cm_codes = {f["code"] for f in audit["contention_matrix"]["findings"]}
    assert "MISSING_E22_ERA_TAG" in cm_codes
    assert "STALE_PRE_E22_TIMESTAMP" in cm_codes
    assert "CONTENTION_PAIR_SMT_COLLISION" in cm_codes

    assert audit["stack_topology"]["exists"] is True
    assert audit["launch_manifest"]["exists"] is True
    assert audit["registry_and_eras"]["model_registry"]["gpu_only_27b_df2_enforced"] is True
    assert (
        audit["registry_and_eras"]["model_registry"]["champion_kernel_profiles_era"]
        == E22_ERA_ID
    )
    assert audit["registry_and_eras"]["instrument_eras"]["e22_era_registered"] is True


def test_synthetic_clean_e22_repo_audit(tmp_path: Path) -> None:
    orch = tmp_path / "orchestration"
    orch.mkdir(parents=True)

    (orch / "contention_matrix.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "era": E22_ERA_ID,
                "measured_at": "2026-12-01T18:00:00Z",
                "binary": {"llama_server_path": "/mnt/raid0/llm/kernels/builds/cpu-20261201-857d70ad1-c27r5/bin/llama-server"},
                "pairs": [
                    {
                        "roles": ["architect_critic", "worker_vision_cpu"],
                        "instance_a": {"role": "architect_critic", "cpu_list": "24-47", "threads": 24},
                        "instance_b": {"role": "worker_vision_cpu", "cpu_list": "48-95", "threads": 48},
                    }
                ],
                "same_role_certifications": [
                    {"role": "frontdoor", "measured_at": "2026-12-01T18:00:00Z", "verdict": "allow"}
                ],
            }
        ),
        encoding="utf-8",
    )
    (orch / "stack_topology.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "stack_topology.v1",
                "era": E22_ERA_ID,
                "numa_mode": "both",
                "numa_config": {
                    "architect_critic": {
                        "instances": [{"cpu_shape": "GPU_LOCAL_Q1", "port": 8083}],
                        "gpu_host_lane": True,
                        "numactl_policy": "membind=1",
                    },
                    "worker_vision": {
                        "instances": [{"cpu_shape": "CPU_48T_HALF_B", "port": 8086}],
                        "numactl_policy": "interleave=2,3",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (orch / "launch_manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "launch_manifest.v1",
                "era": E22_ERA_ID,
                "embedding": {"placement": {8090: {"cpuset": "112-115"}}},
                "aux_services": [{"name": "whisper", "cpuset": "20-23"}],
            }
        ),
        encoding="utf-8",
    )
    (orch / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "champion_kernel_profiles": {"era": E22_ERA_ID},
                "server_mode": {
                    "architect_critic": {
                        "model": "Qwen3.8-27B-Q8_0.gguf",
                        "device": "ROCm0",
                        "ngl": "all",
                        "acceleration": {"spec_type": "draft-dflash"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (orch / "instrument_eras.yaml").write_text(
        yaml.safe_dump({"eras": [{"id": E22_ERA_ID}]}),
        encoding="utf-8",
    )

    audit = audit_repo(tmp_path)
    assert audit["status"] == "E22_REPO_ALIGNED"
    assert audit["error_count"] == 0
    assert audit["warning_count"] == 0


def test_self_test_suite_and_cli_hygiene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    st = run_self_tests()
    assert st["all_passed"] is True
    assert st["passed_count"] == st["total_count"] == 8

    out_path = tmp_path / "receipt.json"
    rc = main(["--repo-root", str(REPO_ROOT), "--self-test", "--audit-repo", "--out", str(out_path)])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["hygiene"]["passed"] is True
    assert payload["self_test"]["all_passed"] is True
    assert payload["pushed"] is False
    assert payload["inference_executed"] is False
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == payload

    # Hygiene checker catches forbidden patterns (built dynamically to stay pii-hook clean)
    bad_digits = "1" * 12
    bad_tmp = "/" + "tmp" + "/leak.json"
    bad_belief = "[" + "belief: test]"
    violations = find_hygiene_violations(
        {
            "bad_digits": bad_digits,
            "bad_tmp": bad_tmp,
            "bad_belief": bad_belief,
            "bad_float": 0.1234567,
        }
    )
    assert len(violations) == 4
