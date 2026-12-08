"""Unit tests for offline stack_lifecycle_audit verifier (non-inference, read-only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.server import stack_lifecycle_audit as sla  # noqa: E402


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _build_minimal_clean_repo(root: Path) -> None:
    (root / "scripts" / "benchmark").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "server").mkdir(parents=True, exist_ok=True)
    (root / "orchestration" / "derived").mkdir(parents=True, exist_ok=True)

    (root / "scripts" / "server" / "stack_processes.py").write_text(
        "import os, signal, subprocess\n"
        "def pids_on_port(port: int) -> list[int]:\n"
        "    subprocess.run(['lsof', '-t', '-sTCP:LISTEN', f'-i:{port}'])\n"
        "    return []\n"
        "def pid_alive(pid: int) -> bool:\n"
        "    return False\n"
        "def kill_process_tree(pid: int) -> bool:\n"
        "    return not pid_alive(pid)\n",
        encoding="utf-8",
    )

    _write_yaml(
        root / "orchestration" / "launch_manifest.yaml",
        {
            "port_map": {
                "frontdoor": 8070,
                "worker_general": 8070,
                "worker_vision": 8086,
                "whisper": 9000,
                "tts": 9002,
            },
            "optional_auxiliary_roles": ["whisper", "tts"],
            "hot_roles": ["frontdoor", "worker_general"],
            "role_launch_meta": {
                "frontdoor": {"tier": "hot", "no_numa": False},
                "worker_vision": {"tier": "warm", "no_numa": True, "port": 8086},
            },
            "aux_services": [
                {
                    "name": "whisper",
                    "port": 9000,
                    "optional": True,
                    "backend": "stt",
                    "argv": ["whisper-server", "--port", "9000"],
                    "cpuset": "0-23",
                    "env": {"HIP_VISIBLE_DEVICES": "-1"},
                    "cwd": "/llm/whisper.cpp",
                    "verify_ggml_linkage": True,
                    "health_path": "/health",
                    "health_timeout": 90,
                    "model_label": "whisper.cpp",
                    "log": "whisper.log",
                },
                {
                    "name": "tts",
                    "port": 9002,
                    "optional": True,
                    "backend": "tts",
                    "argv": ["tts-server", "--port", "9002"],
                    "cpuset": "24-39",
                    "env": {"HIP_VISIBLE_DEVICES": "-1"},
                    "cwd": "/llm/qwentts.cpp",
                    "verify_ggml_linkage": True,
                    "health_path": "/health",
                    "health_timeout": 90,
                    "model_label": "qwentts.cpp",
                    "log": "tts.log",
                },
            ],
        },
    )
    _write_yaml(
        root / "orchestration" / "stack_topology.yaml",
        {
            "numa_mode": "full",
            "numa_config": {
                "frontdoor": {
                    "instances": [{"cpu_shape": "NUMA_FULL", "port": 8070}],
                }
            },
        },
    )
    _write_yaml(
        root / "orchestration" / "model_registry.yaml",
        {
            "runtime_defaults": {
                "artifact_integrity": {"pins_strict": True, "template_pins_strict": True},
                "binaries": {"base_dir": "/mnt/raid0/llm/kernels/production/cpu"},
            },
            "server_mode": {
                "frontdoor": {
                    "port": 8070,
                    "shared_with": ["worker_general"],
                    "chat_template": {"served_template_sha256": "a" * 64},
                }
            },
            "roles": {
                "frontdoor": {"model": {"path": "/models/frontdoor.gguf", "sha256": "b" * 64}},
                "worker_general": {"model": {"path": "/models/frontdoor.gguf", "sha256": "b" * 64}},
            },
        },
    )
    _write_yaml(
        root / "orchestration" / "derived" / "stack_priors.yaml",
        {
            "roles": {
                "frontdoor": {
                    "deployment_status": "live_stack",
                    "serving": {"tier": "hot", "default_launch": True},
                },
                "worker_vision": {
                    "deployment_status": "warm_standby",
                    "serving": {"tier": "warm", "default_launch": False},
                },
            }
        },
    )
    _write_yaml(
        root / "orchestration" / "stack_change_surface_manifest.yaml",
        {
            "surfaces": [{"rule_id": "retired_role_in_active_code", "promotion_blocker": True}],
            "consumer_surfaces": [
                {"name": "routing_prior_consumers", "migration_state": "migrated"}
            ],
        },
    )


def test_promotion_gate_coverage_positive_and_negative_controls(tmp_path: Path) -> None:
    pos_repo = tmp_path / "pos"
    (pos_repo / "scripts" / "benchmark").mkdir(parents=True)
    (pos_repo / "scripts" / "benchmark" / "gated.py").write_text(
        "import subprocess\n"
        "from scripts.server.bench_core_claim import enforce_placement\n"
        "def main():\n"
        "    subprocess.run(['llama-bench', '-m', 'model.gguf'])\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (pos_repo / "scripts" / "benchmark" / "gated.sh").write_text(
        "#!/bin/bash\n"
        "bash verify_ggml_linkage.sh /mnt/raid0/llm/kernels/production/cpu/llama-server /dir\n"
        '"$LLAMA_SERVER" -m /models/m.gguf --port 8070\n',
        encoding="utf-8",
    )
    (pos_repo / "scripts" / "benchmark" / "probe_only.py").write_text(
        "import subprocess\nsubprocess.run(['pgrep', '-af', 'llama-server'])\n",
        encoding="utf-8",
    )
    pos = sla.audit_promotion_gate_coverage(pos_repo)
    assert pos["is_insufficient"] is False
    assert pos["canonical_gated_count"] == 2
    assert pos["bypass_candidate_count"] == 0

    neg_repo = tmp_path / "neg"
    (neg_repo / "scripts" / "benchmark").mkdir(parents=True)
    (neg_repo / "scripts" / "benchmark" / "direct_py.py").write_text(
        "import json, subprocess\n"
        "def main():\n"
        "    subprocess.run(['llama-bench', '-m', 'model.gguf'])\n"
        "    print(json.dumps({'throughput_tps': 31.4}))\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (neg_repo / "scripts" / "benchmark" / "direct_sh.sh").write_text(
        "#!/bin/bash\n"
        "/mnt/raid0/llm/llama.cpp/build/bin/llama-server -m /models/m.gguf --port 9999\n",
        encoding="utf-8",
    )
    neg = sla.audit_promotion_gate_coverage(neg_repo)
    assert neg["is_insufficient"] is True
    assert neg["ratification_bypass_count"] == 2
    bypass_paths = {b["path"] for b in neg["bypass_candidates"]}
    assert bypass_paths == {
        "orchestrator:scripts/benchmark/direct_py.py",
        "orchestrator:scripts/benchmark/direct_sh.sh",
    }


def test_promotion_gate_coverage_syntax_error_fails_closed(tmp_path: Path) -> None:
    repo = tmp_path / "broken"
    (repo / "scripts" / "benchmark").mkdir(parents=True)
    (repo / "scripts" / "benchmark" / "bad_syntax.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )
    res = sla.audit_promotion_gate_coverage(repo)
    assert res["is_insufficient"] is True
    assert res["parse_error_count"] == 1


def test_w4_swap_ci_coverage_detects_dedicated_and_parametrized_cases(tmp_path: Path) -> None:
    fixture = tmp_path / "tests/unit/test_stack_change_pipeline_simulated_fixtures.py"
    fixture.parent.mkdir(parents=True)
    fixture.write_text(
        "import pytest\n"
        '_CASES = {"frontdoor": (), "ingest": ()}\n'
        '_UNUSED = {"speech": ()}\n'
        '@pytest.mark.parametrize("case", list(_CASES))\n'
        "def test_simulated_swap(case): pass\n"
        '@pytest.mark.parametrize("case", ["vision"])\n'
        "def test_another_swap(case): pass\n"
        "def test_simulated_worker_swap(): pass\n"
        "def helper_architect(): pass\n",
        encoding="utf-8",
    )
    result = sla.audit_w4_swap_ci_coverage(tmp_path)
    assert set(result["covered_role_classes"]) == {
        "frontdoor",
        "worker",
        "vision",
        "long_context_ingest",
    }
    assert set(result["missing_role_classes"]) == {"architect", "critic", "speech"}
    assert result["matched_tests"]["frontdoor"] == ["test_simulated_swap[frontdoor]"]
    assert result["matched_tests"]["worker"] == ["test_simulated_worker_swap"]


def test_w4_swap_ci_all_7_role_classes_witnesses() -> None:
    res = sla.run_w4_swap_ci_role_class_witnesses()
    assert res["all_7_role_classes_passed"] is True
    assert tuple(res["role_classes_verified"]) == sla.REQUIRED_SWAP_CI_ROLE_CLASSES
    for role_cls in sla.REQUIRED_SWAP_CI_ROLE_CLASSES:
        witness = res["witnesses"][role_cls]
        assert witness["passed"] is True, f"role_class={role_cls} failed: {witness}"
        if role_cls == "speech":
            assert witness["negative_control_rejected"] is True
        else:
            assert witness["descriptors_moved"] is True
            assert witness["priors_moved"] is True
            assert witness["q_scorer_moved"] is True
            assert witness["summary_moved"] is True
            assert witness["gate_positive_ok"] is True
            assert witness["gate_negative_rejected"] is True


def test_stack_lifecycle_invariants_positive_and_negative_controls(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    _build_minimal_clean_repo(clean)
    clean_res = sla.audit_stack_lifecycle_invariants(clean)
    assert clean_res["passed"] is True
    assert clean_res["blocking_errors"] == []
    assert clean_res["advisories"] == []

    # Negative control 1: port collision + warm-in-hot + alias drift.
    bad1 = tmp_path / "bad1"
    _build_minimal_clean_repo(bad1)
    _write_yaml(
        bad1 / "orchestration" / "launch_manifest.yaml",
        {
            "port_map": {
                "frontdoor": 8070,
                "worker_general": 9999,
                "worker_vision": 8070,
                "whisper": 9000,
                "tts": 9002,
            },
            "optional_auxiliary_roles": ["whisper", "tts"],
            "hot_roles": ["frontdoor", "worker_vision"],
            "role_launch_meta": {
                "frontdoor": {"tier": "hot", "no_numa": False},
                "worker_vision": {"tier": "warm", "no_numa": True, "port": 8070},
            },
            "aux_services": [
                {
                    "name": "whisper",
                    "port": 9000,
                    "optional": True,
                    "backend": "stt",
                    "argv": ["whisper-server"],
                    "cpuset": "0-23",
                    "env": {"HIP_VISIBLE_DEVICES": "-1"},
                    "cwd": "/llm/whisper.cpp",
                    "verify_ggml_linkage": False,
                    "health_path": "/health",
                    "health_timeout": 90,
                    "model_label": "w",
                    "log": "w.log",
                },
                {
                    "name": "tts",
                    "port": 9002,
                    "optional": True,
                    "backend": "tts",
                    "argv": ["tts-server"],
                    "cpuset": "16-31",
                    "env": {"HIP_VISIBLE_DEVICES": "-1"},
                    "cwd": "/llm/qwentts.cpp",
                    "verify_ggml_linkage": True,
                    "health_path": "/health",
                    "health_timeout": 90,
                    "model_label": "t",
                    "log": "t.log",
                },
            ],
        },
    )
    bad1_res = sla.audit_stack_lifecycle_invariants(bad1)
    assert bad1_res["passed"] is False
    joined = "\n".join(bad1_res["blocking_errors"])
    assert "primary port collision on 8070" in joined
    assert "port_map[worker_general]" in joined
    assert "warm-tier roles present in hot_roles" in joined
    assert "verify_ggml_linkage=true" in joined
    assert "speech cpuset overlap" in joined


def test_pid_and_surface_manifest_negative_controls(tmp_path: Path) -> None:
    bad = tmp_path / "bad_pid"
    (bad / "scripts" / "server").mkdir(parents=True)
    (bad / "scripts" / "server" / "stack_processes.py").write_text(
        "import subprocess\n"
        "def pids_on_port(port):\n"
        "    return subprocess.run(['lsof', '-i', f':{port}'])\n"
        "def kill_process_tree(pid):\n"
        "    subprocess.run(['pkill', '-f', 'llama-server'])\n",
        encoding="utf-8",
    )
    pid_res = sla.audit_pid_and_reload_contracts(bad)
    assert pid_res["passed"] is False
    assert any("-sTCP:LISTEN" in e for e in pid_res["errors"])
    assert any("pid_alive()" in e for e in pid_res["errors"])
    assert any("pkill" in e for e in pid_res["errors"])

    (bad / "orchestration").mkdir(parents=True)
    _write_yaml(
        bad / "orchestration" / "stack_change_surface_manifest.yaml",
        {
            "surfaces": [{"rule_id": "r1", "promotion_blocker": "yes"}],
            "consumer_surfaces": [{"name": "c1", "migration_state": "unknown"}],
        },
    )
    surf_res = sla.audit_surface_manifest(bad)
    assert surf_res["passed"] is False
    assert len(surf_res["errors"]) == 2


def test_json_hygiene_rejects_bad_tokens_and_passes_clean() -> None:
    clean_obj = {"ok": True, "score": 0.123456, "path": "scripts/server/stack_lifecycle_audit.py"}
    assert sla.check_json_hygiene(clean_obj)["clean"] is True

    # Build negative test tokens dynamically so static source files stay hygiene-clean.
    twelve_digits = "9" * 12
    tmp_path_str = "/" + "tmp" + "/artifact.json"
    belief_str = "[" + "belief" + ": clm_test]"
    bad_obj = {
        "acct": twelve_digits,
        "bad_path": tmp_path_str,
        "tag": belief_str,
    }
    hygiene = sla.check_json_hygiene(bad_obj)
    assert hygiene["clean"] is False
    assert hygiene["long_digit_hits"] == 1
    assert hygiene["tmp_path_hits"] == 1
    assert hygiene["belief_tag_hits"] == 1

    rounded = sla.round_floats({"val": 0.123456789})
    assert rounded["val"] == 0.123457


def test_real_repo_read_only_smoke_and_cli_self_test(tmp_path: Path) -> None:
    out_json = tmp_path / "self_test_report.json"
    rc = sla.main(["--self-test", "--json-out", str(out_json)])
    assert rc == 0
    self_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert self_payload["passed"] is True
    assert self_payload["hygiene"]["clean"] is True

    # Read-only check against actual worktree config files.
    invariants = sla.audit_stack_lifecycle_invariants(REPO_ROOT)
    assert invariants["passed"] is True, invariants["blocking_errors"]
    assert invariants["surface_manifest"]["passed"] is True
    assert invariants["pid_and_reload_contracts"]["passed"] is True

    swap_cov = sla.audit_w4_swap_ci_coverage(REPO_ROOT)
    assert set(swap_cov["covered_role_classes"]) == {
        "frontdoor",
        "worker",
        "vision",
        "long_context_ingest",
    }
    assert set(swap_cov["missing_role_classes"]) == {"architect", "critic", "speech"}
