"""Unit tests for W-14 Lineup, Registry & Legacy Path Audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.audit.audit_w14_lineup_and_paths import (
    audit_w14_repo,
    find_hygiene_violations,
    main as audit_main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_clean_fixture(root: Path) -> None:
    """Create a minimal clean synthetic epyc-orchestrator tree."""
    (root / "src" / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "server").mkdir(parents=True, exist_ok=True)
    (root / "orchestration" / "procedures").mkdir(parents=True, exist_ok=True)

    (root / "src" / "runtime" / "launcher.py").write_text(
        '"""Launcher using kernel store."""\n'
        "def get_bin(backend_dir):\n"
        '    # Historical note: replaced llama.cpp/build/bin and ik_llama.cpp\n'
        "    return backend_dir('cpu') / 'llama-server'\n",
        encoding="utf-8",
    )
    (root / "scripts" / "server" / "preflight.py").write_text(
        "LLAMA_PROC_PATTERN = r'\\b(llama-server|ik_llama)\\b'\n",
        encoding="utf-8",
    )
    (root / "orchestration" / "model_registry.yaml").write_text(
        "runtime_defaults:\n"
        "  binaries:\n"
        "    base_dir: /mnt/raid0/llm/kernels/production/cpu\n"
        "  repl_memory:\n"
        "    embedding:\n"
        "      server_urls:\n"
        "      - http://127.0.0.1:8090\n"
        "command_templates:\n"
        '  server_start: "{llama_bin_dir}/llama-server -m {model_path}"\n'
        "server_mode:\n"
        "  frontdoor:\n"
        "    port: 8070\n"
        "roles:\n"
        "  frontdoor:\n"
        "    acceleration:\n"
        "      optimal_gpu_serving:\n"
        "        binary: /mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server\n",
        encoding="utf-8",
    )
    (root / "orchestration" / "launch_manifest.yaml").write_text(
        "port_map:\n"
        "  frontdoor: 8070\n"
        "  embedder: 8090\n"
        "role_launch_meta:\n"
        "  frontdoor:\n"
        "    tier: hot\n"
        "  embedder:\n"
        "    tier: hot\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8090\n"
        "embedding:\n"
        "  pool_ports: [8090]\n"
        "  pool_recipe:\n"
        "    slots: 4\n"
        "  extra_recipes: {}\n",
        encoding="utf-8",
    )
    (root / "orchestration" / "stack_topology.yaml").write_text(
        "numa_config:\n"
        "  frontdoor:\n"
        "    instances:\n"
        "      - {cpu_shape: NUMA_FULL, port: 8070}\n",
        encoding="utf-8",
    )


def test_clean_fixture_tree_returns_w14_clean(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    report = audit_w14_repo(tmp_path)

    assert report["verdict"] == "W14_CLEAN"
    assert report["hygiene"]["passed"] is True
    assert report["summary"]["total_blocking_gaps"] == 0
    assert report["summary"]["llama_build_bin"]["blocking_count"] == 0
    assert report["summary"]["ik_llama"]["blocking_count"] == 0
    assert report["summary"]["lineup_resolution"]["unresolved_count"] == 0
    # Historical optimal_gpu_serving.binary + comment/guard matches remain non-blocking
    assert report["summary"]["llama_build_bin"]["historical_or_docs_count"] == 2
    assert report["summary"]["ik_llama"]["comment_or_doc_count"] == 1
    assert report["summary"]["ik_llama"]["process_guard_count"] == 1


def test_planted_llama_build_bin_in_code_and_registry_is_flagged(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    (tmp_path / "src" / "runtime" / "bad_runner.py").write_text(
        'SERVER_BIN = "/mnt/raid0/llm/llama.cpp/build/bin/llama-server"\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts" / "server" / "bad_hip.py").write_text(
        'HIP_BIN = "/mnt/raid0/llm/llama.cpp/build-hip/bin/llama-server"\n',
        encoding="utf-8",
    )
    (tmp_path / "orchestration" / "procedures" / "check_draft_compatibility.yaml").write_text(
        "steps:\n"
        "  - id: S1\n"
        "    action:\n"
        '      command: "/mnt/raid0/llm/llama.cpp/build/bin/llama-gguf-info foo"\n',
        encoding="utf-8",
    )
    reg_path = tmp_path / "orchestration" / "model_registry.yaml"
    reg_path.write_text(
        reg_path.read_text(encoding="utf-8").replace(
            "{llama_bin_dir}/llama-server",
            "/mnt/raid0/llm/llama.cpp/build/bin/llama-server",
        ),
        encoding="utf-8",
    )

    report = audit_w14_repo(tmp_path)
    assert report["verdict"] == "W14_GAPS_REMAINING"
    assert report["summary"]["llama_build_bin"]["blocking_count"] == 4
    locations = {item["location"] for item in report["checks"]["llama_build_bin_paths"]["blocking_findings"]}
    assert "src/runtime/bad_runner.py:1" in locations
    assert "scripts/server/bad_hip.py:1" in locations
    assert "orchestration/procedures/check_draft_compatibility.yaml:4" in locations
    assert "orchestration/model_registry.yaml:9" in locations


def test_planted_ik_llama_launcher_is_flagged(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    (tmp_path / "scripts" / "server" / "legacy_launcher.py").write_text(
        'IK_SERVER = "/mnt/raid0/llm/ik_llama.cpp/build/bin/llama-server"\n',
        encoding="utf-8",
    )
    reg_path = tmp_path / "orchestration" / "model_registry.yaml"
    reg_path.write_text(
        reg_path.read_text(encoding="utf-8")
        + "  worker:\n"
        + "    runtime_requirements:\n"
        + "      binary_dir: /mnt/raid0/llm/ik_llama.cpp/build/bin\n",
        encoding="utf-8",
    )

    report = audit_w14_repo(tmp_path)
    assert report["verdict"] == "W14_GAPS_REMAINING"
    assert report["summary"]["ik_llama"]["active_launcher_count"] >= 2
    blocking = report["checks"]["ik_llama_launcher_text"]["blocking_findings"]
    files = {item["file"] for item in blocking}
    assert "scripts/server/legacy_launcher.py" in files
    assert "orchestration/model_registry.yaml" in files


def test_unresolved_extra_recipes_is_flagged(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    man_path = tmp_path / "orchestration" / "launch_manifest.yaml"
    man_path.write_text(
        "port_map:\n"
        "  frontdoor: 8070\n"
        "  embedder: 8090\n"
        "  embedder_granite_97m_r2: 8096\n"
        "role_launch_meta:\n"
        "  frontdoor:\n"
        "    tier: hot\n"
        "  embedder:\n"
        "    tier: hot\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8090\n"
        "  embedder_granite_97m_r2:\n"
        "    tier: warm\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8096\n"
        "embedding:\n"
        "  pool_ports: [8090]\n"
        "  pool_recipe:\n"
        "    slots: 4\n"
        "  extra_recipes:\n"
        "    8096:\n"
        "      model_name: granite-embedding-97m-multilingual-r2 Q8_0\n"
        "      slots: 4\n",
        encoding="utf-8",
    )

    report = audit_w14_repo(tmp_path)
    assert report["verdict"] == "W14_GAPS_REMAINING"
    lr = report["summary"]["lineup_resolution"]
    assert lr["embedder_extra_recipes_status"] == "UNRESOLVED"
    assert lr["unresolved_count"] == 1
    assert "embedder_extra_recipes" in lr["unresolved_items"]


def test_unresolved_worker_fast_and_eval_batch_frontdoor_flagged(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    man_path = tmp_path / "orchestration" / "launch_manifest.yaml"
    man_path.write_text(
        "port_map:\n"
        "  frontdoor: 8070\n"
        "  embedder: 8090\n"
        "  worker_fast: 8102\n"
        "  eval_batch_frontdoor: 18070\n"
        "role_launch_meta:\n"
        "  frontdoor:\n"
        "    tier: hot\n"
        "  embedder:\n"
        "    tier: hot\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8090\n"
        "  worker_fast:\n"
        "    tier: warm\n"
        "    mode: worker_pool\n"
        "    port: 8102\n"
        "  eval_batch_frontdoor:\n"
        "    tier: warm\n"
        "    mode: eval_batch_frontdoor\n"
        "embedding:\n"
        "  pool_ports: [8090]\n"
        "  extra_recipes: {}\n",
        encoding="utf-8",
    )

    report = audit_w14_repo(tmp_path)
    assert report["verdict"] == "W14_GAPS_REMAINING"
    lr = report["summary"]["lineup_resolution"]
    assert lr["worker_fast_status"] == "UNRESOLVED"
    assert lr["eval_batch_frontdoor_status"] == "UNRESOLVED"
    assert lr["unresolved_count"] == 2


def test_expected_down_marker_resolves_w24_lineup_items(tmp_path: Path) -> None:
    _write_clean_fixture(tmp_path)
    man_path = tmp_path / "orchestration" / "launch_manifest.yaml"
    man_path.write_text(
        "port_map:\n"
        "  frontdoor: 8070\n"
        "  embedder: 8090\n"
        "  worker_fast: 8102\n"
        "  eval_batch_frontdoor: 18070\n"
        "  embedder_granite_97m_r2: 8096\n"
        "role_launch_meta:\n"
        "  frontdoor:\n"
        "    tier: hot\n"
        "  embedder:\n"
        "    tier: hot\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8090\n"
        "  worker_fast:\n"
        "    tier: warm\n"
        "    mode: worker_pool\n"
        "    port: 8102\n"
        "    expected_down: true\n"
        "  eval_batch_frontdoor:\n"
        "    tier: warm\n"
        "    mode: eval_batch_frontdoor\n"
        "    expected_down: true\n"
        "  embedder_granite_97m_r2:\n"
        "    tier: warm\n"
        "    mode: embedding\n"
        "    no_numa: true\n"
        "    port: 8096\n"
        "    expected_down: true\n"
        "embedding:\n"
        "  pool_ports: [8090]\n"
        "  extra_recipes:\n"
        "    8096:\n"
        "      model_name: granite-embedding-97m-multilingual-r2 Q8_0\n"
        "      expected_down: true\n",
        encoding="utf-8",
    )

    report = audit_w14_repo(tmp_path)
    assert report["verdict"] == "W14_CLEAN"
    lr = report["summary"]["lineup_resolution"]
    assert lr["worker_fast_status"] == "RESOLVED_EXPECTED_DOWN"
    assert lr["eval_batch_frontdoor_status"] == "RESOLVED_EXPECTED_DOWN"
    assert lr["embedder_extra_recipes_status"] == "RESOLVED_EXPECTED_DOWN"
    assert lr["unresolved_count"] == 0


def test_cli_strict_exit_codes_and_out_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_clean_fixture(tmp_path)
    out_clean = tmp_path / "out" / "clean.json"
    rc_clean = audit_main(
        ["--repo-root", str(tmp_path), "--out", str(out_clean), "--strict"]
    )
    assert rc_clean == 0
    assert out_clean.is_file()
    loaded_clean = json.loads(out_clean.read_text(encoding="utf-8"))
    assert loaded_clean["verdict"] == "W14_CLEAN"
    capsys.readouterr()

    (tmp_path / "scripts" / "server" / "bad.sh").write_text(
        "#!/bin/bash\n/mnt/raid0/llm/llama.cpp/build/bin/llama-server\n",
        encoding="utf-8",
    )
    out_dirty = tmp_path / "out" / "dirty.json"
    rc_dirty = audit_main(
        ["--repo-root", str(tmp_path), "--out", str(out_dirty), "--strict"]
    )
    assert rc_dirty == 1
    assert out_dirty.is_file()
    loaded_dirty = json.loads(out_dirty.read_text(encoding="utf-8"))
    assert loaded_dirty["verdict"] == "W14_GAPS_REMAINING"
    capsys.readouterr()


def test_hygiene_validator_catches_violations() -> None:
    bad_payload = {
        "a": "/tmp/leaked",
        "b": "token " + ("123456" * 2),
        "c": 1.1234567,
        "d": "[belief: clm_1]",
    }
    violations = find_hygiene_violations(bad_payload)
    assert len(violations) == 4
    assert find_hygiene_violations({"ok": "clean", "n": 1.25, "count": 42}) == []


def test_real_checkout_read_only_smoke() -> None:
    report = audit_w14_repo(REPO_ROOT)

    assert report["schema"] == "epyc.w14_lineup_and_legacy_path_audit.v1"
    assert report["offline_only"] is True
    assert report["inference_executed"] is False
    assert report["gpu_touches"] == 0
    assert report["pushed"] is False
    assert report["hygiene"]["passed"] is True
    assert report["verdict"] in {"W14_CLEAN", "W14_GAPS_REMAINING"}

    # ik_llama has zero active launchers on HEAD (only comments, docs, process guards, detectors)
    assert report["summary"]["ik_llama"]["active_launcher_count"] == 0
    assert report["summary"]["ik_llama"]["blocking_count"] == 0
    assert report["summary"]["ik_llama"]["process_guard_count"] >= 1
    assert report["summary"]["ik_llama"]["comment_or_doc_count"] >= 1

    # Legacy llama.cpp/build/bin active runtime paths are cleared (0 blocking hits)
    assert report["summary"]["llama_build_bin"]["blocking_count"] == 0
    assert report["checks"]["llama_build_bin_paths"]["blocking_findings"] == []

    lineup = report["summary"]["lineup_resolution"]
    assert lineup["worker_fast_status"] in {
        "UNRESOLVED",
        "RESOLVED_REMOVED",
        "RESOLVED_EXPECTED_DOWN",
    }
    assert lineup["eval_batch_frontdoor_status"] in {
        "UNRESOLVED",
        "RESOLVED_REMOVED",
        "RESOLVED_EXPECTED_DOWN",
    }
    assert lineup["embedder_extra_recipes_status"] in {
        "UNRESOLVED",
        "RESOLVED_EMPTY",
        "RESOLVED_EXPECTED_DOWN",
        "RESOLVED_CONSUMED",
    }


def test_server_mode_model_overrides_role_model_in_compute_drift(tmp_path: Path) -> None:
    import yaml

    from src.runtime.live_lineup import compute_drift

    reg = tmp_path / "reg.yaml"
    man = tmp_path / "man.yaml"
    man.write_text(yaml.safe_dump({"port_map": {"coder_escalation": 8083}}))
    reg.write_text(yaml.safe_dump({
        "roles": {"coder_escalation": {"model": {"path": "old/Old-Model-Q4.gguf"}}},
        "server_mode": {"coder_escalation": {"model": "/m/x/promoted-Model-Q8_0.gguf"}},
    }))
    assert compute_drift({8083: {"model_id": "promoted-Model-Q8_0"}}, reg, man) == []
    d = compute_drift({8083: {"model_id": "Old-Model-Q4"}}, reg, man)
    assert len(d) == 1 and d[0]["expected_model"] == "promoted-Model-Q8_0"
