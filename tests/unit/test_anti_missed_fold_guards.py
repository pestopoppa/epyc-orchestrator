"""Regression coverage for the structural and live anti-missed-fold guards."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import check_runtime_wiring as wiring
from scripts.server import stack_drift_check as drift


def write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_runtime_wiring_passes_on_repository():
    result = subprocess.run(
        [sys.executable, str(wiring.ROOT / "scripts/ci/check_runtime_wiring.py"), "--json"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checks = json.loads(result.stdout)["checks"]
    assert {
        name: result["status"] for name, result in checks.items() if name != "registry_parity"
    } == {
        "tmp_artifacts": "PASS",
        "autopilot_env": "PASS",
        "static_importers": "PASS",
    }
    assert checks["registry_parity"]["status"] in {"PASS", "SKIP"}


@pytest.mark.parametrize("source", [wiring.REGISTRY, wiring.MANIFEST, wiring.V14])
def test_tmp_model_is_rejected(tmp_path, source):
    root = wiring.ROOT
    for name in (wiring.REGISTRY, wiring.MANIFEST, wiring.V14):
        write(tmp_path, name, (root / name).read_text())
    path = tmp_path / source
    addition = (
        '\nFRONTDOOR_TEST_DRAFT = "/tmp/foo.gguf"\n'
        if source == wiring.V14
        else "\nnew_model_path: /tmp/foo.gguf\n"
    )
    path.write_text(path.read_text() + addition)
    registry = wiring.read_yaml((tmp_path / wiring.REGISTRY).read_text())
    allow = wiring.read_yaml((root / wiring.ALLOWLIST).read_text())
    violations = wiring.check_tmp_paths(tmp_path, registry, allow)
    assert len(violations) == 1
    assert source in violations[0] and "/tmp/foo.gguf" in violations[0]
    allow["allowed_tmp_paths"]["/tmp/foo.gguf"] = "invalid exception"
    assert any(
        "invalid legacy template exception" in row
        for row in wiring.check_tmp_paths(tmp_path, registry, allow)
    )


def test_master_lean_8074_slot_mismatch():
    lean = wiring.read_yaml((wiring.ROOT / wiring.REGISTRY).read_text())
    master = wiring.read_yaml((wiring.ROOT / wiring.REGISTRY).read_text())
    master["server_mode"]["architect_general"]["slots"] = 9
    master["server_mode"]["architect_general"]["serving_shape"]["slots_by_shape"]["half"] = 7
    selection = wiring.read_yaml((wiring.ROOT / wiring.TOPOLOGY).read_text())["drafter_selection"]
    assert wiring.check_registry_parity(lean, master, selection) == [
        ":8074 slots: master=9, lean=2",
        ":8074 slots_by_shape.half: master=7, lean=2",
    ]


def test_autopilot_explicit_parent_missing_in_daemon(tmp_path):
    for name in (wiring.WAVES, wiring.STACK, wiring.DAEMON, "src/features.py"):
        write(tmp_path, name, (wiring.ROOT / name).read_text())
    path = tmp_path / wiring.DAEMON
    original = path.read_text()
    modified = original.replace('    env.setdefault(EXPLICIT_PARENT_ID_ENV, "1")\n', "")
    assert modified != original
    path.write_text(modified)
    assert wiring.check_autopilot(tmp_path) == [
        f"{wiring.DAEMON}: AUTOPILOT_EXPLICIT_PARENT_ID expected '1', got None",
    ]


def test_new_module_requires_a_non_test_importer(tmp_path):
    shutil.copyfile(wiring.ROOT / wiring.ALLOWLIST, write(tmp_path, wiring.ALLOWLIST, ""))
    write(tmp_path, "src/foo_orphan.py", "import src.foo_orphan\n")
    write(tmp_path, "src/test_example.py", "from src import foo_orphan\n")
    allowlist = wiring.read_yaml((tmp_path / wiring.ALLOWLIST).read_text())
    assert wiring.check_unwired(tmp_path, allowlist) == [
        "src/foo_orphan.py: zero non-test static importers",
    ]
    write(tmp_path, "orchestration/entrypoint.py", "from src import foo_orphan\n")
    assert wiring.check_unwired(tmp_path, allowlist) == []


@pytest.fixture
def baseline():
    return (
        {
            8070: [
                "llama-server",
                "--port",
                "8070",
                "-m",
                "/weights/target.gguf",
                "-md",
                "/weights/draft.gguf",
                "--lora",
                "/weights/adapter.gguf",
                "--cache-ram",
                "16384",
                "--prefill-budget-target-ms",
                "40",
            ],
        },
        {"autopilot_explicit_parent_id": True, "plan_review": False},
    )


def run_drift(capsys, baseline, processes, config, *args):
    status = drift.main(
        ["--json", *args],
        baseline_provider=lambda _root, _v14: baseline,
        process_provider=lambda: processes,
        config_provider=lambda _url: config,
    )
    return status, json.loads(capsys.readouterr().out)


def test_drift_clean_with_flag_aliases(baseline, capsys):
    argv = [
        "/bin/llama-server",
        "--port=8070",
        "--model=/weights/target.gguf",
        "--spec-draft-model=/weights/draft.gguf",
        "--cache-ram=16384",
        "--lora=/weights/adapter.gguf",
        "--prefill-budget-target-ms=40",
    ]
    status, report = run_drift(capsys, baseline, {12: argv}, {"flags": baseline[1]})
    assert status == 0
    assert report["argv_drift"] == report["feature_drift"] == report["errors"] == []


def test_drift_flags_report_exact_port_and_values(baseline, capsys):
    argv = [
        "llama-server",
        "--port",
        "8070",
        "-m",
        "/tmp/model.gguf",
        "-md",
        "/tmp/draft.gguf",
        "--lora",
        "/tmp/adapter.gguf",
        "--cache-ram",
        "0",
        "--prefill-budget-target-ms",
        "20",
    ]
    status, report = run_drift(capsys, baseline, {12: argv}, {"features": baseline[1]})
    assert status == 1
    expected = [
        ("--cache-ram", "16384", "0"),
        ("--lora", "/weights/adapter.gguf", "/tmp/adapter.gguf"),
        ("--prefill-budget-target-ms", "40", "20"),
        ("-m", "/weights/target.gguf", "/tmp/model.gguf"),
        ("-md", "/weights/draft.gguf", "/tmp/draft.gguf"),
    ]
    assert report["argv_drift"] == [
        {"pid": 12, "port": 8070, "flag": flag, "expected": before, "actual": after}
        for flag, before, after in expected
    ]


def test_drift_runtime_feature_flag(baseline, capsys):
    processes = {12: baseline[0][8070]}
    config = {"features": {**baseline[1], "autopilot_explicit_parent_id": False}}
    status, report = run_drift(capsys, baseline, processes, config)
    assert status == 1
    assert report["feature_drift"] == [
        {"port": 8000, "flag": "autopilot_explicit_parent_id", "expected": True, "actual": False},
    ]


def test_drift_no_live_ok(baseline, capsys):
    status, report = run_drift(capsys, baseline, {}, None, "--no-live-ok")
    assert status == 0
    assert report["live_process_count"] == 0
    assert report["ok"] is True


def test_drift_no_live_requires_opt_in(baseline, capsys):
    status, report = run_drift(capsys, baseline, {}, None, "--argv-only")
    assert status == 1
    assert report["errors"] == ["no live llama-server processes"]


def test_tracked_v14_launch_projection():
    try:
        base, flags = drift.load_baseline(wiring.ROOT, False)
    except ValueError as exc:
        if "rev-parse --verify origin/main" in str(exc):
            pytest.skip("origin/main is unavailable in this checkout")
        raise
    v14, v14_flags = drift.load_baseline(wiring.ROOT, True)
    frontdoor = drift.launch_options(v14[8070])
    assert frontdoor["--lora"].endswith(".gguf")
    assert frontdoor["--prefill-budget-target-ms"] == "150"
    assert frontdoor["-md"] != drift.launch_options(base[8070])["-md"]
    assert drift.launch_options(v14[8074])["--cache-ram"] == "16384"
    assert v14_flags == flags
