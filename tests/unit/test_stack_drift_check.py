"""Drift checks for v14 launch settings and the :8198 LoRA pin."""

from pathlib import Path

import yaml

from scripts.server import stack_drift_check as drift
from scripts.server.v14_cutover_flags import apply_v14


def test_v14_prefill_and_thread_drift():
    budget = "--prefill-budget-target-ms"
    commands = {
        port: apply_v14(
            ["llama-server", "--port", str(port), f"{budget}=100"], port, enabled=True
        )
        for port in (8070, 8074, 8083)
    }
    assert budget not in drift.launch_options(commands[8070])
    assert budget not in drift.launch_options(commands[8083])

    hybrid = commands[8074]
    assert budget not in drift.launch_options(hybrid)
    assert hybrid[-4:] == ["-tb", "48", "--threads-http", "8"]
    assert drift.compare_processes({1: hybrid}, commands) == []
    old_hybrid = [*hybrid[:-4], f"{budget}=150"]
    assert {row["flag"] for row in drift.compare_processes({1: old_hybrid}, commands)} == {
        budget,
        "-tb",
        "--threads-http",
    }


def test_dm_lora_v4_pin_detects_v3_drift():
    root = Path(__file__).resolve().parents[2]
    manifest = yaml.safe_load((root / "orchestration/launch_manifest.yaml").read_text())
    aux_only = {
        **manifest,
        "role_launch_meta": {},
        "embedding": {},
    }
    commands = drift.projected_commands(
        aux_only, {"server_mode": {}}, {}, {"models_dir": "/models"}
    )
    argv = commands[8198]
    adapter = "/models/lora/KnowLine-4B-Gen5.5-dm-counterfactual-v5-r16-f16.gguf"
    assert drift.launch_options(argv)["--lora"] == adapter
    assert drift.compare_processes({1: argv}, commands) == []
    v3_argv = [arg.replace("-v5-r16-", "-v3-r16-") for arg in argv]
    assert [row["flag"] for row in drift.compare_processes({1: v3_argv}, commands)] == ["--lora"]


def test_v14_small_ubatch_defaults_are_port_scoped():
    from scripts.server import stack_drift_check as d

    assert set(d.V14_SMALL_UBATCH_REASONS) == {8102, 8198}
    argv = ["s", "--port", "8070", "-ngl", "99"]
    assert d.check_serving_shape_parity(argv, argv)["issues"]
