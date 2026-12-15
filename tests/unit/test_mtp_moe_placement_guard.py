import logging

import pytest

from scripts.server.orchestrator_stack import audit_mtp_moe_placement_args


@pytest.mark.parametrize(
    "argv",
    [
        ["-ngl", "all", "-md", "draft.gguf"],
        ["-ncmoe", "10"],
        ["-ncmoe", "10", "-md", "draft.gguf", "-ngld", "1"],
        ["--n-cpu-moe=10", "--model-draft=draft.gguf", "--n-gpu-layers-draft=all"],
        ["-ncmoe", "0", "-md", "draft.gguf"],
    ],
)
def test_safe_placement(argv, caplog):
    assert not audit_mtp_moe_placement_args(argv, role="test")
    assert not caplog.records


@pytest.mark.parametrize(
    "argv",
    [
        ["-ncmoe", "10", "-md", "draft.gguf"],
        ["--n-cpu-moe", "10", "--model-draft", "draft.gguf", "-ngld", "0"],
        ["-ncmoe", "10", "--draft", "draft.gguf", "-ngld", "all", "--device-draft", "none"],
        ["-ot", "blk.*ffn_up_exps.*=CPU", "--spec-draft-model", "draft.gguf"],
        ["-ncmoe", "10", "-md", "draft.gguf", "-ngld", "1", "-ngld", "0"],
    ],
)
def test_risky_placement_warns_without_mutation(argv, caplog):
    original = argv.copy()
    with caplog.at_level(logging.WARNING):
        assert audit_mtp_moe_placement_args(argv, role="example")
    assert argv == original
    assert len(caplog.records) == 1
    assert "mtp_moe_placement_risk role=example" in caplog.text
    assert "-ngld" in caplog.text
