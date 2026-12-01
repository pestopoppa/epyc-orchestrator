"""Unit tests for unified runtime path resolution (A3-14)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import get_config, reset_config
from src.runtime import (
    config_attestation,
    cpu_region_lock,
    gpu_window_executor,
    inference_tap,
    live_telemetry,
    paths,
    quiescence,
)


@pytest.mark.parametrize(
    "env_vars,expected_rel",
    [
        ({"ORCHESTRATOR_TMP_DIR": "explicit_tmp"}, "explicit_tmp"),
        ({"ORCHESTRATOR_PATHS_TMP_DIR": "paths_tmp"}, "paths_tmp"),
        (
            {
                "ORCHESTRATOR_TMP_DIR": "wins_tmp",
                "ORCHESTRATOR_PATHS_TMP_DIR": "loses_tmp",
            },
            "wins_tmp",
        ),
        ({"ORCHESTRATOR_PATHS_LLM_ROOT": "custom_llm"}, "custom_llm/tmp"),
    ],
)
def test_all_runtime_consumers_share_canonical_tmp_dir(
    monkeypatch, tmp_path: Path, env_vars: dict[str, str], expected_rel: str
) -> None:
    for var in (
        "ORCHESTRATOR_TMP_DIR",
        "ORCHESTRATOR_PATHS_TMP_DIR",
        "ORCHESTRATOR_PATHS_LLM_ROOT",
        "ORCHESTRATOR_LIVE_TELEMETRY_DIR",
        "ORCHESTRATOR_QUIESCENCE_HOLD_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    for var, rel in env_vars.items():
        monkeypatch.setenv(var, str(tmp_path / rel))
    monkeypatch.setattr(inference_tap, "_SENTINEL", None)
    reset_config()
    try:
        expected_root = tmp_path / expected_rel
        assert paths.tmp_dir() == expected_root
        assert get_config().paths.tmp_dir == expected_root
        assert cpu_region_lock.region_lock_path("frontdoor", "r0").parent == expected_root
        assert gpu_window_executor._tmp_dir() == expected_root
        assert live_telemetry._telemetry_root().parent == expected_root
        assert quiescence.hold_dir().parent == expected_root
        assert config_attestation.attestation_dir().parent == expected_root
        assert Path(inference_tap._get_sentinel()).parent == expected_root
    finally:
        monkeypatch.setattr(inference_tap, "_SENTINEL", None)
        reset_config()
