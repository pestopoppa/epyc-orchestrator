"""SCG-SPEECH-OMP-PASSIVE: whisper/tts declare passive OMP wait and override ambient env."""

from __future__ import annotations

import pytest

from scripts.server.stack_env import build_service_env
from scripts.server.stack_manifest import AUX_SERVICES

AMBIENT = {"OMP_WAIT_POLICY": "active", "KMP_BLOCKTIME": "200", "PATH": "/usr/bin"}


@pytest.mark.parametrize("name", ["whisper", "tts"])
def test_manifest_declares_passive(name):
    env = AUX_SERVICES[name].env
    assert env["OMP_WAIT_POLICY"] == "passive"
    assert env["KMP_BLOCKTIME"] == "0"


@pytest.mark.parametrize("name", ["whisper", "tts"])
def test_build_service_env_overrides_ambient(name):
    env = build_service_env(AUX_SERVICES[name], dict(AMBIENT))
    assert env["OMP_WAIT_POLICY"] == "passive"
    assert env["KMP_BLOCKTIME"] == "0"
    assert env["HIP_VISIBLE_DEVICES"] == "-1"


def test_tts_existing_env_intact():
    env = build_service_env(AUX_SERVICES["tts"], dict(AMBIENT))
    assert env["GGML_BACKEND"] == "CPU"
    assert env["SHIM_NPROCS"] == "32"
    assert env["LD_PRELOAD"].endswith("nprocs_shim.so")
