"""Shared launch-env harness fixture for the launch-env / diag-env-override tests."""

from __future__ import annotations

import types

import pytest

from scripts.server import orchestrator_stack as osk
from scripts.server import stack_env
from src.roles import Role

DECLARED = {"GGML_SYNTHETIC_DECLARED": "7"}
AMBIENT = "GGML_AMBIENT_LEAK"


def _block_key(role: str) -> str:
    return stack_env._STACK_ENV_CANONICAL_ALIASES.get(role, str(Role.from_string(role) or role))


@pytest.fixture
def harness(monkeypatch, tmp_path):
    captured: list[dict[str, str]] = []

    def fake_popen(*args, **kwargs):
        captured.append(dict(kwargs["env"]))
        return types.SimpleNamespace(pid=4242)

    monkeypatch.setenv(AMBIENT, "1")
    monkeypatch.setattr(osk.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(osk, "build_server_command", lambda *a, **k: ["llama-server", "--port", "1"])
    monkeypatch.setattr(osk, "_bench_guarded_numa_prefix", lambda *a, **k: [])
    monkeypatch.setattr(osk, "_write_llama_marker", lambda *a, **k: None)
    monkeypatch.setattr(osk, "wait_for_health", lambda port, timeout=0: True)
    monkeypatch.setattr(osk, "pre_evict_nodes", lambda gib, **kw: (True, "faked"))
    monkeypatch.setattr(osk, "placement_summary", lambda pid: "faked")
    monkeypatch.setattr(osk, "_renice_all_threads", lambda *a, **k: None)
    monkeypatch.setattr(osk, "LOG_DIR", tmp_path)
    # Exercise the override path: since b060dd56 every role has a binary_dir.
    monkeypatch.setattr(osk, "_stack_prior_runtime_overrides", lambda role: ("/k/bin/llama-server", []))
    monkeypatch.setattr(osk, "_runtime_requirements_for_role", lambda registry, role: ("/k/bin", []))
    monkeypatch.setattr(osk, "_stack_prior_launch", lambda role: ({"model_path": "/m/fake.gguf"}, {}))

    def declare(role: str) -> None:
        monkeypatch.setitem(stack_env._ROLE_ENV_BLOCKS, _block_key(role), dict(DECLARED))
        assert stack_env._role_env_overrides(role) == DECLARED

    model = types.SimpleNamespace(name="fake-model", full_path="/m/fake.gguf")
    registry = types.SimpleNamespace(get_role=lambda r: types.SimpleNamespace(model=model, name=r))
    return types.SimpleNamespace(captured=captured, declare=declare, registry=registry)
