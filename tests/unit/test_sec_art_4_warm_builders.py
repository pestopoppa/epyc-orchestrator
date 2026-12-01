"""SEC-ART-4 warm-lane builders: eval_batch_frontdoor and worker_pool(explore)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.server import orchestrator_stack as oss
from src.registry import artifact_integrity as ai
from tests.unit.test_artifact_integrity import TEMPLATE, make_gguf, sha


def _setup_warm_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    role_key: str,
    pin_template: str | None,
    template_pins_strict: bool,
    include_chat_template_flag: bool = True,
) -> tuple[Path, Path, list[tuple]]:
    gguf = make_gguf(tmp_path / "warm.gguf")
    tfile = tmp_path / "warm_template.jinja"
    tfile.write_bytes(TEMPLATE)

    reg = tmp_path / "reg.yaml"
    reg.write_text(
        yaml.safe_dump(
            {
                "runtime_defaults": {
                    "artifact_integrity": {
                        "pins_strict": True,
                        "template_pins_strict": template_pins_strict,
                    }
                },
                "roles": {
                    role_key: {
                        "model": {"path": str(gguf), "sha256": sha(gguf)},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    led = tmp_path / "ledger.json"
    ai.register_gguf(gguf, pin_sha256=sha(gguf), ledger=led)

    monkeypatch.setenv("ARTIFACT_INTEGRITY_ENFORCE_IN_TESTS", "1")
    monkeypatch.setenv(ai.REGISTRY_ENV, str(reg))
    monkeypatch.setenv(ai.LEDGER_ENV, str(led))
    monkeypatch.delenv(ai.TEMPLATE_PINS_STRICT[0], raising=False)
    monkeypatch.delenv(ai.PINS_STRICT[0], raising=False)
    ai._REG_CACHE.clear()

    flags: dict[str, object] = {
        "flash_attn": True,
        "jinja": True,
        "reasoning": "off",
        "cache_ram": 32768,
        "ctx_checkpoints": 32,
        "spec": {"enabled": False},
    }
    if include_chat_template_flag:
        flags["chat_template_file"] = str(tfile)
    if pin_template is not None:
        flags["served_template_sha256"] = pin_template

    runtime = {
        "binary_path": "/opt/llama/bin/llama-server",
        "cache": {
            "context_tokens": 32768,
            "slots": 2,
            "ubatch": 2048,
            "kv_type_k": "q8_0",
            "kv_type_v": "q8_0",
            "mlock": True,
            "no_mmap": True,
        },
        "flags": flags,
    }
    requirements = {"model_path": str(gguf), "draft_model_path": str(gguf)}

    monkeypatch.setattr(oss, "_stack_prior_launch", lambda _role: (requirements, runtime))
    monkeypatch.setattr(oss, "_resolve_thread_count", lambda _role, _inst=0: "48")
    monkeypatch.setattr(oss, "_resolve_parallel_slots", lambda *a, **k: "2")
    monkeypatch.setattr(oss, "WORKER_POOL_MODELS", {"explore": str(gguf), "fast": str(gguf)})

    popen_calls: list[tuple] = []

    def _boom(*args, **kwargs):
        popen_calls.append(args)
        raise AssertionError("Popen must not be reached when template pin fails")

    monkeypatch.setattr(subprocess, "Popen", _boom)
    return gguf, tfile, popen_calls


@pytest.mark.parametrize(
    ("mode_kwargs", "role_key"),
    [
        ({"eval_batch_frontdoor_mode": True}, "frontdoor"),
        ({"worker_pool_mode": True, "worker_type": "explore"}, "worker_general"),
    ],
)
def test_warm_builders_emit_serving_flags_and_pass_strict_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_kwargs: dict[str, object],
    role_key: str,
) -> None:
    _gguf, tfile, _popen = _setup_warm_env(
        tmp_path,
        monkeypatch,
        role_key=role_key,
        pin_template=ai.template_sha256(TEMPLATE),
        template_pins_strict=True,
    )
    cmd = oss.build_server_command(None, 18070, prepare_runtime_dirs=False, **mode_kwargs)
    assert ai.argv_value(cmd, "--chat-template-file") == str(tfile)
    assert ai.argv_value(cmd, "--cache-ram") == "32768"
    assert ai.argv_value(cmd, "--ctx-checkpoints") == "32"
    assert "--jinja" in cmd
    assert "--flash-attn" in cmd


@pytest.mark.parametrize(
    ("mode_kwargs", "role_key"),
    [
        ({"eval_batch_frontdoor_mode": True}, "frontdoor"),
        ({"worker_pool_mode": True, "worker_type": "explore"}, "worker_general"),
    ],
)
def test_warm_builders_refuse_1byte_modified_template_before_popen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_kwargs: dict[str, object],
    role_key: str,
) -> None:
    _gguf, tfile, popen_calls = _setup_warm_env(
        tmp_path,
        monkeypatch,
        role_key=role_key,
        pin_template=ai.template_sha256(TEMPLATE),
        template_pins_strict=True,
    )
    mutated = bytearray(TEMPLATE)
    mutated[5] ^= 0x01
    tfile.write_bytes(bytes(mutated))

    with pytest.raises(ai.TemplatePinError) as exc_info:
        oss.build_server_command(None, 18070, prepare_runtime_dirs=False, **mode_kwargs)

    assert popen_calls == []
    msg = str(exc_info.value)
    assert ai.template_sha256(TEMPLATE) in msg
    assert ai.template_sha256(bytes(mutated)) in msg


@pytest.mark.parametrize(
    ("mode_kwargs", "role_key"),
    [
        ({"eval_batch_frontdoor_mode": True}, "frontdoor"),
        ({"worker_pool_mode": True, "worker_type": "explore"}, "worker_general"),
    ],
)
def test_warm_builders_preserve_default_non_strict_missing_pin_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_kwargs: dict[str, object],
    role_key: str,
) -> None:
    _gguf, tfile, _popen = _setup_warm_env(
        tmp_path,
        monkeypatch,
        role_key=role_key,
        pin_template=None,
        template_pins_strict=False,
    )
    cmd = oss.build_server_command(None, 18070, prepare_runtime_dirs=False, **mode_kwargs)
    assert ai.argv_value(cmd, "--chat-template-file") == str(tfile)
