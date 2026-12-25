import json
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from scripts.server import v14_cutover_flags as m

SCRIPT = Path(m.__file__)


def test_default_off_identity(monkeypatch):
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    a = ["x", "--cache-ram", "0"]
    env = {"LLAMA_DSV41_CED_TAIL": "512", "OTHER": "value"}
    for port in (8074, 8070, 8072, 8083):
        r = m.apply_v14(a, port)
        assert r == a and r is not a
        copied_env = m.apply_v14_env(env, port)
        assert type(copied_env) is dict
        assert copied_env == env and copied_env is not env


def test_env_enables(monkeypatch):
    monkeypatch.setenv(m.ENV_FLAG, "1")
    assert "--spec-draft-n-max" in m.apply_v14(["x"], 8072)
    assert m.apply_v14_env({}, 8074) == {"LLAMA_DSV41_CED_TAIL": "2688"}
    assert m.apply_v14_env({}, 8074, enabled=False) == {}


def test_8074_replaces():
    a = [
        "s",
        "-b",
        "2048",
        "--batch-size=4096",
        "-ub=256",
        "--ubatch-size",
        "128",
        "--cache-ram",
        "0",
        "--ctx-checkpoints=2",
        "--chat-template-file",
        "old.jinja",
    ]
    assert m.apply_v14(a, 8074, enabled=True) == [
        "s",
        "-b",
        "36864",
        "-ub",
        "512",
        "--cache-ram",
        "8192",
        "--ctx-checkpoints",
        "8",
        "--chat-template-file",
        m.DS41F_TEMPLATE,
    ]
    assert Path(m.DS41F_TEMPLATE).name == "ds41f_1214_candidate_v2.jinja"


@pytest.mark.parametrize("port", [8074, 8070, 8072, 8083])
def test_enabled_env_copy(port):
    env = MappingProxyType({"LLAMA_DSV41_CED_TAIL": "512", "OTHER": "value"})
    after = m.apply_v14_env(env, port, enabled=True)
    assert type(after) is dict
    assert after == {
        "LLAMA_DSV41_CED_TAIL": "2688" if port == 8074 else "512",
        "OTHER": "value",
    }
    assert env == {"LLAMA_DSV41_CED_TAIL": "512", "OTHER": "value"}


def test_8070_dedup():
    a = [
        "s",
        "-ot",
        "per_layer_token_embd=GPU",
        "--override-tensor=per_layer_token_embd=GPU",
        "-ot",
        "other=CPU",
        "--ple",
        "old.gguf",
        "--ple=other.gguf",
    ]
    assert m.apply_v14(a, 8070, enabled=True, verify_paths=True) == [
        "s",
        "-ot",
        "other=CPU",
        "-ot",
        "per_layer_token_embd=CPU",
        "--ple",
        "Q8_0",
    ]


def test_8070_explicit_gguf(tmp_path):
    gguf = tmp_path / "custom.gguf"
    gguf.touch()
    assert m.apply_v14([], 8070, enabled=True, verify_paths=True, ple_path=gguf) == [
        "-ot",
        "per_layer_token_embd=CPU",
        "--ple",
        str(gguf),
    ]


def test_8072_draft():
    r = m.apply_v14(["s", "--spec-draft-n-max", "5", "--draft-max", "6"], 8072, enabled=True)
    assert r == ["s", "--spec-draft-n-max", "3"]


def test_other_ports_untouched():
    a = ["s", "--draft-max", "9"]
    assert m.apply_v14(a, 8198, enabled=True) == a


def test_8083_swap(monkeypatch):
    a = [
        "s",
        "--port",
        "8083",
        "-m",
        "old.gguf",
        "--model=other.gguf",
        "-md=old-draft.gguf",
        "--model-draft",
        "other-draft.gguf",
        "--spec-type=nextn",
        "--spec-draft-n-max",
        "5",
        "--draft-max=9",
    ]
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    assert m.apply_v14(a, 8083, verify_paths=True) == a
    monkeypatch.setenv(m.ENV_FLAG, "1")
    assert m.apply_v14(a, 8083, enabled=False, verify_paths=True) == a
    assert m.apply_v14(a, 8083) == [
        "s",
        "--port",
        "8083",
        "-m",
        "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf",
        "-md",
        "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf",
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "7",
    ]


@pytest.mark.parametrize("missing", ["model", "draft", None])
def test_8083_verify_paths(monkeypatch, tmp_path, missing):
    for kind in ("model", "draft"):
        path = tmp_path / f"{kind}.gguf"
        monkeypatch.setattr(m, f"SPECIALIST_27B_{kind.upper()}", str(path))
        if kind != missing:
            path.touch()
    if missing:
        with pytest.raises(m.V14CutoverError, match=f"specialist {missing} missing"):
            m.apply_v14([], 8083, enabled=True, verify_paths=True)
    else:
        assert m.apply_v14([], 8083, enabled=True, verify_paths=True) == m.apply_v14(
            [], 8083, enabled=True
        )


def test_fail_closed(tmp_path):
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, verify_paths=True, ple_path=tmp_path / "missing.gguf")
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, ple_path="")
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8074, enabled=True, verify_paths=True, template_path=str(tmp_path / "no"))


@pytest.mark.parametrize("port", [8074, 8070, 8072, 8083])
def test_idempotent(port):
    once = m.apply_v14(["s"], port, enabled=True)
    assert m.apply_v14(once, port, enabled=True) == once


def test_dry_run():
    d = m.dry_run()
    assert d["enabled_default"] is False
    assert set(d["ports"]) == {"8074", "8070", "8072", "8083"}
    assert d["provenance"]["KS-G0"] == "EIR@ad46ec4bf"
    assert d["provenance"]["QWEN4-PLE"] == "EIR@6703c3028 (-10.68 GiB VRAM, -34.54% KLD)"
    assert d["provenance"]["DS41-CED.2"] == (
        "EIR@683964e86 (LLAMA_DSV41_CED_TAIL=2688 -b 36864 -ub 512, bit-exact +50.6% prefill)"
    )
    assert "+6.28% warm / +13.34% ABBA" in d["provenance"]["Q38FN-MTP-DEPTH"]
    assert d["provenance"]["SPECIALIST-SHOWDOWN-4WAY"] == (
        "EIR@7f1aba0ca (Qwen3.8-27B-Q8_0 + DFlash2-Q8_0, "
        "30.5 GiB, 107/118, 0.8028 SSU-F16, 12/12 @ 128 t/s)"
    )
    specialist = d["ports"]["8083"]
    assert specialist["role"] == "coder_escalation"
    assert "Qwen3.8-Flash-Next-EXL3-3.05bpw" in specialist["before"][4]
    assert specialist["after"] == m.apply_v14(specialist["before"], 8083, enabled=True)
    assert specialist["rollback"].startswith(f"unset {m.ENV_FLAG}; relaunch :8083")
    for port in ("8070", "8072", "8083"):
        assert d["ports"][port]["env_before"] == d["ports"][port]["env_after"] == {}
    architect = d["ports"]["8074"]
    assert architect["env_before"] == {}
    assert architect["env_after"] == {"LLAMA_DSV41_CED_TAIL": "2688"}
    assert architect["rollback"].startswith(
        "unset ORCHESTRATOR_V14_CUTOVER_PRESET LLAMA_DSV41_CED_TAIL;"
    )


def test_cli_dry_run():
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run-json"], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == m.dry_run()
