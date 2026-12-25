import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.server import v14_cutover_flags as m

SCRIPT = Path(m.__file__)


def test_default_off_identity(monkeypatch):
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    a = ["x", "--cache-ram", "0"]
    for port in (8074, 8070, 8072, 8083):
        r = m.apply_v14(a, port)
        assert r == a and r is not a


def test_env_enables(monkeypatch):
    monkeypatch.setenv(m.ENV_FLAG, "1")
    assert "--spec-draft-n-max" in m.apply_v14(["x"], 8072)


def test_8074_replaces():
    a = ["s", "--cache-ram", "0", "--ctx-checkpoints=2", "--chat-template-file", "old.jinja"]
    r = m.apply_v14(a, 8074, enabled=True)
    assert r.count("--cache-ram") == 1 and r[r.index("--cache-ram") + 1] == "8192"
    assert r[r.index("--ctx-checkpoints") + 1] == "8"
    assert r.count("--chat-template-file") == 1 and "old.jinja" not in r


def test_8070_dedup():
    a = ["s", "-ot", "per_layer_token_embd=GPU", "-ot", "other=CPU", "--ple", "old.gguf"]
    r = m.apply_v14(a, 8070, enabled=True, ple_path="new.gguf")
    assert r.count("--ple") == 1 and r[r.index("--ple") + 1] == "new.gguf"
    assert r.count("per_layer_token_embd=CPU") == 1 and "per_layer_token_embd=GPU" not in r
    assert "other=CPU" in r


def test_8072_draft():
    r = m.apply_v14(["s", "--spec-draft-n-max", "5", "--draft-max", "6"], 8072, enabled=True)
    assert r == ["s", "--spec-draft-n-max", "3"]


def test_other_ports_untouched():
    a = ["s", "--draft-max", "9"]
    for port in (8083, 8198):
        assert m.apply_v14(a, port, enabled=True) == a


def test_fail_closed(tmp_path):
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, verify_paths=True, ple_path=str(tmp_path / "no"))
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, ple_path="")
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8074, enabled=True, verify_paths=True, template_path=str(tmp_path / "no"))


@pytest.mark.parametrize("port", [8074, 8070, 8072])
def test_idempotent(port):
    once = m.apply_v14(["s"], port, enabled=True)
    assert m.apply_v14(once, port, enabled=True) == once


def test_cli_dry_run():
    out = subprocess.run([sys.executable, str(SCRIPT), "--dry-run-json"],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    assert set(d["ports"]) == {"8074", "8070", "8072"}
    assert d["provenance"]["KS-G0"] == "EIR@ad46ec4bf"
    assert d["provenance"]["QWEN4-PLE"] == "EIR@6703c3028"
