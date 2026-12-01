"""B2-04/B2-05: registry parse memoization and lazy lane probe."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower  # noqa: E402


def test_registry_parsed_once_per_mtime(monkeypatch, tmp_path):
    reg = tmp_path / "model_registry.yaml"
    reg.write_text("runtime_defaults:\n  timeouts:\n    default: 7\nserver_mode:\n  a: {slots: 1}\n")
    monkeypatch.setattr(eval_tower, "_MODEL_REGISTRY_PATH", reg)
    eval_tower._MODEL_REGISTRY_CACHE.clear()
    calls = []
    real = eval_tower.yaml.load
    monkeypatch.setattr(
        eval_tower.yaml, "load", lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    )
    for _ in range(5):
        assert eval_tower._read_registry_timeout("x", "y", 1) == 7
        assert eval_tower._eval_server_mode() == {"a": {"slots": 1}}
    assert len(calls) == 1
    reg.write_text("runtime_defaults:\n  timeouts:\n    default: 9\n")
    import os

    os.utime(reg, ns=(1, reg.stat().st_mtime_ns + 10**9))
    assert eval_tower._read_registry_timeout("x", "y", 1) == 9
    assert len(calls) == 2


def test_registry_missing_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_tower, "_MODEL_REGISTRY_PATH", tmp_path / "nope.yaml")
    assert eval_tower._read_registry_timeout("x", "y", 42) == 42
    assert eval_tower._eval_server_mode() == {}
