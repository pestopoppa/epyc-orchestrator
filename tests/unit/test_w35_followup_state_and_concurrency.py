"""Regression coverage for migration state and eval runtime facts."""

import json
import logging

import pytest

from scripts.autopilot import eval_tower_concurrency as concurrency
from scripts.server import runtime_facts_manifest as manifest
from src.config import stack_migration


def _state(path, role):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"servers": [{"role": role, "port": 8082}]}))


def test_migration_uses_logs_not_repo_root(monkeypatch, tmp_path):
    monkeypatch.setattr(stack_migration, "_REPO_ROOT", tmp_path)
    monkeypatch.delenv("ORCHESTRATOR_PATHS_LOG_DIR", raising=False)
    _state(tmp_path / "orchestrator_state.json", "wrong")
    assert stack_migration._discover_active_instances() == []
    _state(tmp_path / "logs" / "orchestrator_state.json", "correct")
    assert stack_migration._discover_active_instances()[0]["role"] == "correct"


def test_migration_honors_log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(stack_migration, "_REPO_ROOT", tmp_path)
    monkeypatch.setenv("ORCHESTRATOR_PATHS_LOG_DIR", str(tmp_path / "custom"))
    _state(tmp_path / "logs" / "orchestrator_state.json", "wrong")
    _state(tmp_path / "custom" / "orchestrator_state.json", "correct")
    assert stack_migration._discover_active_instances()[0]["role"] == "correct"


def _payload(port=8082, servers=True):
    return {
        "schema": manifest.RUNTIME_FACTS_SCHEMA,
        "schema_version": manifest.RUNTIME_FACTS_MANIFEST_VERSION,
        "runtime_stack": {
            "stack_numa_mode": "quarter",
            "selected_servers": [{"port": port, "roles": ["worker_general"]}] if servers else [],
            "selected_ports": [port] if servers else [],
        },
    }


def test_eval_delegates_to_canonical_readers(monkeypatch):
    calls = []
    monkeypatch.setattr(manifest, "read_runtime_stack_selected_servers", lambda: calls.append("servers") or [{}])
    monkeypatch.setattr(manifest, "read_runtime_stack_numa_mode", lambda: calls.append("mode") or "quarter")
    assert concurrency._runtime_facts_stack_numa_mode() == "quarter"
    assert calls == ["servers", "mode"]


def test_eval_accepts_valid_manifest(monkeypatch, tmp_path, caplog):
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    monkeypatch.setattr(manifest, "runtime_facts_manifest_path", lambda: path)
    with caplog.at_level(logging.WARNING, logger="autopilot.eval"):
        assert concurrency._runtime_facts_stack_numa_mode() == "quarter"
    assert not caplog.records


@pytest.mark.parametrize(
    "content",
    [b"\xff", b"[]", json.dumps(_payload(servers=False)).encode(),
     json.dumps(_payload(port=0)).encode(), json.dumps(_payload(port=-1)).encode()],
    ids=["non-utf8", "non-object", "empty-lineup", "zero-port", "negative-port"],
)
def test_eval_rejects_bad_manifest_with_warning(monkeypatch, tmp_path, caplog, content):
    path = tmp_path / "facts.json"
    path.write_bytes(content)
    monkeypatch.setattr(manifest, "runtime_facts_manifest_path", lambda: path)
    with caplog.at_level(logging.WARNING, logger="autopilot.eval"):
        assert concurrency._runtime_facts_stack_numa_mode() is None
    assert sum("runtime-facts manifest rejected" in r.getMessage() for r in caplog.records) == 1
