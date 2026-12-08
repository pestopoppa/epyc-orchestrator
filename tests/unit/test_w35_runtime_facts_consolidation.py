"""W-35: every runtime-facts reader shares one fail-closed contract.

Precedence is realized fleet > validated runtime-facts manifest > env hint >
default. These tests drive the readers through a real manifest file on disk (only
the socket probes are stubbed), so a reader that resolves a different path, skips
a validation rule, or consults the ambient env first fails here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import pytest

from scripts.server import runtime_facts_manifest as rfm
from scripts.server import stack_paths
from scripts.server.realized_fleet import full_instance_ports, quarter_instance_ports
from scripts.server.stack_numa import NUMA_CONFIG
from src.api.routes import dashboard, dashboard_topology, health
from src.config import models

ENV = "ORCHESTRATOR_STACK_NUMA_MODE"


def _lineup(mode: str) -> list[dict]:
    """One realized instance per quarterable role, derived from NUMA_CONFIG."""
    servers = []
    for role, cfg in NUMA_CONFIG.items():
        instances = cfg.get("instances") or []
        full_idx = cfg.get("full_instance_idx")
        if full_idx is None or len(instances) <= 1:
            continue
        idx = full_idx if mode == "full" else next(i for i in range(len(instances)) if i != full_idx)
        servers.append({"port": instances[idx][1], "roles": [role], "numa_instance": idx})
    assert servers
    return servers


def _payload(mode="quarter", servers=None, ports=None) -> dict:
    servers = _lineup("quarter") if servers is None else servers
    return {
        "schema": rfm.RUNTIME_FACTS_SCHEMA,
        "schema_version": rfm.RUNTIME_FACTS_MANIFEST_VERSION,
        "runtime_stack": {
            "stack_numa_mode": mode,
            "selected_servers": servers,
            "selected_ports": [s["port"] for s in servers] if ports is None else ports,
        },
    }


@pytest.fixture
def facts(monkeypatch, tmp_path) -> Path:
    """Point every reader at one tmp manifest; no sockets, no host state."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    state_file = log_dir / "orchestrator_state.json"
    monkeypatch.setenv("ORCHESTRATOR_PATHS_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("ORCHESTRATOR_PATHS_LOG_DIR", str(log_dir))
    # Ambient TMPDIR must not select the manifest.
    monkeypatch.setenv("TMPDIR", str(tmp_path / "unrelated"))
    monkeypatch.delenv("ORCHESTRATOR_IGNORE_RUNTIME_STACK_FACTS", raising=False)
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setitem(stack_paths._PATHS, "tmp_dir", tmp_path)
    for reader in (rfm.read_runtime_stack_numa_mode, rfm.read_runtime_stack_selected_servers):
        monkeypatch.setitem(reader.__kwdefaults__, "state_file", state_file)

    monkeypatch.setattr(dashboard_topology, "_cached_realized_numa_mode", lambda: None)
    monkeypatch.setattr(dashboard_topology, "_CONTRADICTION_LOG_STATE", {})
    monkeypatch.setattr(models, "_bootstrap_port_listening", lambda _port: True)
    monkeypatch.setattr(models, "_port_listening", lambda _port: True)
    return rfm.runtime_facts_manifest_path()


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _ports(servers) -> set[int]:
    return {s["port"] for s in servers}


def _stub_dashboard_io(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(dashboard, "_discover_llama_ports", lambda: {})
    monkeypatch.setattr(dashboard, "_discover_llama_models", lambda: {})
    monkeypatch.setattr(dashboard, "_discover_llama_processes", lambda: {})
    monkeypatch.setattr(dashboard, "_load_state_services", lambda: [])
    monkeypatch.setattr(dashboard, "_read_tap_events_tail", lambda *a, **kw: "")
    monkeypatch.setattr(dashboard, "_todays_progress_log", lambda: tmp_path / "missing.jsonl")


# --- agreement: one valid manifest, a lying env -----------------------------


def test_all_readers_use_manifest_over_contradicting_env(facts, monkeypatch) -> None:
    _write(facts, _payload())
    monkeypatch.setenv(ENV, "full")
    want = _ports(_lineup("quarter"))

    assert dashboard_topology.active_stack_numa_mode() == "quarter"
    assert _ports(dashboard_topology.expected_stack_services()) == want
    assert set(dashboard_topology._manifest_port_hints()) == want
    assert dashboard_topology._launch_contract_ports() == want
    assert _ports(models._bootstrap_runtime_selected_servers()) == want
    assert _ports(models._runtime_or_env_selected_servers()) == want


def test_health_probes_manifest_ports_under_contradicting_env(facts, monkeypatch) -> None:
    server = _lineup("quarter")[0]
    role = server["roles"][0]
    _write(facts, _payload())
    monkeypatch.setenv(ENV, "full")
    monkeypatch.setattr(
        health, "live_stack_default_launch_role_records", lambda _path: {role: {"serving": {}}}
    )

    urls, missing = health._runtime_selected_backend_urls()

    assert urls == {role: f"http://localhost:{server['port']}"}
    assert missing == set()


def test_dashboard_payloads_carry_mode_and_env_disagreement(facts, monkeypatch, tmp_path) -> None:
    _write(facts, _payload())
    monkeypatch.setenv(ENV, "full")
    _stub_dashboard_io(monkeypatch, tmp_path)

    class _NoBackend:
        def __init__(self, **_kw) -> None:
            raise RuntimeError("no network in unit tests")

    monkeypatch.setattr(dashboard.httpx, "AsyncClient", _NoBackend)
    port = _lineup("quarter")[0]["port"]
    payloads = {
        "topology": json.loads(asyncio.run(dashboard.topology()).body),
        "topology_activity": dashboard._topology_activity_payload(),
        "region_locks": dashboard._region_locks_payload(),
        "node_detail": json.loads(asyncio.run(dashboard.node_detail(port)).body),
    }

    for surface, payload in payloads.items():
        provenance = payload["stack_numa_mode_provenance"]
        assert payload["stack_numa_mode"] == "quarter", surface
        assert provenance["source"] == "runtime_manifest", surface
        assert provenance["disagreements"] == ["env disagrees: full"], surface


def test_snapshot_propagates_one_resolution(facts, monkeypatch, tmp_path) -> None:
    _write(facts, _payload())
    monkeypatch.setenv(ENV, "full")
    _stub_dashboard_io(monkeypatch, tmp_path)
    monkeypatch.setattr(dashboard, "ORCHESTRATOR_LOG_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "_TOPOLOGY_NODES_CACHE", {"ts": 0.0, "nodes": None})
    monkeypatch.setattr(dashboard, "_REGION_LOCKS_CACHE", {"ts": 0.0, "payload": None})
    monkeypatch.setattr(dashboard, "_structured_tap_requests_for_dashboard", lambda **_kw: [])

    async def _sample(mode, ports=None):
        return {
            "slots_by_port": {},
            "slots_poll_meta": {},
            "placement_before": dashboard._region_locks_payload(mode),
            "placement_after": dashboard._region_locks_payload(mode),
        }

    monkeypatch.setattr(dashboard, "_sample_slots_with_placement_window", _sample)
    monkeypatch.setattr(dashboard, "_annotate_live_observability_frame", lambda **_kw: {"frame_id": "t"})

    from src.api.routes.dashboard_live import build_snapshot_frame

    snap = asyncio.run(build_snapshot_frame(dashboard))

    for block in (snap, snap["topology"], snap["region_locks"], snap["topology_activity"]):
        assert block["stack_numa_mode"] == "quarter"
        assert block["stack_numa_mode_provenance"]["disagreements"] == ["env disagrees: full"]


# --- realized fleet outranks the manifest lineup ----------------------------


def test_realized_fleet_overrides_contradicting_manifest_lineup(facts, monkeypatch, caplog) -> None:
    _write(facts, _payload("full", _lineup("full")))
    monkeypatch.setattr(dashboard_topology, "_cached_realized_numa_mode", lambda: "quarter")

    with caplog.at_level(logging.WARNING, logger=dashboard_topology.logger.name):
        ports = _ports(dashboard_topology.expected_stack_services())
        hints = set(dashboard_topology._manifest_port_hints())

    assert quarter_instance_ports() <= ports
    assert ports.isdisjoint(full_instance_ports())
    assert hints.isdisjoint(full_instance_ports())
    assert dashboard_topology.active_stack_numa_mode_resolution()["disagreements"] == [
        "manifest disagrees: full"
    ]
    assert sum("lineup ignored" in r.getMessage() for r in caplog.records) == 1


# --- loudness ---------------------------------------------------------------


def test_disagreement_warns_once_per_change(facts, monkeypatch, caplog) -> None:
    _write(facts, _payload())

    def _contradictions() -> int:
        return sum("is contradicted" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.WARNING, logger=dashboard_topology.logger.name):
        dashboard_topology.active_stack_numa_mode()
        assert _contradictions() == 0  # agreement is silent
        monkeypatch.setenv(ENV, "full")
        dashboard_topology.active_stack_numa_mode()
        dashboard_topology.active_stack_numa_mode()
        assert _contradictions() == 1
        monkeypatch.delenv(ENV)
        dashboard_topology.active_stack_numa_mode()
        monkeypatch.setenv(ENV, "full")
        dashboard_topology.active_stack_numa_mode()
        assert _contradictions() == 2  # cleared, then recurred


@pytest.mark.parametrize("bootstrap", [True, False])
def test_config_warns_when_env_contradicts_facts(facts, monkeypatch, caplog, bootstrap) -> None:
    _write(facts, _payload())
    if not bootstrap:
        monkeypatch.setattr(models, "_bootstrap_runtime_selected_servers", lambda: None)

    with caplog.at_level(logging.WARNING, logger=models._LOGGER.name):
        monkeypatch.setenv(ENV, "quarter")
        assert models._runtime_or_env_selected_servers()
        assert "disagrees with runtime facts" not in caplog.text
        monkeypatch.setenv(ENV, "full")
        assert _ports(models._runtime_or_env_selected_servers()) == _ports(_lineup("quarter"))
        assert "disagrees with runtime facts" in caplog.text


# --- fail closed ------------------------------------------------------------

_BAD_FACTS = {
    "empty_file": b"",
    "truncated_json": b'{"schema": ',
    "not_utf8": b"\xff\xfe\x00{}",
    "not_an_object": b"[]",
    "empty_object": b"{}",
    "wrong_schema_version": json.dumps({**_payload(), "schema_version": 99}).encode(),
    "null_mode": json.dumps(_payload(mode=None)).encode(),
    "unknown_mode": json.dumps(_payload(mode="octant")).encode(),
    "empty_lineup": json.dumps(_payload(servers=[])).encode(),
    "port_mismatch": json.dumps(_payload(ports=[1])).encode(),
    "duplicate_port": json.dumps(_payload(servers=_lineup("quarter")[:1] * 2)).encode(),
    "nonpositive_port": json.dumps(
        _payload(servers=[*_lineup("quarter"), {"port": 0, "roles": ["x"]}])
    ).encode(),
    "stale": json.dumps(_payload()).encode(),
}


@pytest.mark.parametrize("case", sorted(_BAD_FACTS))
def test_bad_facts_fail_closed_in_every_reader(facts, monkeypatch, tmp_path, caplog, case) -> None:
    facts.write_bytes(_BAD_FACTS[case])
    if case == "stale":
        state_file = tmp_path / "logs" / "orchestrator_state.json"
        state_file.write_text("{}", encoding="utf-8")
        os.utime(facts, (100, 100))
        os.utime(state_file, (101, 101))

    assert rfm.read_runtime_stack_selected_servers() is None
    assert models._bootstrap_runtime_selected_servers() is None
    assert models._runtime_or_env_selected_servers() is None
    assert health._runtime_selected_backend_urls() is None
    assert dashboard_topology._launch_contract_ports() == set()

    with caplog.at_level(logging.WARNING, logger=dashboard_topology.logger.name):
        resolution = dashboard_topology.active_stack_numa_mode_resolution()
    assert resolution["manifest"] is None
    assert resolution["manifest_rejected"] is True
    assert resolution["source"] == "default"
    assert "runtime-facts manifest rejected" in caplog.text
    # Falls back to the static manifest for the resolved mode, never to "nothing expected".
    assert dashboard_topology.expected_stack_services() == dashboard_topology.expected_stack_services(
        resolution["mode"]
    )


def test_absent_facts_are_not_reported_as_rejected(facts) -> None:
    resolution = dashboard_topology.active_stack_numa_mode_resolution()
    assert resolution["manifest"] is None
    assert resolution["manifest_rejected"] is False


def test_bootstrap_and_canonical_readers_share_the_default_path(monkeypatch) -> None:
    """The stdlib bootstrap reader restates the path; pin it to the writer's."""
    for name in ("ORCHESTRATOR_PATHS_TMP_DIR", "ORCHESTRATOR_PATHS_LLM_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TMPDIR", "/nonexistent-ambient-tmp")
    want = rfm.runtime_facts_manifest_path(stack_paths._get_paths()["tmp_dir"])
    seen: list[Path] = []

    def _read_text(self, *_a, **_kw):
        seen.append(self)
        raise FileNotFoundError(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", _read_text)
        assert models._bootstrap_runtime_selected_servers() is None
    assert seen == [want]
