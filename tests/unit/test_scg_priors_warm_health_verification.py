"""Offline E2E: WARM vision roles are default_launch=false and absent-by-design != degraded."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.api.routes import health
from src.registry.stack_priors import live_stack_default_launch_role_records
from scripts.benchmark import seeding_types

PRIORS = Path(__file__).resolve().parents[2] / "orchestration" / "derived" / "stack_priors.yaml"
WARM = {"worker_vision", "vision_escalation"}
HOT = {"frontdoor", "architect_general", "architect_critic"}


def _roles() -> dict:
    return yaml.safe_load(PRIORS.read_text(encoding="utf-8"))["roles"]


def test_compiled_priors_stamp_warm_roles_not_default_launch() -> None:
    roles = _roles()
    for role in WARM:
        assert roles[role]["serving"]["default_launch"] is False
        assert 8086 in roles[role]["serving"]["ports"] or role == "vision_escalation"
    for role in HOT:
        assert roles[role]["serving"]["default_launch"] is True
    assert WARM.isdisjoint(live_stack_default_launch_role_records(PRIORS))
    assert WARM.isdisjoint(seeding_types.DEFAULT_ROLES)
    assert HOT <= set(seeding_types.DEFAULT_ROLES)


def _run_health(monkeypatch, down_port: int | None = None):
    monkeypatch.delenv("ORCHESTRATOR_PATHS_STACK_PRIORS_PATH", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "scripts.server.runtime_facts_manifest",
        SimpleNamespace(read_runtime_stack_selected_servers=lambda: []),
    )
    probed: list[str] = []

    async def probe(url, timeout=2.0):
        probed.append(url)
        ok = down_port is None or not url.endswith(f":{down_port}")
        return {"ok": ok, "latency_ms": 1, "url": url, "status_code": 200 if ok else None}

    monkeypatch.setattr(health, "_probe_backend", probe)
    monkeypatch.setattr(health, "_check_knowledge_tools", lambda: {})
    return asyncio.run(health.health(tracker=None)), probed


def test_health_not_degraded_when_warm_vision_absent_by_design(monkeypatch) -> None:
    resp, probed = _run_health(monkeypatch)
    assert not any(u.endswith(":8086") for u in probed)
    assert resp.backend_probes
    assert not any(WARM & set(name.split("/")) for name in resp.backend_probes)
    assert resp.status == "ok"


def test_health_still_degraded_when_hot_role_down(monkeypatch) -> None:
    resp, _ = _run_health(monkeypatch, down_port=8070)
    assert resp.status == "degraded"
