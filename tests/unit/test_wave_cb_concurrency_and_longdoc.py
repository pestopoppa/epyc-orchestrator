"""Wave CB: long-doc frontdoor guard + architect queue depth/backpressure."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from src.api.routes.chat_pipeline import routing as R
from src.runtime import cpu_region_lock as crl
from src.runtime import lock_queue as lq


def _req(prompt="x", context="", force_role=None):
    return SimpleNamespace(prompt=prompt, context=context, force_role=force_role)


ARCH = ["architect_general", "coder_escalation"]


def test_long_doc_reroutes(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_LONG_DOC_FRONTDOOR_MIN_CHARS", raising=False)
    d, s = R.apply_long_doc_frontdoor_guard(_req("summarize", "a" * 25000), ARCH, "learned", "t")
    assert d == ["frontdoor"] and s == "learned:long_doc_frontdoor"


def test_short_stays(monkeypatch):
    d, s = R.apply_long_doc_frontdoor_guard(_req("hi", "a" * 100), ARCH, "learned", "t")
    assert d == ARCH and s == "learned"


def test_force_role_stays():
    d, _ = R.apply_long_doc_frontdoor_guard(_req("q", "a" * 25000, "architect_general"), ARCH, "s", "t")
    assert d == ARCH


def test_architect_trigger_stays():
    from src.proactive_delegation.complexity import ARCHITECT_TRIGGERS

    trig = next(iter(ARCHITECT_TRIGGERS))
    d, _ = R.apply_long_doc_frontdoor_guard(_req(trig, "a" * 25000), ARCH, "s", "t")
    assert d == ARCH


def test_threshold_zero_disables(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_LONG_DOC_FRONTDOOR_MIN_CHARS", "0")
    d, _ = R.apply_long_doc_frontdoor_guard(_req("q", "a" * 90000), ARCH, "s", "t")
    assert d == ARCH


def test_non_architect_untouched():
    d, _ = R.apply_long_doc_frontdoor_guard(_req("q", "a" * 90000), ["worker_general"], "s", "t")
    assert d == ["worker_general"]


@pytest.fixture
def tmpdir_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(crl, "_tmp_dir", lambda: tmp_path)
    return tmp_path


def _ticket(tmp_path, role, pid=None):
    qdir = lq.queue_dir(tmp_path)
    lq.write_ticket(qdir, resource_keys=[f"role:{role}:r0"], mode="exclusive", tag="t")


def test_queue_depth_counts(tmpdir_lock):
    entries = [
        {"pid": os.getpid(), "role": "architect_general", "regions": ["r0"]},
        {"pid": os.getpid(), "role": "other", "regions": ["r0"]},
        {"pid": 2**30, "role": "architect_general", "regions": ["r0"]},
    ]
    (tmpdir_lock / "cpu_region.occupancy.json").write_text(json.dumps({"entries": entries}))
    _ticket(tmpdir_lock, "architect_general")
    _ticket(tmpdir_lock, "architect_general")
    _ticket(tmpdir_lock, "other")
    assert crl.get_role_queue_depth("architect_general") == {"active": 1, "waiting": 2, "total": 3}


def test_queue_depth_fail_open(monkeypatch):
    def boom():
        raise OSError("x")

    monkeypatch.setattr(crl, "_read_occupancy_entries_unlocked", boom)
    assert crl.get_role_queue_depth("architect_general") == {"active": 0, "waiting": 0, "total": 0}


def test_health_endpoint(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes import health

    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_QUEUE_SHED_DEPTH", "3")
    monkeypatch.setattr(crl, "get_role_queue_depth", lambda r: {"active": 1, "waiting": 2, "total": 3})
    app = FastAPI()
    app.include_router(health.router)
    body = TestClient(app).get("/health/queue-depth").json()
    assert body == {
        "roles": {"architect_general": {"active": 1, "waiting": 2, "total": 3}},
        "shed_depth_threshold": 3,
    }


def _depth(monkeypatch, waiting):
    monkeypatch.setattr(
        crl, "get_role_queue_depth", lambda r: {"active": 1, "waiting": waiting, "total": 1 + waiting}
    )


def test_shed_disabled_default(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_QUEUE_SHED_DEPTH", raising=False)
    _depth(monkeypatch, 50)
    d, s = R.apply_architect_queue_backpressure(_req(), ARCH, "s", "t")
    assert d == ARCH and s == "s"


def test_shed_triggers(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_QUEUE_SHED_DEPTH", "2")
    _depth(monkeypatch, 2)
    d, s = R.apply_architect_queue_backpressure(_req(), ARCH, "s", "t")
    assert d == ["coder_escalation"] and s == "s:architect_queue_shed"


def test_shed_below_threshold_and_force_role(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_QUEUE_SHED_DEPTH", "2")
    _depth(monkeypatch, 1)
    assert R.apply_architect_queue_backpressure(_req(), ARCH, "s", "t")[0] == ARCH
    _depth(monkeypatch, 9)
    assert R.apply_architect_queue_backpressure(_req(force_role="architect_general"), ARCH, "s", "t")[0] == ARCH
