"""STACK-FLEET-LAYER-DEFAULT-ON-1 (RULING-20270102-004): fleet layer default-ON."""

from __future__ import annotations

import logging

import pytest

import src.fleet as fleet_mod
from src.fleet import FleetBuildError, FleetParityError, fleet_layer_enabled
from src.roles import Role, get_fallback_roles

ENV = "ORCHESTRATOR_FLEET_LAYER"


@pytest.fixture(autouse=True)
def _reset():
    fleet_mod.reset_fleet_cache()
    yield
    fleet_mod.reset_fleet_cache()


@pytest.mark.parametrize("val", [None, "", "  ", "1", "true", "YES", "on"])
def test_default_and_truthy_on(monkeypatch, val):
    if val is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, val)
    assert fleet_layer_enabled() is True


@pytest.mark.parametrize("val", ["0", "false", "No", "OFF", " off "])
def test_explicit_rollback(monkeypatch, val):
    monkeypatch.setenv(ENV, val)
    assert fleet_layer_enabled() is False


def test_env_flag_registry_default_on():
    from src.runtime_env_flags import ENV_FLAGS

    assert ENV_FLAGS[ENV].default is True


def test_live_production_build_clean():
    fleets, bindings = fleet_mod.build_fleets_and_bindings()
    assert fleets and bindings
    assert fleet_mod.get_fleets_and_bindings() is not None
    assert fleet_mod._BUILD_FAILED is False


@pytest.mark.parametrize("exc", [FleetBuildError("boom"), FleetParityError("skew")])
def test_fail_closed_fallback(monkeypatch, caplog, exc):
    monkeypatch.delenv(ENV, raising=False)

    def _raise(*a, **k):
        raise exc

    monkeypatch.setattr(fleet_mod, "build_fleets_and_bindings", _raise)
    with caplog.at_level(logging.CRITICAL, logger="src.fleet"):
        assert fleet_mod.get_fleets_and_bindings() is None
    assert any(r.levelno == logging.CRITICAL for r in caplog.records)
    assert fleet_mod.compiled_fleet_fallback_map() is None
    # legacy fallback map preserved
    assert get_fallback_roles(Role.WORKER_MATH) is not None


def test_legacy_url_fallbacks_still_present():
    from src.config.models import _LEGACY_SERVER_URL_FALLBACKS

    assert _LEGACY_SERVER_URL_FALLBACKS
