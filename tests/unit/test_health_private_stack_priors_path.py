"""Isolation controls for health's stack-priors path resolution."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.api.routes import health

ENV = "ORCHESTRATOR_PATHS_STACK_PRIORS_PATH"
DEFAULT = (
    Path(health.__file__).resolve().parents[3] / "orchestration" / "derived" / "stack_priors.yaml"
)


def write_priors(path: Path, endpoint: str, port: int = 19642) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "frontdoor": {
                        "deployment_status": "live_stack",
                        "serving": {"endpoint": endpoint, "ports": [port]},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def runtime(monkeypatch, selected: bool) -> None:
    monkeypatch.setitem(
        sys.modules,
        "scripts.server.runtime_facts_manifest",
        SimpleNamespace(
            read_runtime_stack_selected_servers=lambda: (
                [{"port": 19642, "roles": ["frontdoor"]}] if selected else []
            )
        ),
    )


def test_unset_preserves_checkout_default(monkeypatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    assert health._DEFAULT_STACK_PRIORS_PATH == DEFAULT
    assert health._default_stack_priors_path() == DEFAULT


@pytest.mark.parametrize("value", ["", "  \t\n"])
def test_empty_preserves_checkout_default(monkeypatch, value: str) -> None:
    monkeypatch.setenv(ENV, value)
    assert health._default_stack_priors_path() == DEFAULT


def test_private_override_loads_endpoints_and_runtime_changes(monkeypatch, tmp_path: Path) -> None:
    first = write_priors(tmp_path / "first.yaml", "http://private.invalid:19642")
    second = write_priors(tmp_path / "second.yaml", "http://other.invalid:19642")
    monkeypatch.setenv(ENV, str(first))
    assert health._stack_prior_backend_urls() == {"frontdoor": "http://private.invalid:19642"}
    monkeypatch.setenv(ENV, str(second))
    assert health._stack_prior_backend_urls() == {"frontdoor": "http://other.invalid:19642"}


def test_private_override_runtime_selected_branch(monkeypatch, tmp_path: Path) -> None:
    priors = write_priors(tmp_path / "private.yaml", "http://private.invalid:19642")
    monkeypatch.setenv(ENV, str(priors))
    runtime(monkeypatch, True)
    assert health._runtime_selected_backend_urls() == (
        {"frontdoor": "http://localhost:19642"},
        set(),
    )

    async def probe(url):
        return {"ok": True, "url": url}

    monkeypatch.setattr(health, "_probe_backend", probe)
    assert (
        asyncio.run(health._probe_core_backends())["frontdoor"]["url"] == "http://localhost:19642"
    )


def test_unset_runtime_selected_preserves_default(monkeypatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    runtime(monkeypatch, True)
    seen = []
    monkeypatch.setattr(
        health, "live_stack_default_launch_role_records", lambda path: seen.append(path) or {}
    )
    assert health._runtime_selected_backend_urls() is None
    assert seen == [DEFAULT]


def test_spaces_unicode_path(monkeypatch, tmp_path: Path) -> None:
    path = write_priors(tmp_path / "private path" / "δοκιμή.yaml", "http://private.invalid:19642")
    monkeypatch.setenv(ENV, str(path))
    assert health._default_stack_priors_path() == path
    assert health._stack_prior_backend_urls()["frontdoor"] == "http://private.invalid:19642"


def test_relative_path_semantics(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    path = write_priors(Path("private/stack_priors.yaml"), "http://private.invalid:19642")
    monkeypatch.setenv(ENV, str(path))
    assert health._default_stack_priors_path() == path
    assert health._stack_prior_backend_urls()["frontdoor"] == "http://private.invalid:19642"


def test_explicit_parameter_overrides_environment(monkeypatch, tmp_path: Path) -> None:
    private = write_priors(tmp_path / "private.yaml", "http://private.invalid:19642")
    explicit = write_priors(tmp_path / "explicit.yaml", "http://explicit.invalid:19642")
    monkeypatch.setenv(ENV, str(private))
    runtime(monkeypatch, False)

    async def probe(url):
        return {"ok": True, "url": url}

    monkeypatch.setattr(health, "_probe_backend", probe)
    assert (
        health._stack_prior_backend_urls(explicit)["frontdoor"] == "http://explicit.invalid:19642"
    )
    assert (
        asyncio.run(health._probe_core_backends(explicit))["frontdoor"]["url"]
        == "http://explicit.invalid:19642"
    )
    runtime(monkeypatch, True)
    assert health._runtime_selected_backend_urls(explicit) == (
        {"frontdoor": "http://localhost:19642"},
        set(),
    )


def test_missing_override_falls_back_cleanly(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV, str(tmp_path / "missing.yaml"))
    runtime(monkeypatch, False)
    monkeypatch.setattr(health, "_fallback_backend_urls", lambda: {})
    assert health._stack_prior_backend_urls() == {}
    assert asyncio.run(health._probe_core_backends()) == {}
