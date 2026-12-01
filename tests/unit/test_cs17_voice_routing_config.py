"""Unit tests for CS-17 configuration-driven voice cognition routing."""

from __future__ import annotations

from contextlib import contextmanager
import json
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from src.api.dependencies import dep_app_state, dep_session_store
from src.api.routes import voice as voice_route
from src.backends.llama_server import LlamaServerBackend, ServerConfig
from src.config import get_config, reset_config
from src.features import reset_features
from src.llm_primitives import LLMPrimitives, LLMPrimitivesConfig
from src.prefix_cache import CachingBackend, PrefixRouter
from src.registry.registry_loader import RegistryLoader
from src.roles import Role
from src.session.sqlite_store import SQLiteSessionStore
from src.voice.routing_config import (
    DEFAULT_VOICE_COGNITION_TARGET,
    VOICE_COGNITION_TARGET_ENV,
    VOICE_ROUTING_CONFIG_PATH_ENV,
    VoiceCognitionRoute,
    VoiceRoutingConfig,
    VoiceRoutingConfigError,
    load_voice_routing_config,
    parse_server_url_endpoints,
    resolve_voice_cognition_target,
)


class _FakeSSEStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    def __iter__(self):
        for chunk in self._chunks:
            yield f"data: {json.dumps({'content': chunk, 'stop': False})}\n\n".encode("utf-8")
        yield f"data: {json.dumps({'content': '', 'stop': True})}\n\n".encode("utf-8")


@pytest.fixture(autouse=True)
def _clean_voice_routing_env(monkeypatch):
    monkeypatch.delenv(VOICE_COGNITION_TARGET_ENV, raising=False)
    monkeypatch.delenv(VOICE_ROUTING_CONFIG_PATH_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SERVER_URLS_FRONTDOOR", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SERVER_URLS_WORKER_EXPLORE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_GENERAL", raising=False)
    reset_config()
    reset_features()
    yield
    reset_config()
    reset_features()


def _write_yaml(path, content: str):
    path.write_text(content, encoding="utf-8")
    return path


def _minimal_priors_yaml(path, roles: dict[str, dict[str, Any]]):
    import yaml

    payload = {
        "stack_priors_version": 4,
        "status": "compiled",
        "roles": roles,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Default architect_critic resolution
# ---------------------------------------------------------------------------


def test_default_voice_routing_resolves_architect_critic():
    cfg_file = load_voice_routing_config()
    assert isinstance(cfg_file, VoiceRoutingConfig)
    assert cfg_file.cognition_target == DEFAULT_VOICE_COGNITION_TARGET == "architect_critic"
    assert cfg_file.max_tokens == 2048
    assert cfg_file.source == "config_file"

    route = resolve_voice_cognition_target()
    assert isinstance(route, VoiceCognitionRoute)
    assert route.role == "architect_critic"
    assert route.canonical_role == "architect_critic"
    assert route.endpoint == "http://localhost:8083"
    assert route.server_url == "http://localhost:8083"
    assert route.port == 8083
    assert route.ports == (8083,)
    assert route.server_role == "architect_critic"
    assert route.model_id == "qwen3.8-27b-q8_0"
    assert route.timeout_s == 600
    assert route.max_tokens == 2048
    assert route.source == "config_file"

    orch_cfg = get_config()
    assert orch_cfg.voice.cognition_target == "architect_critic"
    assert orch_cfg.voice.max_tokens == 2048


def test_default_resolution_enriches_model_name_from_registry():
    registry = RegistryLoader(validate_paths=False)
    route = resolve_voice_cognition_target(registry=registry)
    assert route.role == "architect_critic"
    assert route.model_name == "Qwen3.8-27B-Q8_0"
    assert route.port == 8083


# ---------------------------------------------------------------------------
# 2. Config-only switching (zero code edits)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_role", "expected_canonical", "expected_port", "expected_ports", "expected_model"),
    [
        ("frontdoor", "frontdoor", 8070, (8070, 8080, 8180), "qwen3.6-35b-a3b-mtp-q8_0"),
        ("worker_explore", "worker_general", 8070, (8070, 8080, 8180), "qwen3.6-35b-a3b-mtp-q8_0"),
        ("architect_general", "architect_general", 8074, (8074,), "qwen3.8-flash-next-ud-iq4_xs"),
    ],
)
def test_config_file_only_switch_between_valid_serving_roles(
    monkeypatch,
    tmp_path,
    target_role: str,
    expected_canonical: str,
    expected_port: int,
    expected_ports: tuple[int, ...],
    expected_model: str,
):
    cfg_path = _write_yaml(
        tmp_path / "voice_routing.yaml",
        f"version: 1\nvoice_routing:\n  cognition_target: {target_role}\n  max_tokens: 1024\n",
    )
    monkeypatch.setenv(VOICE_ROUTING_CONFIG_PATH_ENV, str(cfg_path))

    route = resolve_voice_cognition_target()
    assert route.role == target_role
    assert route.canonical_role == expected_canonical
    assert route.port == expected_port
    assert route.ports == expected_ports
    assert route.endpoint == f"http://localhost:{expected_port}"
    assert route.model_id == expected_model
    assert route.max_tokens == 1024
    assert route.source == "config_file"


def test_config_only_switch_to_newly_declared_35b_mi210_role_in_priors(monkeypatch, tmp_path):
    """Adding a post-CS-12 35B-A3B MI210 role to priors + YAML requires zero code edits."""
    priors_path = _minimal_priors_yaml(
        tmp_path / "stack_priors.yaml",
        {
            "architect_critic": {
                "deployment_status": "live_stack",
                "model_id": "qwen3.8-27b-q8_0",
                "display_name": "Qwen3.8-27B-Q8_0",
                "serving": {
                    "endpoint": "http://localhost:8083",
                    "server_role": "architect_critic",
                    "ports": [8083],
                },
            },
            "voice_35b_mi210": {
                "deployment_status": "live_stack",
                "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                "display_name": "Qwen3.6-35B-A3B-MTP-Q8_0",
                "serving": {
                    "endpoint": "http://localhost:8085",
                    "server_role": "voice_35b_mi210",
                    "ports": [8085],
                },
            },
        },
    )
    cfg_path = _write_yaml(
        tmp_path / "voice_routing.yaml",
        "version: 1\nvoice_routing:\n  cognition_target: voice_35b_mi210\n  max_tokens: 1536\n",
    )

    route = resolve_voice_cognition_target(config_path=cfg_path, priors_path=priors_path)
    assert route.role == "voice_35b_mi210"
    assert route.canonical_role == "voice_35b_mi210"
    assert route.endpoint == "http://localhost:8085"
    assert route.server_url == "http://localhost:8085"
    assert route.port == 8085
    assert route.ports == (8085,)
    assert route.model_id == "qwen3.6-35b-a3b-mtp-q8_0"
    assert route.model_name == "Qwen3.6-35B-A3B-MTP-Q8_0"
    assert route.max_tokens == 1536
    assert route.endpoint_source == "stack_priors"


def test_config_object_voice_section_respected_when_no_env_or_file_override():
    cfg = SimpleNamespace(
        voice=SimpleNamespace(cognition_target="worker_explore", max_tokens=768),
        server_urls=SimpleNamespace(
            as_dict=lambda: {"worker_explore": "http://localhost:18070"}
        ),
        timeouts=SimpleNamespace(for_role=lambda _role: 95),
    )
    route = resolve_voice_cognition_target(config=cfg)
    assert route.role == "worker_explore"
    assert route.canonical_role == "worker_general"
    assert route.endpoint == "http://localhost:18070"
    assert route.port == 18070
    assert route.timeout_s == 95
    assert route.max_tokens == 768
    assert route.source == "config"


# ---------------------------------------------------------------------------
# 3. Precedence and environment overrides
# ---------------------------------------------------------------------------


def test_precedence_override_gt_env_gt_file_gt_config(monkeypatch, tmp_path):
    cfg_path = _write_yaml(
        tmp_path / "voice_routing.yaml",
        "version: 1\nvoice_routing:\n  cognition_target: worker_explore\n",
    )
    cfg = SimpleNamespace(
        voice=SimpleNamespace(cognition_target="architect_general", max_tokens=512),
        server_urls=get_config().server_urls,
        timeouts=get_config().timeouts,
    )

    # Config object < explicit file
    r_file = resolve_voice_cognition_target(config=cfg, config_path=cfg_path)
    assert r_file.role == "worker_explore"
    assert r_file.source == "config_file"

    # Explicit file < env var
    monkeypatch.setenv(VOICE_COGNITION_TARGET_ENV, "frontdoor")
    r_env = resolve_voice_cognition_target(config=cfg, config_path=cfg_path)
    assert r_env.role == "frontdoor"
    assert r_env.source == "env"

    # Env var < explicit override
    r_override = resolve_voice_cognition_target(
        Role.ARCHITECT_GENERAL, config=cfg, config_path=cfg_path
    )
    assert r_override.role == "architect_general"
    assert r_override.source == "override"

    # Orchestrator get_config() honors ORCHESTRATOR_VOICE_COGNITION_TARGET on reset
    reset_config()
    assert get_config().voice.cognition_target == "frontdoor"


# ---------------------------------------------------------------------------
# 4. Dynamic port and endpoint resolution
# ---------------------------------------------------------------------------


def test_dynamic_port_override_via_server_urls_env_and_priors(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", "http://127.0.0.1:19083")
    route = resolve_voice_cognition_target()
    assert route.role == "architect_critic"
    assert route.endpoint == "http://127.0.0.1:19083"
    assert route.server_url == "http://127.0.0.1:19083"
    assert route.port == 19083
    assert route.ports == (19083,)
    assert route.endpoint_source == "env"

    monkeypatch.delenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", raising=False)
    priors_path = _minimal_priors_yaml(
        tmp_path / "priors_moved.yaml",
        {
            "architect_critic": {
                "deployment_status": "live_stack",
                "model_id": "qwen3.8-27b-q8_0",
                "serving": {
                    "endpoint": "http://localhost:9083",
                    "server_role": "architect_critic",
                    "ports": [9083],
                },
            }
        },
    )
    moved = resolve_voice_cognition_target(priors_path=priors_path)
    assert moved.endpoint == "http://localhost:9083"
    assert moved.port == 9083
    assert moved.ports == (9083,)
    assert moved.endpoint_source == "stack_priors"


def test_parse_server_url_endpoints_handles_full_and_multi_port_lists():
    primary, ports = parse_server_url_endpoints(
        "full:http://localhost:8070,http://localhost:8080,http://localhost:8180"
    )
    assert primary == "http://localhost:8070"
    assert ports == (8070, 8080, 8180)


# ---------------------------------------------------------------------------
# 5. Fail-closed validation (no silent fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_role",
    [
        "nonexistent_voice_role",
        "thinking_reasoning",
        "draft_qwen25",
        "qwen36_35b_a3b_mtp_q8_local",
        "",
        "   ",
        "frontdoor bad",
        "frontdoor\narchitect_critic",
    ],
)
def test_unknown_retired_draft_or_malformed_target_fails_closed(monkeypatch, bad_role: str):
    registry = RegistryLoader(validate_paths=False)
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target(bad_role, registry=registry)

    monkeypatch.setenv(VOICE_COGNITION_TARGET_ENV, bad_role)
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target(registry=registry)


def test_unconfigured_endpoint_fails_closed_without_fallback(monkeypatch, tmp_path):
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target(server_urls={})

    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target(
            "architect_critic", server_urls={"frontdoor": "http://localhost:8070"}
        )

    missing_priors = tmp_path / "missing_priors.yaml"
    empty_cfg = SimpleNamespace(
        server_urls=SimpleNamespace(as_dict=lambda: {}),
        timeouts=SimpleNamespace(for_role=lambda _r: 60),
    )
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target(config=empty_cfg, priors_path=missing_priors)

    monkeypatch.setenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", "")
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target()

    monkeypatch.setenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", "not-a-valid-url")
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target()


def test_malformed_yaml_config_fails_closed(monkeypatch, tmp_path):
    missing = tmp_path / "missing_voice_routing.yaml"
    with pytest.raises(VoiceRoutingConfigError):
        load_voice_routing_config(missing)

    monkeypatch.setenv(VOICE_ROUTING_CONFIG_PATH_ENV, str(missing))
    with pytest.raises(VoiceRoutingConfigError):
        resolve_voice_cognition_target()

    bad_yaml = _write_yaml(tmp_path / "bad.yaml", "version: 1\nvoice_routing: []\n")
    with pytest.raises(VoiceRoutingConfigError):
        load_voice_routing_config(bad_yaml)

    missing_key = _write_yaml(tmp_path / "missing_key.yaml", "version: 1\nvoice_routing: {}\n")
    with pytest.raises(VoiceRoutingConfigError):
        load_voice_routing_config(missing_key)

    bad_tokens = _write_yaml(
        tmp_path / "bad_tokens.yaml",
        "version: 1\nvoice_routing:\n  cognition_target: architect_critic\n  max_tokens: 0\n",
    )
    with pytest.raises(VoiceRoutingConfigError):
        load_voice_routing_config(bad_tokens)


# ---------------------------------------------------------------------------
# 6. /v1/voice/turn route wiring
# ---------------------------------------------------------------------------


def _build_recording_voice_app(monkeypatch, store: SQLiteSessionStore, *, backend_role: str):
    import src.llm_primitives as lp_mod
    from src.scheduling import contention_gate

    monkeypatch.setenv("ORCHESTRATOR_VOICE_TURN", "1")
    reset_features()

    recorded_init: list[dict[str, Any]] = []
    recorded_calls: list[dict[str, Any]] = []
    recorded_timeouts: list[str] = []

    admit_decision = SimpleNamespace(
        admitted=True,
        decision="admit",
        waited_s=0.0,
        blocking_roles=[],
        reason="cs17_test",
    )
    monkeypatch.setattr(
        contention_gate,
        "get_gate",
        lambda: SimpleNamespace(admit=lambda *_a, **_kw: admit_decision),
    )
    monkeypatch.setattr("src.inference_lock.inference_lock", lambda *_a, **_kw: contextmanager(lambda: (yield))())
    monkeypatch.setattr(
        "src.runtime.cpu_region_lock.cpu_region_lock_for_instance",
        lambda *_a, **_kw: contextmanager(lambda: (yield))(),
    )
    monkeypatch.setattr("src.inference_tap.is_active", lambda: False)
    monkeypatch.setattr("src.chat_completions_roles.chat_completions_roles", lambda: set())

    orig_timeout = voice_route.router  # keep import clean
    _ = orig_timeout
    from src.api.routes import chat_utils

    orig_role_timeout_for = chat_utils.role_timeout_for

    def spying_timeout(role: str) -> int:
        recorded_timeouts.append(role)
        return orig_role_timeout_for(role)

    monkeypatch.setattr(chat_utils, "role_timeout_for", spying_timeout)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_FakeSSEStream(["Routed ", f"via {backend_role}."]))

    server_url = "http://127.0.0.1:18083"
    llama_backend = LlamaServerBackend(ServerConfig(base_url=server_url, timeout=30, num_slots=2))
    llama_backend.client.close()
    llama_backend.client = httpx.Client(
        base_url=server_url,
        transport=httpx.MockTransport(handler),
        timeout=30.0,
    )
    caching = CachingBackend(llama_backend, PrefixRouter(num_slots=2))
    prims = LLMPrimitives(mock_mode=False, config=LLMPrimitivesConfig(output_cap=8192))
    prims.server_urls = {backend_role: server_url}
    prims._backends = {backend_role: caching}

    orig_llm_call = prims.llm_call

    def spying_llm_call(prompt: str, **kwargs):
        recorded_calls.append({"prompt": prompt, **kwargs})
        return orig_llm_call(prompt, **kwargs)

    prims.llm_call = spying_llm_call

    def primitives_factory(**kwargs):
        recorded_init.append(kwargs)
        return prims

    monkeypatch.setattr(lp_mod, "LLMPrimitives", primitives_factory)

    app = FastAPI()
    app.include_router(voice_route.router, prefix="/v1")
    registry_stub = SimpleNamespace(
        get_role=lambda _role: None,
        get_role_defaults=lambda _role: (2048, 0.0, None),
    )
    app.dependency_overrides[dep_app_state] = lambda: SimpleNamespace(
        registry=registry_stub, health_tracker=None, admission=None
    )
    app.dependency_overrides[dep_session_store] = lambda: store
    return TestClient(app), recorded_init, recorded_calls, recorded_timeouts


def test_voice_turn_route_defaults_to_architect_critic_and_forwards_dynamic_url(
    monkeypatch, tmp_path
):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs17_default.db",
        embeddings_path=tmp_path / "cs17_default.npy",
    )
    try:
        store.ensure_session("ses-cs17-default")
        monkeypatch.setenv("ORCHESTRATOR_SERVER_URLS_ARCHITECT_CRITIC", "http://127.0.0.1:19083")
        client, recorded_init, recorded_calls, recorded_timeouts = _build_recording_voice_app(
            monkeypatch, store, backend_role="architect_critic"
        )

        resp = client.post(
            "/v1/voice/turn",
            json={"session_id": "ses-cs17-default", "user_request": "Confirm target."},
        )
        assert resp.status_code == 200
        assert "Routed " in resp.text
        assert "via architect_critic." in resp.text
        assert "event: done\n" in resp.text

        assert recorded_timeouts == ["architect_critic"]
        assert len(recorded_init) == 1
        assert recorded_init[0]["server_urls"]["architect_critic"] == "http://127.0.0.1:19083"
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["role"] == "architect_critic"
        assert recorded_calls[0]["n_tokens"] == 2048
    finally:
        store.close()


def test_voice_turn_route_switches_target_via_config_and_env_without_code_edits(
    monkeypatch, tmp_path
):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs17_switch.db",
        embeddings_path=tmp_path / "cs17_switch.npy",
    )
    try:
        # 1) Switch via config file alone (e.g. 35B-A3B worker_explore)
        cfg_path = _write_yaml(
            tmp_path / "voice_routing.yaml",
            "version: 1\nvoice_routing:\n  cognition_target: worker_explore\n  max_tokens: 1024\n",
        )
        monkeypatch.setenv(VOICE_ROUTING_CONFIG_PATH_ENV, str(cfg_path))
        store.ensure_session("ses-cs17-cfg")
        client, recorded_init, recorded_calls, recorded_timeouts = _build_recording_voice_app(
            monkeypatch, store, backend_role="worker_explore"
        )
        r1 = client.post(
            "/v1/voice/turn",
            json={"session_id": "ses-cs17-cfg", "user_request": "Route via yaml."},
        )
        assert r1.status_code == 200
        assert "via worker_explore." in r1.text
        assert recorded_timeouts == ["worker_explore"]
        assert recorded_calls[0]["role"] == "worker_explore"
        assert recorded_calls[0]["n_tokens"] == 1024
        assert "worker_explore" in recorded_init[0]["server_urls"]

        # 2) Override YAML with ORCHESTRATOR_VOICE_COGNITION_TARGET=frontdoor
        monkeypatch.setenv(VOICE_COGNITION_TARGET_ENV, "frontdoor")
        store.ensure_session("ses-cs17-env")
        client_env, _init_env, calls_env, timeouts_env = _build_recording_voice_app(
            monkeypatch, store, backend_role="frontdoor"
        )
        r2 = client_env.post(
            "/v1/voice/turn",
            json={"session_id": "ses-cs17-env", "user_request": "Route via env."},
        )
        assert r2.status_code == 200
        assert "via frontdoor." in r2.text
        assert timeouts_env == ["frontdoor"]
        assert calls_env[0]["role"] == "frontdoor"
    finally:
        store.close()


def test_voice_turn_route_fails_closed_on_unknown_target_without_writes(monkeypatch, tmp_path):
    store = SQLiteSessionStore(
        db_path=tmp_path / "cs17_failclosed.db",
        embeddings_path=tmp_path / "cs17_failclosed.npy",
    )
    try:
        store.ensure_session("ses-cs17-fail")
        monkeypatch.setenv(VOICE_COGNITION_TARGET_ENV, "unknown_voice_target")
        client, recorded_init, recorded_calls, _ = _build_recording_voice_app(
            monkeypatch, store, backend_role="architect_critic"
        )

        resp = client.post(
            "/v1/voice/turn",
            json={"session_id": "ses-cs17-fail", "user_request": "Should fail closed."},
        )
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "unknown_voice_target" in detail
        assert recorded_init == []
        assert recorded_calls == []
        assert store.get_conversation_turns("ses-cs17-fail") == []
        assert store.leases.get("ses-cs17-fail") is None
    finally:
        store.close()
