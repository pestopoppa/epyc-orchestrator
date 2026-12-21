"""Offline coverage for the independent UFH mode and verbosity controls."""

import pytest
from pydantic import ValidationError

from src.api.models.openai import OpenAIChatRequest
from src.api.models.requests import ChatRequest
from src.api.routes.chat import _apply_ufh_controls
from src.api.routes.openai_compat import _ufh_controls
from src.backends.llama_server import LlamaServerBackend
from src.backends.llama_wire import build_chat_payload
from src.model_server import InferenceRequest
from src.registry.registry_loader import RegistryLoader
from src.ufh_controls import (
    UFHControls,
    apply_lora_to_payload,
    apply_verbosity_to_messages,
    apply_verbosity_to_prompt,
    controls_scope,
    normalize_lora_mode,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("ORCHESTRATOR_UFH_DEFAULT_LORA_MODE", "ORCHESTRATOR_UFH_LORA_PORTS",
                "ORCHESTRATOR_UFH_LORA_ADAPTER_ID"):
        monkeypatch.delenv(key, raising=False)


def request_model(model, **kwargs):
    if model is OpenAIChatRequest:
        return model(model="orchestrator", messages=[{"role": "user", "content": "Hello"}], **kwargs)
    return model(prompt="Hello", **kwargs)


@pytest.mark.parametrize("model", [OpenAIChatRequest, ChatRequest])
@pytest.mark.parametrize("value,expected", [("conversational", 0.0), (0.0, 0.0),
                                            ("specialist", 1.0), (1.0, 1.0)])
def test_request_modes(model, value, expected):
    assert request_model(model, x_lora_mode=value).x_lora_mode == expected


@pytest.mark.parametrize("model", [OpenAIChatRequest, ChatRequest])
@pytest.mark.parametrize("value", [0.5, "0.5", True, -1, 2, "invalid"])
def test_request_rejects_bad_modes(model, value):
    with pytest.raises(ValidationError):
        request_model(model, x_lora_mode=value)


@pytest.mark.parametrize("model", [OpenAIChatRequest, ChatRequest])
def test_request_rejects_bad_verbosity(model):
    with pytest.raises(ValidationError):
        request_model(model, x_verbosity="verbose")


@pytest.mark.parametrize("scale", [0.0, 1.0])
@pytest.mark.parametrize("verbosity", ["terse", "balanced", "detailed"])
def test_independent_controls(scale, verbosity):
    chat = request_model(ChatRequest, x_lora_mode=scale, x_verbosity=verbosity)
    v1 = request_model(OpenAIChatRequest, x_lora_mode=scale, x_verbosity=verbosity)
    controls = _ufh_controls(v1)
    assert controls == UFHControls(scale, verbosity)
    with controls_scope(controls):
        assert apply_lora_to_payload({}, "http://localhost:8070") == {
            "lora": [{"id": 0, "scale": scale}]
        }
        assert verbosity.upper() in apply_verbosity_to_prompt("Hello", verbosity)
        messages = apply_verbosity_to_messages([{"role": "user", "content": "Hello"}], verbosity)
        assert messages[0]["role"] == "system"
        assert verbosity.upper() in messages[0]["content"]
        assert verbosity.upper() in _apply_ufh_controls(chat).prompt


def test_omitted_and_non_lora_backend_unchanged():
    assert _ufh_controls(request_model(OpenAIChatRequest)) is None
    chat = request_model(ChatRequest)
    assert _apply_ufh_controls(chat) is chat
    assert apply_verbosity_to_prompt("Hello", None) == "Hello"
    messages = [{"role": "user", "content": "Hello"}]
    assert apply_verbosity_to_messages(messages, None) is messages
    assert apply_lora_to_payload({}, "http://localhost:8070") == {}
    with controls_scope(UFHControls.from_values("specialist")):
        assert apply_lora_to_payload({}, "http://localhost:8080") == {}


def test_configured_default_and_override(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UFH_DEFAULT_LORA_MODE", "specialist")
    monkeypatch.setenv("ORCHESTRATOR_UFH_LORA_PORTS", "9000")
    monkeypatch.setenv("ORCHESTRATOR_UFH_LORA_ADAPTER_ID", "2")
    assert apply_lora_to_payload({}, "http://localhost:9000") == {
        "lora": [{"id": 2, "scale": 1.0}]
    }
    with controls_scope(UFHControls.from_values(0)):
        assert apply_lora_to_payload({}, "http://localhost:9000")["lora"][0]["scale"] == 0
        original = {"lora": [{"id": 3, "scale": 1.0}]}
        assert apply_lora_to_payload(original, "http://localhost:9000") == original


@pytest.mark.parametrize("scale", [0.0, 1.0])
@pytest.mark.parametrize("stream", [False, True])
def test_both_llama_payload_builders(scale, stream):
    backend = LlamaServerBackend(base_url="http://localhost:8070")
    cfg = RegistryLoader(validate_paths=False).get_role("architect_general")
    req = InferenceRequest(role="architect_general", prompt="Hello", n_tokens=128)
    with controls_scope(UFHControls.from_values(scale)):
        native = backend._build_payload(cfg, req)
        chat, _, _ = build_chat_payload(
            cfg, req, base_url=backend.config.base_url, stream=stream,
            apply_sampling=backend._apply_deterministic_sampling,
            apply_schema=backend._apply_schema_constraint,
            chat_payload_fn=lambda _: None, cache_prompt_fn=lambda _: True,
            apply_pinned_slot_fn=lambda *_: None, chat_template_kwargs_fn=lambda *_: None,
        )
    assert native["lora"] == chat["lora"] == [{"id": 0, "scale": scale}]


def test_normalize_rejects_nonfinite():
    with pytest.raises(ValueError):
        normalize_lora_mode(float("nan"))
