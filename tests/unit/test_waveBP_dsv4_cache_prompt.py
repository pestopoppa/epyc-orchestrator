"""Wave BP: per-role ``cache_prompt: false`` fail-closed override (DS41F KV-restore corruption)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src.backends.llama_server import _cache_prompt
from src.model_server import InferenceRequest
from tests.support import thinking_lane_helpers as _tlh
from tests.support.thinking_lane_helpers import (
    REGISTRY_CTK,
    _backend,
    _chat_response,
    _FakeStream,
    _sse,
)

_clean_features = _tlh._clean_features
role_config = _tlh.role_config


def _req(v):
    return SimpleNamespace(cache_prompt=v)


def test_one_arg_and_missing_attr():
    assert _cache_prompt(_req(None)) is True
    assert _cache_prompt(_req(False)) is False
    assert _cache_prompt(SimpleNamespace()) is True


@pytest.mark.parametrize("rv", [None, True, False])
def test_role_false_overrides(rv):
    assert _cache_prompt(_req(rv), SimpleNamespace(cache_prompt=False)) is False


@pytest.mark.parametrize("rv,exp", [(None, True), (True, True), (False, False)])
def test_role_none_honors_request(rv, exp):
    assert _cache_prompt(_req(rv), SimpleNamespace(cache_prompt=None)) is exp


@pytest.mark.parametrize("rc_val,expected", [(False, False), (None, True)])
def test_all_payload_paths(role_config, rc_val, expected):
    role_config.cache_prompt = rc_val
    req = InferenceRequest(role="architect_general", prompt="q", n_tokens=8)
    patch_ctk = patch("src.registry.registry_loader.chat_template_kwargs_for_role",
                      return_value=REGISTRY_CTK)

    # completion path
    assert _backend(False)._build_payload(role_config, req)["cache_prompt"] is expected

    # chat non-stream
    backend, cap = _backend(True), {}

    def _post(path, json=None, timeout=None):
        cap["p"] = json
        return _chat_response("OK", None)

    with patch.object(backend.client, "post", side_effect=_post), patch_ctk:
        backend.infer(role_config, req)
    assert cap["p"]["cache_prompt"] is expected

    # chat stream
    backend, cap2 = _backend(True), {}
    lines = [_sse({"role": "assistant", "content": "ok"}, "stop"), "data: [DONE]"]

    def _stream(method, path, json=None, timeout=None):
        cap2["p"] = json
        return _FakeStream(lines)

    with patch.object(backend.client, "stream", side_effect=_stream), patch_ctk:
        backend.infer_stream_text(role_config, req, on_chunk=lambda c: None)
    assert cap2["p"]["cache_prompt"] is expected


def test_real_registry():
    from src.registry.registry_loader import RegistryLoader

    ld = RegistryLoader(validate_paths=False)
    assert ld.get_role("architect_general").cache_prompt is False
    assert ld.get_role("frontdoor").cache_prompt is None
    sm: dict[str, Any] = ld._raw["server_mode"]["architect_general"]
    assert sm["cache_ram"] == 0 and sm["ctx_checkpoints"] == 0
