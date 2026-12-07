"""Pin the proposed Option A deadline against measured prefill data."""

import json
from types import SimpleNamespace

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision
from src.backends import serving_params
from src.backends.context_limits import estimate_tokens_conservative
from src.features import Features

ROLE = "coder_escalation"
URL = "http://127.0.0.1:8083"
WINDOW = 262_144
SLA = 120


@pytest.fixture
def measured_resolver(monkeypatch):
    records = [
        json.dumps(
            {
                "record_id": str(i),
                "server": {"base_url": URL, "port": 8083},
                "timings": {"prompt_n": 100_000, "prompt_ms": 250_000, "cache_n": 0},
            }
        )
        for i in range(3)
    ]
    contexts = SimpleNamespace(
        limit_for_url=lambda url: SimpleNamespace(per_request_n_ctx=WINDOW, source="test")
    )
    resolver = serving_params.ServingParamsResolver(
        context_resolver=contexts, record_lines=lambda: records, launch_id=lambda port: None
    )
    monkeypatch.setattr(serving_params, "get_serving_params_resolver", lambda: resolver)
    monkeypatch.setattr(routing_decision, "role_timeout_for", lambda role: SLA)
    from src import config

    monkeypatch.setattr(
        config,
        "get_config",
        lambda: SimpleNamespace(server_urls=SimpleNamespace(as_dict=lambda: {ROLE: URL})),
    )
    return resolver


def request_for(tokens):
    return ChatRequest(prompt="x" * (tokens * 3))


def test_flag_default_off_preserves_decode_sla(monkeypatch, measured_resolver):
    assert Features().derived_prefill_timeout is False
    monkeypatch.setattr(routing_decision, "features", lambda: Features())
    assert routing_decision.resolve_timeout(request_for(WINDOW), [ROLE]) == SLA


def test_flag_on_adds_full_context_prefill(monkeypatch, measured_resolver):
    monkeypatch.setattr(
        routing_decision, "features", lambda: Features(derived_prefill_timeout=True)
    )
    request = request_for(WINDOW)
    allowance = measured_resolver.prefill_allowance(
        URL, estimate_tokens_conservative(request.prompt)
    )
    assert allowance["allowance_s"] > 0
    assert routing_decision.resolve_timeout(request, [ROLE]) == SLA + allowance["allowance_s"]


def test_flag_on_scales_and_caps_at_context_window(monkeypatch, measured_resolver):
    monkeypatch.setattr(
        routing_decision, "features", lambda: Features(derived_prefill_timeout=True)
    )
    sizes = [1_000, 32_768, 131_072, WINDOW, WINDOW * 2]
    timeouts = [routing_decision.resolve_timeout(request_for(size), [ROLE]) for size in sizes]
    assert timeouts[0] == SLA
    assert timeouts[0] < timeouts[1] < timeouts[2] < timeouts[3]
    assert timeouts[4] == timeouts[3]
    assert timeouts[4] <= SLA + serving_params.MAX_ALLOWANCE_S
