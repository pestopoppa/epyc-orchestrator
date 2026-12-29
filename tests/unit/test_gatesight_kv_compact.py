import json

import httpx
import pytest

from src.backends.gatesight_compact import compact_before_request, maybe_compact_slot

BASE_URL = "http://localhost:8083"


@pytest.fixture(autouse=True)
def clean_gatesight_env(monkeypatch):
    for suffix in ("KV_COMPACT", "COMPACT_MIN_TOKENS", "COMPACT_KEEP_RATIO", "ALLOWED_PORTS"):
        monkeypatch.delenv(f"ORCHESTRATOR_GATESIGHT_{suffix}", raising=False)


def test_compacts_at_threshold(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_GATESIGHT_KV_COMPACT", "1")

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == f"{BASE_URL}/slots/2?action=compact"
        assert json.loads(request.content) == {"selector": "gatesight", "keep_ratio": 0.5}
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert maybe_compact_slot(BASE_URL, 2, 32768, client=client)["status"] == "compacted"


@pytest.mark.parametrize(
    ("port", "tokens", "settings", "reason"),
    [
        (8083, 32768, {}, "disabled_or_disallowed"),
        (8070, 32768, {}, "disabled_or_disallowed"),
        (8083, 32767, {"KV_COMPACT": "1"}, "below_threshold"),
        (8070, 32768, {"KV_COMPACT": "1", "ALLOWED_PORTS": "8070,8083"}, "disabled_or_disallowed"),
        (8074, 32768, {"KV_COMPACT": "1", "ALLOWED_PORTS": "8074"}, "disabled_or_disallowed"),
        (8083, 32768, {"KV_COMPACT": "1", "ALLOWED_PORTS": "8070"}, "disabled_or_disallowed"),
        (8083, 32768, {"KV_COMPACT": "0"}, "disabled_or_disallowed"),
        (8083, 32768, {"KV_COMPACT": "1", "COMPACT_MIN_TOKENS": "40000"}, "below_threshold"),
    ],
)
def test_skips_compaction(port, tokens, settings, reason, monkeypatch):
    for key, value in settings.items():
        monkeypatch.setenv(f"ORCHESTRATOR_GATESIGHT_{key}", value)

    def unexpected(request):
        pytest.fail(f"unexpected HTTP request: {request.url}")

    url = f"http://localhost:{port}"
    with httpx.Client(base_url=url, transport=httpx.MockTransport(unexpected)) as client:
        result = maybe_compact_slot(url, 0, tokens, client=client)
        if reason == "disabled_or_disallowed":
            compact_before_request(url, 0, client)
    assert result == {"status": "skipped", "reason": reason}


@pytest.mark.parametrize("status_code", [400, 500, None])
def test_fails_open(status_code, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_GATESIGHT_KV_COMPACT", "1")

    def handle(request):
        if status_code is None:
            raise httpx.ReadTimeout("test timeout", request=request)
        return httpx.Response(status_code)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = maybe_compact_slot(BASE_URL, 0, 32768, client=client)
    assert result["status"] == "error"
    assert result.get("status_code") == status_code


@pytest.mark.parametrize("busy", [False, True])
def test_pre_request_uses_idle_slot_and_context_threshold(busy, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_GATESIGHT_KV_COMPACT", "1")
    monkeypatch.setenv("ORCHESTRATOR_GATESIGHT_COMPACT_KEEP_RATIO", "0.6")
    methods = []

    def handle(request):
        methods.append(request.method)
        if request.method == "GET":
            assert request.url.path == "/slots"
            return httpx.Response(
                200,
                json=[{"id": 0, "is_processing": busy, "n_prompt_tokens": 12288, "n_ctx": 16384}],
            )
        assert json.loads(request.content)["keep_ratio"] == 0.6
        return httpx.Response(200)

    with httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handle)) as client:
        compact_before_request(BASE_URL, None, client)
    assert methods == (["GET"] if busy else ["GET", "POST"])


@pytest.mark.parametrize("port", [8083, 8070, 8074])
def test_backend_preflight_only_on_specialist(port, monkeypatch):
    from src.backends.llama_server import LlamaServerBackend
    from src.model_server import InferenceRequest
    from src.registry_loader import (
        AccelerationConfig,
        MemoryConfig,
        ModelConfig,
        PerformanceMetrics,
        RoleConfig,
    )

    monkeypatch.setenv("ORCHESTRATOR_GATESIGHT_KV_COMPACT", "1")
    role = RoleConfig(
        name="test_role",
        tier="C",
        description="Test role",
        model=ModelConfig(name="test", path="test.gguf", quant="Q8_0", size_gb=1.0),
        acceleration=AccelerationConfig(type="baseline", temperature=0.0),
        performance=PerformanceMetrics(baseline_tps=10.0),
        memory=MemoryConfig(residency="hot"),
    )
    paths = []

    def handle(request):
        paths.append(request.url.path)
        if request.url.path == "/slots":
            return httpx.Response(
                200, json=[{"id": 0, "is_processing": False, "n_prompt_tokens": 32768}]
            )
        if request.url.path == "/slots/0":
            return httpx.Response(500)
        return httpx.Response(200, json={"content": "ok", "tokens_predicted": 1})

    url = f"http://localhost:{port}"
    backend = LlamaServerBackend(base_url=url)
    backend.client.close()
    with httpx.Client(base_url=url, transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(backend, "client", client)
        result = backend.infer(role, InferenceRequest(role=role.name, prompt="Hello"))
    assert result.success and result.output == "ok"
    assert paths == (["/slots", "/slots/0", "/completion"] if port == 8083 else ["/completion"])
