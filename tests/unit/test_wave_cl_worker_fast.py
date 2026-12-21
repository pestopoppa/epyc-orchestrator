"""Wave CL: fail-open worker_fast (:8102) routing."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.api.routes import worker_fast_routing as wfr


class _F:
    def __init__(self, on: bool) -> None:
        self.worker_fast_routing = on


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    wfr.reset_worker_fast_health_cache()
    yield
    wfr.reset_worker_fast_health_cache()


def _set(monkeypatch, on: bool, healthy: bool):
    monkeypatch.setattr("src.features.features", lambda: _F(on))
    monkeypatch.setattr(wfr, "is_worker_fast_healthy", lambda *a, **k: healthy)


def test_default_off_preserves_fallback(monkeypatch):
    from src.features import Features

    assert Features().worker_fast_routing is False
    _set(monkeypatch, False, True)
    assert wfr.resolve_fast_worker_role() == "worker_summarize"


def test_on_and_healthy_selects_fast(monkeypatch):
    _set(monkeypatch, True, True)
    assert wfr.resolve_fast_worker_role() == "worker_fast"


def test_on_unhealthy_fails_open(monkeypatch):
    _set(monkeypatch, True, False)
    assert wfr.resolve_fast_worker_role() == "worker_summarize"


def test_health_probe_ttl_cache(monkeypatch):
    calls = []

    class R:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(url, timeout):
        calls.append(url)
        return R()

    monkeypatch.setattr(wfr.urllib.request, "urlopen", fake)
    assert wfr.is_worker_fast_healthy("http://x:1") is True
    assert wfr.is_worker_fast_healthy("http://x:1") is True
    assert len(calls) == 1
    wfr.reset_worker_fast_health_cache()
    monkeypatch.setattr(wfr.urllib.request, "urlopen", MagicMock(side_effect=OSError))
    assert wfr.is_worker_fast_healthy("http://x:1") is False


def test_error_response_falls_back(monkeypatch):
    _set(monkeypatch, True, True)
    prim = MagicMock()
    prim.llm_call.side_effect = lambda p, role, **k: "[ERROR: boom]" if role == "worker_fast" else "ok"
    assert wfr.llm_call_with_fast_worker_fallback(prim, "p", n_tokens=5) == "ok"
    assert [c.kwargs["role"] for c in prim.llm_call.call_args_list] == ["worker_fast", "worker_summarize"]


def test_exception_falls_back(monkeypatch):
    _set(monkeypatch, True, True)
    prim = MagicMock()

    def f(p, role, **k):
        if role == "worker_fast":
            raise RuntimeError("down")
        return "ok"

    prim.llm_call.side_effect = f
    assert wfr.llm_call_with_fast_worker_fallback(prim, "p") == "ok"


def test_delegation_reports_uses_fast(monkeypatch):
    from src.api.routes import chat_delegation_reports as r

    _set(monkeypatch, True, True)
    prim = MagicMock()
    prim.llm_call.return_value = "- short"
    out = r._maybe_summarize_specialist_report("x" * 20000, "q", prim, force=True)
    assert prim.llm_call.call_args.kwargs["role"] == "worker_fast"
    assert prim.llm_call.call_args.kwargs["skip_suffix"] is True
    assert "short" in out


def test_summarization_role(monkeypatch):
    from src.api.routes import chat_summarization as cs

    _set(monkeypatch, True, True)
    assert cs._summarization_worker_role() == "worker_fast"
    _set(monkeypatch, False, True)
    assert cs._summarization_worker_role() != "worker_fast"


def test_session_log_role(monkeypatch):
    from src.graph import session_log as sl

    _set(monkeypatch, True, True)
    assert sl._session_summary_worker_role() == "worker_fast"
    _set(monkeypatch, False, True)
    assert sl._session_summary_worker_role() != "worker_fast"


def test_hot_swap_classification():
    from scripts.autopilot.config_applicator import classify_params

    res = classify_params({"worker_fast_routing": True, "tool_output_compression": True})
    assert set(res["hot_swap"]) == {"worker_fast_routing", "tool_output_compression"}


def test_worker_fast_command(monkeypatch):
    from scripts.server import orchestrator_stack as os_

    monkeypatch.delenv("ORCHESTRATOR_WORKER_FAST_DEVICE", raising=False)
    cmd = os_._build_worker_fast_command(8102, "/mnt/raid0/llm/models/LFM2.5-1.2B-Instruct-Q8_0.gguf")
    assert "LFM2.5-1.2B-Instruct-Q8_0.gguf" in cmd[2]
    for tok in ("-ngl", "99", "--no-mmap", "-np", "16", "131072", "-ctk", "q8_0", "-ctv", "q8_0"):
        assert tok in cmd
    assert "--device" not in cmd
    monkeypatch.setenv("ORCHESTRATOR_WORKER_FAST_DEVICE", "CUDA0")
    cmd = os_._build_worker_fast_command(8102, "m")
    assert cmd[cmd.index("--device") + 1] == "CUDA0"
