"""Wave BN-1: honest admission errors + bounded model-fallback deadline grace."""

import contextvars
import time
from types import SimpleNamespace

import pytest

from src.exceptions import AdmissionDenied, InferenceFailed
from src.llm_primitives import inference as inf
from src.llm_primitives.inference import InferenceMixin


class _Lease:
    def __init__(self, ok):
        self.ok = ok

    def acquire_http(self, *a, **k):
        return self.ok


def _acquire(deadline_s, cancel_check, ok=False):
    return InferenceMixin._acquire_admissions(
        SimpleNamespace(server_urls={}),
        _Lease(ok),
        role="r",
        prompt="p",
        n_tokens=1,
        request=None,
        backend_url="http://x:1",
        admission=object(),
        request_priority=None,
        deadline_s=deadline_s,
        cancel_check=cancel_check,
    )


def test_expired_deadline_message():
    with pytest.raises(AdmissionDenied, match="Deadline expired before acquiring"):
        _acquire(time.perf_counter() - 1, None)


def test_live_deadline_queue_full():
    with pytest.raises(AdmissionDenied, match="Backend queue full"):
        _acquire(time.perf_counter() + 100, lambda: False)


def test_cancelled_message():
    with pytest.raises(AdmissionDenied, match="Request cancelled before acquiring"):
        _acquire(time.perf_counter() + 100, lambda: True)


class _Host(InferenceMixin):
    def __init__(self, behaviors, deadline=None, cancel=None):
        self.behaviors = dict(behaviors)
        self.seen = []
        self._request_deadline_s_ctx = contextvars.ContextVar("d", default=None)
        self._request_deadline_s = deadline
        self._cancel = cancel
        self.health_tracker = None
        self._content_cache = None

    def get_request_deadline_s(self):
        v = self._request_deadline_s_ctx.get()
        return v if v is not None else self._request_deadline_s

    def get_request_cancel_check(self):
        return self._cancel

    def _preflight_prefix_len_route(self, prompt, role, n_tokens):
        return role

    def _real_call_single(self, prompt, role, *a, **k):
        self.seen.append((role, self.get_request_deadline_s()))
        b = self.behaviors[role]
        if isinstance(b, Exception):
            raise b
        return b


@pytest.fixture(autouse=True)
def _fb(monkeypatch):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(
        model_fallback=True, content_cache=False))
    monkeypatch.setattr("src.roles.get_fallback_roles", lambda r: ["fb1", "fb2"])
    monkeypatch.delenv("ORCHESTRATOR_MODEL_FALLBACK_GRACE_S", raising=False)


def _run(host):
    return host._real_call_impl("p", "primary")


def test_grace_extends_and_restores_on_success():
    exp = time.perf_counter() - 5
    h = _Host({"primary": InferenceFailed("boom"), "fb1": "ok"}, deadline=exp)
    assert _run(h) == "ok"
    assert h.seen[1][1] > time.perf_counter() + 30
    assert h.get_request_deadline_s() == exp


def test_grace_restored_on_failure_and_reraises_primary():
    exp = time.perf_counter() - 5
    primary = InferenceFailed("boom")
    h = _Host({"primary": primary, "fb1": InferenceFailed("x"),
               "fb2": AdmissionDenied("y")}, deadline=exp)
    with pytest.raises(InferenceFailed) as ei:
        _run(h)
    assert ei.value is primary
    assert h.get_request_deadline_s() == exp


def test_no_fallback_when_cancelled():
    h = _Host({"primary": InferenceFailed("boom"), "fb1": "ok"}, cancel=lambda: True)
    with pytest.raises(InferenceFailed):
        _run(h)
    assert [s[0] for s in h.seen] == ["primary"]


def test_error_string_continues_to_next_then_reraises():
    h = _Host({"primary": InferenceFailed("boom"), "fb1": "[ERROR: nope]", "fb2": "good"})
    assert _run(h) == "good"
    h2 = _Host({"primary": InferenceFailed("boom"), "fb1": "[ERROR: a]", "fb2": "[ERROR: b]"})
    with pytest.raises(InferenceFailed, match="boom"):
        _run(h2)


def test_grace_zero_disables_extension(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MODEL_FALLBACK_GRACE_S", "0")
    exp = time.perf_counter() - 5
    h = _Host({"primary": InferenceFailed("boom"), "fb1": "ok"}, deadline=exp)
    _run(h)
    assert h.seen[1][1] == exp


@pytest.mark.parametrize("v,exp", [("abc", 45.0), ("999", 120.0), ("-3", 0.0), ("nan", 45.0)])
def test_grace_parse(monkeypatch, v, exp):
    monkeypatch.setenv("ORCHESTRATOR_MODEL_FALLBACK_GRACE_S", v)
    assert inf._model_fallback_grace_s() == exp
