"""Idle KV flushing is isolated from live model servers."""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

import actions
from src.runtime import inference_lock


@pytest.fixture(autouse=True)
def mock_http(monkeypatch):
    monkeypatch.setattr(inference_lock, "_SLOT_ERASE_CAPABILITY", {})
    get = Mock(side_effect=AssertionError("unexpected HTTP GET"))
    post = Mock(side_effect=AssertionError("unexpected HTTP POST"))
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    return get, post


def response(status, data=None):
    return SimpleNamespace(status_code=status, json=lambda: data)


def test_idle_only_and_cached_fallback(mock_http):
    get, post = mock_http
    get.side_effect = [
        response(
            200,
            [
                {"id": 0, "is_processing": False},
                {"id": 1, "is_processing": True},
                {"id": 2, "is_processing": False},
            ],
        ),
        response(200),
        response(200),
    ]
    post.side_effect = None
    post.return_value = response(405)
    assert inference_lock.flush_idle_slots([1234, 1234]) == {1234: 2}
    assert inference_lock._SLOT_ERASE_CAPABILITY[1234] == "GET_QUERY"
    post.assert_called_once_with("http://127.0.0.1:1234/slots/0?action=erase", timeout=2.0)
    assert get.call_args_list[-1].args[0].endswith("/slots/2?action=erase")
    assert all("/slots/1?" not in call.args[0] for call in get.call_args_list)


def test_unsupported_is_cached(mock_http):
    get, post = mock_http
    get.side_effect = [response(200, [{"id": 0}]), response(405)]
    post.side_effect = [response(404), response(501)]
    assert inference_lock.flush_idle_slots([1234]) == {1234: 0}
    assert inference_lock._SLOT_ERASE_CAPABILITY[1234] is False
    assert inference_lock.flush_idle_slots([1234]) == {1234: 0}
    assert get.call_count == 2
    assert post.call_count == 2


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("offline"), httpx.TimeoutException("timeout")]
)
def test_fail_open(mock_http, error):
    mock_http[0].side_effect = error
    assert inference_lock.flush_idle_slots([1234]) == {1234: 0}


@pytest.mark.parametrize(
    "tier,enabled,expected", [(1, "1", 1), (2, "1", 1), (0, "1", 0), (1, "0", 0)]
)
def test_deep_eval_flush_guard(monkeypatch, tier, enabled, expected):
    monkeypatch.setenv("AUTOPILOT_FLUSH_KV_BEFORE_TRIAL", enabled)
    flush = Mock()
    monkeypatch.setattr(actions, "_flush_eval_kv_slots", flush)
    tower = SimpleNamespace(evaluate=Mock(return_value="result"))
    ctx = SimpleNamespace(state={}, tower=tower)
    assert actions._action_deep_eval({"tier": tier}, ctx) == ("result", "seeder")
    assert flush.call_count == expected
    tower.evaluate.assert_called_once_with(tier=tier)
