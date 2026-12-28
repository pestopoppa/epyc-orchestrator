from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.scheduling.kv_pool_admission import (
    KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV,
    SharedKVPoolAdmission,
)


@pytest.mark.parametrize(
    ("setting", "port", "disabled"),
    [(None, 8070, True), (None, 8083, True), ("", 8070, False),
     ("none", 8070, False), ("none", 8083, False), ("8070", 8083, False),
     ("*", 8083, True), ("8070,8083", 8070, True),
     ("8070,8083", 8083, True)],
)
def test_history_port_gate(monkeypatch, setting, port, disabled):
    monkeypatch.delenv(KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_CACHE_CREDIT_MARGIN_TOKENS", "0")
    if setting is not None:
        monkeypatch.setenv(KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV, setting)
    match = SimpleNamespace(matched_chars=9000, tokens_per_char=lambda: 1 / 3,
                            age_s=1, tokens_since=0)
    history = SimpleNamespace(lookup=Mock(return_value=(match, None)))
    pool = SharedKVPoolAdmission(history=history, cross_process=False)
    estimate, info = pool._credit(f"http://localhost:{port}", 4000, None,
                                  {"chars": 12000}, None)
    if disabled:
        assert estimate == 4000
        assert info["cache_credit_source"] is None
        assert info["cache_credit_unavailable"]["fp_history"] == "disabled_port"
        history.lookup.assert_not_called()
    else:
        assert estimate == 1000
        assert info["cache_credit_source"] == "fp_history"
        history.lookup.assert_called_once()


def test_disabled_history_keeps_slots_credit(monkeypatch):
    monkeypatch.delenv(KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_CACHE_CREDIT_MARGIN_TOKENS", "0")
    pool = SharedKVPoolAdmission(cross_process=False)
    estimate, info = pool._credit("http://localhost:8070", 4000, "x" * 12000,
                                  None, (None, None, None, 9000, None))
    assert estimate == 1000
    assert info["cache_credit_source"] == "slots_text"
    assert info["cache_credit_unavailable"]["fp_history"] == "disabled_port"


def test_default_grants_zero_fp_history_credit_but_records_telemetry(monkeypatch):
    monkeypatch.delenv(KV_FP_HISTORY_CREDIT_DISABLED_PORTS_ENV, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_KV_POOL_CACHE_CREDIT_MARGIN_TOKENS", "0")
    history = SimpleNamespace(lookup=Mock())
    pool = SharedKVPoolAdmission(history=history, cross_process=False)
    for port in (8070, 8083):
        estimate, info = pool._credit(f"http://localhost:{port}", 4000, None,
                                      {"chars": 12000}, None)
        assert estimate == 4000
        assert info["cache_credited_tokens"] == 0
        assert info["prefill_tokens_est"] == 4000
        assert info["cache_credit_unavailable"]["fp_history"] == "disabled_port"
    history.lookup.assert_not_called()
