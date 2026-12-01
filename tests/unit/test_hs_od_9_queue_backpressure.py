"""Unit tests for HS-OD-9 dynamic queue-state backpressure."""

from __future__ import annotations

import json
from pathlib import Path
import time
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from src.api import app
from src.api.admission import AdmissionController, SlotCapacity, WaitEstimate
from src.api.state import get_state, reset_state
from src.features import Features, get_features, reset_features
from src.scheduling.queue_backpressure import (
    DynamicBackpressureConfig,
    DynamicBackpressureController,
    QueueMetrics,
    get_backpressure_controller,
    hold_in_queue_if_budget_fits,
    set_custom_wait_estimator,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_DYNAMIC_QUEUE_BACKPRESSURE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_DYNAMIC_QUEUE_BACKPRESSURE", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_BACKPRESSURE_RECEIPTS_PATH", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_V1_BACKPRESSURE_HOLD_BUDGET_S", raising=False)
    set_custom_wait_estimator(None)
    get_backpressure_controller().reset()
    reset_features()
    reset_state()
    yield
    set_custom_wait_estimator(None)
    get_backpressure_controller().reset()
    reset_features()
    reset_state()


def _install_v1_primitives(monkeypatch, *, llm_call=None):
    primitives = MagicMock()
    primitives.total_tokens_generated = 5
    primitives.get_request_trace_keys.return_value = {}
    primitives.get_request_usage.return_value = None
    primitives.llm_call = MagicMock(
        side_effect=llm_call if llm_call is not None else (lambda *a, **k: 'FINAL("ok")')
    )
    monkeypatch.setattr("src.llm_primitives.LLMPrimitives", lambda *a, **k: primitives)
    return primitives


def test_hs_od_9_flag_defaults_false():
    assert Features().dynamic_queue_backpressure is False
    assert get_features().dynamic_queue_backpressure is False
    assert get_features(production=True).dynamic_queue_backpressure is False


def test_flag_off_contention_denied_exact_legacy_parity(monkeypatch):
    from src.scheduling.contention_gate import ContentionDenied

    called = False

    def _fail_if_called(*a, **k):
        nonlocal called
        called = True
        raise AssertionError("queue_backpressure must not be called when flag is OFF")

    monkeypatch.setattr(
        "src.scheduling.queue_backpressure.resolve_backpressure_decision",
        _fail_if_called,
    )

    @app.get("/__test_hs_od_9_flag_off_contention")
    def _raise_contention():
        raise ContentionDenied("legacy contention check", role="frontdoor")

    client = TestClient(app)
    resp = client.get("/__test_hs_od_9_flag_off_contention")
    assert called is False
    assert resp.status_code == 503
    assert resp.headers.get("Retry-After") == "5"
    assert "retry-after-ms" not in resp.headers
    body = resp.json()
    assert body["retry_after_s"] == 5
    assert "retry_after_ms" not in body
    assert "retry_after_basis" not in body
    assert "backpressure" not in body
    assert body["failure_provenance"]["schema"] == "epyc.failure_provenance.v1"


def test_flag_off_context_overflow_exact_legacy_parity():
    from src.exceptions import ContextOverflowError

    @app.get("/__test_hs_od_9_flag_off_overflow")
    def _raise_overflow():
        raise ContextOverflowError(
            "pool full",
            kind=ContextOverflowError.POOL_EXHAUSTED,
            role="architect_critic",
        )

    client = TestClient(app)
    resp = client.get("/__test_hs_od_9_flag_off_overflow")
    assert resp.status_code == 503
    assert resp.headers.get("Retry-After") == "10"
    assert "retry-after-ms" not in resp.headers
    body = resp.json()
    assert "retry_after_ms" not in body
    assert "retry_after_basis" not in body


def test_flag_off_v1_admission_denied_exact_legacy_parity(monkeypatch):
    from src.exceptions import AdmissionDenied, AdmissionDeniedText

    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    reset_features()
    state = get_state()
    state.registry = MagicMock()
    denial = AdmissionDenied("[ERROR: admission] Backend queue full for http://localhost:9999")
    _install_v1_primitives(monkeypatch, llm_call=lambda *a, **k: AdmissionDeniedText(denial))

    client = TestClient(app)
    for stream in (False, True):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "orchestrator",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
                "x_disable_repl": True,
            },
        )
        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "5"
        assert resp.headers["retry-after-ms"] == "5000"


def test_admission_controller_dar_lat_1_slot_capacity_and_expected_wait():
    ctrl = AdmissionController({"http://localhost:8070": 2})
    free_est = ctrl.expected_wait_s("http://localhost:8070", role="frontdoor")
    assert free_est.expected_wait_s == 0.0
    assert free_est.basis == "free_slot"

    # Saturate both slots and record EMA service latency
    assert ctrl.try_acquire("http://localhost:8070") is True
    assert ctrl.try_acquire("http://localhost:8070") is True
    ctrl.record_latency("http://localhost:8070", 4.0)

    # Simulate 2 waiting interactive requests under the admission lock
    with ctrl._lock:
        ctrl._waiting["http://localhost:8070"]["interactive"] = 2
        ctrl._waiting["http://localhost:8070"]["background"] = 1

    est_interactive = ctrl.expected_wait_s(
        "http://localhost:8070", priority="interactive", role="frontdoor"
    )
    est_background = ctrl.expected_wait_s(
        "http://localhost:8070", priority="background", role="frontdoor"
    )
    # interactive: (2 + 1) / 2 * 4.0 = 6.0; background: (3 + 1) / 2 * 4.0 = 8.0
    assert est_interactive.expected_wait_s == pytest.approx(6.0)
    assert est_interactive.basis == "dar_lat_1_ledger"
    assert est_background.expected_wait_s == pytest.approx(8.0)

    missing = ctrl.expected_wait_s("http://unknown:9999")
    assert missing.expected_wait_s is None
    assert missing.basis == "absent"


def test_controller_passthrough_bounds_smoothing_and_hysteresis():
    now = 1000.0
    cfg = DynamicBackpressureConfig(
        min_delay_s=0.5,
        max_delay_s=20.0,
        enter_saturation=1.0,
        exit_saturation=0.5,
        enter_delay_s=0.2,
        exit_delay_s=0.1,
        ema_alpha=0.5,
        stale_after_s=10.0,
    )
    ctrl = DynamicBackpressureController(cfg, clock=lambda: now)

    # Below threshold -> zero-delay pass-through
    d0 = ctrl.evaluate(
        QueueMetrics(
            role="frontdoor",
            queued=0,
            running=1,
            limit=4,
            expected_wait_s=0.0,
            observed_at_monotonic=now,
        ),
        channel_key="frontdoor",
        for_bounce=False,
    )
    assert d0.action == "pass_through"
    assert d0.delay_s == 0.0
    assert d0.delay_ms == 0
    assert d0.retry_after_basis == "pass_through"
    assert d0.should_hold is False
    assert d0.should_bounce is False

    # Saturated spike (raw=100.0s) -> clamped to max_delay_s=20.0s, hysteresis active
    d1 = ctrl.evaluate(
        QueueMetrics(
            role="frontdoor",
            queued=4,
            running=4,
            limit=4,
            expected_wait_s=100.0,
            observed_at_monotonic=now,
        ),
        channel_key="frontdoor",
        for_bounce=False,
    )
    assert d1.action == "bounce"
    assert d1.delay_s == 20.0
    assert d1.retry_after_s == 20
    assert d1.retry_after_ms == 20000
    assert d1.retry_after_basis == "estimate"
    assert d1.hysteresis_active is True

    # Lower raw wait (raw=0.0s) but saturation=0.75 is still in hysteresis band (exit=0.5)
    # EMA smoothed = 0.5*0 + 0.5*100 = 50 -> clamped 20; still active
    d2 = ctrl.evaluate(
        QueueMetrics(
            role="frontdoor",
            queued=0,
            running=3,
            limit=4,
            expected_wait_s=0.0,
            observed_at_monotonic=now,
        ),
        channel_key="frontdoor",
        for_bounce=False,
    )
    assert d2.hysteresis_active is True
    assert d2.action == "bounce"

    # Drop below exit_saturation and let EMA decay below exit_delay_s -> clears to pass-through
    ctrl.reset("frontdoor")
    ctrl.evaluate(
        QueueMetrics(
            role="frontdoor",
            queued=1,
            running=4,
            limit=4,
            expected_wait_s=0.4,
            observed_at_monotonic=now,
        ),
        channel_key="frontdoor",
        for_bounce=False,
    )
    # Repeated 0.0s samples with saturation=0.25 <= exit_saturation=0.5 decay EMA <= 0.1
    final = None
    for _ in range(5):
        final = ctrl.evaluate(
            QueueMetrics(
                role="frontdoor",
                queued=0,
                running=1,
                limit=4,
                expected_wait_s=0.0,
                observed_at_monotonic=now,
            ),
            channel_key="frontdoor",
            for_bounce=False,
        )
    assert final is not None
    assert final.action == "pass_through"
    assert final.hysteresis_active is False
    assert final.delay_s == 0.0


def test_controller_min_clamp_and_kv_pressure_derivation():
    now = 500.0
    ctrl = DynamicBackpressureController(
        DynamicBackpressureConfig(min_delay_s=0.5, max_delay_s=15.0, ema_alpha=1.0),
        clock=lambda: now,
    )
    # Small non-zero delay clamps up to min_delay_s=0.5
    d_min = ctrl.evaluate(
        QueueMetrics(
            role="worker",
            queued=1,
            running=1,
            limit=1,
            expected_wait_s=0.12,
            observed_at_monotonic=now,
        ),
        channel_key="worker",
    )
    assert d_min.delay_s == pytest.approx(0.5)
    assert d_min.retry_after_ms == 500
    assert d_min.retry_after_s == 1

    # SlotCapacity without precomputed expected_wait_s derives from queue depth + latency + kv_occupancy
    snap = SlotCapacity(
        role="architect",
        backend_url="http://localhost:8083",
        queued=2,
        waiting_interactive=2,
        waiting_background=0,
        running=1,
        limit=1,
        kv_occupancy=1.0,
        expected_latency_s=3.0,
        observed_at_monotonic=now,
    )
    d_derived = ctrl.evaluate(snap, channel_key="architect")
    # (2 + 1) / 1 * 3.0 * 2.0 (kv_max_mult) = 18.0 -> clamped to 15.0
    assert d_derived.delay_s == pytest.approx(15.0)
    assert d_derived.retry_after_basis == "estimate"


@pytest.mark.parametrize(
    "bad_metrics,expected_reason",
    [
        (None, "absent"),
        (QueueMetrics(queued=1, running=1, limit=1, expected_wait_s=None), "absent"),
        (QueueMetrics(queued=1, running=1, limit=1, expected_wait_s=2.0, stale=True), "stale"),
        (
            QueueMetrics(
                queued=1,
                running=1,
                limit=1,
                expected_wait_s=2.0,
                observed_at_monotonic=800.0,  # age=200s > stale_after_s=15s
            ),
            "stale",
        ),
        (QueueMetrics(queued=1, running=1, limit=1, expected_wait_s=float("nan")), "invalid"),
        (QueueMetrics(queued=1, running=1, limit=1, expected_wait_s=-1.0), "invalid"),
        (QueueMetrics(queued=1, running=1, limit=1, expected_wait_s=True), "invalid"),  # type: ignore[arg-type]
    ],
)
def test_controller_fails_safe_to_constant_on_absent_stale_or_invalid(bad_metrics, expected_reason):
    now = 1000.0
    ctrl = DynamicBackpressureController(clock=lambda: now)
    decision = ctrl.evaluate(bad_metrics, fallback_delay_s=7.0, for_bounce=True)
    assert decision.retry_after_basis == "constant"
    assert decision.delay_s == pytest.approx(7.0)
    assert decision.retry_after_s == 7
    assert decision.retry_after_ms == 7000
    assert decision.fallback_reason == expected_reason
    assert decision.stale is (expected_reason == "stale")


@pytest.mark.anyio
async def test_hold_within_budget_admits_when_queue_clears():
    ctrl = DynamicBackpressureController(DynamicBackpressureConfig(ema_alpha=1.0))
    now = time.monotonic()
    hold_decision = ctrl.evaluate(
        QueueMetrics(
            role="frontdoor",
            queued=1,
            running=1,
            limit=1,
            expected_wait_s=1.2,
            observed_at_monotonic=now,
        ),
        wait_budget_s=5.0,
        for_bounce=False,
    )
    assert hold_decision.action == "hold"
    assert hold_decision.should_hold is True
    assert hold_decision.should_bounce is False

    polls = 0

    def _recheck():
        nonlocal polls
        polls += 1
        if polls >= 2:
            return ctrl.evaluate(
                QueueMetrics(
                    role="frontdoor",
                    queued=0,
                    running=0,
                    limit=1,
                    expected_wait_s=0.0,
                    observed_at_monotonic=time.monotonic(),
                ),
                wait_budget_s=5.0,
                for_bounce=False,
            )
        return hold_decision

    slept: list[float] = []

    async def _fake_sleep(sec: float) -> None:
        slept.append(sec)

    admitted, final_decision, _ = await hold_in_queue_if_budget_fits(
        hold_decision,
        wait_budget_s=5.0,
        recheck=_recheck,
        sleep_fn=_fake_sleep,
        poll_interval_s=0.05,
    )
    assert admitted is True
    assert final_decision.action == "pass_through"
    assert len(slept) >= 2


def test_flag_on_contention_denied_emits_dynamic_headers_and_receipt(monkeypatch, tmp_path: Path):
    from src.scheduling.contention_gate import ContentionDenied

    receipt_file = tmp_path / "backpressure_receipts.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_DYNAMIC_QUEUE_BACKPRESSURE", "1")
    monkeypatch.setenv("ORCHESTRATOR_BACKPRESSURE_RECEIPTS_PATH", str(receipt_file))
    reset_features()

    now = time.monotonic()
    set_custom_wait_estimator(
        lambda role, prio: WaitEstimate(
            expected_wait_s=2.4,
            basis="dar_lat_1",
            source="unit_test_ledger",
            snapshot=SlotCapacity(
                role=role,
                backend_url="http://localhost:8070",
                queued=3,
                waiting_interactive=3,
                waiting_background=0,
                running=2,
                limit=2,
                expected_latency_s=1.2,
                observed_at_monotonic=now,
            ),
        )
    )

    @app.get("/__test_hs_od_9_flag_on_contention")
    def _raise_contention():
        raise ContentionDenied("saturated", role="frontdoor")

    client = TestClient(app)
    resp = client.get("/__test_hs_od_9_flag_on_contention", headers={"x-task-id": "task_od9_1"})
    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "3"  # ceil(2.4)
    assert resp.headers["retry-after-ms"] == "2400"

    body = resp.json()
    assert body["retry_after_s"] == 3
    assert body["retry_after_ms"] == 2400
    assert body["retry_after_basis"] == "estimate"
    assert body["backpressure"]["action"] == "bounce"
    assert body["backpressure"]["queue_depth"] == 3

    # failure_provenance stays strictly closed (epyc.failure_provenance.v1)
    prov = body["failure_provenance"]
    assert prov["schema"] == "epyc.failure_provenance.v1"
    assert "retry_after_ms" not in prov
    assert "retry_after_basis" not in prov

    lines = [json.loads(line) for line in receipt_file.read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["event"] == "VB-V1-BACKPRESSURE"
    assert lines[0]["retry_after_ms"] == 2400
    assert lines[0]["retry_after_basis"] == "estimate"
    assert "retry_after_ms" not in lines[0]["failure_provenance"]


def test_flag_on_v1_predispatch_bounce_when_saturated_and_passthrough_when_idle(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.setenv("ORCHESTRATOR_DYNAMIC_QUEUE_BACKPRESSURE", "1")
    reset_features()
    state = get_state()
    state.registry = MagicMock()
    primitives = _install_v1_primitives(monkeypatch)
    client = TestClient(app)

    # Idle queue -> pass-through with zero extra delay, normal 200 completion
    set_custom_wait_estimator(
        lambda role, prio: WaitEstimate(
            expected_wait_s=0.0,
            basis="free_slot",
            source="unit_test_ledger",
            snapshot=SlotCapacity(
                role=role,
                backend_url="http://localhost:8070",
                queued=0,
                waiting_interactive=0,
                waiting_background=0,
                running=0,
                limit=2,
                observed_at_monotonic=time.monotonic(),
            ),
        )
    )
    ok = client.post(
        "/v1/chat/completions",
        json={
            "model": "orchestrator",
            "messages": [{"role": "user", "content": "hello"}],
            "x_show_routing": True,
        },
    )
    assert ok.status_code == 200
    assert ok.json()["x_orchestrator_metadata"]["backpressure"]["action"] == "pass_through"
    assert primitives.llm_call.call_count == 1

    # Saturated queue exceeding wait budget -> 503 bounce BEFORE calling backend
    get_backpressure_controller().reset()
    set_custom_wait_estimator(
        lambda role, prio: WaitEstimate(
            expected_wait_s=6.5,
            basis="dar_lat_1",
            source="unit_test_ledger",
            snapshot=SlotCapacity(
                role=role,
                backend_url="http://localhost:8070",
                queued=4,
                waiting_interactive=4,
                waiting_background=0,
                running=2,
                limit=2,
                expected_latency_s=2.6,
                observed_at_monotonic=time.monotonic(),
            ),
        )
    )
    bounced = client.post(
        "/v1/chat/completions",
        json={
            "model": "orchestrator",
            "messages": [{"role": "user", "content": "hello"}],
        },
        headers={"x-wait-budget-ms": "1000"},
    )
    assert bounced.status_code == 503
    assert bounced.headers["Retry-After"] == "7"
    assert bounced.headers["retry-after-ms"] == "6500"
    assert bounced.json()["retry_after_basis"] == "estimate"
    assert primitives.llm_call.call_count == 1  # backend not called on bounce
