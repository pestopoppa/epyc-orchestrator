"""Offline AP-72 latency capture and gate parity."""

from __future__ import annotations

import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

AUTOPILOT_DIR = str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot")
if AUTOPILOT_DIR not in sys.path:
    sys.path.insert(0, AUTOPILOT_DIR)

import eval_tower as et  # noqa: E402
from scripts.autopilot import host_health, safety_gate as sg  # noqa: E402

TTFT_LOW = "ttft_below_physical_floor"
TPOT_LOW = "tpot_below_physical_floor"
SPEED_HIGH = "speed_above_physical_bound"


@pytest.fixture(autouse=True)
def offline_configuration(monkeypatch):
    for name in (
        sg.SPEED_PHYSICAL_BOUND_FLAG_ENV,
        sg.SPEED_PHYSICAL_CEILING_ENV,
        sg.TTFT_PHYSICAL_FLOOR_ENV,
        sg.TPOT_PHYSICAL_FLOOR_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(
        host_health.HostHealthState,
        "snapshot",
        staticmethod(lambda: SimpleNamespace(is_throttled=lambda: (False, []))),
    )


def _question(**kwargs):
    return et.QuestionResult(
        question_id="q", suite="math", prompt="1+1?", expected="2", correct=True, **kwargs
    )


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([(10, 20, 10), (30, 180, 30)], (20, 4)),
        ([(None, 48, 4), (30, None, 2), (60, 900, 0), (0, 0, 3)], (45, 12)),
        ([(None, 48, 4)], (None, 12)),
        ([(30, None, 4)], (30, None)),
        ([(None, None, 10), (float("nan"), -1, 10), (True, float("inf"), 10)], (None, None)),
        ([], (None, None)),
    ],
)
def test_aggregate_uses_independent_medians(samples, expected):
    rows = [
        _question(ttft_ms=ttft, decode_ms=decode, tokens_generated=tokens, elapsed_s=5)
        for ttft, decode, tokens in samples
    ]
    if rows:
        rows.append(_question(ttft_ms=9000, decode_ms=9000, tokens_generated=1, error="timeout"))
        rows.append(
            _question(
                ttft_ms=9000,
                decode_ms=9000,
                tokens_generated=1,
                disposition=et.DISPOSITION_INFRA_FAILED,
            )
        )
    result = et.EvalTower()._aggregate(rows, tier=1)
    assert (result.ttft_ms, result.tpot_ms) == expected
    assert (asdict(result)["ttft_ms"], asdict(result)["tpot_ms"]) == expected


@pytest.mark.parametrize("ttft", [None, 30.0])
def test_response_timing_flows_through_scoring_and_aggregation(ttft):
    tower = et.EvalTower()
    response = {
        "answer": "2",
        "tokens_generated": 20,
        "generation_ms": 240,
        "prompt_eval_ms": 700,
    }
    if ttft is not None:
        response["ttft_ms"] = ttft
    outcome = et._GenOutcome(
        gen_ended_at_s=10,
        resp=response,
        answer="2",
        tokens=20,
        elapsed=4,
        expected="2",
        suite="math",
    )
    question = {"prompt": "1+1?", "expected": "2", "suite": "math"}
    row = tower._score_generation(question, outcome, client=None)
    assert (row.ttft_ms, row.decode_ms) == (ttft, 240)
    result = tower._aggregate([row], tier=1)
    assert (result.ttft_ms, result.tpot_ms) == (ttft, 12)
    assert result.question_results[0].get("ttft_ms") == ttft
    assert result.question_results[0]["decode_ms"] == 240


def _trial(**kwargs):
    return sg.EvalResult(tier=1, quality=2, cost=0.5, **kwargs)


def _verdict(result):
    gate = sg.SafetyGate(
        baseline_state={"baselines_by_tier": {"1": 2}, "frontdoor_speed": 10},
        use_sequential=False,
    )
    pure = sg.verdict_from_evidence(result, sg.gate_evidence_from(gate, result))
    checked = gate.check(result)
    assert checked == pure
    return checked


@pytest.mark.parametrize(
    ("speed", "ttft", "tpot", "expected"),
    [
        (100, 40, 4, set()),
        (101, 40, 4, {SPEED_HIGH}),
        (100, 39.9, 4, {TTFT_LOW}),
        (100, 40, 3.9, {TPOT_LOW}),
        (101, 0, -1, {SPEED_HIGH, TTFT_LOW, TPOT_LOW}),
        (100, None, None, set()),
    ],
)
@pytest.mark.parametrize("reliability", [1.0, 0.1])
def test_physicality_parity_and_fail_closed(monkeypatch, speed, ttft, tpot, expected, reliability):
    monkeypatch.setenv(sg.SPEED_PHYSICAL_BOUND_FLAG_ENV, "1")
    monkeypatch.setenv(sg.SPEED_PHYSICAL_CEILING_ENV, "100")
    monkeypatch.setenv(sg.TTFT_PHYSICAL_FLOOR_ENV, "40")
    monkeypatch.setenv(sg.TPOT_PHYSICAL_FLOOR_ENV, "4")
    verdict = _verdict(_trial(speed=speed, ttft_ms=ttft, tpot_ms=tpot, reliability=reliability))
    assert set(verdict.categories) & {SPEED_HIGH, TTFT_LOW, TPOT_LOW} == expected
    assert verdict.reliability_blocked == (reliability == 0.1)
    assert verdict.passed == (not expected and reliability == 1.0)


@pytest.mark.parametrize("flag", [None, "0"])
def test_disabled_latency_floors_leave_verdict_identical(monkeypatch, flag):
    if flag is not None:
        monkeypatch.setenv(sg.SPEED_PHYSICAL_BOUND_FLAG_ENV, flag)
        monkeypatch.setenv(sg.TTFT_PHYSICAL_FLOOR_ENV, "40")
        monkeypatch.setenv(sg.TPOT_PHYSICAL_FLOOR_ENV, "4")

    def unexpected_table_read():
        pytest.fail("disabled physicality read the YAML table")

    monkeypatch.setattr(sg, "_load_speed_ceiling_table", unexpected_table_read)
    old = _trial(speed=1e6, reliability=1.0)
    assert old.ttft_ms is old.tpot_ms is None
    assert _verdict(replace(old, ttft_ms=0.1, tpot_ms=0.1)) == _verdict(old)
    assert old.gate_verdict.passed


def test_yaml_floors_and_per_metric_env_override(monkeypatch):
    monkeypatch.setenv(sg.SPEED_PHYSICAL_BOUND_FLAG_ENV, "1")
    result = _trial(
        speed=12,
        reliability=1.0,
        ttft_ms=100,
        tpot_ms=4,
        routing_distribution={"frontdoor": 1.0},
    )
    assert _verdict(result).categories == [TTFT_LOW, TPOT_LOW]

    monkeypatch.setenv(sg.TTFT_PHYSICAL_FLOOR_ENV, "75")
    assert _verdict(replace(result, gate_verdict=None)).categories == [TPOT_LOW]
    assert _verdict(
        replace(result, gate_verdict=None, routing_distribution={"unknown-role": 1.0})
    ).passed


def test_current_models_and_mixed_model_floor_selection(monkeypatch):
    monkeypatch.setenv(sg.SPEED_PHYSICAL_BOUND_FLAG_ENV, "1")
    table = {
        "models": {
            "a": {"roles": ["a_role"], "ttft_floor_ms": 40, "tpot_floor_ms": 2},
        },
        "c27r5_models": {
            "a": {"ttft_floor_ms": 30},
            "b": {"roles": ["b_role"], "ttft_floor_ms": 20},
        },
    }
    monkeypatch.setattr(sg, "_load_speed_ceiling_table", lambda: table)
    trial = _trial(
        speed=12,
        reliability=1,
        ttft_ms=20,
        tpot_ms=1,
        routing_distribution={"a_role": 0.5, "b_role": 0.5},
    )
    assert _verdict(trial).passed
    assert _verdict(replace(trial, gate_verdict=None, ttft_ms=19)).categories == [TTFT_LOW]
    assert _verdict(
        replace(trial, gate_verdict=None, routing_distribution={"a_role": 1.0})
    ).categories == [TTFT_LOW, TPOT_LOW]


def test_explicit_gate_evidence_pins_each_latency_bound():
    result = _trial(speed=12, reliability=1.0, ttft_ms=30, tpot_ms=3)
    evidence = sg.GateEvidence(baseline_quality=2.0, ttft_floor_ms=40, tpot_floor_ms=4)
    verdict = sg.verdict_from_evidence(result, evidence)
    assert not verdict.passed
    assert verdict.categories == [TTFT_LOW, TPOT_LOW]
    assert result.gate_verdict is None
