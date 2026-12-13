from scripts.autopilot.safety_gate import (
    EvalResult,
    throughput_leg,
    throughput_speed_for_floor,
)

BASE = 23.9


def _res(speed, conc, agg):
    return EvalResult(
        tier=1, quality=2.0, speed=speed, cost=0.1, reliability=1.0,
        aggregate_speed=agg, eval_concurrency=conc,
    )


def _leg(r):
    return throughput_leg(throughput_speed_for_floor(r), BASE, reliability_blocked=False)


def test_serial_speed_floor_unchanged():
    leg = _leg(_res(15.0, 1, 40.0))  # aggregate ignored when concurrency == 1
    assert "throughput" in leg.categories


def test_concurrent_aggregate_passes():
    leg = _leg(_res(11.8, 4, 31.4))
    assert not leg.violations


def test_concurrent_low_aggregate_still_fails():
    leg = _leg(_res(11.8, 4, 15.0))
    assert "throughput" in leg.categories


def test_absent_aggregate_falls_back_to_speed():
    assert throughput_speed_for_floor(_res(11.8, 4, 0.0)) == 11.8
