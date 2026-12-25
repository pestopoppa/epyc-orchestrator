import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
from hil6_bounded_loop import Hil6BoundedConfig, Hil6BoundedLoop, Hil6PolicyError  # noqa: E402


@pytest.mark.parametrize("kw", [{"daemon": True}, {"continuous_daemon_allowed": True},
                                {"max_iterations": 0}, {"max_iterations": 21}])
def test_policy_refusals(kw):
    with pytest.raises(Hil6PolicyError):
        Hil6BoundedConfig(**kw)


def test_regression_early_stop():
    cfg = Hil6BoundedConfig(max_iterations=10, max_regressions=2, dry_run=False)
    r = Hil6BoundedLoop(cfg, lambda i: {"delta": -1.0}).run()
    assert r["stop_reason"] == "regression" and r["iterations"] == 2


def test_budget_stop():
    cfg = Hil6BoundedConfig(max_iterations=10, total_token_budget=100, dry_run=False)
    r = Hil6BoundedLoop(cfg, lambda i: {"delta": 1.0, "tokens": 60}).run()
    assert r["stop_reason"] == "budget_exhausted" and r["iterations"] == 2


def test_clean_completion_receipt(tmp_path):
    p = tmp_path / "r.jsonl"
    cfg = Hil6BoundedConfig(max_iterations=3, dry_run=False)
    r = Hil6BoundedLoop(cfg, lambda i: {"delta": 1.0}, receipt_path=p).run()
    assert r["stop_reason"] == "completed" and r["iterations"] == 3
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    assert len(lines) == 4 and lines[-1]["type"] == "summary"
