"""Decision-model coverage wiring + sidecar -b/-ub manifest guard."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "autopilot"))

from eval_tower import EvalTower, QuestionResult, _routing_strategy_details  # noqa: E402
from north_star_telemetry import compute_north_star_metrics  # noqa: E402


def test_manifest_sidecars_have_b_ub_4096() -> None:
    text = (ROOT / "orchestration" / "launch_manifest.yaml").read_text()
    data = yaml.safe_load(text)

    def argvs(node):
        if isinstance(node, dict):
            for v in node.values():
                yield from argvs(v)
        elif isinstance(node, list):
            if node and all(isinstance(x, str) for x in node):
                yield node
            else:
                for v in node:
                    yield from argvs(v)

    found = {}
    for argv in argvs(data):
        if "--port" in argv and argv[argv.index("--port") + 1] in ("8197", "8198"):
            found[argv[argv.index("--port") + 1]] = argv
    assert set(found) == {"8197", "8198"}
    for argv in found.values():
        i = argv.index("-c")
        assert argv[i : i + 6] == ["-c", "4096", "-b", "4096", "-ub", "4096"]


def test_routing_strategy_extraction() -> None:
    assert _routing_strategy_details({"routing_strategy": "x"}) == {"routing_strategy": "x"}
    assert _routing_strategy_details({"routing_meta": {"strategy": "y"}}) == {
        "routing_strategy": "y"
    }
    assert _routing_strategy_details({}) == {}


def _qr(i: int, route: str) -> QuestionResult:
    return QuestionResult(
        question_id=f"q{i}",
        suite="general",
        prompt=f"p{i}",
        expected="a",
        answer="a",
        correct=True,
        route_used=route,
        details={"routing_strategy": "decision_model_pre_routing"},
    )


def test_aggregate_propagates_strategy_and_classifies_roles() -> None:
    res = EvalTower(timeout=5)._aggregate(
        [_qr(1, "coder_escalation"), _qr(2, "frontdoor"), _qr(3, "frontdoor")], tier=0
    )
    assert res.details["routing_strategies"] == {"decision_model_pre_routing": 3}
    assert "unknown" not in res.routing_distribution
    assert "coder_escalation" in res.routing_distribution
    payload = {**res.details, "question_results": res.question_results}
    assert compute_north_star_metrics(payload).decision_model_coverage_pct == 100.0
