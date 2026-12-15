"""SkillBank and lever telemetry survives evaluation and journal analysis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import eval_tower  # noqa: E402
import sprint_forensics  # noqa: E402


def test_response_to_compact_row(monkeypatch):
    response = {
        "answer": "4",
        "tokens_generated": 2,
        "skill_ids": ["a", "b"],
        "routing_meta": {"pandora_voi_decision": {"inspected": True, "reason": "x"}},
        "verify_monitor_interventions": 0,
        "corvus_tokens_saved_est": 25,
    }
    monkeypatch.setattr(eval_tower, "call_orchestrator_forced", lambda **kwargs: response)
    with eval_tower.httpx.Client(timeout=1) as client:
        result = eval_tower.EvalTower()._eval_question(
            {
                "id": "q",
                "suite": "math",
                "prompt": "2+2?",
                "expected": "4",
                "scoring_method": "exact_match",
            },
            client,
        )
    details = eval_tower._compact_question_result(result)["details"]
    assert details == {
        "skills_retrieved": 2,
        "pandora_voi_decision": {"inspected": True, "reason": "x"},
        "verify_monitor_interventions": 0,
        "corvus_tokens_saved_est": 25,
    }
    assert eval_tower._routing_strategy_details({}) == {}
    result.details = {}
    assert "details" not in eval_tower._compact_question_result(result)
    result.details = {"pandora_voi_decision": {"reason": "x" * 1000}}
    assert (
        len(
            eval_tower._compact_question_result(result)["details"]["pandora_voi_decision"]["reason"]
        )
        == 256
    )


def test_mixed_telemetry_summary():
    rows = [
        {
            "correct": True,
            "details": {
                "skills_retrieved": 2,
                "pandora_voi_decision": {"inspected": True},
                "verify_monitor_interventions": 2,
                "corvus_tokens_saved_est": 100,
            },
        },
        {
            "correct": False,
            "details": {
                "skills_retrieved": 1,
                "pandora_voi_decision": False,
                "verify_monitor_interventions": 1,
                "corvus_tokens_saved_est": 30,
            },
        },
        {"correct": True, "details": {"skills_retrieved": 0}},
        {"correct": False},
        {},
    ]
    trials = [{"eval_details": {"question_results": rows}}]
    summary = sprint_forensics.skillbank_and_levers(trials)
    assert summary == {
        "skillbank_hit_rate": 2 / 5,
        "skillbank_pass_rate_with": 0.5,
        "skillbank_pass_rate_without": 0.5,
        "total_skills_retrieved": 3,
        "pandora_voi_inspected_rate": 0.5,
        "verify_monitor_total_interventions": 3,
        "corvus_total_tokens_saved_est": 130,
    }
    assert "skillbank_and_levers" in sprint_forensics.format_forensic_digest(trials)
    assert sprint_forensics.skillbank_and_levers([{"question_results": [{}]}]) == {}
