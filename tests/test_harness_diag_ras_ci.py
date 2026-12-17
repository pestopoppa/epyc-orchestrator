import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "harness_tagger", Path(__file__).resolve().parents[1] / "scripts/benchmark/harness_failure_code_tagger.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_ras_conditions_and_summary():
    good = {"expected_skill": "edit", "skills_offered": ["edit"], "tool_required": True,
            "tools_used": 1, "touched_paths": ["a"], "allowed_paths": ["a"]}
    result = m.tag_ras_conditions(good)
    assert result["all_ras_supported"] is True and result["ras_tags"] == []
    for key, tag in [("skill_routed", "RAS_ROUTING_MISS"),
                     ("skill_followed", "RAS_ADHERENCE_MISS"), ("scope_ok", "RAS_SCOPE_DRIFT")]:
        result = m.tag_ras_conditions({**good, key: False})
        assert result["all_ras_supported"] is False and result["ras_tags"] == [tag]
    assert m.tag_ras_conditions({})["all_ras_supported"] is None
    summary = m.summarize_ras_regression([good, {**good, "skill_routed": False, "error": True}, {}])
    assert summary["support_rates"] == {"routing_supported": 0.5, "adherence_supported": 1, "scope_supported": 1}
    assert summary["all_ras_supported_count"] == 1 and summary["meets_threshold"] is True
    assert m.summarize_ras_regression([{}])["meets_threshold"] is None
    assert m.summarize_ras_regression([good], support_threshold=1.1)["meets_threshold"] is False


def test_raw_attempts_and_clustered_ci():
    trials = [{"task_id": "a", "passed": True}, {"task_id": "a", "passed": False, "error": "failed"},
              {"task_id": "b", "passed": True, "stitched": True, "attempt_index": 2}]
    result = m.summarize_raw_attempt_ci(trials, seed=7)
    assert result == m.summarize_raw_attempt_ci(iter(trials), seed=7)
    assert result["raw_pass_rate"] == pytest.approx(2 / 3)
    assert result["error_trials"] == 1 and result["total_trials"] == 3
    assert result["first_attempt_total"] == 2 and result["first_attempt_pass_rate"] == 0.5
    assert result["stitched_trials"] == 1 and result["unique_tasks"] == 2
    assert 0 <= result["ci_low"] <= result["raw_pass_rate"] <= result["ci_high"] <= 1
    assert m.summarize_raw_attempt_ci([])["ci_low"] is None
    single = m.summarize_raw_attempt_ci(trials[:2])
    assert single["ci_low"] == single["ci_high"] == 0.5


def test_hygiene():
    assert "AUDIT_COMMAND_TIMEOUT" in m.audit_harness_hygiene({"steps": [{"returncode": 124}]})
    assert "AUDIT_COMMAND_TIMEOUT" in m.audit_harness_hygiene({"steps": [{"duration_s": 5, "timeout_s": 4}]})
    assert "AUDIT_CONTEXT_OVERFLOW" in m.audit_harness_hygiene({"prompt_tokens": 101, "n_ctx": 100})
    assert "AUDIT_NO_REREAD_BEFORE_DONE" in m.audit_harness_hygiene({"steps": ["read", "edit"]})
    assert m.audit_harness_hygiene({"steps": ["read", "edit", "read"]}) == []
