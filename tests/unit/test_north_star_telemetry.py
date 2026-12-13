import json
from dataclasses import asdict

from scripts.autopilot.experiment_journal import JournalEntry, attach_north_star_telemetry
from scripts.autopilot.north_star_telemetry import (
    compute_north_star_metrics,
    format_north_star_summary,
)


def _entry():
    return JournalEntry(1, "t", "s", "a", 0, 0.0, 0.0, 0.0, 0.0, "dominated")


def test_sprint_cascade_numbers():
    m = compute_north_star_metrics({"solved_tasks": 12, "ds41f_8074_wall_s": 37.8})
    assert round(m.solved_per_8074_s, 4) == 0.3175
    assert round(m.quality_rescue_per_8074_s, 4) == 0.3175
    m = compute_north_star_metrics(
        {"solved_tasks": 12, "ds41f_8074_wall_s": 37.8, "net_rescues_8074": 1}
    )
    assert round(m.quality_rescue_per_8074_s, 4) == 0.0265


def test_zero_guards():
    m = compute_north_star_metrics({"solved_tasks": 0, "total_tokens": 100})
    assert m.tokens_per_solved_task is None
    assert m.quality_rescue_per_8074_s is None
    assert m.decision_model_coverage_pct is None


def test_tokens_per_solved():
    m = compute_north_star_metrics(
        {"solved_tasks": 4, "prompt_tokens": 5000, "completion_tokens": 680}
    )
    assert m.tokens_per_solved_task == 1420


def test_coverage_explicit_and_clamped():
    m = compute_north_star_metrics(
        {"decision_model_decisions": 885, "total_orchestration_decisions": 1000}
    )
    assert m.decision_model_coverage_pct == 88.5
    m = compute_north_star_metrics(
        {"decision_model_decisions": 20, "total_orchestration_decisions": 10}
    )
    assert m.decision_model_coverage_pct == 100.0


def test_coverage_and_wall_from_role_telemetry():
    m = compute_north_star_metrics({
        "solved_tasks": 12,
        "role_timings": {"architect_general": {"wall_s": 37.8}},
        "routing_strategies": {"learned": 5, "embed": 2, "tier2_first_consultation_cascade": 1,
                               "deterministic": 1, "llm": 1},
    })
    assert m.ds41f_8074_wall_s == 37.8
    assert m.decision_model_coverage_pct == 90.0


def test_format():
    m = compute_north_star_metrics({"solved_tasks": 12, "ds41f_8074_wall_s": 37.8,
                                    "total_tokens": 17040,
                                    "decision_model_decisions": 885,
                                    "total_orchestration_decisions": 1000})
    assert format_north_star_summary(m) == (
        "north_star: rescue/8074s=0.3175 tok/solved=1420 dm_cov=88.5%")


def test_journal_roundtrip_and_legacy():
    e = attach_north_star_telemetry(_entry(), {"solved_tasks": 12, "ds41f_8074_wall_s": 37.8,
                                               "total_tokens": 120,
                                               "decision_model_decisions": 1,
                                               "total_orchestration_decisions": 2})
    row = json.loads(json.dumps(asdict(e)))
    e2 = JournalEntry.from_row(row)
    assert e2.tokens_per_solved_task == 10.0
    assert e2.decision_model_coverage_pct == 50.0
    legacy = {k: v for k, v in row.items() if k not in (
        "quality_rescue_per_8074_s", "tokens_per_solved_task", "decision_model_coverage_pct")}
    e3 = JournalEntry.from_row(legacy)
    assert e3.quality_rescue_per_8074_s is None and e3.tokens_per_solved_task is None
