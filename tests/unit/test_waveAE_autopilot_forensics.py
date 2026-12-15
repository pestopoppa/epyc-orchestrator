"""Wave AE: journal evidence reaches both planner and critic without blocking them."""

import importlib
from types import SimpleNamespace

import pytest

from sprint_forensics import HEADING, extract_forensic_findings, format_forensic_digest


def findings(*rows, **details):
    return extract_forensic_findings(
        [{"eval_details": {"question_results": list(rows), **details}}]
    )


def kinds(result):
    return [item["kind"] for item in result]


@pytest.mark.parametrize("termination", [{"finish_reason": "length"}, {"truncated": True}])
def test_truncation_requires_two_failed_rows_per_role_suite(termination):
    row = {"role": "frontdoor", "suite": "mcq", "correct": False, **termination}
    assert kinds(findings(row, row)) == ["truncation_guillotine"]
    assert not findings(row, {**row, "suite": "other"})
    assert not findings(row, {**row, "correct": True})
    nested = {"details": row}
    assert "truncation_guillotine" in kinds(findings(nested, nested))


@pytest.mark.parametrize(
    "details",
    [
        {"tool_sentinel_summary": {"tool_invoked": 3, "passed": 2}},
        {"tool_use_trajectory_divergence": {"tool_invoked_but_wrong_rows": 1}},
    ],
)
def test_tool_envelope_divergence(details):
    assert kinds(findings(**details)) == ["tool_envelope_divergence"]
    assert not findings(tool_sentinel_summary={"tool_invoked": 2, "passed": 2})


@pytest.mark.parametrize(
    "gate",
    [
        {"timeout_fallback_rate": 0.10},
        {"route_ms_median": 2000},
        {"route_ms_p95": 2000},
        {"route_ms": {"median": 2000}},
    ],
)
def test_decision_summary_thresholds(gate):
    assert kinds(findings(decision_model=gate)) == ["decision_gate_timeout_or_latency"]
    assert not findings(decision_model={"timeout_fallback_rate": 0.099, "route_ms_p95": 1999})


def test_decision_row_percentiles_and_timeout_denominator():
    rows = [{"route_ms": 1, "timeout_fallback": False} for _ in range(10)]
    rows[0]["timeout_fallback"] = True
    assert "decision_gate_timeout_or_latency" in kinds(findings(*rows))
    rows[0] = {"route_ms": 2000, "timeout_fallback": False}
    assert "decision_gate_timeout_or_latency" in kinds(findings(*rows))
    assert not findings(*[{"route_ms": 1999} for _ in range(10)])


@pytest.mark.parametrize(
    "error", [{"status_code": 502}, {"infra_error": True}, {"error": "TD-21.4 parse failure"}]
)
def test_architect_health_threshold(error):
    row = {"role": "architect_general", "correct": True}
    assert kinds(findings({**row, **error}, *[row] * 4)) == ["architect_health_or_starvation"]
    assert not findings({**row, **error}, *[row] * 5)


@pytest.mark.parametrize("suite", ["aime25", "gpqa_diamond_cot", "physics", "usaco"])
def test_architect_starvation_requires_hard_failure(suite):
    row = {"suite": suite, "correct": False, "role": "frontdoor"}
    assert kinds(findings(row)) == ["architect_health_or_starvation"]
    assert not findings(row, {"role": "architect_general", "correct": False})
    assert not findings({**row, "correct": True})
    assert not findings({**row, "suite": "easy"})


def test_scalar_streak_pivots_to_top_bottleneck_and_resets():
    numeric = {"action_type": "numeric_trial", "pareto_status": "dominated"}
    trials = [
        {"eval_details": {"tool_sentinel_summary": {"tool_invoked": 2, "passed": 1}}},
        *[numeric] * 3,
    ]
    result = extract_forensic_findings(trials)
    assert kinds(result) == ["tool_envelope_divergence", "scalar_knob_saturation"]
    for word in ("prompt_mutation", "structural_experiment", "gepa_optimize", result[0]["kind"]):
        assert word in result[-1]["recommendation"]
    assert kinds(extract_forensic_findings(trials, max_findings=1)) == ["scalar_knob_saturation"]
    for breaker in ({**numeric, "pareto_status": "frontier"}, {"action_type": "seed_batch"}, None):
        assert "scalar_knob_saturation" not in kinds(extract_forensic_findings([*trials, breaker]))
    assert not extract_forensic_findings([numeric] * 2)


@pytest.mark.parametrize("limit", [0, 10, len(HEADING), 80, 900])
def test_digest_is_bounded_and_empty_without_findings(limit):
    trials = [{"action_type": "numeric_trial", "pareto_status": "dominated"}] * 3
    digest = format_forensic_digest(trials, max_chars=limit)
    assert len(digest) <= limit
    if digest:
        assert digest.startswith(HEADING)
    assert not format_forensic_digest([])


@pytest.mark.parametrize(
    "rows", [None, 42, [None, [], "bad", {}], [{"eval_details": []}], [{"question_results": 42}]]
)
def test_sparse_malformed_inputs_fail_open(rows):
    assert extract_forensic_findings(rows) == []
    assert format_forensic_digest(rows) == ""


def test_bad_telemetry_does_not_hide_valid_findings():
    assert kinds(
        findings(
            tool_sentinel_summary={"tool_invoked": "garbage"}, decision_model={"route_ms_p95": 2000}
        )
    ) == ["decision_gate_timeout_or_latency"]


@pytest.mark.parametrize("source", ["explicit", "journal", "empty", "broken"])
def test_coordinator_injects_digest_and_critic_context(monkeypatch, source):
    helpers = importlib.import_module("tests.unit.test_autopilot_planner_coordinator")
    planner = helpers.planner_coordinator
    trials = [{"action_type": "numeric_trial", "pareto_status": "dominated"}] * 3
    monkeypatch.setenv("AUTOPILOT_PLANNER_SPEND_BREAKER", "0")
    monkeypatch.setattr(planner, "_append_planner_archive", lambda _: None)
    monkeypatch.setattr(planner, "_write_trial_planning_banner", lambda _: None)
    monkeypatch.setattr(
        planner, "action_repair_completer", lambda: helpers._unreachable_repair_complete
    )
    journal = importlib.import_module("experiment_journal")
    monkeypatch.setattr(
        journal,
        "ExperimentJournal",
        lambda **kw: SimpleNamespace(recent=lambda n: [SimpleNamespace(**r) for r in trials]),
    )
    if source == "broken":

        def broken(*args, **kwargs):
            raise RuntimeError("malformed journal")

        monkeypatch.setattr(journal, "ExperimentJournal", broken)
    provider = helpers.FakeProvider(
        "claude",
        [
            helpers.PlannerProviderResult(
                provider="claude",
                role="draft",
                ok=True,
                text=helpers._action_text({"type": "seed_batch", "n_questions": 10}),
            )
        ],
    )
    kwargs = {"recent_trials": trials} if source == "explicit" else {}
    planner.plan_with_providers(
        "original",
        session_id=None,
        trial_id=1 if source in {"journal", "broken"} else None,
        belief_context=helpers.READY_BELIEFS,
        settings=planner.PlannerSettings(mode="single"),
        provider_factory=lambda _: provider,
        **kwargs,
    )
    prompt = provider.calls[0]["prompt"]
    if source in {"explicit", "journal"}:
        assert HEADING in prompt
        assert HEADING in planner._selected_critique_context(prompt)
    else:
        assert HEADING not in prompt
        assert prompt.endswith("original")


@pytest.mark.parametrize("summary", [{"calls": 5, "infra_errors": 1}, {"infra_error_rate": 0.20}])
def test_architect_summary_health(summary):
    assert kinds(findings(architect_general=summary)) == ["architect_health_or_starvation"]


@pytest.mark.parametrize("summary", [{"tool_invoked": 3}, {"tool_invoked": 3, "passed": "bad"}])
def test_incomplete_sentinel_counts_are_unknown(summary):
    assert not findings(tool_sentinel_summary=summary)
