"""ETV-T2 unit tests: report-only trajectory/outcome divergence for tool_use sentinels."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "scripts" / "autopilot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_tower  # type: ignore[import-not-found]  # noqa: E402
import safety_gate  # type: ignore[import-not-found]  # noqa: E402
from eval_tower import EvalTower, QuestionResult  # type: ignore[import-not-found]  # noqa: E402
from safety_gate import EvalResult, SafetyGate  # type: ignore[import-not-found]  # noqa: E402
from tool_use_divergence_report import (  # type: ignore[import-not-found]  # noqa: E402
    TOOL_USE_TRAJECTORY_DIVERGENCE_SCHEMA,
    audit_etv_t2_paths,
    expand_inputs,
    format_tool_use_divergence_observe_line,
    main as report_main,
    summarize_tool_use_trajectory_divergence,
)


def _qr(
    qid: str,
    *,
    suite: str = "tool_use",
    correct: bool = False,
    tools_used: int = 0,
    tools_called: list[str] | None = None,
    error: str = "",
    disposition: str = "scored",
    partition: str = "core",
) -> QuestionResult:
    return QuestionResult(
        question_id=qid,
        suite=suite,
        prompt="Use the tool to fetch the secret.",
        expected="SECRET-42",
        qid=qid,
        answer="SECRET-42" if correct else "no secret",
        correct=correct,
        tools_used=tools_used,
        tools_called=list(tools_called or []),
        error=error,
        disposition=disposition,
        eval_partition=partition,
        tokens_generated=24,
        elapsed_s=1.0,
        eval_wall_s=1.0,
    )


def test_counts_tools_used_int_and_tools_called_list_and_ignores_other_suites() -> None:
    rows = [
        # Wrapper markers should be skipped cleanly.
        {"row_type": "batch_start", "eval_batch_id": "b1", "label": "arm"},
        # 1. tools_used int > 0 without tools_called -> invoked & wrong (divergent)
        {"suite": "tool_use", "correct": False, "tools_used": 2},
        # 2. tools_called non-empty list with tools_used=0 -> invoked & wrong (divergent)
        {
            "row_type": "question_result",
            "eval_batch_id": "b1",
            "label": "arm",
            "result": {
                "suite": "tool_use",
                "correct": False,
                "tools_used": 0,
                "tools_called": ["get_eval_secret"],
            },
        },
        # 3. Both populated -> invoked & correct
        _qr("tu-3", correct=True, tools_used=1, tools_called=["get_eval_secret"]),
        # 4. No tool & wrong
        {"suite": "tool_use", "correct": False, "tools_used": 0, "tools_called": []},
        # 5. Invoked & wrong with error=True
        {"suite": "tool_use", "correct": False, "tools_used": 1, "error": True},
        # Non-tool_use rows must be ignored completely.
        {"suite": "math", "correct": False, "tools_used": 3, "tools_called": ["calc"]},
        _qr("m-1", suite="coder", correct=False, tools_used=2, tools_called=["run"]),
        {"row_type": "batch_complete", "eval_batch_id": "b1", "label": "arm", "complete": True},
    ]

    summary = summarize_tool_use_trajectory_divergence(rows)
    assert summary["schema"] == TOOL_USE_TRAJECTORY_DIVERGENCE_SCHEMA
    assert summary["report_only"] is True
    assert summary["authority"] == "observe_only"
    assert summary["total_tool_use_rows"] == 5
    assert summary["correct_rows"] == 1
    assert summary["wrong_rows"] == 4
    assert summary["tool_invoked_rows"] == 4
    assert summary["no_tool_rows"] == 1
    assert summary["tool_invoked_but_wrong_rows"] == 3
    assert summary["tool_invoked_and_correct_rows"] == 1
    assert summary["no_tool_and_wrong_rows"] == 1
    assert summary["no_tool_and_correct_rows"] == 0
    assert summary["non_error_tool_invoked_but_wrong_rows"] == 2
    assert summary["error_tool_invoked_but_wrong_rows"] == 1
    assert summary["malformed_rows"] == 0
    assert summary["divergence_share_of_wrong"] == pytest.approx(0.75)
    assert summary["divergence_share_of_total"] == pytest.approx(0.6)


def test_malformed_empty_and_zero_wrong_edge_cases() -> None:
    empty = summarize_tool_use_trajectory_divergence([])
    assert empty["total_tool_use_rows"] == 0
    assert empty["wrong_rows"] == 0
    assert empty["tool_invoked_but_wrong_rows"] == 0
    assert empty["divergence_share_of_wrong"] is None
    assert empty["divergence_share_of_total"] is None
    assert "[observe-only]" in empty["summary_line"]
    assert "divergence_share_of_wrong=NA" in empty["summary_line"]
    assert "report_only=True" in empty["summary_line"]

    rows = [
        # Malformed wrapper
        {"row_type": "question_result", "result": "bad"},
        # Missing/non-bool correct
        {"suite": "tool_use", "tools_used": 1},
        {"suite": "tool_use", "correct": "false", "tools_used": 1},
        # Valid correct rows only (zero wrong), plus malformed tools_called type
        {"suite": "tool_use", "correct": True, "tools_used": 1, "tools_called": "oops"},
        {"suite": "tool_use", "correct": True, "tools_used": 0, "tools_called": []},
    ]
    summary = summarize_tool_use_trajectory_divergence(rows)
    assert summary["total_tool_use_rows"] == 2
    assert summary["wrong_rows"] == 0
    assert summary["tool_invoked_but_wrong_rows"] == 0
    assert summary["malformed_rows"] == 3
    assert summary["malformed_trace_rows"] == 1
    assert summary["divergence_share_of_wrong"] is None
    assert summary["divergence_share_of_total"] == 0.0
    assert "divergence_share_of_wrong=NA" in summary["summary_line"]


def test_eval_tower_aggregate_emits_observe_only_line_and_details(caplog) -> None:
    rows = [
        _qr("tu-1", correct=False, tools_used=2, tools_called=["get_eval_secret"]),
        _qr("tu-2", correct=False, tools_used=0),
        _qr("tu-3", correct=True, tools_used=1, tools_called=["get_eval_secret"]),
        _qr("math-1", suite="math", correct=True, tools_used=0),
    ]
    tower = EvalTower()
    with caplog.at_level(logging.INFO, logger="autopilot.eval"):
        result = tower._aggregate(rows, tier=1)

    div = result.details["tool_use_trajectory_divergence"]
    assert div["report_only"] is True
    assert div["authority"] == "observe_only"
    assert div["total_tool_use_rows"] == 3
    assert div["wrong_rows"] == 2
    assert div["tool_invoked_but_wrong_rows"] == 1
    assert div["no_tool_and_wrong_rows"] == 1
    assert div["divergence_share_of_wrong"] == pytest.approx(0.5)
    assert div["divergence_share_of_total"] == pytest.approx(1 / 3)

    expected_line = format_tool_use_divergence_observe_line(div)
    assert expected_line == div["summary_line"]
    assert "[observe-only]" in expected_line
    assert "report_only=True" in expected_line
    assert "tool_invoked_but_wrong=1/3" in expected_line
    assert any(expected_line in rec.getMessage() for rec in caplog.records)
    # Empty aggregate also keeps schema intact
    empty_res = tower._aggregate([], tier=1)
    assert empty_res.details["tool_use_trajectory_divergence"]["total_tool_use_rows"] == 0


def test_eval_t1_preserves_divergence_when_tool_sentinel_partition_excluded(monkeypatch) -> None:
    monkeypatch.delenv("AUTOPILOT_T1_CORE_ID", raising=False)
    monkeypatch.delenv("AUTOPILOT_T1_CORE_PATH", raising=False)
    tower = EvalTower()
    tower._pool = {
        "math": [
            {
                "id": "core-1",
                "suite": "math",
                "tier": 1,
                "prompt": "2+2?",
                "expected": "4",
            }
        ]
    }
    monkeypatch.setattr(
        EvalTower,
        "_load_tool_sentinels",
        lambda self: [
            {"id": "ts-1", "suite": "tool_use", "prompt": "secret 1", "expected": "s1"},
            {"id": "ts-2", "suite": "tool_use", "prompt": "secret 2", "expected": "s2"},
        ],
    )

    def _fake_batch(self, questions, client, **_kwargs):  # noqa: ANN001, ARG001
        out = []
        for q in questions:
            if q.get("eval_partition") == "tool_sentinel":
                out.append(
                    _qr(
                        q["id"],
                        suite="tool_use",
                        correct=False,
                        tools_used=2,
                        tools_called=["get_eval_secret", "get_eval_secret"],
                        partition="tool_sentinel",
                    )
                )
            else:
                out.append(_qr(q["id"], suite="math", correct=True, partition="core"))
        return out

    monkeypatch.setattr(EvalTower, "_eval_batch", _fake_batch)
    result = tower.eval_t1(n=1, seed=42)

    assert result.quality == 3.0
    assert result.per_suite_quality == {"math": 3.0}
    div = result.details["tool_use_trajectory_divergence"]
    assert div["total_tool_use_rows"] == 2
    assert div["tool_invoked_but_wrong_rows"] == 2
    assert div["divergence_share_of_wrong"] == 1.0


@pytest.mark.parametrize(
    ("suite_wrong_count", "expected_passed", "expected_cat_subset"),
    [
        # 2/5 wrong on tool_use -> 1.8 vs baseline 3.0 -> delta -1.2 (strictly below -0.6 quantum, advisory only)
        (2, True, {"tool_use_regression_advisory"}),
        # 5/5 wrong on tool_use -> 0.0 vs baseline 3.0 -> delta -3.0 (catastrophic hard fail)
        (5, False, {"per_suite_regression"}),
    ],
)
def test_safety_gate_pareto_and_per_suite_invariant_at_0pct_vs_100pct_divergence(
    monkeypatch,
    suite_wrong_count: int,
    expected_passed: bool,
    expected_cat_subset: set[str],
) -> None:
    """SafetyGate verdicts, Pareto objectives, and per-suite regression must be 100% invariant."""
    monkeypatch.setattr(
        safety_gate,
        "_pareto_archive_for_safety_guard",
        lambda: None,
    )
    baseline = {
        "quality": 2.35,
        "speed": 10.0,
        "cost": 0.5,
        "reliability": 1.0,
        "frontdoor_speed": 10.0,
        "per_suite_quality": {"math": 2.325, "tool_use": 3.0},
        "baselines_by_tier": {"1": 2.35},
        "per_suite_quality_by_tier": {"1": {"math": 2.325, "tool_use": 3.0}},
        "per_suite_counts_by_tier": {"1": {"math": 40, "tool_use": 5}},
    }

    def _build_arm(invoked_on_wrong: bool) -> EvalResult:
        # 31/40 math correct -> per_suite math=2.325; total with 3/5 tool_use = 34/45*3=2.267 (-5.5% if 2.4, so use baseline 2.35 -> -3.5%)
        rows = [_qr(f"m-{i}", suite="math", correct=i < 31) for i in range(40)]
        for j in range(5):
            is_correct = j >= suite_wrong_count
            if is_correct:
                rows.append(
                    _qr(
                        f"tu-{j}",
                        suite="tool_use",
                        correct=True,
                        tools_used=1,
                        tools_called=["get_eval_secret"],
                    )
                )
            else:
                rows.append(
                    _qr(
                        f"tu-{j}",
                        suite="tool_use",
                        correct=False,
                        tools_used=3 if invoked_on_wrong else 0,
                        tools_called=["get_eval_secret"] * 3 if invoked_on_wrong else [],
                    )
                )
        return EvalTower()._aggregate(rows, tier=1)

    res_0pct = _build_arm(invoked_on_wrong=False)
    res_100pct = _build_arm(invoked_on_wrong=True)

    assert res_0pct.details["tool_use_trajectory_divergence"]["tool_invoked_but_wrong_rows"] == 0
    assert res_0pct.details["tool_use_trajectory_divergence"]["divergence_share_of_wrong"] == 0.0
    assert (
        res_100pct.details["tool_use_trajectory_divergence"]["tool_invoked_but_wrong_rows"]
        == suite_wrong_count
    )
    assert res_100pct.details["tool_use_trajectory_divergence"]["divergence_share_of_wrong"] == 1.0

    # Pareto frontier tuple & per-suite quality must be identical
    assert res_0pct.objectives == res_100pct.objectives
    assert res_0pct.per_suite_quality == res_100pct.per_suite_quality
    assert res_0pct.per_suite_counts == res_100pct.per_suite_counts

    gate_a = SafetyGate(baseline_state=dict(baseline), use_sequential=False)
    gate_b = SafetyGate(baseline_state=dict(baseline), use_sequential=False)
    verdict_a = gate_a.check(res_0pct)
    verdict_b = gate_b.check(res_100pct)

    assert verdict_a.passed is expected_passed
    assert verdict_b.passed is expected_passed
    assert expected_cat_subset <= set(verdict_a.categories)
    assert verdict_a.passed == verdict_b.passed
    assert verdict_a.violations == verdict_b.violations
    assert verdict_a.warnings == verdict_b.warnings
    assert verdict_a.categories == verdict_b.categories
    assert verdict_a.reliability_blocked == verdict_b.reliability_blocked
    assert verdict_a.quality_unmeasured == verdict_b.quality_unmeasured
    assert verdict_a.retry_not_revert == verdict_b.retry_not_revert


def test_offline_etv_t2_cli_scans_sidecars_and_journals(tmp_path: Path, capsys) -> None:
    sidecar = tmp_path / "question_results.armA.jsonl"
    sidecar.write_text(
        "\n".join(
            [
                json.dumps({"row_type": "batch_start", "eval_batch_id": "b1", "label": "armA"}),
                json.dumps(
                    {
                        "row_type": "question_result",
                        "eval_batch_id": "b1",
                        "label": "armA",
                        "result": {"suite": "tool_use", "correct": False, "tools_used": 2},
                    }
                ),
                json.dumps({"row_type": "batch_complete", "eval_batch_id": "b1", "label": "armA"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    journal = tmp_path / "autopilot_journal_test.jsonl"
    # Include a legacy NaN scalar (pre-D4 journal lines) to verify NaN tolerance.
    journal_line = (
        json.dumps(
            {
                "trial_id": 1,
                "species": "seeder",
                "eval_details": {
                    "tool_helpfulness": "__NAN__",
                    "question_results": [
                        {
                            "suite": "tool_use",
                            "correct": False,
                            "tools_used": 0,
                        },
                        {
                            "suite": "tool_use",
                            "correct": True,
                            "tools_used": 1,
                            "tools_called": ["get_eval_secret"],
                        },
                    ],
                },
            }
        ).replace('"__NAN__"', "NaN")
        + "\n"
    )
    journal.write_text(journal_line, encoding="utf-8")

    # Sidecar-only scan
    sidecar_audit = audit_etv_t2_paths(expand_inputs([str(tmp_path)]))
    assert sidecar_audit["aggregate"]["total_tool_use_rows"] == 1
    assert sidecar_audit["aggregate"]["tool_invoked_but_wrong_rows"] == 1

    # Explicit journal + sidecar scan via CLI
    rc = report_main(["--etv-t2", "--include-journals", "--json", str(sidecar), str(journal)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["report_only"] is True
    assert payload["aggregate"]["total_tool_use_rows"] == 3
    assert payload["aggregate"]["wrong_rows"] == 2
    assert payload["aggregate"]["tool_invoked_but_wrong_rows"] == 1
    assert payload["aggregate"]["no_tool_and_wrong_rows"] == 1
    assert payload["aggregate"]["divergence_share_of_wrong"] == pytest.approx(0.5)
    assert eval_tower.format_tool_use_divergence_observe_line(payload["aggregate"]) == (
        payload["aggregate"]["summary_line"]
    )
