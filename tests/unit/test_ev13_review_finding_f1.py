#!/usr/bin/env python3
"""Unit tests for EV-13 review-finding-F1 scorer and EV-6 cross-family judge-swap."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from scripts.benchmark import review_finding_f1 as rf1


def test_exact_prf_and_micro_average():
    cases = [
        {
            "case_id": "pr-1",
            "golden_findings": [
                {
                    "golden_id": "g1",
                    "file": "a.py",
                    "line_start": 10,
                    "line_end": 12,
                    "issue_class": "sql_injection",
                    "severity": "high",
                },
                {
                    "golden_id": "g2",
                    "file": "a.py",
                    "line_start": 30,
                    "line_end": 30,
                    "issue_class": "path_traversal",
                    "severity": "medium",
                },
            ],
        },
        {
            "case_id": "pr-2",
            "golden_findings": [
                {
                    "golden_id": "g3",
                    "file": "b.ts",
                    "line_start": 5,
                    "line_end": 7,
                    "issue_class": "xss",
                    "severity": "high",
                },
            ],
        },
    ]
    findings = {
        "pr-1": [
            {
                "finding_id": "c1",
                "file": "a.py",
                "line_start": 11,
                "line_end": 12,
                "issue_class": "sqli",
            },
            # g2 missed -> 1 FN
        ],
        "pr-2": [
            {
                "finding_id": "c2",
                "file": "b.ts",
                "line_start": 5,
                "line_end": 7,
                "issue_class": "cross_site_scripting",
            },
        ],
    }
    metrics, per_case = rf1.score_dataset(cases, findings)
    assert metrics.tp == 2
    assert metrics.fp == 0
    assert metrics.fn == 1
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert metrics.f1 == pytest.approx(0.8, abs=1e-6)
    assert [(c.case_id, c.tp, c.fp, c.fn) for c in per_case] == [
        ("pr-1", 1, 0, 1),
        ("pr-2", 1, 0, 0),
    ]


def test_false_positive_penalty_and_low_severity_neutral_rule():
    cases = [
        {
            "case_id": "pr-fp",
            "golden_findings": [
                {
                    "golden_id": "g-high",
                    "file": "core.py",
                    "line_start": 20,
                    "line_end": 22,
                    "issue_class": "null_deref",
                    "severity": "high",
                },
                {
                    "golden_id": "g-low",
                    "file": "core.py",
                    "line_start": 5,
                    "line_end": 5,
                    "issue_class": "style_naming",
                    "severity": "low",
                },
            ],
        }
    ]
    findings = {
        "pr-fp": [
            # 1 TP
            {"file": "core.py", "line_start": 20, "issue_class": "null_deref"},
            # Duplicate on same golden -> 1 FP (golden counted at most once)
            {"file": "core.py", "line_start": 21, "issue_class": "null_deref"},
            # Wrong issue class -> 1 FP
            {"file": "core.py", "line_start": 50, "issue_class": "sql_injection"},
            # Matches low-severity golden -> neutral (neither TP nor FP)
            {"file": "core.py", "line_start": 5, "issue_class": "style_naming"},
        ]
    }
    metrics, per_case = rf1.score_dataset(cases, findings)
    assert metrics.tp == 1
    assert metrics.fp == 2
    assert metrics.fn == 0
    assert metrics.neutral_low == 1
    assert per_case[0].neutral_low == 1
    assert metrics.precision == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(0.5, abs=1e-6)


def test_hungarian_optimal_bipartite_matching():
    # Matrix where greedy picking (0,0)=100.9 blocks (1,0) and leaves row 1 unmatched,
    # while Hungarian picks (0,1)=100.6 and (1,0)=100.7 for cardinality 2!
    weights = [
        [100.9, 100.6],
        [100.7, 0.0],
    ]
    hungarian_pairs = rf1.hungarian_max_weight_matching(weights)
    greedy_pairs = rf1.greedy_bipartite_matching(weights)
    assert hungarian_pairs == [(0, 1), (1, 0)]
    assert greedy_pairs == [(0, 0)]


def test_ev6_cross_family_refuses_same_family_and_unknown():
    # Self-judging identical model refused
    with pytest.raises(rf1.EV6CrossFamilyError, match="self-judging"):
        rf1.enforce_cross_family("Qwen3.8-27B-Q8_0", "Qwen3.8-27B-Q8_0")

    # Same-family (Qwen-on-Qwen) refused
    with pytest.raises(rf1.EV6CrossFamilyError, match="same_family"):
        rf1.enforce_cross_family("Qwen3.8-27B-Q8_0", "Qwen3.6-35B-A3B-Q8_0")

    # Unknown family refused fail-closed
    with pytest.raises(rf1.EV6CrossFamilyError, match="unverified"):
        rf1.enforce_cross_family("Qwen3.8-27B-Q8_0", "obscure-custom-model-7b")

    # Cross-family allowed
    verdict = rf1.enforce_cross_family("Qwen3.8-27B-Q8_0", "gemma-4-26B-A4B-Q4_K_M")
    assert verdict.independent is True
    assert verdict.reader_family == "qwen"
    assert verdict.judge_family == "gemma"
    assert rf1.check_cross_family("Qwen3.8-27B-Q8_0", "Llama-3.3-70B-Instruct") is True
    assert rf1.check_cross_family("Qwen3.8-27B-Q8_0", "Qwen3.6-35B-A3B") is False


def test_judge_swap_gate_pass_and_fail_detection():
    # Boundary 0.32 vs 0.30 = 2.0 pp must PASS (IEEE-754 safe)
    boundary = rf1.evaluate_judge_swap(
        "gemma-4-26B-A4B",
        0.32,
        "Llama-3.3-70B",
        0.30,
        reader_model="Qwen3.8-27B",
    )
    assert boundary.passed is True
    assert boundary.delta_pp == pytest.approx(2.0)

    # Clear pass
    passing = rf1.evaluate_judge_swap(
        "gemma-4-26B-A4B",
        0.805,
        "Llama-3.3-70B",
        0.795,
        reader_model="Qwen3.8-27B",
    )
    assert passing.passed is True
    assert passing.delta_pp == pytest.approx(1.0)

    # Clear fail (> 2.0 pp)
    failing = rf1.evaluate_judge_swap(
        "gemma-4-26B-A4B",
        0.338,
        "Llama-3.3-70B",
        0.367,
        reader_model="Qwen3.8-27B",
    )
    assert failing.passed is False
    assert failing.delta_pp == pytest.approx(2.9)

    with pytest.raises(rf1.JudgeSwapGateError, match="FAIL"):
        rf1.evaluate_judge_swap(
            "gemma-4-26B-A4B",
            0.338,
            "Llama-3.3-70B",
            0.367,
            reader_model="Qwen3.8-27B",
            fail_closed=True,
        )

    # Must also enforce EV-6 cross-family on both judges when reader_model is supplied
    with pytest.raises(rf1.EV6CrossFamilyError):
        rf1.evaluate_judge_swap(
            "gemma-4-26B-A4B",
            0.80,
            "Qwen3.6-35B-A3B",
            0.80,
            reader_model="Qwen3.8-27B",
        )


def test_stub_cli_execution_and_bundled_fixture(tmp_path, capsys):
    out_path = tmp_path / "stub_report.json"
    rc = rf1.main(["--stub", "--out", str(out_path)])
    assert rc == 0
    stdout_report = json.loads(capsys.readouterr().out)
    disk_report = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_report == disk_report
    assert disk_report["schema"] == rf1.REPORT_SCHEMA
    assert disk_report["mode"] == "stub"
    assert disk_report["dataset"]["n_golden_scored"] >= 10
    assert len(disk_report["dataset"]["languages"]) >= 5
    assert disk_report["ev6_cross_family"]["judge_a"]["independent"] is True
    assert disk_report["ev6_cross_family"]["judge_b"]["independent"] is True
    assert disk_report["judge_a_summary"]["protocol_ok"] is True
    assert 0.0 < disk_report["judge_a_summary"]["mean_f1"] < 1.0
    assert disk_report["judge_swap"]["passed"] is True
    assert disk_report["judge_swap"]["delta_pp"] <= 2.0


def test_augment_v1_normalization_and_live_mode_refuses_same_family_before_http():
    raw_augment = [
        {
            "pr_title": "Fix auth check",
            "comments": [
                {
                    "file": "auth.py",
                    "line": 12,
                    "category": "missing-await",
                    "severity": "high",
                    "comment": "Forgot await",
                }
            ],
        }
    ]
    cases = rf1.normalize_augment_v1_cases(raw_augment)
    assert len(cases) == 1
    assert cases[0]["golden_findings"][0]["issue_class"] == "missing_await"

    with patch("urllib.request.urlopen") as mock_urlopen:
        with pytest.raises(rf1.EV6CrossFamilyError):
            rf1.run_live_evaluation(
                cases,
                server_url="http://127.0.0.1:8000",
                reader_model="Qwen3.8-27B",
                judge_a="Qwen3.6-35B-A3B",
                judge_b="gemma-4-26B-A4B",
                runs=1,
            )
        assert mock_urlopen.call_count == 0


def test_live_mode_mocked_http_roundtrip():
    cases = [
        {
            "case_id": "live-pr-1",
            "pr_title": "Fix SQL query",
            "diff": "+ cursor.execute(f'SELECT * FROM u WHERE id={uid}')",
            "golden_findings": [
                {
                    "golden_id": "g-live-1",
                    "file": "db.py",
                    "line_start": 10,
                    "issue_class": "sql_injection",
                    "severity": "high",
                    "comment": "SQL injection",
                }
            ],
        }
    ]
    responses = [
        json.dumps({"findings": [{"finding_id": "c-live-1", "file": "db.py", "line_start": 10, "issue_class": "sql_injection", "comment": "SQLi"}]}),
        json.dumps({"match": True}),
        json.dumps({"match": True}),
    ]
    resp_iter = iter(responses)

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._buf = io.BytesIO(json.dumps({"choices": [{"message": {"content": body}}]}).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    with patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: _FakeResp(next(resp_iter))):
        report = rf1.run_live_evaluation(
            cases,
            server_url="http://127.0.0.1:8000",
            reader_model="Qwen3.8-27B",
            judge_a="gemma-4-26B-A4B",
            judge_b="Llama-3.3-70B-Instruct",
            runs=1,
        )
    assert report["judge_a_summary"]["mean_f1"] == pytest.approx(1.0)
    assert report["judge_swap"]["passed"] is True
    assert report["judge_swap"]["delta_pp"] == pytest.approx(0.0)
