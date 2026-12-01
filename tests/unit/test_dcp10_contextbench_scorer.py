"""Unit tests for DCP-10 Macro-Per-Task ContextBench Discovery Scorer Wrapper."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.benchmark.dcp10_contextbench_scorer import (
    EditLocFallbackForbiddenError,
    classify_header_language,
    classify_task_hygiene,
    compute_shipped_buggy_comparison,
    is_workspace_scratch_path,
    main,
    normalize_contextbench_path,
    run_deterministic_smoke_eval,
    run_task_discovery_and_pack,
    score_contextbench_cohort,
    shipped_lstrip_bug_normalize,
    should_omit_symbol_metric,
)
from src.contextbench_score import ScoringInputError


def _scope(cohort: dict, arm: str, scope: str, budget: int | None = None) -> dict:
    arm_block = next(item for item in cohort["arms"] if item["arm"] == arm)
    return next(
        s for s in arm_block["scopes"]
        if s["scope"] == scope and s["budget_tokens"] == budget
    )


def _cand(path: str, *, full: int = 500, slices: int = 200, codemap: int = 100,
          ranges: tuple[tuple[int, int], ...] = ((1, 2),), total_lines: int = 10,
          desired_mode: str = "slices") -> dict:
    return {
        "path": path,
        "priority": 1.0,
        "cost_full": full,
        "cost_slices": slices,
        "cost_codemap": codemap,
        "desired_mode": desired_mode,
        "line_ranges": [list(r) for r in ranges],
        "total_lines": total_lines,
    }


def test_fix1_macro_per_task_averaging_never_micro():
    # Task 1 has 1 file / 2 lines and scores 1.0; Task 2 has 9 files / 18 lines and scores 0.0.
    # Macro average must be 0.5 (never micro-pooled 0.1).
    tasks = [
        {
            "instance_id": "t_small",
            "language": "python",
            "gold_context": [{"file": "a.py", "start_line": 1, "end_line": 2}],
        },
        {
            "instance_id": "t_large",
            "language": "python",
            "gold_context": [
                {"file": f"m{i}.py", "start_line": 1, "end_line": 2}
                for i in range(9)
            ],
        },
    ]
    preds = [
        {
            "task_id": "t_small",
            "arm": "arm1",
            "status": "ok",
            "pred_files": ["a.py"],
            "pred_spans": [{"file": "a.py", "start_line": 1, "end_line": 2}],
            "pack_candidates": [_cand("a.py", total_lines=2)],
        },
        {
            "task_id": "t_large",
            "arm": "arm1",
            "status": "ok",
            "pred_files": ["unrelated.py"],
            "pred_spans": [{"file": "unrelated.py", "start_line": 1, "end_line": 2}],
            "pack_candidates": [_cand("unrelated.py", total_lines=2)],
        },
    ]
    report = score_contextbench_cohort(tasks, preds, declared_arms=["arm1"])
    disc = _scope(report["full_cohort"], "arm1", "discovery")
    assert report["aggregation"] == "macro_per_task"
    assert disc["metrics_macro"]["file_recall"]["value"] == pytest.approx(0.5)
    assert disc["metrics_macro"]["line_recall"]["value"] == pytest.approx(0.5)
    shipped = compute_shipped_buggy_comparison(tasks, preds, arm="arm1")
    assert shipped["micro_file_recall"] == pytest.approx(0.1)
    assert shipped["micro_line_recall"] == pytest.approx(0.1)


def test_fix2_errors_and_empty_predictions_stay_in_denominator_at_zero():
    tasks = [
        {
            "instance_id": "t_ok",
            "language": "python",
            "gold_context": [{"file": "a.py", "start_line": 1, "end_line": 2}],
        },
        {
            "instance_id": "t_err",
            "language": "python",
            "gold_context": [{"file": "b.py", "start_line": 1, "end_line": 2}],
        },
        {
            "instance_id": "t_noctx",
            "language": "python",
            "gold_context": [{"file": "c.py", "start_line": 1, "end_line": 2}],
        },
        {
            "instance_id": "t_empty_ok",
            "language": "python",
            "gold_context": [{"file": "d.py", "start_line": 1, "end_line": 2}],
        },
    ]
    preds = [
        {
            "task_id": "t_ok",
            "arm": "a",
            "status": "ok",
            "pred_files": ["a.py"],
            "pred_spans": [{"file": "a.py", "start_line": 1, "end_line": 2}],
            "pack_candidates": [_cand("a.py", total_lines=2)],
        },
        # Even if error carries partial spans, it must score 0.0 in denominator.
        {
            "task_id": "t_err",
            "arm": "a",
            "status": "error",
            "pred_files": ["b.py"],
            "pred_spans": [{"file": "b.py", "start_line": 1, "end_line": 2}],
            "pack_candidates": [_cand("b.py", total_lines=2)],
        },
        {
            "task_id": "t_noctx",
            "arm": "a",
            "status": "no_context_extracted",
            "pred_files": [],
            "pred_spans": [],
            "pack_candidates": [],
        },
        {
            "task_id": "t_empty_ok",
            "arm": "a",
            "status": "ok",
            "pred_files": [],
            "pred_spans": [],
            "pack_candidates": [],
        },
    ]
    report = score_contextbench_cohort(tasks, preds, declared_arms=["a"])
    fc = report["full_cohort"]
    assert fc["eligible_task_count"] == 4
    arm_block = fc["arms"][0]
    assert arm_block["denominator_count"] == 4
    assert arm_block["error_task_ids"] == ["t_err", "t_noctx"]
    assert arm_block["empty_prediction_task_ids"] == ["t_empty_ok"]
    assert arm_block["zero_scored_denominator_task_ids"] == ["t_empty_ok", "t_err", "t_noctx"]
    for scope_name, budget in [("discovery", None), ("packed", 2000), ("packed", 4000), ("packed", 8000)]:
        sc = _scope(fc, "a", scope_name, budget)
        # 1 perfect task out of 4 in denominator => 0.25 macro precision, recall, F1.
        for metric_name, metric_obj in sc["metrics_macro"].items():
            assert metric_obj["value"] == pytest.approx(0.25), f"{scope_name}/{budget}/{metric_name}"

    with pytest.raises(ScoringInputError, match="missing prediction"):
        score_contextbench_cohort(tasks, preds[:-1], declared_arms=["a"])
    # Optional explicit mode treats missing prediction as error=0 in denominator.
    report_missing_err = score_contextbench_cohort(
        tasks, preds[:-1], declared_arms=["a"], treat_missing_prediction_as_error=True
    )
    assert _scope(report_missing_err["full_cohort"], "a", "discovery")["metrics_macro"]["file_recall"]["value"] == pytest.approx(0.25)


def test_fix3_and_fix4_exclude_empty_gold_and_workspace_scratch_tasks():
    tasks = [
        {
            "instance_id": "valid_1",
            "repo": "fmtlib/fmt",
            "language": "cpp",
            "gold_context": [{"file": "/workspace/fmt/src/format.cc", "start_line": 1, "end_line": 3}],
        },
        {
            "instance_id": "empty_gold_1",
            "repo": "org/r",
            "language": "python",
            "gold_context": [],
        },
        {
            "instance_id": "empty_gold_json_str",
            "repo": "org/r",
            "language": "python",
            "gold_context": "[]",
        },
        {
            "instance_id": "scratch_bare",
            "repo": "fmtlib/fmt",
            "language": "cpp",
            "gold_context": [{"file": "/workspace/reproduce.cpp", "start_line": 1, "end_line": 5}],
        },
        {
            "instance_id": "scratch_dir",
            "repo": "org/r",
            "language": "python",
            "gold_context": [{"file": "/workspace/scratch/repro.py", "start_line": 1, "end_line": 2}],
        },
    ]
    preds = [
        {
            "task_id": "valid_1",
            "arm": "a",
            "status": "ok",
            "pred_files": ["src/format.cc"],
            "pred_spans": [{"file": "src/format.cc", "start_line": 1, "end_line": 3}],
            "pack_candidates": [_cand("src/format.cc", total_lines=3, desired_mode="full", full=50)],
        }
    ]
    report = score_contextbench_cohort(tasks, preds, declared_arms=["a"])
    assert report["excluded_empty_gold_count"] == 2
    assert report["excluded_empty_gold_tasks"] == ["empty_gold_1", "empty_gold_json_str"]
    assert report["excluded_scratch_count"] == 2
    assert report["excluded_scratch_tasks"] == ["scratch_bare", "scratch_dir"]
    assert report["excluded_scratch_paths"] == {
        "scratch_bare": ["/workspace/reproduce.cpp"],
        "scratch_dir": ["/workspace/scratch/repro.py"],
    }
    assert report["full_cohort"]["eligible_task_ids"] == ["valid_1"]
    assert report["resolvable_only"]["eligible_task_ids"] == ["valid_1"]
    assert is_workspace_scratch_path("/workspace/fmt/src/format.cc", repo="fmtlib/fmt") is False
    assert is_workspace_scratch_path("/workspace/reproduce.cpp", repo="fmtlib/fmt") is True

    with pytest.raises(ScoringInputError, match="no eligible tasks"):
        score_contextbench_cohort([tasks[1], tasks[3]], [], declared_arms=["a"])


def test_fix5_unresolvable_path_flagged_reports_both_full_and_resolvable_only():
    tasks = [
        {
            "instance_id": "resolvable_task",
            "language": "python",
            "gold_context": [{"file": "src/a.py", "start_line": 1, "end_line": 4}],
        },
        {
            "instance_id": "missing_checkout_file",
            "language": "python",
            "gold_context": [{"file": "src/missing_at_commit.py", "start_line": 1, "end_line": 4}],
        },
        {
            "instance_id": "unsafe_traversal",
            "language": "python",
            "gold_context": [{"file": "../outside_repo.py", "start_line": 1, "end_line": 4}],
        },
    ]
    preds = [
        {
            "task_id": "resolvable_task",
            "arm": "a",
            "status": "ok",
            "pred_files": ["src/a.py"],
            "pred_spans": [{"file": "src/a.py", "start_line": 1, "end_line": 4}],
            "pack_candidates": [_cand("src/a.py", total_lines=4)],
        },
        {
            "task_id": "missing_checkout_file",
            "arm": "a",
            "status": "ok",
            "pred_files": ["src/other.py"],
            "pred_spans": [{"file": "src/other.py", "start_line": 1, "end_line": 4}],
            "pack_candidates": [_cand("src/other.py", total_lines=4)],
        },
        {
            "task_id": "unsafe_traversal",
            "arm": "a",
            "status": "ok",
            "pred_files": ["src/other.py"],
            "pred_spans": [{"file": "src/other.py", "start_line": 1, "end_line": 4}],
            "pack_candidates": [_cand("src/other.py", total_lines=4)],
        },
    ]
    repo_files = {
        "resolvable_task": {"src/a.py"},
        "missing_checkout_file": {"src/other.py"},
        "unsafe_traversal": {"src/other.py"},
    }
    report = score_contextbench_cohort(
        tasks, preds, declared_arms=["a"], repo_files_by_task=repo_files
    )
    assert report["unresolvable_path_flagged_count"] == 2
    assert report["unresolvable_path_flagged_tasks"] == ["missing_checkout_file", "unsafe_traversal"]
    assert report["unresolvable_gold_paths_by_task"] == {
        "missing_checkout_file": ["src/missing_at_commit.py"],
        "unsafe_traversal": ["../outside_repo.py"],
    }
    # Full cohort includes all 3 tasks (recall = 1/3); resolvable_only includes only 1 (recall = 1.0).
    assert report["full_cohort"]["eligible_task_count"] == 3
    assert report["resolvable_only"]["eligible_task_count"] == 1
    assert _scope(report["full_cohort"], "a", "discovery")["metrics_macro"]["file_recall"]["value"] == pytest.approx(1 / 3)
    assert _scope(report["resolvable_only"], "a", "discovery")["metrics_macro"]["file_recall"]["value"] == pytest.approx(1.0)
    per_task = {
        row["task_id"]: row
        for row in _scope(report["full_cohort"], "a", "discovery")["per_task"]
    }
    assert per_task["missing_checkout_file"]["unresolvable_path_flagged"] is True
    assert per_task["unsafe_traversal"]["unresolvable_path_flagged"] is True
    assert per_task["resolvable_task"]["unresolvable_path_flagged"] is False


def test_fix6_prefix_strip_preserves_dotfiles_and_fixes_lstrip_bug():
    cases = [
        ("./.github/workflows/ci.yml", None, ".github/workflows/ci.yml"),
        ("./.env.example", None, ".env.example"),
        ("/workspace/org__app__0.1/.github/workflows/ci.yml", "org/app", ".github/workflows/ci.yml"),
        ("/workspace/app/./.config//settings.py", "org/app", ".config/settings.py"),
        ("/testbed/.pre-commit-config.yaml", None, ".pre-commit-config.yaml"),
    ]
    for raw, repo, expected in cases:
        assert normalize_contextbench_path(raw, repo=repo) == expected

    # Prove shipped lstrip("./") bug mangles dot-paths:
    assert shipped_lstrip_bug_normalize("./.github/workflows/ci.yml") == "github/workflows/ci.yml"
    assert shipped_lstrip_bug_normalize("./.env.example") == "env.example"

    for unsafe in ("../secret.py", "src/../secret.py", "/etc/passwd", "a\\b.py", "C:/a.py", "a\x00b"):
        with pytest.raises(ScoringInputError):
            normalize_contextbench_path(unsafe)


def test_fix7_drop_editloc_gold_patch_fallback_fail_closed():
    tasks = [
        {
            "instance_id": "t1",
            "language": "python",
            "gold_context": [{"file": "pkg/mod.py", "start_line": 10, "end_line": 20}],
            "patch_spans": [{"file": "pkg/mod.py", "start_line": 10, "end_line": 20}],
        }
    ]
    preds = [
        {
            "task_id": "t1",
            "arm": "files-only",
            "status": "ok",
            "pred_files": ["pkg/mod.py"],
            "pred_spans": [],
            "pack_candidates": [],
        }
    ]
    with pytest.raises(EditLocFallbackForbiddenError):
        score_contextbench_cohort(
            tasks, preds, declared_arms=["files-only"], allow_editloc_gold_fallback=True
        )
    report = score_contextbench_cohort(tasks, preds, declared_arms=["files-only"])
    assert report["editloc_gold_fallback_disabled"] is True
    disc = _scope(report["full_cohort"], "files-only", "discovery")
    assert disc["metrics_macro"]["file_recall"]["value"] == 1.0
    assert disc["metrics_macro"]["line_recall"]["value"] == 0.0
    assert disc["metrics_macro"]["line_precision"]["value"] == 0.0
    assert disc["metrics_macro"]["line_f1"]["value"] == 0.0


def test_fix8_cpp_header_classification_symbol_omission_and_1x_2x_4x_budgets():
    cpp_header = "namespace fmt { template<typename T> class box { public: T v; }; }"
    c_header = "int plain_c_api(int x);"
    assert classify_header_language("include/fmt/core.h", task_language="cpp") == "cpp"
    assert classify_header_language("include/fmt/core.h", content=cpp_header) == "cpp"
    assert classify_header_language("include/fmt/core.h", task_language="c", content=cpp_header) == "cpp"
    assert classify_header_language("include/c_api.h", task_language="c", content=c_header) == "c"
    assert classify_header_language("include/unknown.h") == "c_or_cpp"
    assert classify_header_language("src/main.cpp") == "cpp"
    assert classify_header_language("src/main.c") == "c"
    assert classify_header_language("src/main.py") == "python"

    assert should_omit_symbol_metric("cpp") is True
    assert should_omit_symbol_metric("c") is True
    assert should_omit_symbol_metric(None, ["include/core.h"]) is True
    assert should_omit_symbol_metric("python", ["src/app.py"]) is False

    tasks = [
        {
            "instance_id": "cpp_task",
            "repo": "fmtlib/fmt",
            "language": "cpp",
            "gold_context": [
                {"file": "include/fmt/core.h", "start_line": 1, "end_line": 5, "content": cpp_header},
                {"file": "src/format.cpp", "start_line": 1, "end_line": 10},
            ],
        },
        {
            "instance_id": "py_task",
            "language": "python",
            "gold_context": [{"file": "pkg/a.py", "start_line": 1, "end_line": 4}],
        },
    ]
    preds = [
        {
            "task_id": "cpp_task",
            "arm": "lex",
            "status": "ok",
            "pred_files": ["include/fmt/core.h", "src/format.cpp"],
            "pred_spans": [
                {"file": "include/fmt/core.h", "start_line": 1, "end_line": 5},
                {"file": "src/format.cpp", "start_line": 1, "end_line": 10},
            ],
            "pack_candidates": [
                _cand("include/fmt/core.h", full=1200, slices=1200, codemap=1200,
                      ranges=((1, 5),), total_lines=5, desired_mode="full"),
                _cand("src/format.cpp", full=3500, slices=3500, codemap=3500,
                      ranges=((1, 10),), total_lines=10, desired_mode="full"),
            ],
        },
        {
            "task_id": "py_task",
            "arm": "lex",
            "status": "ok",
            "pred_files": ["pkg/a.py"],
            "pred_spans": [{"file": "pkg/a.py", "start_line": 1, "end_line": 4}],
            "pack_candidates": [
                _cand("pkg/a.py", full=5000, slices=500, codemap=100,
                      ranges=((1, 4),), total_lines=100, desired_mode="slices"),
            ],
        },
    ]
    report = score_contextbench_cohort(tasks, preds, declared_arms=["lex"])
    assert report["header_language_classifications"] == {
        "cpp_task": {"include/fmt/core.h": "cpp"}
    }
    fc = report["full_cohort"]
    assert fc["symbol_metric_omitted_task_ids"] == ["cpp_task"]

    # Check 1x (2000), 2x (4000), 4x (8000) budget progression on cpp_task + py_task.
    s_raw = _scope(fc, "lex", "discovery", None)
    s_1x = _scope(fc, "lex", "packed", 2000)
    s_2x = _scope(fc, "lex", "packed", 4000)
    s_4x = _scope(fc, "lex", "packed", 8000)
    assert s_1x["budget_label"] == "1x"
    assert s_2x["budget_label"] == "2x"
    assert s_4x["budget_label"] == "4x"
    assert s_raw["metrics_macro"]["file_recall"]["value"] == pytest.approx(1.0)
    # At 1x (2000), include/fmt/core.h (1200) fits, src/format.cpp (3500) does not -> cpp file_recall=0.5, macro=(0.5+1.0)/2=0.75
    assert s_1x["metrics_macro"]["file_recall"]["value"] == pytest.approx(0.75)
    # At 2x (4000), 1200 + 3500 = 4700 > 4000, so src/format.cpp still excluded -> 0.75
    assert s_2x["metrics_macro"]["file_recall"]["value"] == pytest.approx(0.75)
    # At 4x (8000), 4700 <= 8000 -> both fit -> 1.0
    assert s_4x["metrics_macro"]["file_recall"]["value"] == pytest.approx(1.0)

    cpp_row = next(r for r in s_1x["per_task"] if r["task_id"] == "cpp_task")
    assert cpp_row["symbol_metric_omitted"] is True
    assert cpp_row["symbol_metrics"] is None
    assert cpp_row["symbol_metric_reason"] == "omitted_for_c_cpp"


def test_deterministic_smoke_eval_real_discover_and_pack_proves_all_eight_fixes(tmp_path: Path):
    smoke = run_deterministic_smoke_eval(workspace_root=tmp_path / "smoke_ws")
    report = smoke["report"]
    audit = smoke["shipped_scorer_bug_audit"]

    assert report["schema"] == "epyc.dcp10.contextbench_scorer_report.v1"
    assert report["aggregation"] == "macro_per_task"
    assert report["editloc_gold_fallback_disabled"] is True
    assert report["budgets"] == [2000, 4000, 8000]
    assert report["excluded_empty_gold_tasks"] == ["smoke__python__empty_gold"]
    assert report["excluded_scratch_tasks"] == ["smoke__cpp__workspace_scratch"]
    assert report["unresolvable_path_flagged_tasks"] == ["smoke__python__unresolvable_flag"]
    assert report["header_language_classifications"] == {
        "smoke__cpp__header_classification": {"include/fmt/core.h": "cpp"}
    }

    fc = report["full_cohort"]
    ro = report["resolvable_only"]
    assert fc["eligible_task_count"] == 5
    assert ro["eligible_task_count"] == 4
    assert fc["symbol_metric_omitted_task_ids"] == ["smoke__cpp__header_classification"]

    # Real discover_candidates + pack_to_budget spans produce distinct 1x / 2x / 4x scores
    s_1x = _scope(fc, "task-root-lexical", "packed", 2000)["metrics_macro"]
    s_2x = _scope(fc, "task-root-lexical", "packed", 4000)["metrics_macro"]
    s_4x = _scope(fc, "task-root-lexical", "packed", 8000)["metrics_macro"]
    assert s_1x["file_precision"]["value"] > s_2x["file_precision"]["value"] > s_4x["file_precision"]["value"]

    # files-only-no-spans arm fails closed on lines (0.0), whereas shipped audit triggers EditLoc fallback
    no_spans_disc = _scope(fc, "files-only-no-spans", "discovery")["metrics_macro"]
    assert no_spans_disc["file_recall"]["value"] > 0.0
    assert no_spans_disc["line_recall"]["value"] == 0.0
    assert no_spans_disc["line_precision"]["value"] == 0.0
    assert no_spans_disc["line_f1"]["value"] == 0.0

    # Verify all 8 shipped-scorer bugs were caught in audit
    lex_audit = audit["task-root-lexical"]
    assert lex_audit["empty_gold_vacuous_1_tasks"] == ["smoke__python__empty_gold"]
    assert lex_audit["scratch_tasks_not_excluded"] == ["smoke__cpp__workspace_scratch"]
    assert lex_audit["dropped_error_tasks"] == ["smoke__python__no_context_extracted"]
    assert lex_audit["dot_path_manglings"][0]["shipped"] == "github/workflows/ci.yml"
    assert lex_audit["cpp_headers_forced_c"] == ["/workspace/fmt/include/fmt/core.h"]
    assert audit["files-only-no-spans"]["editloc_gold_fallback_triggered"] == [
        "smoke__python__macro_vs_micro"
    ]


def test_run_task_discovery_and_pack_with_checkout_and_cli(tmp_path: Path):
    repo = tmp_path / "mini_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "alpha.py").write_text(
        "def alpha_target_fn(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    task = {
        "instance_id": "mini_1",
        "language": "python",
        "problem_statement": "alpha_target_fn",
        "gold_context": [{"file": "src/alpha.py", "start_line": 1, "end_line": 2}],
    }
    pred = run_task_discovery_and_pack(task, repo_root=repo, arm="lex")
    assert pred["status"] == "ok"
    assert pred["pred_files"] == ["src/alpha.py"]
    assert [p["budget_tokens"] for p in pred["pack_plans"]] == [2000, 4000, 8000]

    out_path = tmp_path / "smoke_out.json"
    rc = main(["--smoke", "--output", str(out_path)])
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["smoke_schema"] == "epyc.dcp10.smoke_eval.v1"

    tasks_jsonl = tmp_path / "tasks.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    cli_out = tmp_path / "cli_score.json"
    tasks_jsonl.write_text(json.dumps(task) + "\n", encoding="utf-8")
    preds_jsonl.write_text(
        json.dumps({
            "task_id": pred["task_id"],
            "arm": "lex",
            "status": pred["status"],
            "pred_files": pred["pred_files"],
            "pred_spans": pred["pred_spans"],
            "pack_candidates": pred["pack_candidates"],
        }) + "\n",
        encoding="utf-8",
    )
    rc2 = main([
        "--tasks", str(tasks_jsonl),
        "--predictions", str(preds_jsonl),
        "--arms", "lex",
        "--output", str(cli_out),
    ])
    assert rc2 == 0
    scored = json.loads(cli_out.read_text(encoding="utf-8"))
    assert scored["full_cohort"]["eligible_task_count"] == 1
    assert classify_task_hygiene(task, checkout_root=repo).unresolvable_path_flagged is False
