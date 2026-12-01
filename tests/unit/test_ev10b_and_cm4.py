"""Unit tests for EV-10b surrogate-verifier producer wiring and CM-4 offline evaluation."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.benchmark.codemode_ab import cm4_eval
from src.features import Features, _REGISTRY_BY_NAME, get_features, reset_features
from src.flag_env import reset_cache as reset_flag_cache

AUTOPILOT_DIR = Path(__file__).resolve().parents[2] / "scripts" / "autopilot"
if str(AUTOPILOT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOPILOT_DIR))

import eval_tower as et  # noqa: E402
import surrogate_verifier as sv  # noqa: E402

coverage_report = importlib.import_module("eval_task_coverage_report")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_runtime_flags.json"))
    for key in (
        sv.FLAG_ENV,
        "ORCHESTRATOR_FEATURE_AUTOPILOT_SURROGATE_VERIFIER",
        "AUTOPILOT_SURROGATE_VERIFIER_MODEL",
        "ORCHESTRATOR_REPL_CLASSIFY",
        "ORCHESTRATOR_REPL_CLASSIFY_BUDGET",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_REPLAY_RECORDING", "0")
    reset_features()
    reset_flag_cache()
    yield
    reset_features()
    reset_flag_cache()


# ── EV-10b: Feature flag & cross-family fail-closed checks ─────────────────


def test_ev10b_flag_defaults_false_and_respects_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _REGISTRY_BY_NAME["autopilot_surrogate_verifier"]
    assert spec.default_test is False
    assert spec.default_prod is False
    assert spec.env_name == "AUTOPILOT_SURROGATE_VERIFIER"
    assert Features().autopilot_surrogate_verifier is False
    assert sv.surrogate_verifier_enabled() is False

    monkeypatch.setenv("AUTOPILOT_SURROGATE_VERIFIER", "1")
    reset_features()
    reset_flag_cache()
    assert sv.surrogate_verifier_enabled() is True
    assert get_features().autopilot_surrogate_verifier is True


def test_ev10b_cross_family_enforced_fail_closed_before_session() -> None:
    calls = 0

    def verifier(_task: Any) -> list[bool]:
        nonlocal calls
        calls += 1
        return [True]

    # Same family (Qwen vs Qwen) rejected fail-closed without calling verifier_session.
    with pytest.raises(ValueError, match="same-family"):
        sv.run_surrogate_verification(
            [{"qid": "q1", "prompt": "p", "answer": "a", "generator_model": "Qwen3.8-27B-Q8_0"}],
            verifier_session=verifier,
            verifier_model="Qwen3.6-35B-A3B",
            cross_family_fn=et.check_cross_family,
        )
    assert calls == 0

    # Unknown family rejected fail-closed.
    with pytest.raises(ValueError, match="same-family"):
        sv.run_surrogate_verification(
            [{"qid": "q1", "prompt": "p", "answer": "a", "generator_model": "custom-unlisted"}],
            verifier_session=verifier,
            verifier_model="Gemma-4-26B-A4B",
            cross_family_fn=et.check_cross_family,
        )
    assert calls == 0

    # Different known families succeed.
    batch = sv.run_surrogate_verification(
        [{"qid": "q1", "prompt": "p", "answer": "a", "generator_model": "Qwen3.8-27B-Q8_0"}],
        verifier_session=verifier,
        verifier_model="Gemma-4-26B-A4B",
        cross_family_fn=et.check_cross_family,
    )
    assert calls == 1
    assert batch.accepted is True
    assert batch.cross_family_verified is True


def test_ev10b_strips_ground_truth_oracle_fields_from_verifier_session() -> None:
    seen_keys: set[str] = set()

    def verifier(task: Any) -> list[dict[str, Any]]:
        seen_keys.update(task.keys())
        return [{"name": "non_empty", "passed": bool(task.get("answer"))}]

    res = sv.verify_task_surrogate(
        {
            "qid": "leak-1",
            "prompt": "Compute 2+2",
            "answer": "4",
            "expected": "4",
            "expected_contains": ["4"],
            "expected_output": "4",
            "oracle_pass": True,
            "oracle_score": 1.0,
            "ground_truth": "4",
            "ground_truth_note": "secret",
            "test_cases": ["assert f() == 4"],
            "scoring_config": {"secret": True},
        },
        generator_model="Qwen3.8-27B-Q8_0",
        verifier_model="Gemma-4-26B-A4B",
        verifier_session=verifier,
        oracle_pass=True,
        cross_family_fn=et.check_cross_family,
        leak_constrained=True,
    )
    assert res.feedback.accepted is True
    for forbidden in (
        "expected",
        "expected_contains",
        "expected_output",
        "oracle_pass",
        "oracle_score",
        "ground_truth",
        "ground_truth_note",
        "test_cases",
        "scoring_config",
    ):
        assert forbidden not in seen_keys
    assert {"qid", "prompt", "answer"} <= seen_keys


def test_ev10b_oracle_arbitration_and_opaque_bit_projection() -> None:
    # 1. Anti-overfit oracle conflict: surrogate passes (1.0), oracle fails (False).
    conflict = sv.verify_task_surrogate(
        {"qid": "q-conflict", "prompt": "p", "answer": "wrong"},
        generator_model="Qwen3.8-27B-Q8_0",
        verifier_model="Llama-3.3-70B",
        verifier_session=lambda _t: [True, True],
        oracle_pass=False,
        cross_family_fn=et.check_cross_family,
    )
    assert conflict.proxy_reward == 1.0
    assert conflict.feedback.opaque_only is True
    assert conflict.feedback.accepted is False
    assert conflict.authoritative_pass is False
    # Author path receives ONLY opaque correctness bit even if opaque_bit_only=False.
    assert conflict.to_author_dict(opaque_bit_only=False) == {
        "qid": "q-conflict",
        "correct": False,
        "opaque_only": True,
    }

    # 2. Surrogate finds assertion failure (0.5) while ground-truth oracle passes (True).
    dense = sv.verify_task_surrogate(
        {"qid": "q-dense", "prompt": "p", "answer": "ok"},
        generator_model="Qwen3.8-27B-Q8_0",
        verifier_model="Llama-3.3-70B",
        verifier_session=lambda _t: [
            {"name": "edge_case", "passed": False, "detail": "missing edge guard"},
            {"name": "format", "passed": True},
        ],
        oracle_pass=True,
        cross_family_fn=et.check_cross_family,
    )
    assert dense.proxy_reward == 0.5
    assert dense.feedback.dense_feedback is True
    assert dense.authoritative_pass is True  # oracle remains authoritative
    assert dense.to_author_dict(opaque_bit_only=True) == {
        "qid": "q-dense",
        "correct": True,
        "opaque_only": True,
    }
    dense_author = dense.to_author_dict(opaque_bit_only=False)
    assert dense_author["dense_feedback"] is True
    assert dense_author["failed_assertions"] == [
        {"name": "edge_case", "detail": "missing edge guard"}
    ]


def test_ev10b_eval_tower_hook_and_coverage_report_producer_consumer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "instrument_ledger.json"
    monkeypatch.setattr(et, "_INSTRUMENT_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(et, "_DATASET_SHA_BY_CORE_ID", {})

    q_prompt = "2+2?"
    stable_qid = coverage_report._stable_question_qid("math", q_prompt)
    pool_path = tmp_path / "question_pool.jsonl"
    pool_path.write_text(
        "\n".join(
            [
                json.dumps({"__pool_metadata__": True, "total_questions": 1}),
                json.dumps({"id": "m1", "suite": "math", "tier": 1, "prompt": q_prompt}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sample_questions = [
        {
            "id": "m1",
            "qid": stable_qid,
            "suite": "math",
            "tier": 1,
            "prompt": q_prompt,
            "expected": "4",
            "scoring_method": "exact_match",
        }
    ]
    tower = et.EvalTower(url="http://127.0.0.1:9999")
    monkeypatch.setattr(tower, "_load_pool", lambda: list(sample_questions))
    monkeypatch.setattr(
        et,
        "_sample_tier_stratified_eval_questions",
        lambda pool, n, rng, **_kw: (list(sample_questions), {"actual_n": 1}),
    )

    state = {"oracle": True, "assertions": [True, True]}

    def fake_eval_batch(questions, _client, **_kw):
        return et._EvalBatchResults(
            [
                et.QuestionResult(
                    question_id="m1",
                    suite="math",
                    prompt=q_prompt,
                    expected="4",
                    qid=stable_qid,
                    answer="4" if state["oracle"] else "5",
                    correct=state["oracle"],
                    route_used="Qwen3.8-27B-Q8_0",
                    scoring_method="exact_match",
                    disposition="scored",
                )
            ],
            sidecar_persistence={"archive_status": "not_applicable"},
        )

    monkeypatch.setattr(tower, "_eval_batch", fake_eval_batch)

    session_calls = 0

    class _CrossFamilyVerifier:
        model_identity = "Gemma-4-26B-A4B"

        def verify(self, task: dict[str, Any]) -> list[bool]:
            nonlocal session_calls
            session_calls += 1
            assert "expected" not in task
            return list(state["assertions"])

    # 1. Default OFF: verifier never runs, quality unchanged, no surrogate_feedback emitted.
    off_res = tower.eval_t1(n=1, seed=42, trial_id=1, surrogate_verifier=_CrossFamilyVerifier())
    assert session_calls == 0
    assert "surrogate_feedback" not in off_res.details
    assert off_res.quality == pytest.approx(3.0)

    # 2. Enabled: run 3 trials (dense, accepted, oracle_conflict) and feed straight to coverage report.
    monkeypatch.setenv("AUTOPILOT_SURROGATE_VERIFIER", "1")
    reset_features()
    reset_flag_cache()

    scenarios = [
        (10, True, [True, False]),   # dense_feedback (0.5)
        (11, True, [True, True]),    # accepted (1.0)
        (12, False, [True, True]),   # opaque_only oracle conflict (1.0, oracle False)
    ]
    journal_rows: list[dict[str, Any]] = []
    for tid, oracle_ok, assertions in scenarios:
        state["oracle"] = oracle_ok
        state["assertions"] = assertions
        res = tower.eval_t1(n=1, seed=42, trial_id=tid, surrogate_verifier=_CrossFamilyVerifier())
        assert "surrogate_feedback" in res.details
        # Ground-truth oracle remains authoritative for EvalResult.quality.
        assert res.quality == pytest.approx(3.0 if oracle_ok else 0.0)
        journal_rows.append(
            {
                "trial_id": tid,
                "eval_details": {
                    "question_results": list(res.question_results),
                    "details": res.details,
                },
            }
        )

    assert session_calls == 3

    journal_path = tmp_path / "autopilot_journal.jsonl"
    journal_path.write_text(
        "\n".join(json.dumps(row) for row in journal_rows) + "\n",
        encoding="utf-8",
    )

    report = coverage_report.build_report(
        journal_paths=[journal_path],
        pool_path=pool_path,
        fold_supersessions=False,
    )
    surrogate = report["surrogate_verifier"]
    assert surrogate["rows"] == 3
    assert surrogate["accepted"] == 1
    assert surrogate["dense_feedback"] == 1
    assert surrogate["opaque_only"] == 1
    assert surrogate["proxy_reward_rows"] == 3
    assert surrogate["avg_proxy_reward"] == 0.8333
    assert surrogate["trial_id_min"] == 10
    assert surrogate["trial_id_max"] == 12
    assert surrogate["status"] == "oracle_conflict"

    markdown = coverage_report.render_markdown(report)
    assert "Surrogate Verifier Feedback" in markdown
    assert "Opaque-only oracle conflicts: `1`" in markdown

    # 3. Same-family verifier fails closed inside EvalTower hook too.
    with pytest.raises(ValueError, match="same-family"):
        tower.eval_t1(
            n=1,
            seed=42,
            trial_id=13,
            surrogate_verifier=lambda _t: [True],
            surrogate_verifier_model="Qwen3.6-35B-A3B",
        )


def test_ev10b_eval_t2_hook_respects_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ledger_path = tmp_path / "instrument_ledger.json"
    monkeypatch.setattr(et, "_INSTRUMENT_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(et, "_DATASET_SHA_BY_CORE_ID", {})

    q = {
        "id": "t2-1",
        "qid": "math:t2-1",
        "suite": "math",
        "tier": 2,
        "prompt": "Solve x+1=2",
        "expected": "1",
        "scoring_method": "exact_match",
    }
    tower = et.EvalTower(url="http://127.0.0.1:9999")
    monkeypatch.setattr(tower, "_load_pool", lambda: [dict(q)])
    monkeypatch.setattr(et, "_sample_scoreable_eval_questions", lambda *_a, **_kw: [dict(q)])
    monkeypatch.setattr(
        tower,
        "_eval_batch",
        lambda *_a, **_kw: et._EvalBatchResults(
            [
                et.QuestionResult(
                    question_id="t2-1",
                    suite="math",
                    prompt=q["prompt"],
                    expected="1",
                    qid="math:t2-1",
                    answer="1",
                    correct=True,
                    route_used="Qwen3.8-27B-Q8_0",
                    scoring_method="exact_match",
                    disposition="scored",
                )
            ],
            sidecar_persistence={"archive_status": "not_applicable"},
        ),
    )

    off = tower.eval_t2(n=1, seed=42, surrogate_verifier=lambda _t: [True], surrogate_verifier_model="Gemma-4-26B-A4B")
    assert "surrogate_feedback" not in off.details

    monkeypatch.setenv("AUTOPILOT_SURROGATE_VERIFIER", "1")
    reset_features()
    reset_flag_cache()
    on = tower.eval_t2(n=1, seed=42, surrogate_verifier=lambda _t: [True], surrogate_verifier_model="Gemma-4-26B-A4B")
    assert on.details["surrogate_feedback"]["accepted"] is True
    assert on.details["surrogate_feedback"]["proxy_reward"] == 1.0


# ── CM-4: Offline Jev-techniques + REPL-retrieval vs in-prompt benchmark ───


def test_cm4_caps_and_truncation_enforced() -> None:
    caps = cm4_eval.verify_cm4_caps()
    assert caps["max_items_per_call"] == 200
    assert caps["default_session_budget"] == 2000
    assert caps["max_item_chars"] == 4000
    assert caps["classify_max_items"] == 500
    assert caps["per_call_200_accepted"] is True
    assert caps["per_call_201_rejected"] == {
        "route_classify": True,
        "risk_bands": True,
        "q_scores": True,
    }
    assert caps["session_budget_2000_exhausted_on_2001"] is True
    assert caps["item_char_cap_4000_truncated"] is True
    assert caps["classify_501_rejected"] is True
    assert caps["all_caps_verified"] is True


def test_cm4_offline_n20_n100_n500_benchmark_and_design_comparison() -> None:
    report = cm4_eval.run_cm4_benchmark(ns=(20, 100, 500), seed=42)
    assert report["flag"] == "ORCHESTRATOR_REPL_CLASSIFY"
    assert report["flag_default"] is False
    assert report["ns"] == [20, 100, 500]
    assert report["all_checks_passed"] is True

    jev = report["jev_typed_decision_overhead"]
    assert jev["jev_value_only_prompt_tokens"] < jev["full_schema_prompt_tokens"]
    assert jev["prompt_tokens_saved_per_item"] > 0

    by_n = {row["n"]: row for row in report["by_n"]}
    assert set(by_n) == {20, 100, 500}
    assert (
        by_n[20]["prompt_tokens"]["in_prompt_tokens"]
        < by_n[100]["prompt_tokens"]["in_prompt_tokens"]
        < by_n[500]["prompt_tokens"]["in_prompt_tokens"]
    )
    for n, row in by_n.items():
        pt = row["prompt_tokens"]
        assert pt["repl_classify_tokens"] < pt["in_prompt_tokens"]
        assert pt["repl_retrieval_tokens"] < pt["in_prompt_tokens"]
        assert row["all_schemas_stable"] is True
        assert row["jev_classify"]["none_count"] == 0
        assert row["jev_classify"]["offline_stub_accuracy"] == 1.0
        assert row["route_classify"]["trinity_role_accuracy"] == 1.0
        assert row["q_scores"]["non_empty_rate"] == 1.0
        assert row["calls_per_deterministic_classifier"] == (1 if n <= 200 else 3)

    assert by_n[500]["prompt_tokens"]["classify_pct_reduction"] > 80.0
    assert by_n[500]["prompt_tokens"]["retrieval_pct_reduction"] > 80.0

    options = report["design_evaluation"]["options"]
    assert [o["option_id"] for o in options] == [
        "in_prompt_n_items",
        "repl_jev_classify",
        "repl_retrieval_deterministic",
    ]
    # Clean strict-JSON serialization check
    dumped = json.dumps(report, allow_nan=False)
    assert len(dumped) > 1000
