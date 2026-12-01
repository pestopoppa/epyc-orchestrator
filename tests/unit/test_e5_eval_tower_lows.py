"""Dedicated regression tests for all 12 E5 EvalTower LOWs sweep items.

Items covered (eval-tower-program.md E5):
  1. ET-8     — watchdog=0 fail-fast (serial + concurrent)
  2. ET-15    — suite-health freshness bound + stat-race guard
  3. ET-14    — on_question thread-contract note + serialized callback + locked tap write
  4. DRIFT-4  — lazy rlvr_tiers facade in src/autopilot_core/__init__.py
  5. SCORE-20 — AUROC label guard (banker's rounding, 2-distinct conf, NaN/non-binary)
  6. SCORE-22 — cross-family gate receives resolved physical MODEL name, not role string
  7. QID-2    — single shared _stable_question_qid + id-mutability contract
  8. QID-3    — duplicate-qid accounting in paired vectors & designed-core lookup
  9. ET-9     — seed-driven replacement draw for unscoreable items
 10. ET-13    — honest routing buckets (unrecognized routes stay unknown, not frontdoor)
 11. SEA-1    — explicit unknown_partition_count / unknown_partitions in SEAGym views
 12. ET-12    — fixed progressive_eval T0 -> T1 -> T2 Pareto-candidate contract
"""

from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "scripts" / "autopilot", REPO_ROOT / "scripts" / "benchmark"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import autopilot_tui  # noqa: E402
import core_v2_select  # noqa: E402
import eval_task_coverage_report  # noqa: E402
import eval_tower  # noqa: E402
import eval_tower_seagym_views as seagym_views  # noqa: E402
import paired_stats  # noqa: E402
import src.autopilot_core.question_identity as question_identity  # noqa: E402
import src.autopilot_core.verification_families as vf  # noqa: E402
from eval_tower import EvalTower, QuestionResult  # noqa: E402
from safety_gate import EvalResult  # noqa: E402
from src.llm_primitives.stat_tests import compute_calibration_metrics, roc_auc  # noqa: E402


# ── 1. ET-8: watchdog=0 fail-fast ──────────────────────────────────────────


def test_et8_watchdog_zero_fails_fast_serial(monkeypatch) -> None:
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", "1")
    monkeypatch.setenv("AUTOPILOT_EVAL_NO_PROGRESS_TIMEOUT_S", "0")
    monkeypatch.setenv("AUTOPILOT_EVAL_ORPHAN_DRAIN_TIMEOUT_S", "0.01")
    release = threading.Event()
    tower = EvalTower(timeout=5)

    def fake_eval_question(q: dict, _client: object) -> QuestionResult:
        release.wait(5.0)
        return QuestionResult(
            question_id=str(q["id"]),
            suite="unit",
            prompt=str(q["id"]),
            expected="ok",
            correct=True,
        )

    monkeypatch.setattr(tower, "_eval_question", fake_eval_question)
    started = time.monotonic()
    try:
        results = tower._eval_batch(
            [{"id": "q0"}, {"id": "q1"}],
            client=object(),  # type: ignore[arg-type]
            label="et8-serial",
        )
    finally:
        release.set()
    elapsed = time.monotonic() - started

    assert elapsed < 2.0, f"watchdog=0 must fail fast, took {elapsed:.2f}s"
    assert results[0].error and results[0].error.startswith("eval_no_progress_timeout:")
    assert results[1].error == "eval_cancelled_after_no_progress_timeout"


def test_et8_watchdog_zero_fails_fast_concurrent(monkeypatch) -> None:
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", "2")
    monkeypatch.setenv("AUTOPILOT_EVAL_NO_PROGRESS_TIMEOUT_S", "0")
    monkeypatch.setenv("AUTOPILOT_EVAL_ORPHAN_DRAIN_TIMEOUT_S", "0.01")
    release = threading.Event()
    tower = EvalTower(timeout=5)

    def fake_generate(q: dict, _client: object) -> "eval_tower._GenOutcome":
        release.wait(5.0)
        return eval_tower._GenOutcome(
            gen_ended_at_s=time.time(),
            final_result=QuestionResult(
                question_id=str(q["id"]),
                suite="unit",
                prompt=str(q["id"]),
                expected="ok",
                correct=True,
            ),
        )

    monkeypatch.setattr(tower, "_generate_question", fake_generate)
    started = time.monotonic()
    try:
        results = tower._eval_batch(
            [{"id": "q0"}, {"id": "q1"}, {"id": "q2"}],
            client=object(),  # type: ignore[arg-type]
            label="et8-concurrent",
        )
    finally:
        release.set()
    elapsed = time.monotonic() - started

    assert elapsed < 2.0, f"watchdog=0 must fail fast, took {elapsed:.2f}s"
    assert results[0].error and results[0].error.startswith("eval_no_progress_timeout:")
    assert results[2].error == "eval_cancelled_after_no_progress_timeout"


# ── 2. ET-15: suite-health freshness bound + stat-race guard ───────────────


def _health_payload(*, generated_at: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "windows": {
            "last_100_trials": {
                "suite_summary": [
                    {
                        "suite": "broken_suite",
                        "artifact_verdict": "artifact",
                        "flags": ["pinned_zero_or_broken"],
                    }
                ]
            }
        }
    }
    if generated_at is not None:
        payload["generated_at"] = generated_at
    return payload


def test_et15_suite_health_freshness_bound_and_stat_race(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AUTOPILOT_SEQ_PROMOTION_SUITE_HEALTH_MAX_AGE_DAYS", raising=False)

    # Stale by mtime (30 days old) -> ignored with status="stale"
    stale_mtime_path = tmp_path / "item_analytics_stale_mtime.json"
    stale_mtime_path.write_text(json.dumps(_health_payload()))
    old_ts = time.time() - (30.0 * 86400.0)
    os.utime(stale_mtime_path, (old_ts, old_ts))
    monkeypatch.setenv("AUTOPILOT_SEQ_PROMOTION_SUITE_HEALTH_PATH", str(stale_mtime_path))
    excluded, info = eval_tower._promotion_excluded_suites_from_health()
    assert excluded == set()
    assert info["status"] == "stale"
    assert info["age_days"] > 14.0
    assert info["max_age_days"] == eval_tower.PROMOTION_EVAL_SUITE_HEALTH_MAX_AGE_DAYS

    # Fresh mtime but stale generated_at (45 days old) -> still rejected as stale
    old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stale_gen_path = tmp_path / "item_analytics_stale_gen.json"
    stale_gen_path.write_text(json.dumps(_health_payload(generated_at=old_iso)))
    monkeypatch.setenv("AUTOPILOT_SEQ_PROMOTION_SUITE_HEALTH_PATH", str(stale_gen_path))
    excluded, info = eval_tower._promotion_excluded_suites_from_health()
    assert excluded == set()
    assert info["status"] == "stale"
    assert info["age_days"] >= 44.0

    # Override max age to 60 days -> now accepted
    monkeypatch.setenv("AUTOPILOT_SEQ_PROMOTION_SUITE_HEALTH_MAX_AGE_DAYS", "60")
    excluded, info = eval_tower._promotion_excluded_suites_from_health()
    assert excluded == {"broken_suite"}
    assert info["status"] == "ok"

    # Discovery with max_age_days skips vanished files (stat race) and stale files
    monkeypatch.delenv("AUTOPILOT_SEQ_PROMOTION_SUITE_HEALTH_PATH", raising=False)
    fresh_path = tmp_path / "item_analytics_fresh.json"
    fresh_path.write_text(json.dumps(_health_payload()))
    vanished_path = tmp_path / "item_analytics_vanished.json"
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: iter([stale_mtime_path, vanished_path, fresh_path]),
    )
    assert eval_tower._latest_promotion_suite_health_path(max_age_days=14.0) == fresh_path
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: iter([stale_mtime_path, vanished_path]),
    )
    assert eval_tower._latest_promotion_suite_health_path(max_age_days=14.0) is None


# ── 3. ET-14: on_question thread-contract note + locked tap write ──────────


def test_et14_on_question_thread_contract_and_locked_serialization(monkeypatch) -> None:
    doc = EvalTower.__init__.__doc__ or ""
    assert "on_question" in doc
    assert "thread" in doc.lower()

    active = 0
    max_active = 0
    calls: list[str] = []
    state_lock = threading.Lock()

    def slow_callback(prompt: str) -> None:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with state_lock:
            calls.append(prompt)
            active -= 1

    monkeypatch.setattr(
        eval_tower,
        "call_orchestrator_forced",
        lambda **_kw: {"answer": "4", "tokens_generated": 1, "model": "fake"},
    )
    tower = EvalTower(on_question=slow_callback)
    threads = [
        threading.Thread(
            target=tower._generate_question,
            args=(
                {
                    "id": f"q{i}",
                    "suite": "math",
                    "prompt": f"prompt-{i}",
                    "expected": "4",
                    "scoring_method": "exact_match",
                },
                object(),
            ),
        )
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
        assert not t.is_alive()

    assert len(calls) == 4
    assert max_active == 1, "EvalTower must serialize on_question across worker threads"

    # Also verify AutoPilotTUI.set_prompt holds its lock across tap file writes.
    entered = threading.Event()
    release = threading.Event()

    def blocked_write(_path: Path, _text: str) -> None:
        entered.set()
        assert release.wait(2.0)

    monkeypatch.setattr(Path, "write_text", blocked_write)
    tui = autopilot_tui.AutoPilotTUI()
    writer = threading.Thread(target=tui.set_prompt, args=("hello",))
    writer.start()
    acquired = False
    try:
        assert entered.wait(2.0)
        acquired = tui._lock.acquire(blocking=False)
        assert not acquired
    finally:
        if acquired:
            tui._lock.release()
        release.set()
        writer.join(2.0)
    assert tui._current_prompt == "hello"


# ── 4. DRIFT-4: lazy rlvr facade ───────────────────────────────────────────


def test_drift4_autopilot_core_lazy_rlvr_facade() -> None:
    probe = """
import sys
import importlib

class BlockRLVR:
    def find_spec(self, fullname, path, target=None):
        if fullname == "src.autopilot_core.rlvr_tiers":
            raise RuntimeError("rlvr_tiers must not be eagerly imported")
        return None

blocker = BlockRLVR()
sys.meta_path.insert(0, blocker)
import src.autopilot_core as core
from src.autopilot_core import tier_specs
assert "src.autopilot_core.rlvr_tiers" not in sys.modules
assert hasattr(tier_specs, "quality_from")
assert "rlvr_reward_from_result" in dir(core)

sys.meta_path.remove(blocker)
fn = core.rlvr_reward_from_result
assert "src.autopilot_core.rlvr_tiers" in sys.modules
from src.autopilot_core.rlvr_tiers import rlvr_reward_from_result as direct_fn
assert fn is direct_fn
print("DRIFT4_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRIFT4_OK" in proc.stdout


# ── 5. SCORE-20: AUROC label guard ─────────────────────────────────────────


def test_score20_auroc_label_guard_and_two_distinct_confidences() -> None:
    # Banker's rounding boundary: round(0.5) == 0 previously killed a valid AUROC.
    boundary = compute_calibration_metrics([0.2, 0.8], [0.0, 0.5])
    assert boundary["auroc"] == pytest.approx(1.0)
    assert roc_auc([0.2, 0.8], [0.0, 0.5]) == pytest.approx(1.0)

    # Valid 2-distinct-confidence binary vector must compute AUROC (not None).
    two_level = compute_calibration_metrics([0.1, 0.9, 0.1, 0.9], [0, 1, 0, 1])
    assert two_level["auroc"] == pytest.approx(1.0)

    # Empty / constant confidence / single-class -> None (never bogus 0.5/NaN).
    assert roc_auc([], []) is None
    assert compute_calibration_metrics([], [])["auroc"] is None
    assert compute_calibration_metrics([0.5, 0.5], [0, 1])["auroc"] is None
    assert compute_calibration_metrics([0.2, 0.8], [1, 1])["auroc"] is None
    assert compute_calibration_metrics([0.2, 0.8], [0, 0])["auroc"] is None

    # Non-binary / out-of-[0, 1] / non-finite labels or scores -> None cleanly.
    for bad_scores, bad_labels in [
        ([0.2, 0.8], [0.0, 2.0]),
        ([0.2, 0.8], [-1.0, 1.0]),
        ([0.2, 0.8], [0.5, 1.5]),
        ([0.2, 0.8], [0.0, float("nan")]),
        ([0.2, float("nan")], [0.0, 1.0]),
        ([0.2, float("inf")], [0.0, 1.0]),
    ]:
        assert roc_auc(bad_scores, bad_labels) is None
        assert compute_calibration_metrics(bad_scores, bad_labels)["auroc"] is None


# ── 6. SCORE-22: cross-family gate gets resolved MODEL name, not role ──────


def test_score22_cross_family_gate_receives_resolved_model_names(monkeypatch) -> None:
    fixture_reg = {
        "roles": {
            "architect_general": {"model": {"name": "Qwen3.8-27B-Q8_0"}},
            "worker_general": {"model": {"name": "Qwen3.8-27B-Q8_0"}},
            "llama_judge_role": {"model": {"name": "Llama-3.1-70B-Instruct"}},
        }
    }
    monkeypatch.setattr(vf, "_registry", lambda: fixture_reg)
    monkeypatch.setattr(vf, "_REGISTRY_CACHE", None)

    seen_pairs: list[tuple[str, str]] = []
    real_status = eval_tower.check_cross_family_status

    def spy_status(gen: str, ver: str) -> tuple[bool, str]:
        seen_pairs.append((gen, ver))
        return real_status(gen, ver)

    monkeypatch.setattr(eval_tower, "check_cross_family_status", spy_status)
    monkeypatch.setenv(
        "AUTOPILOT_RUBRIC_JUDGE_ROLES",
        "worker_general,reviewer,llama_judge_role",
    )
    judge_calls: list[str] = []

    def fake_call(**kwargs: Any) -> dict[str, Any]:
        judge_calls.append(str(kwargs.get("force_role")))
        return {
            "answer": json.dumps(
                {
                    "scores": {
                        "reasoning_trajectory": 0.9,
                        "tool_calls": 0.8,
                        "outline": 0.8,
                        "content_stage": 0.9,
                    }
                }
            )
        }

    monkeypatch.setattr(eval_tower, "call_orchestrator_forced", fake_call)
    tower = EvalTower()
    _scores, source = tower._rubric_scores_for_answer(
        q={"prompt": "explain X", "expected_contains": []},
        answer="detailed explanation",
        generator_model="architect_general",
        tool_events=[],
        client=object(),  # type: ignore[arg-type]
    )

    assert source == "judge"
    assert judge_calls == ["llama_judge_role"]
    assert seen_pairs == [
        ("Qwen3.8-27B-Q8_0", "Qwen3.8-27B-Q8_0"),
        ("Qwen3.8-27B-Q8_0", "reviewer"),
        ("Qwen3.8-27B-Q8_0", "Llama-3.1-70B-Instruct"),
    ]

    # llm_judge labeling path also passes resolved physical model names.
    seen_pairs.clear()

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"answer": "true"}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    outcome = eval_tower._GenOutcome(
        gen_ended_at_s=0.0,
        resp={"model": "architect_general"},
        answer="an unrelated answer",
        error=None,
        tokens=5,
        elapsed=0.01,
        question_id="q-judge",
        suite="unit",
        prompt="p",
        expected="ref",
        stable_qid="qid-judge",
        scoring_method="llm_judge",
        scoring_config={"judge_role": "llama_judge_role"},
        eval_partition="core",
    )
    res = tower._score_generation({"expected": "ref"}, outcome, client=None)
    assert res.judge_independence == "cross_family"
    assert seen_pairs == [("Qwen3.8-27B-Q8_0", "Llama-3.1-70B-Instruct")]


# ── 7. QID-2: single shared _stable_question_qid + id-mutability contract ──


def test_qid2_single_shared_stable_question_qid_and_mutability_doc() -> None:
    assert core_v2_select._stable_question_qid is question_identity.stable_question_qid
    assert (
        eval_task_coverage_report._stable_question_qid
        is question_identity.stable_question_qid
    )
    assert eval_tower._stable_question_qid("math", "2+2?") == (
        question_identity.stable_question_qid("math", "2+2?")
    )

    # Confirm the two duplicate local function definitions are gone from AST.
    for rel in (
        "scripts/autopilot/core_v2_select.py",
        "scripts/autopilot/eval_task_coverage_report.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text())
        local_defs = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_stable_question_qid"
        ]
        assert local_defs == [], f"duplicate _stable_question_qid found in {rel}"

    # Verify id-mutability contract is explicitly documented.
    doc = (question_identity.__doc__ or "").lower()
    assert "mutable" in doc
    assert "prompt" in doc
    assert "positional" in doc


# ── 8. QID-3: duplicate-qid accounting in paired vectors & core lookup ─────


def test_qid3_paired_vectors_account_for_duplicate_qids() -> None:
    profile = {"dataset_sha256": "abc", "test_profile": "p1"}
    arm_a_rows = [
        {"qid": "q1", "suite": "math", "correct": True},
        {"qid": "q1", "suite": "math", "correct": False},
        {"qid": "q2", "suite": "math", "correct": True},
    ]
    arm_b_rows = {1: True, "1": False, "q2": True}
    screen = eval_tower.screen_paired_arms(
        [
            {"label": "A", "profile": profile, "outcomes": arm_a_rows},
            {"label": "B", "profile": profile, "outcomes": arm_b_rows},
        ]
    )
    assert screen["arms"]["A"]["n"] == 2
    assert screen["arms"]["A"]["duplicate_qid_count"] == 1
    assert screen["arms"]["A"]["duplicate_qids"] == {"q1": 1}
    assert screen["arms"]["A"]["asserted_n"] == 3

    assert screen["arms"]["B"]["n"] == 2
    assert screen["arms"]["B"]["duplicate_qid_count"] == 1
    assert screen["arms"]["B"]["duplicate_qids"] == {"1": 1}
    assert screen["arms"]["B"]["asserted_n"] == 3

    # paired_stats.trial_vectors_with_duplicates accounts for per-trial duplicates.
    vectors, duplicates = paired_stats.trial_vectors_with_duplicates(
        [
            {
                "trial_id": 7,
                "eval_details": {
                    "question_results": [
                        {"qid": "q1", "suite": "math", "correct": True},
                        {"qid": "q1", "suite": "math", "correct": False},
                        {"qid": "q2", "suite": "math", "correct": True},
                    ]
                },
            }
        ]
    )
    assert len(vectors[7]) == 2
    assert duplicates == {7: {"q1": 1}}


def test_qid3_designed_core_lookup_rejects_ambiguous_bare_and_cross_suite_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    pool = {
        "math": [
            {
                "id": "shared_1",
                "suite": "math",
                "prompt": "math prompt",
                "expected": "4",
                "scoring_method": "exact_match",
            }
        ],
        "coder": [
            {
                "id": "shared_1",
                "suite": "coder",
                "prompt": "coder prompt",
                "expected": "return 1",
                "scoring_method": "exact_match",
            }
        ],
    }

    def _run_core(rows: list[dict[str, Any]], name: str):
        core_path = tmp_path / f"{name}.jsonl"
        core_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        monkeypatch.setenv("AUTOPILOT_T1_CORE_PATH", str(core_path))
        tower = EvalTower()
        tower._pool = pool
        return tower._load_designed_core("core_v2")

    # 1. Bare ambiguous id across suites must raise instead of first-suite-wins.
    with pytest.raises(ValueError, match="ambiguous"):
        _run_core(
            [{"__core_metadata__": True, "core_id": "core_v2"}, {"id": "shared_1"}],
            "ambiguous_bare",
        )

    # 2. Qualified suite/id resolves cleanly to the requested suite.
    qs, _meta, _p = _run_core(
        [{"__core_metadata__": True, "core_id": "core_v2"}, {"id": "coder/shared_1"}],
        "qualified_ok",
    )
    assert len(qs) == 1
    assert qs[0]["suite"] == "coder"

    # 3. Qualified missing suite/id must NOT fall back onto another suite's bare id.
    with pytest.raises(ValueError, match="not found"):
        _run_core(
            [{"__core_metadata__": True, "core_id": "core_v2"}, {"id": "physics/shared_1"}],
            "qualified_missing",
        )

    # 4. Duplicate question references in the designed core fail closed.
    with pytest.raises(ValueError, match="duplicate"):
        _run_core(
            [
                {"__core_metadata__": True, "core_id": "core_v2"},
                {"id": "math/shared_1"},
                {"id": "math/shared_1"},
            ],
            "duplicate_core",
        )


# ── 9. ET-9: seed-driven replacement draw ──────────────────────────────────


def test_et9_unscoreable_replacement_draw_is_seed_driven() -> None:
    suite_qs = [
        {"id": "dead-0", "expected": "", "scoring_method": "substring"},
        {"id": "dead-1", "expected": "", "scoring_method": "substring"},
        *[
            {"id": f"good-{i:02d}", "expected": str(i), "scoring_method": "exact_match"}
            for i in range(20)
        ],
    ]

    # Deterministic for identical seed.
    draw_a = eval_tower._sample_scoreable_questions("math", suite_qs, 4, random.Random(1234))
    draw_b = eval_tower._sample_scoreable_questions("math", suite_qs, 4, random.Random(1234))
    assert [q["id"] for q in draw_a] == [q["id"] for q in draw_b]
    assert all(eval_tower._is_scoreable_question(q) for q in draw_a)

    # Force dead items into initial sample by using a deterministic prefix draw +
    # seeded replacement across multiple seeds to prove replacements aren't
    # always head-of-file ["good-00", "good-01"].
    class _DeadFirstSeededRng(random.Random):
        def __init__(self, seed: int) -> None:
            super().__init__(seed)
            self._calls = 0

        def sample(self, population, k, *, counts=None):  # noqa: ANN001
            self._calls += 1
            if self._calls == 1:
                return list(population[:k])  # includes dead-0, dead-1, good-00, good-01
            return super().sample(population, k, counts=counts)

    replacement_pairs = {
        tuple(
            q["id"]
            for q in eval_tower._sample_scoreable_questions(
                "math", suite_qs, 4, _DeadFirstSeededRng(seed)
            )[2:]
        )
        for seed in range(25)
    }
    assert len(replacement_pairs) > 5, (
        "replacement draws must vary by seed rather than taking pool file head"
    )
    assert any(
        qid not in {"good-02", "good-03"} for pair in replacement_pairs for qid in pair
    )


# ── 10. ET-13: honest routing buckets ──────────────────────────────────────


def test_et13_routing_distribution_buckets_are_honest() -> None:
    rows = [
        QuestionResult(
            question_id=f"q{i}",
            suite="math",
            prompt="p",
            expected="e",
            correct=True,
            route_used=route,
            tokens_generated=10,
            elapsed_s=1.0,
        )
        for i, route in enumerate(
            [
                "frontdoor",
                "worker_coder",
                "architect_critic",
                "Qwen3.8-27B",
                "ingest_long_context",
                "",
            ]
        )
    ]
    agg = EvalTower()._aggregate(rows, tier=1)
    assert agg.routing_distribution == {
        "frontdoor": pytest.approx(1 / 6),
        "worker": pytest.approx(1 / 6),
        "architect": pytest.approx(1 / 6),
        "unknown": pytest.approx(3 / 6),
    }


# ── 11. SEA-1: unknown-partition counter ───────────────────────────────────


def test_sea1_seagym_views_counts_unknown_partitions_and_tiers(monkeypatch) -> None:
    payload = {
        "tier": None,
        "question_results": [
            {"qid": "q1", "suite": "math", "partition": "train", "correct": True},
            {"qid": "q2", "suite": "math", "partition": "canary_shadow", "correct": False},
            {"qid": "q3", "suite": "math", "seagym_view": "mystery_view", "correct": True},
            {"qid": "q4", "suite": "math", "partition": "core", "correct": True},
            {"qid": "q5", "suite": "math", "correct": False},
        ],
    }
    summary = seagym_views.build_seagym_view_summary(payload)
    assert summary["unknown_partition_count"] == 4
    assert summary["unknown_partitions"] == {
        "core_unknown_tier:None": 1,
        "partition:canary_shadow": 1,
        "unknown_tier:None": 1,
        "view:mystery_view": 1,
    }
    rendered = seagym_views.render_seagym_view_summary(summary)
    assert "unknown_partition_count" in rendered
    assert "partition:canary_shadow=1" in rendered

    # Out-of-schema view returned by classifier also increments unknown counter.
    monkeypatch.setattr(seagym_views, "seagym_view_for_question", lambda *_a, **_kw: "out_of_schema")
    fallback_summary = seagym_views.build_seagym_view_summary(
        {"tier": 1, "question_results": [{"qid": "q6", "suite": "math", "correct": True}]}
    )
    assert fallback_summary["view_counts"]["validation"] == 1
    assert fallback_summary["unknown_partition_count"] == 1
    assert fallback_summary["unknown_partitions"] == {"view:out_of_schema": 1}


# ── 12. ET-12: progressive_eval fixed contract ─────────────────────────────


class _StubProgressiveTower(EvalTower):
    def __init__(self, *, t0_q: float, t0_measured: bool = True, t1_measured: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._t0_q = t0_q
        self._t0_measured = t0_measured
        self._t1_measured = t1_measured

    def eval_t0(self) -> EvalResult:
        self.calls.append(("t0", None))
        return EvalResult(
            tier=0,
            quality=self._t0_q,
            speed=10.0,
            cost=0.1,
            reliability=1.0,
            quality_measured=self._t0_measured,
        )

    def eval_t1(self, n: int = 100, seed: int = 42, trial_id: int | None = None) -> EvalResult:
        self.calls.append(("t1", (n, seed, trial_id)))
        return EvalResult(
            tier=1,
            quality=2.1,
            speed=40.0,
            cost=0.2,
            reliability=1.0,
            quality_measured=self._t1_measured,
        )

    def eval_t2(self, n: int = 500, seed: int = 42, trial_id: int | None = None) -> EvalResult:
        self.calls.append(("t2", (n, seed, trial_id)))
        return EvalResult(tier=2, quality=2.3, speed=35.0, cost=0.3, reliability=1.0)


def test_et12_progressive_eval_honors_t0_t1_t2_contract() -> None:
    # Below aligned T0 threshold (2.5) -> stops at T0.
    low_t0 = _StubProgressiveTower(t0_q=2.0)
    res, tier = low_t0.progressive_eval(seed=7)
    assert tier == 0
    assert res.tier == 0
    assert low_t0.calls == [("t0", None)]

    # Unmeasured T0 fails closed at tier 0 even with high placeholder quality.
    unmeasured = _StubProgressiveTower(t0_q=3.0, t0_measured=False)
    res, tier = unmeasured.progressive_eval(seed=7)
    assert tier == 0
    assert unmeasured.calls == [("t0", None)]

    # Passing T0, non-Pareto T1 -> stops at T1.
    no_promote = _StubProgressiveTower(t0_q=2.8)
    res, tier = no_promote.progressive_eval(
        seed=9,
        t1_n=40,
        trial_id=12,
        is_pareto_candidate=lambda _r: False,
    )
    assert tier == 1
    assert res.tier == 1
    assert no_promote.calls == [("t0", None), ("t1", (40, 9, 12))]

    # Passing T0 + Pareto-candidate T1 -> escalates to T2 and returns (t2, 2).
    promote = _StubProgressiveTower(t0_q=2.8)
    res, tier = promote.progressive_eval(
        seed=9,
        t1_n=40,
        t2_n=200,
        trial_id=12,
        is_pareto_candidate=lambda r: r.quality >= 2.0,
    )
    assert tier == 2
    assert res.tier == 2
    assert promote.calls == [
        ("t0", None),
        ("t1", (40, 9, 12)),
        ("t2", (200, 9, 12)),
    ]
