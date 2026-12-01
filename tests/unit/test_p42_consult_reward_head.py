"""Unit tests for P4-2 (RTG-09): separate ``consult_reward`` MemRL head behind default-False flag."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.progress_logger import EventType, ProgressEntry, ProgressLogger
from orchestration.repl_memory.q_reward import (
    CONSULT_REWARD_ACTION_TYPE,
    compute_consult_reward,
    compute_reward,
    consult_reward_head_enabled,
)
from orchestration.repl_memory.q_scorer import QScorer, ScoringConfig
from src.features import Features, get_features, reset_features
from src.orchestration.consultation import emit_consult_reward_head
from src.routing.p3_p4_routing_guards import ConsultRewardConfig
from src.runtime_flag_spec import load_spec
from src.trace import ConsultIntegrationQualityRecord


@pytest.fixture(autouse=True)
def _clean_feature_singleton():
    reset_features()
    yield
    reset_features()


def _unit_vec(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _make_stub_embedder(seed: int = 42, dim: int = 8) -> MagicMock:
    vec = _unit_vec(seed, dim)
    embedder = MagicMock()
    embedder.config = MagicMock(truncate_dim=None)
    embedder.embed_task_ir.return_value = vec
    embedder.embed_text.return_value = vec
    embedder.embed_failure_context.return_value = vec
    embedder.embed_escalation.return_value = vec
    return embedder


def _make_scorer(tmp_path: Path, *, seed: int = 42, dim: int = 8) -> tuple[QScorer, EpisodicStore, MagicMock, MagicMock]:
    store = EpisodicStore(db_path=tmp_path / "episodic", embedding_dim=dim, use_faiss=False)
    embedder = _make_stub_embedder(seed=seed, dim=dim)
    logger = ProgressLogger(log_dir=tmp_path / "logs")
    reader = MagicMock()
    config = ScoringConfig(
        baseline_tps_by_role={"coder_escalation": 20.0, "frontdoor": 30.0},
        baseline_duration_by_role={"coder_escalation": {"p50_s": 5.0, "p90_s": 20.0}},
        baseline_quality_by_role={"coder_escalation": 0.90, "frontdoor": 0.80},
        memory_cost_by_role={"coder_escalation": 1.0, "frontdoor": 1.0},
    )
    scorer = QScorer(
        store=store,
        embedder=embedder,
        logger=logger,
        reader=reader,
        config=config,
    )
    return scorer, store, embedder, reader


def _sample_good_record() -> ConsultIntegrationQualityRecord:
    return ConsultIntegrationQualityRecord(
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="task-p42-1",
        session_id="sess-p42-1",
        skill="review_before_commit",
        advice_adopted_correctly=True,
        issue_catch_rate=0.80,
        false_block_rate=0.05,
        downstream_answer_quality_delta=0.20,
        contention_impact_tax=0.10,
    )


def _sample_bad_record() -> ConsultIntegrationQualityRecord:
    return ConsultIntegrationQualityRecord(
        requester_role="coder_escalation",
        consult_role="architect_critic",
        task_id="task-p42-2",
        session_id="sess-p42-2",
        skill="review_before_commit",
        advice_adopted_correctly=False,
        issue_catch_rate=0.0,
        false_block_rate=0.90,
        downstream_answer_quality_delta=-0.40,
        contention_impact_tax=1.50,
    )


# ═════════════════════════════════════════════════════════════════════════════
# 1. Feature Flag Defaults & Spec Consistency
# ═════════════════════════════════════════════════════════════════════════════


def test_p42_flag_default_false_in_test_prod_and_spec(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    for env_key in (
        "ORCHESTRATOR_CONSULT_REWARD_HEAD",
        "ORCHESTRATOR_FEATURE_CONSULT_REWARD_HEAD",
    ):
        monkeypatch.delenv(env_key, raising=False)
    reset_features()

    assert Features().consult_reward_head is False
    assert get_features(production=False).consult_reward_head is False
    assert get_features(production=True).consult_reward_head is False
    assert consult_reward_head_enabled() is False

    spec = load_spec()
    assert "consult_reward_head" in spec.flags

    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
    reset_features()
    assert get_features(production=False).consult_reward_head is True
    assert consult_reward_head_enabled() is True


# ═════════════════════════════════════════════════════════════════════════════
# 2. Flag-Off No-Op Invariance
# ═════════════════════════════════════════════════════════════════════════════


def test_p42_flag_off_is_strict_noop(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.delenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_CONSULT_REWARD_HEAD", raising=False)
    reset_features()

    rec = _sample_good_record()

    # 1. Pure reward helper returns None when flag is OFF.
    assert compute_consult_reward(rec) is None

    # 2. Consultation helper returns None and never touches scorer when flag is OFF.
    mock_scorer = MagicMock()
    assert emit_consult_reward_head(rec, q_scorer=mock_scorer) is None
    mock_scorer.score_consult_reward.assert_not_called()

    # 3. QScorer.score_consult_reward performs zero store/embedder/logger writes when flag is OFF.
    scorer, store, embedder, _ = _make_scorer(tmp_path)
    res = scorer.score_consult_reward(rec, task_description="fix parser edge case")
    assert res["enabled"] is False
    assert res["consult_reward"] is None
    assert res["memories_created"] == 0
    assert res["memories_updated"] == 0
    assert res["blended_with_delegation"] is False
    assert res["delegation_reward_untouched"] is True
    assert store.count() == 0
    embedder.embed_task_ir.assert_not_called()


# ═════════════════════════════════════════════════════════════════════════════
# 3. Flag-On consult_reward Computation & Separate Episodic Persistence
# ═════════════════════════════════════════════════════════════════════════════


def test_p42_flag_on_computes_consult_reward_from_p41_record(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
    reset_features()

    good = compute_consult_reward(_sample_good_record())
    assert good is not None
    assert good.valid is True
    assert good.head_name == "consult_reward"
    assert good.blended_with_delegation is False
    assert good.delegation_reward_untouched is True
    assert set(good.observed_metrics) == {
        "advice_adopted_correctly",
        "issue_catch_rate",
        "false_block_rate",
        "downstream_answer_quality_delta",
        "contention_impact_tax",
    }
    assert good.consult_reward is not None and 0.4 < good.consult_reward <= 1.0

    bad = compute_consult_reward(_sample_bad_record())
    assert bad is not None
    assert bad.valid is True
    assert bad.consult_reward is not None and -1.0 <= bad.consult_reward < -0.5

    # Monotonic directional checks on individual P4-1 metrics.
    base_kwargs: dict[str, Any] = dict(
        requester_role="coder_escalation",
        consult_role="architect_critic",
        advice_adopted_correctly=True,
        issue_catch_rate=0.5,
        false_block_rate=0.1,
        downstream_answer_quality_delta=0.1,
        contention_impact_tax=0.2,
    )
    r_base = compute_consult_reward(ConsultIntegrationQualityRecord(**base_kwargs))
    r_higher_false_block = compute_consult_reward(
        ConsultIntegrationQualityRecord(**{**base_kwargs, "false_block_rate": 0.8})
    )
    r_higher_quality_delta = compute_consult_reward(
        ConsultIntegrationQualityRecord(**{**base_kwargs, "downstream_answer_quality_delta": 0.6})
    )
    r_higher_contention_tax = compute_consult_reward(
        ConsultIntegrationQualityRecord(**{**base_kwargs, "contention_impact_tax": 1.2})
    )
    assert r_base is not None and r_base.consult_reward is not None
    assert r_higher_false_block is not None and r_higher_false_block.consult_reward is not None
    assert r_higher_quality_delta is not None and r_higher_quality_delta.consult_reward is not None
    assert r_higher_contention_tax is not None and r_higher_contention_tax.consult_reward is not None

    assert r_higher_false_block.consult_reward < r_base.consult_reward
    assert r_higher_quality_delta.consult_reward > r_base.consult_reward
    assert r_higher_contention_tax.consult_reward < r_base.consult_reward


def test_p42_fails_closed_on_empty_or_invalid_metrics(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
    reset_features()

    scorer, store, embedder, _ = _make_scorer(tmp_path)

    empty_rec = ConsultIntegrationQualityRecord(
        requester_role="coder_escalation",
        consult_role="architect_critic",
    )
    res_empty = scorer.score_consult_reward(empty_rec)
    assert res_empty["enabled"] is True
    assert res_empty["valid"] is False
    assert res_empty["consult_reward"] is None
    assert res_empty["error"] == "no_observed_consult_metrics"
    assert res_empty["memories_created"] == 0
    assert store.count() == 0
    embedder.embed_task_ir.assert_not_called()

    invalid_mapping = {"false_block_rate": 1.5}
    res_invalid = scorer.score_consult_reward(invalid_mapping)
    assert res_invalid["enabled"] is True
    assert res_invalid["valid"] is False
    assert res_invalid["consult_reward"] is None
    assert res_invalid["error"] == "invalid_false_block_rate"
    assert store.count() == 0


def test_p42_scorer_and_consultation_helper_persist_separate_consult_head(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
    reset_features()

    scorer, store, _, _ = _make_scorer(tmp_path)
    rec = _sample_good_record()

    # Standalone consultation helper (no scorer) returns ConsultRewardResult.
    standalone = emit_consult_reward_head(rec)
    assert standalone is not None
    assert standalone.valid is True
    assert standalone.head_name == "consult_reward"

    # Consultation helper with scorer persists into action_type="consult_reward".
    custom_cfg = ConsultRewardConfig(weight_quality_delta=0.50)
    res1 = emit_consult_reward_head(
        rec,
        q_scorer=scorer,
        task_description="validate parser compatibility before commit",
        config=custom_cfg,
    )
    assert isinstance(res1, dict)
    assert res1["enabled"] is True
    assert res1["valid"] is True
    assert res1["action_type"] == CONSULT_REWARD_ACTION_TYPE == "consult_reward"
    assert res1["action"] == "consult:architect_critic:review_before_commit"
    assert res1["blended_with_delegation"] is False
    assert res1["delegation_reward_untouched"] is True
    assert res1["memories_created"] == 1
    assert res1["memories_updated"] == 0

    # Strict namespace isolation: zero routing/escalation memories touched.
    assert store.count(action_type="consult_reward") == 1
    assert store.count(action_type="routing") == 0
    assert store.count(action_type="escalation") == 0

    # Second identical scoring updates the existing consult_reward memory in place.
    res2 = scorer.score_consult_reward(
        rec,
        task_description="validate parser compatibility before commit",
        config=custom_cfg,
    )
    assert res2["memories_created"] == 0
    assert res2["memories_updated"] == 1
    assert store.count(action_type="consult_reward") == 1
    assert store.count(action_type="routing") == 0


# ═════════════════════════════════════════════════════════════════════════════
# 4. Strict Non-Blending Isolation: Bitwise Identical Delegation Reward
# ═════════════════════════════════════════════════════════════════════════════


def test_p42_compute_reward_bitwise_identical_regardless_of_flag(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    cfg = ScoringConfig(
        baseline_tps_by_role={"coder_escalation": 20.0},
        baseline_duration_by_role={"coder_escalation": {"p50_s": 5.0, "p90_s": 20.0}},
        baseline_quality_by_role={"coder_escalation": 0.90},
        memory_cost_by_role={"coder_escalation": 1.25},
        cost_lambda_duration=0.10,
    )

    scenarios = [
        (
            ProgressEntry(
                event_type=EventType.TASK_COMPLETED,
                task_id="t1",
                outcome="success",
                data={
                    "producer_role": "coder_escalation",
                    "tokens_generated": 200,
                    "generation_ms": 15000,
                    "regret": 0.15,
                    "speedup_vs_teacher": 1.3,
                },
            ),
            [ProgressEntry(event_type=EventType.GATE_PASSED, task_id="t1")],
            [],
            [ProgressEntry(event_type=EventType.PLAN_REVIEWED, task_id="t1", data={"decision": "ok"})],
            12.5,
        ),
        (
            ProgressEntry(
                event_type=EventType.TASK_FAILED,
                task_id="t2",
                outcome="failure",
                data={"producer_role": "coder_escalation"},
            ),
            [ProgressEntry(event_type=EventType.GATE_FAILED, task_id="t2")],
            [ProgressEntry(event_type=EventType.ESCALATION_TRIGGERED, task_id="t2", data={"from_tier": "frontdoor", "to_tier": "coder_escalation"})],
            [ProgressEntry(event_type=EventType.PLAN_REVIEWED, task_id="t2", data={"decision": "corrected"})],
            25.0,
        ),
    ]

    for outcome, gates, escalations, plan_reviews, dur_s in scenarios:
        monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "0")
        reset_features()
        r_off = compute_reward(
            outcome,
            gates,
            escalations,
            plan_reviews,
            outcome.data,
            config=cfg,
            task_duration_s=dur_s,
        )

        monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
        reset_features()
        r_on = compute_reward(
            outcome,
            gates,
            escalations,
            plan_reviews,
            outcome.data,
            config=cfg,
            task_duration_s=dur_s,
        )

        assert r_off == r_on
        assert struct.pack("!d", r_off) == struct.pack("!d", r_on)


def test_p42_score_task_delegation_reward_bitwise_identical_with_consult_head(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "missing_flags.json"))
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=11.25)

    def _build_trajectory() -> list[ProgressEntry]:
        return [
            ProgressEntry(
                event_type=EventType.TASK_STARTED,
                task_id="task-iso-1",
                timestamp=t0,
                data={"task_type": "code", "objective": "implement safe consult head"},
            ),
            ProgressEntry(
                event_type=EventType.ROUTING_DECISION,
                task_id="task-iso-1",
                timestamp=t0,
                data={"routing": ["architect_general"], "strategy": "learned"},
            ),
            ProgressEntry(
                event_type=EventType.ESCALATION_TRIGGERED,
                task_id="task-iso-1",
                timestamp=t0 + timedelta(seconds=3),
                data={
                    "from_tier": "frontdoor",
                    "to_tier": "coder_escalation",
                    "action": "escalate:frontdoor->coder_escalation",
                    "reason": "complex_edit",
                },
            ),
            ProgressEntry(
                event_type=EventType.TASK_COMPLETED,
                task_id="task-iso-1",
                timestamp=t1,
                outcome="success",
                data={
                    "producer_role": "coder_escalation",
                    "final_answer_role": "coder_escalation",
                    "tokens_generated": 150,
                    "generation_ms": 9000,
                },
            ),
        ]

    consult_records = [_sample_good_record(), _sample_bad_record()]

    # Run with consult_reward_head OFF
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "0")
    reset_features()
    scorer_off, store_off, _, reader_off = _make_scorer(tmp_path / "off")
    reader_off.get_task_trajectory.return_value = _build_trajectory()
    res_off = scorer_off._score_task("task-iso-1", consult_records=consult_records)

    # Run with consult_reward_head ON
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_REWARD_HEAD", "1")
    reset_features()
    scorer_on, store_on, _, reader_on = _make_scorer(tmp_path / "on")
    reader_on.get_task_trajectory.return_value = _build_trajectory()
    res_on = scorer_on._score_task("task-iso-1", consult_records=consult_records)

    # 1. Delegation/routing reward must be BITWISE IDENTICAL.
    assert res_on["reward"] == res_off["reward"]
    assert struct.pack("!d", res_on["reward"]) == struct.pack("!d", res_off["reward"])
    assert res_on["contrastive_adj"] == res_off["contrastive_adj"]
    assert struct.pack("!d", res_on["contrastive_adj"]) == struct.pack(
        "!d", res_off["contrastive_adj"]
    )
    assert res_on["memories_updated"] == res_off["memories_updated"]
    assert res_on["memories_created"] == res_off["memories_created"]

    # 2. Routing and escalation memories in episodic store must be bitwise identical.
    for action_type in ("routing", "escalation"):
        mems_off = store_off.get_all_memories(action_type=action_type)
        mems_on = store_on.get_all_memories(action_type=action_type)
        assert len(mems_on) == len(mems_off) == 1
        assert mems_on[0].q_value == mems_off[0].q_value
        assert struct.pack("!d", mems_on[0].q_value) == struct.pack("!d", mems_off[0].q_value)
        assert mems_on[0].action == mems_off[0].action

    # 3. Consult reward head was populated ONLY when flag is ON, strictly in its own namespace.
    assert "consult_reward_head" not in res_off
    assert store_off.count(action_type="consult_reward") == 0

    assert "consult_reward_head" in res_on
    assert len(res_on["consult_reward_head"]) == 2
    assert all(item["blended_with_delegation"] is False for item in res_on["consult_reward_head"])
    assert all(item["delegation_reward_untouched"] is True for item in res_on["consult_reward_head"])
    assert res_on["consult_reward_head"][0]["consult_reward"] > 0.0
    assert res_on["consult_reward_head"][1]["consult_reward"] < 0.0
    assert store_on.count(action_type="consult_reward") == 1  # Same action+objective TD-updated
