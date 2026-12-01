"""Unit tests for MemT eval_v2.py dswap/dzero (warn_mode_bias) audit in MemRL."""

from __future__ import annotations

import numpy as np
import pytest

from orchestration.repl_memory.mode_bias_audit import (
    EpisodeSpecificityInput,
    FrozenMemRLEpisode,
    compute_mode_bias_audit,
    evaluate_episodic_specificity,
)
from orchestration.repl_memory.q_scorer import ScoringConfig
from orchestration.repl_memory.replay.engine import ReplayEngine
from orchestration.repl_memory.replay.metrics import ReplayMetrics
from orchestration.repl_memory.retriever import RetrievalConfig
from src.features import Features, get_features, reset_features, set_features


@pytest.fixture(autouse=True)
def _clean_features(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
        str(tmp_path / "missing-runtime-flags.json"),
    )
    monkeypatch.delenv("ORCHESTRATOR_MEMRL_DSWAP_BIAS_AUDIT", raising=False)
    reset_features()
    yield
    reset_features()


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    vec = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec) + 1e-8
    return vec


def _make_genuine_episodes(n: int = 10, dim: int = 128) -> list[FrozenMemRLEpisode]:
    actions = ["coder_escalation", "architect_general", "ingest_long_context", "worker_math"]
    episodes: list[FrozenMemRLEpisode] = []
    for i in range(n):
        q = _unit_vec(1000 + i, dim=dim)
        correct_action = actions[i % len(actions)]
        partner_action = actions[(i + 1) % len(actions)]
        episodes.append(
            FrozenMemRLEpisode(
                episode_id=f"ep_{i}",
                task_type="code",
                objective=f"Episode {i}",
                query_embedding=q.copy(),
                expected_action=correct_action,
                correct_memory_embedding=q.copy(),
                correct_memory_action=correct_action,
                # Partner memory sits near the query (simulating swapped state) with wrong action
                partner_memory_embedding=q.copy(),
                partner_memory_action=partner_action,
                fallback_empty_action="frontdoor",
            )
        )
    return episodes


def _make_mode_biased_episodes(n: int = 10, dim: int = 128) -> list[FrozenMemRLEpisode]:
    """All episodes have fallback/prior already predicting expected_action (memorized)."""
    episodes: list[FrozenMemRLEpisode] = []
    for i in range(n):
        q = _unit_vec(2000 + i, dim=dim)
        expected = "coder_escalation"
        # 8/10 episodes succeed even with empty state or swapped memory (80% prior/mode bias)
        fallback = expected if i < 8 else "frontdoor"
        partner_action = expected if i < 8 else "worker_explore"
        episodes.append(
            FrozenMemRLEpisode(
                episode_id=f"bias_{i}",
                task_type="code",
                objective=f"Biased episode {i}",
                query_embedding=q.copy(),
                expected_action=expected,
                correct_memory_embedding=q.copy(),
                correct_memory_action=expected,
                partner_memory_embedding=q.copy(),
                partner_memory_action=partner_action,
                fallback_empty_action=fallback,
            )
        )
    return episodes


class TestModeBiasFlagAndMetrics:
    def test_feature_flag_defaults_false(self):
        assert Features().memrl_dswap_bias_audit is False
        assert get_features(production=False).memrl_dswap_bias_audit is False
        assert get_features(production=True).memrl_dswap_bias_audit is False

    def test_replay_metrics_round_trip_with_and_without_audit(self):
        m_plain = ReplayMetrics(candidate_id="plain", num_trajectories=2, num_complete=2)
        d_plain = m_plain.to_dict()
        assert "mode_bias_audit" not in d_plain
        assert ReplayMetrics.from_dict(d_plain).mode_bias_audit is None

        m_audit = ReplayMetrics(
            candidate_id="audited",
            num_trajectories=2,
            num_complete=2,
            mode_bias_audit={"dzero": 0.8, "dswap": 0.75, "warn_mode_bias": False},
        )
        d_audit = m_audit.to_dict()
        assert d_audit["mode_bias_audit"]["dzero"] == 0.8
        assert ReplayMetrics.from_dict(d_audit).mode_bias_audit["warn_mode_bias"] is False


class TestDswapDzeroSpecificityDiagnostic:
    def test_catches_high_empty_prior_memorization_mode_bias(self):
        # Analogous to MemT dev-200 where empty=80.0%, live=81.5% -> dzero=+1.5 pp (<30 pp)
        episodes = [
            EpisodeSpecificityInput(
                episode_id=f"m{i}",
                live_correct=(i < 16),
                empty_correct=(i < 16),
                swapped_correct=(i < 15),
            )
            for i in range(20)
        ]
        report = compute_mode_bias_audit(episodes)
        assert report.live_acc == pytest.approx(0.80)
        assert report.empty_acc == pytest.approx(0.80)
        assert report.swapped_acc == pytest.approx(0.75)
        assert report.dzero == pytest.approx(0.0)
        assert report.dswap == pytest.approx(0.05)
        assert report.warn_mode_bias is True
        assert report.stop_on_futility is True
        assert any("dzero_below_threshold" in r for r in report.reasons)
        assert any("dswap_below_threshold" in r for r in report.reasons)

    def test_catches_swapped_state_template_bias_even_when_dzero_high(self):
        # Empty state fails (0.10), but ANY non-empty partner memory gives 0.80 vs 0.85 live
        episodes = [
            EpisodeSpecificityInput(
                episode_id=f"s{i}",
                live_correct=(i < 17),
                empty_correct=(i < 2),
                swapped_correct=(i < 16),
            )
            for i in range(20)
        ]
        report = compute_mode_bias_audit(episodes)
        assert report.dzero == pytest.approx(0.75)
        assert report.dswap == pytest.approx(0.05)
        assert report.stop_on_futility is False
        assert report.warn_mode_bias is True
        assert any("dswap_below_threshold" in r for r in report.reasons)

    def test_catches_eval_v2_nll_ratio_mode_bias(self):
        # MemT eval_v2.py rule: mz = empty_nll - live_nll > 0.5 and ms / mz < 0.15
        episodes = [
            EpisodeSpecificityInput(
                episode_id=f"nll_{i}",
                live_correct=True,
                empty_correct=False,
                swapped_correct=False,
                live_nll=0.5,
                empty_nll=2.5,     # mz = 2.0
                swapped_nll=0.6,   # ms = 0.1 -> ms / mz = 0.05 < 0.15
            )
            for i in range(5)
        ]
        report = compute_mode_bias_audit(episodes)
        assert report.nll_dzero_mean == pytest.approx(2.0)
        assert report.nll_dswap_mean == pytest.approx(0.1)
        assert report.nll_mode_bias_rate == pytest.approx(1.0)
        assert report.warn_mode_bias is True
        assert any("nll_mode_bias" in r for r in report.reasons)

    def test_genuine_live_memory_retrieval_passes(self):
        episodes = [
            EpisodeSpecificityInput(
                episode_id=f"g{i}",
                live_correct=(i < 18),     # 0.90
                empty_correct=(i < 2),     # 0.10
                swapped_correct=(i < 3),   # 0.15
                live_nll=0.3,
                empty_nll=2.8,             # mz = 2.5
                swapped_nll=2.3,           # ms = 2.0 -> ratio 0.80
            )
            for i in range(20)
        ]
        report = compute_mode_bias_audit(episodes)
        assert report.dzero == pytest.approx(0.80)
        assert report.dswap == pytest.approx(0.75)
        assert report.stop_on_futility is False
        assert report.warn_mode_bias is False
        assert report.reasons == ()


class TestFrozenEpisodicStoreSpecificityReplay:
    def test_episodic_store_replay_catches_mode_biased_and_passes_genuine(self, tmp_path):
        r_cfg = RetrievalConfig(confidence_threshold=0.5, min_q_value=0.0)

        biased_eps = _make_mode_biased_episodes(n=10, dim=128)
        biased_report = evaluate_episodic_specificity(
            biased_eps,
            retrieval_config=r_cfg,
            tmp_dir=tmp_path / "biased",
            embedding_dim=128,
        )
        assert biased_report.live_acc == pytest.approx(1.0)
        assert biased_report.empty_acc == pytest.approx(0.8)
        assert biased_report.swapped_acc == pytest.approx(0.8)
        assert biased_report.dzero == pytest.approx(0.2)
        assert biased_report.dswap == pytest.approx(0.2)
        assert biased_report.stop_on_futility is True
        assert biased_report.warn_mode_bias is True

        genuine_eps = _make_genuine_episodes(n=10, dim=128)
        genuine_report = evaluate_episodic_specificity(
            genuine_eps,
            retrieval_config=r_cfg,
            tmp_dir=tmp_path / "genuine",
            embedding_dim=128,
        )
        assert genuine_report.live_acc == pytest.approx(1.0)
        assert genuine_report.empty_acc == pytest.approx(0.0)
        assert genuine_report.swapped_acc == pytest.approx(0.0)
        assert genuine_report.dzero == pytest.approx(1.0)
        assert genuine_report.dswap == pytest.approx(1.0)
        assert genuine_report.stop_on_futility is False
        assert genuine_report.warn_mode_bias is False

    def test_replay_engine_integration_flag_gated(self, tmp_path):
        engine = ReplayEngine(tmp_dir=tmp_path / "replay", embedding_dim=128)
        genuine_eps = _make_genuine_episodes(n=6, dim=128)

        # Flag OFF -> mode_bias_audit omitted
        m_off = engine.run_with_metrics(
            RetrievalConfig(),
            ScoringConfig(),
            [],
            candidate_id="off",
            mode_bias_episodes=genuine_eps,
        )
        assert m_off.mode_bias_audit is None

        # Flag ON -> mode_bias_audit emitted
        set_features(Features(memrl_dswap_bias_audit=True))
        m_on = engine.run_with_metrics(
            RetrievalConfig(confidence_threshold=0.5, min_q_value=0.0),
            ScoringConfig(),
            [],
            candidate_id="on",
            mode_bias_episodes=genuine_eps,
        )
        assert m_on.mode_bias_audit is not None
        assert m_on.mode_bias_audit["dzero"] == pytest.approx(1.0)
        assert m_on.mode_bias_audit["dswap"] == pytest.approx(1.0)
        assert m_on.mode_bias_audit["warn_mode_bias"] is False
