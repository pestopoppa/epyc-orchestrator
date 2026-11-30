"""Unit tests for MEMRL-VENN-BILINEAR-HEAD-1.

Verifies:
  1. Exact Venn BilinearHead parameter count: 49,153 for 3-field EmbeddingGemma-2
     (2304-d state x 768-d option, rank 16 + scalar bias) and 36,913 for 3 one-hot
     options.
  2. Store-offline AWR (and BC) compilation over synthetic EmbeddingGemma-2 episodic
     rows, save/load round-trip with zero store dependency, and < 0.5 ms p95 CPU
     single-query scoring latency.
  3. Grouped-CV debiased-ECE calibration gate (500+ report items, 95% CI upper bound
     <= 0.05) and held-out report accuracy vs KNN memory policy baseline.
  4. Strict default-False feature flag (``venn_bilinear_head``) and flag-off parity
     across ``score_with_venn_flag``, ``HybridRouter``, and ``native.py``.
  5. Non-bypassable advisory-only contract (``SecurityCallerRefusedError``) that
     unconditionally refuses security, guardrail, containment, auth, eBPF/Landlock,
     and authoritative callers regardless of flag state.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.retrieval_config import RetrievalConfig
from orchestration.repl_memory.venn_bilinear_head import (
    DEFAULT_OPTION_DIM,
    DEFAULT_RANK,
    DEFAULT_STATE_DIM,
    EMBEDDING_GEMMA2_DIM,
    VENN_CANONICAL_PARAM_COUNT,
    BilinearHead,
    SecurityCallerRefusedError,
    advantage_weights,
    chunk_split,
    compile_venn_bilinear_head,
    debiased_ece,
    evaluate_calibration_gate,
    export_episodic_records,
    score_with_venn_flag,
    validate_advisory_caller,
)
from src.features import Features, get_features, reset_features, set_features
from src.typed_decisions.native import score_choice_advisory_venn
from src.typed_decisions.types import Question, QuestionKind


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


def _synthetic_eg2_episodic_dataset(
    *,
    n_groups: int = 44,
    group_size: int = 64,
    seed: int = 17,
) -> tuple[dict[str, np.ndarray], tuple[str, ...], np.ndarray, np.ndarray]:
    """Build synthetic 3-field EmbeddingGemma-2 (2304-d) episodic routing rows.

    Each state consists of 3 unit-normalized 768-d EmbeddingGemma-2 fields:
      - field 0: prompt semantic intent (carries primary class signal)
      - field 1: context domain embedding (carries secondary signal + nuisance)
      - field 2: noisy session history (high-variance distractor where naive KNN
        over raw 2304-d cosine degrades, while rank-16 AWR BilinearHead projects
        onto the informative low-rank subspace!)

    Actions are drawn from a noisy exploratory logging policy (65% optimal, 35%
    suboptimal), with outcomes = 0.90 + noise when optimal and 0.15 + noise when
    suboptimal — exercising AWR advantage weighting cleanly.
    """
    rng = np.random.default_rng(seed)
    options = ("frontdoor", "coder_escalation", "architect_general", "ingest_long_context")
    n_options = len(options)
    d = EMBEDDING_GEMMA2_DIM  # 768

    # Orthonormal-ish EmbeddingGemma-2 option prototypes (4 x 768).
    raw_proto = rng.normal(size=(n_options, d)).astype(np.float32)
    q_mat, _ = np.linalg.qr(raw_proto.T)
    option_vectors = np.ascontiguousarray(q_mat[:, :n_options].T, dtype=np.float32)

    # Distinct latent intent subspace for field 0 and field 1.
    intent_basis, _ = np.linalg.qr(rng.normal(size=(d, n_options)).astype(np.float32))
    intent_centers = intent_basis[:, :n_options].T  # (4, 768)
    context_basis, _ = np.linalg.qr(rng.normal(size=(d, n_options)).astype(np.float32))
    context_centers = context_basis[:, :n_options].T

    total = n_groups * group_size
    xs = np.empty((total, DEFAULT_STATE_DIM), dtype=np.float32)
    true_opt = np.empty(total, dtype=np.int64)
    logged_action = np.empty(total, dtype=np.int64)
    outcomes = np.empty(total, dtype=np.float32)
    groups = np.empty(total, dtype=np.int64)

    for g in range(n_groups):
        base_idx = g * group_size
        # Each group has its own nuisance drift in field 2 to make grouped CV realistic.
        group_nuisance = rng.normal(scale=0.6, size=(d,)).astype(np.float32)
        for j in range(group_size):
            idx = base_idx + j
            cls = int(rng.integers(0, n_options))
            true_opt[idx] = cls
            groups[idx] = g

            f0 = intent_centers[cls] + rng.normal(scale=0.06, size=(d,)).astype(np.float32)
            f0 /= np.linalg.norm(f0) + 1e-8

            f1 = 0.7 * context_centers[cls] + rng.normal(scale=0.10, size=(d,)).astype(np.float32)
            f1 /= np.linalg.norm(f1) + 1e-8

            # High-amplitude distractor field (normalized, so 1/3 of naive Euclidean/cosine energy).
            f2 = group_nuisance + rng.normal(scale=0.5, size=(d,)).astype(np.float32)
            f2 /= np.linalg.norm(f2) + 1e-8

            xs[idx, 0:d] = f0
            xs[idx, d : 2 * d] = f1
            xs[idx, 2 * d : 3 * d] = f2

            # Exploratory logging policy: 65% optimal, 35% suboptimal.
            if rng.random() < 0.65:
                act = cls
                reward = 0.90 + float(rng.normal(scale=0.05))
            else:
                others = [o for o in range(n_options) if o != cls]
                act = int(rng.choice(others))
                reward = 0.15 + float(rng.normal(scale=0.05))
            logged_action[idx] = act
            outcomes[idx] = float(np.clip(reward, 0.0, 1.0))

    split = chunk_split(total, seed=seed, chunk=group_size, shares=(0.6, 0.2, 0.2))
    records = {
        "x": xs,
        "action": logged_action,
        "outcome": outcomes,
        "split": split,
        "group": groups,
    }
    return records, options, option_vectors, true_opt


# ── 1. Exact Parameter Count & Architecture ──────────────────────────────


class TestBilinearHeadArchitecture:
    def test_exact_49153_parameter_count_for_embedding_gemma2(self):
        head = BilinearHead()
        assert head.state_dim == DEFAULT_STATE_DIM == 2304
        assert head.option_dim == DEFAULT_OPTION_DIM == 768
        assert head.rank == DEFAULT_RANK == 16
        assert head.left_weight.shape == (2304, 16)
        assert head.right_weight.shape == (768, 16)
        assert head.bias.shape == ()
        assert head.param_count == VENN_CANONICAL_PARAM_COUNT == 49_153

        # Matches Venn outcome.py docstring for 3 one-hot option vectors: 36,913 params.
        onehot_head = BilinearHead(state_dim=2304, option_dim=3, rank=16)
        assert onehot_head.param_count == 36_913

        # Also accepts 3-field (3, 768) input directly.
        opt_vecs = np.eye(4, 768, dtype=np.float32)
        head.bind_options(("a", "b", "c", "d"), opt_vecs)
        field_state = np.zeros((3, 768), dtype=np.float32)
        advisory = head.score(field_state, caller="hybrid_router")
        assert advisory.advisory_only is True
        assert advisory.authoritative is False
        assert len(advisory.probabilities) == 4
        assert sum(advisory.probabilities.values()) == pytest.approx(1.0, abs=1e-6)


# ── 2. Offline AWR Training, <0.5 ms CPU Scoring, Grouped-CV ECE vs KNN ──


class TestVennOfflineAwrCalibrationAndLatency:
    def test_offline_awr_train_eval_calibration_knn_and_sub_half_ms_latency(self, tmp_path):
        records, options, option_vectors, true_opt = _synthetic_eg2_episodic_dataset(
            n_groups=44, group_size=64, seed=42
        )
        # Ensure held-out report slice meets Venn's >=500 calibration bar.
        assert int(np.sum(records["split"] == 2)) >= 500

        compiled = compile_venn_bilinear_head(
            records,
            options,
            option_vectors,
            objective="awr",
            goal="maximize",
            k_neighbors=11,
            rank=16,
            seed=42,
            cv_folds=5,
            weight_decays=(1e-3, 1e-2),
            max_epochs=25,
            patience=5,
            batch_size=128,
            lr=1e-2,
            min_report_items=500,
            ece_upper_bound=0.05,
            bootstrap_repeats=300,
            eval_targets=true_opt,
        )

        # Exact 49,153 parameters verified on compiled head.
        assert compiled.head.param_count == 49_153
        assert compiled.report["parameters"] == 49_153
        assert compiled.report["store_offline"] is True
        assert compiled.report["advisory_only"] is True

        # Held-out accuracy & comparison vs KNN recorded and strong on synthetic EG2 fixture.
        report_acc = compiled.report["report_accuracy"]
        knn_acc = compiled.report["knn_report_accuracy"]
        assert report_acc >= 0.90, f"expected >=0.90 AWR held-out acc, got {report_acc:.4f}"
        assert report_acc >= knn_acc - 0.02, (
            f"compiled AWR head ({report_acc:.4f}) trailed KNN ({knn_acc:.4f})"
        )
        assert compiled.report["accuracy_delta_vs_knn"] == pytest.approx(report_acc - knn_acc)

        # Grouped-CV debiased ECE & held-out report calibration gate pass cleanly.
        assert 0.0 <= compiled.cv_gate.ece <= 0.10
        assert compiled.report_gate.n_items >= 500
        assert compiled.report_gate.additional_report_items_needed == 0
        assert compiled.report_gate.ci95[1] <= 0.05, (
            f"expected report debiased ECE 95% CI upper bound <= 0.05, got {compiled.report_gate.ci95}"
        )
        assert compiled.calibrated is True

        # Store-offline persistence round-trip (.npz, allow_pickle=False).
        save_path = tmp_path / "venn_head.npz"
        compiled.head.save(save_path, report=compiled.report)
        reloaded, meta = BilinearHead.load(save_path)
        assert reloaded.param_count == 49_153
        assert reloaded.digest() == compiled.head.digest()
        assert reloaded.calibrated is True
        assert meta["temperature"] == pytest.approx(compiled.head.temperature)

        # Measure single-query CPU scoring latency (< 0.5 ms p95 with store completely offline!).
        rep_x = np.ascontiguousarray(records["x"][records["split"] == 2], dtype=np.float32)
        # Warm up BLAS cache.
        for i in range(20):
            reloaded.score(rep_x[i % len(rep_x)], caller="hybrid_router")
        latencies_ms = []
        for i in range(500):
            t0 = time.perf_counter()
            res = reloaded.score(rep_x[i % len(rep_x)], caller="hybrid_router")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert res.advisory_only is True
            assert res.authoritative is False
        p95_ms = float(np.percentile(latencies_ms, 95))
        assert p95_ms < 0.5, f"expected p95 CPU scoring latency < 0.5 ms, got {p95_ms:.4f} ms"

    def test_awr_strictly_outperforms_knn_under_confounded_topics_and_passes_ece_gate(self):
        """With shared confounding domain topics in fields 1 & 2 + exploratory logging noise,
        rank-16 AWR BilinearHead projects out confounding topics, strictly beats raw-cosine KNN,
        and clears Venn's grouped-CV debiased-ECE <= 0.05 calibration gate."""
        rng = np.random.default_rng(123)
        options = ("frontdoor", "coder_escalation", "architect_general", "ingest_long_context")
        n_options = len(options)
        d = EMBEDDING_GEMMA2_DIM  # 768
        n_groups, group_size = 44, 64
        total = n_groups * group_size

        raw_proto = rng.normal(size=(n_options, d)).astype(np.float32)
        q_mat, _ = np.linalg.qr(raw_proto.T)
        option_vectors = np.ascontiguousarray(q_mat[:, :n_options].T, dtype=np.float32)

        intent_basis, _ = np.linalg.qr(rng.normal(size=(d, n_options + 12)).astype(np.float32))
        centers = intent_basis[:, :n_options].T  # (4, 768)
        topics = intent_basis[:, n_options : n_options + 12].T  # 12 confounding domain topics

        xs = np.empty((total, DEFAULT_STATE_DIM), dtype=np.float32)
        true_opt = np.empty(total, dtype=np.int64)
        logged_action = np.empty(total, dtype=np.int64)
        outcomes = np.empty(total, dtype=np.float32)
        groups = np.empty(total, dtype=np.int64)

        for g in range(n_groups):
            base = g * group_size
            for j in range(group_size):
                idx = base + j
                cls = int(rng.integers(0, n_options))
                topic = int(rng.integers(0, 12))
                true_opt[idx] = cls
                groups[idx] = g

                f0 = (
                    0.25 * centers[cls]
                    + 0.55 * topics[topic]
                    + rng.normal(scale=0.03, size=(d,)).astype(np.float32)
                )
                f0 /= np.linalg.norm(f0) + 1e-8
                f1 = 0.85 * topics[topic] + rng.normal(scale=0.03, size=(d,)).astype(np.float32)
                f1 /= np.linalg.norm(f1) + 1e-8
                f2 = (
                    0.85 * topics[(topic + 3) % 12]
                    + rng.normal(scale=0.03, size=(d,)).astype(np.float32)
                )
                f2 /= np.linalg.norm(f2) + 1e-8

                xs[idx, 0:d] = f0
                xs[idx, d : 2 * d] = f1
                xs[idx, 2 * d : 3 * d] = f2

                # 55% optimal / 45% exploratory logging policy with reward separation.
                if rng.random() < 0.55:
                    act = cls
                    rew = 0.90 + float(rng.normal(scale=0.08))
                else:
                    others = [o for o in range(n_options) if o != cls]
                    act = int(rng.choice(others))
                    rew = 0.15 + float(rng.normal(scale=0.08))
                logged_action[idx] = act
                outcomes[idx] = float(np.clip(rew, 0.0, 1.0))

        split = chunk_split(total, seed=123, chunk=group_size, shares=(0.6, 0.2, 0.2))
        records = {
            "x": xs,
            "action": logged_action,
            "outcome": outcomes,
            "split": split,
            "group": groups,
        }
        compiled = compile_venn_bilinear_head(
            records,
            options,
            option_vectors,
            objective="awr",
            goal="maximize",
            k_neighbors=11,
            rank=16,
            seed=123,
            cv_folds=5,
            weight_decays=(1e-3, 1e-2, 1e-1),
            max_epochs=25,
            patience=5,
            batch_size=128,
            lr=1e-2,
            min_report_items=500,
            ece_upper_bound=0.05,
            bootstrap_repeats=300,
            eval_targets=true_opt,
        )
        assert compiled.head.param_count == 49_153
        assert compiled.report["report_accuracy"] > compiled.report["knn_report_accuracy"] + 0.03, (
            f"expected AWR ({compiled.report['report_accuracy']:.4f}) > KNN ({compiled.report['knn_report_accuracy']:.4f}) + 0.03"
        )
        assert compiled.report_gate.n_items >= 500
        assert compiled.report_gate.ci95[1] <= 0.05
        assert compiled.calibrated is True

    def test_calibration_gate_rejects_small_or_miscalibrated_slices(self):
        rng = np.random.default_rng(7)
        # 1) Too few report items (< 500) -> never marked calibrated.
        p_small = np.tile([0.9, 0.1], (100, 1))
        y_small = (rng.random(100) >= 0.9).astype(np.int64)
        gate_small = evaluate_calibration_gate(p_small, y_small, min_report_items=500, repeats=100)
        assert gate_small.calibrated is False
        assert gate_small.additional_report_items_needed == 400

        # 2) Severely overconfident predictions (0.99 conf, 50% accuracy) -> ECE >> 0.05 -> refused.
        p_bad = np.tile([0.99, 0.01], (600, 1))
        y_bad = np.array([0, 1] * 300, dtype=np.int64)
        gate_bad = evaluate_calibration_gate(p_bad, y_bad, min_report_items=500, repeats=100)
        assert debiased_ece(p_bad, y_bad) > 0.40
        assert gate_bad.calibrated is False
        assert gate_bad.ci95[1] > 0.05

    def test_export_episodic_records_and_awr_weights_clip(self):
        rng = np.random.default_rng(3)
        opts = ("frontdoor", "coder_escalation")
        rows = [
            {
                "embedding": rng.normal(size=(16,)).astype(np.float32),
                "action": f"{opts[i % 2]}:direct",
                "q_value": 0.9 if i % 2 == 0 else 0.2,
                "group": i // 64,
            }
            for i in range(384)
        ]
        exported = export_episodic_records(rows, opts, seed=0)
        assert exported["x"].shape == (384, 16)
        assert set(np.unique(exported["split"]).tolist()) == {0, 1, 2}

        # Advantage weights clip cleanly at 20.0.
        w, tau = advantage_weights(
            np.array([100.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([True, True, True]),
            clip=20.0,
        )
        assert tau > 0
        assert float(w[0]) <= 20.0


# ── 3. Feature Flag Default-False & Flag-Off Parity ──────────────────────


class _FakeEmbedder:
    def __init__(self, vec: np.ndarray):
        self.vec = vec
        self.calls = 0

    def embed_task_ir(self, task_ir: dict[str, Any], side: str = "query") -> np.ndarray:
        self.calls += 1
        return self.vec


class _FakeRetriever:
    def __init__(self, vec: np.ndarray):
        self.embedder = _FakeEmbedder(vec)
        self.config = RetrievalConfig()
        self.last_role: str | None = None
        self.retrieve_calls = 0

    def retrieve_for_routing(self, task_ir: dict[str, Any], **kwargs: Any):
        self.retrieve_calls += 1
        return []

    def evaluate_risk_gate(self, results, route_key: str = ""):
        return {"enforced": False, "passed": True, "action": "not_enforced", "reason": "disabled"}

    def should_use_learned(self, results) -> bool:
        return False

    def get_best_action(self, results):
        return None

    def get_effective_confidence_threshold(self) -> float:
        return 0.6

    def update_last_role(self, role: str) -> None:
        self.last_role = role


class _FakeRuleRouter:
    def route(self, task_ir: dict[str, Any]) -> list[str]:
        return ["frontdoor"]


class TestFlagOffParityAndIntegration:
    def test_venn_bilinear_head_flag_defaults_false_in_test_and_prod(self):
        assert Features().venn_bilinear_head is False
        assert get_features(production=False).venn_bilinear_head is False
        assert get_features(production=True).venn_bilinear_head is False

    def test_flag_off_parity_across_helper_hybrid_router_and_native(self):
        options = ("frontdoor", "coder_escalation")
        opt_vecs = np.zeros((2, 768), dtype=np.float32)
        opt_vecs[0, 0] = 1.0
        opt_vecs[1, 1] = 1.0
        head = BilinearHead(state_dim=2304, option_dim=768, rank=16, seed=0)
        head.left_weight[:] = 0.0
        head.right_weight[:] = 0.0
        # Force strong deterministic logit favoring option 1 ("coder_escalation").
        head.left_weight[0, 0] = 5.0
        head.right_weight[1, 0] = 5.0
        head.bind_options(options, opt_vecs)
        head.calibrated = True

        state = np.zeros((2304,), dtype=np.float32)
        state[0] = 1.0

        # Flag OFF (default): score_with_venn_flag returns None.
        assert score_with_venn_flag(head, state, caller="hybrid_router") is None

        # Flag OFF in HybridRouter: identical to incumbent rules routing with zero Venn hit.
        retriever_off = _FakeRetriever(state)
        router = HybridRouter(
            retriever=retriever_off,  # type: ignore[arg-type]
            rule_based_router=_FakeRuleRouter(),  # type: ignore[arg-type]
            venn_bilinear_head=head,
            venn_confidence_threshold=0.6,
        )
        router._live_routing_roles = {"frontdoor", "coder_escalation"}
        task_ir = {"task_type": "code", "objective": "fix bug", "venn_state_vector": state}
        roles_off, strat_off = router.route(task_ir)
        assert roles_off == ["frontdoor"]
        assert strat_off == "rules"
        assert retriever_off.retrieve_calls == 1

        # Flag OFF in native.py bridge: returns None.
        q = Question(id="route", kind=QuestionKind.CHOICE, text="Route?", options=options)
        assert score_choice_advisory_venn(q, state, head, caller="typed_decision_router") is None

        # Flag ON: HybridRouter uses calibrated Venn advisory head without calling retriever!
        set_features(Features(venn_bilinear_head=True))
        retriever_on = _FakeRetriever(state)
        router_on = HybridRouter(
            retriever=retriever_on,  # type: ignore[arg-type]
            rule_based_router=_FakeRuleRouter(),  # type: ignore[arg-type]
            venn_bilinear_head=head,
            venn_confidence_threshold=0.6,
        )
        router_on._live_routing_roles = {"frontdoor", "coder_escalation"}
        roles_on, strat_on = router_on.route(task_ir)
        assert roles_on == ["coder_escalation"]
        assert strat_on == "venn_bilinear_advisory"
        assert retriever_on.retrieve_calls == 0
        assert router_on.last_decision_meta["advisory_only"] is True
        assert router_on.last_decision_meta["authoritative"] is False

        # Flag ON in native.py bridge: returns typed Decision(mode="venn_advisory").
        dec = score_choice_advisory_venn(q, state, head, caller="typed_decision_router")
        assert dec is not None
        assert dec.mode == "venn_advisory"
        assert dec.value == "coder_escalation"
        assert dec.probabilities["coder_escalation"] > 0.99

        # Uncalibrated head is refused by HybridRouter and native bridge (falls back safely).
        head.calibrated = False
        assert score_choice_advisory_venn(q, state, head, caller="typed_decision_router") is None
        roles_uncal, strat_uncal = router_on.route(task_ir)
        assert roles_uncal == ["frontdoor"]
        assert strat_uncal == "rules"


# ── 4. Strict Advisory-Only Contract (SecurityCallerRefusedError) ────────


class TestSecurityCallerRefusal:
    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"caller": "security_gate"},
            {"caller": "guardrail_engine"},
            {"caller": "exec_containment"},
            {"caller": "ebpf_lsm_monitor"},
            {"caller": "landlock_broker"},
            {"caller": "authz_policy"},
            {"caller": "safety_filter"},
            {"caller": "prompt_injection_scanner"},
            {"caller": "sandbox_enforcer"},
            {"caller": "hybrid_router", "purpose": "guardrail_enforcement"},
            {"caller": "hybrid_router", "domain": "containment"},
            {"caller": "hybrid_router", "authoritative": True},
            {"caller": ""},
            {"caller": "   "},
        ],
    )
    def test_security_and_authoritative_callers_unconditionally_refused(self, bad_kwargs):
        options = ("frontdoor", "coder_escalation")
        opt_vecs = np.eye(2, 768, dtype=np.float32)
        head = BilinearHead(state_dim=2304, option_dim=768, rank=16, seed=0)
        head.bind_options(options, opt_vecs)
        head.calibrated = True
        state = np.zeros((2304,), dtype=np.float32)
        q = Question(id="route", kind=QuestionKind.CHOICE, text="Route?", options=options)

        # Direct validator refuses unconditionally.
        with pytest.raises(SecurityCallerRefusedError):
            validate_advisory_caller(**bad_kwargs)

        # Direct BilinearHead.score refuses unconditionally.
        with pytest.raises(SecurityCallerRefusedError):
            head.score(state, **bad_kwargs)

        # Flag OFF still refuses security callers unconditionally.
        set_features(Features(venn_bilinear_head=False))
        with pytest.raises(SecurityCallerRefusedError):
            score_with_venn_flag(head, state, **bad_kwargs)
        with pytest.raises(SecurityCallerRefusedError):
            score_choice_advisory_venn(q, state, head, **bad_kwargs)

        # Flag ON also refuses security callers unconditionally.
        set_features(Features(venn_bilinear_head=True))
        with pytest.raises(SecurityCallerRefusedError):
            score_with_venn_flag(head, state, **bad_kwargs)
        with pytest.raises(SecurityCallerRefusedError):
            score_choice_advisory_venn(q, state, head, **bad_kwargs)

    def test_hybrid_router_propagates_security_caller_refusal(self):
        options = ("frontdoor", "coder_escalation")
        head = BilinearHead(state_dim=2304, option_dim=768, rank=16, seed=0)
        head.bind_options(options, np.eye(2, 768, dtype=np.float32))
        head.calibrated = True
        state = np.zeros((2304,), dtype=np.float32)

        set_features(Features(venn_bilinear_head=True))
        router = HybridRouter(
            retriever=_FakeRetriever(state),  # type: ignore[arg-type]
            rule_based_router=_FakeRuleRouter(),  # type: ignore[arg-type]
            venn_bilinear_head=head,
        )
        with pytest.raises(SecurityCallerRefusedError):
            router.route(
                {
                    "task_type": "code",
                    "objective": "check safety",
                    "caller": "exec_containment_guardrail",
                    "venn_state_vector": state,
                }
            )
