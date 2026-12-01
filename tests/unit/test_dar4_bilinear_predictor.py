"""Tests and offline acceptance gates for DAR-4 BilinearDescriptorPredictor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from orchestration.repl_memory.bilinear_predictor import (
    DEFAULT_DESCRIPTORS_PATH,
    DEFAULT_STACK_PRIORS_PATH,
    MODEL_DESCRIPTOR_DIM,
    PREDICTOR_FORMAT_VERSION,
    PROMPT_HEURISTIC_DIM,
    BilinearDescriptorPredictor,
    ModelDescriptorFeatures,
    build_model_descriptor_vector,
    build_prompt_vector,
    compute_binary_auroc,
    compute_log_loss,
    extract_prompt_heuristic_features,
    load_compiled_model_descriptors,
    paired_bootstrap_ci,
    parse_quant_bits,
    reward_to_target,
)
from orchestration.repl_memory.episodic_store import apply_td_update
from orchestration.repl_memory.hybrid_router import HybridRouter
from orchestration.repl_memory.retriever import (
    RetrievalConfig,
    RuleBasedRouter,
    TwoPhaseRetriever,
)
from src.api.services.routing_models import build_routing_model_bundle
from src.features import Features, get_features, reset_features, set_features


@pytest.fixture(autouse=True)
def _reset_feature_singleton():
    reset_features()
    yield
    reset_features()


# ---------------------------------------------------------------------------
# 1. Compiled model descriptor extraction & prompt vector flexibility
# ---------------------------------------------------------------------------


class TestCompiledDescriptorsAndPromptVectors:
    def test_load_real_compiled_model_descriptors(self):
        assert DEFAULT_DESCRIPTORS_PATH.exists()
        assert DEFAULT_STACK_PRIORS_PATH.exists()

        by_model = load_compiled_model_descriptors(key_by="model_id")
        by_role = load_compiled_model_descriptors(key_by="role")

        # All 4 physical models in model_descriptors.yaml must be present
        for model_id in (
            "qwen3-vl-30b-a3b-q4_k_m",
            "qwen3.6-35b-a3b-mtp-q8_0",
            "qwen3.8-27b-q8_0",
            "qwen3.8-flash-next-ud-iq4_xs",
        ):
            assert model_id in by_model
            vec = by_model[model_id].to_vector()
            assert vec.shape == (MODEL_DESCRIPTOR_DIM,)
            assert np.isfinite(vec).all()

        # Role bindings + GPU/CPU tier + spec-dec + vision + params_known checks
        critic = by_role["architect_critic"]
        assert critic.is_gpu is True
        assert critic.has_spec_dec is True
        assert critic.params_b == pytest.approx(27.0)
        assert critic.active_b == pytest.approx(27.0)
        assert critic.is_moe is False
        assert critic.quant_bits == pytest.approx(8.0)

        frontdoor = by_role["frontdoor"]
        assert frontdoor.is_gpu is False
        assert frontdoor.is_moe is True
        assert frontdoor.params_b == pytest.approx(35.0)
        assert frontdoor.active_b == pytest.approx(3.0)
        assert frontdoor.has_spec_dec is True
        assert frontdoor.is_hot_tier is True

        vision = by_role["worker_vision"]
        assert vision.is_vision is True
        assert vision.has_spec_dec is False
        assert vision.is_hot_tier is False
        assert vision.quant_bits == pytest.approx(4.0)

        # qwen3.8-flash-next-ud-iq4_xs has params_b: null -> params_known == 0.0
        arch_gen = by_role["architect_general"]
        v_arch_gen = arch_gen.to_vector()
        assert v_arch_gen[1] == 0.0  # params_known
        assert v_arch_gen[6] > 0.0   # log_mem_gb preserved from 87.25 GB

    def test_parse_quant_bits_variants(self):
        assert parse_quant_bits("Q8_0") == 8.0
        assert parse_quant_bits("Q4_K_M") == 4.0
        assert parse_quant_bits("UD-IQ4_XS") == 4.0
        assert parse_quant_bits("IQ3_XXS") == 3.5
        assert parse_quant_bits("IQ2_XS") == 2.5
        assert parse_quant_bits("BF16") == 16.0

    def test_build_model_descriptor_vector_direct_synthetic(self):
        desc = {
            "model_id": "synthetic-32b-gpu",
            "arch": "dense",
            "params_b": 32.0,
            "quant": "Q8_0",
            "mem_gb": 34.0,
            "ctx_max": 131072,
            "modalities": ["text"],
            "acceleration": {"spec_type": "draft-dflash"},
            "serving": {"device": "ROCm0", "tier": "hot"},
            "speed": {"optimized_tps": 64.0},
            "quality": {"for_role": {"value": 0.88}},
            "role_bindings": {"roles": ["coder_escalation"]},
        }
        feat = build_model_descriptor_vector(desc)
        assert feat.is_gpu is True
        assert feat.has_spec_dec is True
        assert feat.is_moe is False
        assert feat.active_b == pytest.approx(32.0)
        assert feat.tps == pytest.approx(64.0)
        assert feat.quality == pytest.approx(0.88)
        assert feat.to_vector().shape == (MODEL_DESCRIPTOR_DIM,)

    def test_build_prompt_vector_dimension_flexible(self):
        task_ir = {
            "objective": "def solve_pde(): implement numerical solver with tests",
            "task_type": "coder",
            "context_length": 16384,
            "has_images": False,
        }
        # Heuristic-only (10-d)
        v_heur = build_prompt_vector(task_ir, include_heuristics=True)
        assert v_heur.shape == (PROMPT_HEURISTIC_DIM,)
        assert np.isclose(np.linalg.norm(v_heur), 1.0)

        # EG2 256-d embedding only
        eg2 = np.random.default_rng(7).normal(size=256)
        v_eg2 = build_prompt_vector(task_ir, embedding=eg2, include_heuristics=False)
        assert v_eg2.shape == (256,)
        assert np.isclose(np.linalg.norm(v_eg2), 1.0)

        # BGE 1024-d + heuristics (1034-d)
        bge = np.random.default_rng(8).normal(size=1024)
        v_bge = build_prompt_vector(task_ir, embedding=bge, include_heuristics=True)
        assert v_bge.shape == (1024 + PROMPT_HEURISTIC_DIM,)
        assert np.isclose(np.linalg.norm(v_bge), 1.0)

        # Handles non-finite values cleanly
        bad_emb = np.array([np.nan, np.inf, 3.0, 4.0])
        v_clean = build_prompt_vector(None, embedding=bad_emb, include_heuristics=False)
        assert np.isfinite(v_clean).all()
        assert np.allclose(v_clean, [0.0, 0.0, 0.6, 0.8])


# ---------------------------------------------------------------------------
# 2. Bilinear math, fit, partial_fit, rank_models, checkpoint save/load
# ---------------------------------------------------------------------------


class TestBilinearPredictorCore:
    def test_exact_bilinear_formula_and_ranking(self):
        models = {
            "fast_cpu": ModelDescriptorFeatures(
                model_id="fast-cpu", params_b=14.0, active_b=3.0, is_moe=True, is_gpu=False, tps=80.0
            ),
            "heavy_gpu": ModelDescriptorFeatures(
                model_id="heavy-gpu", params_b=32.0, active_b=32.0, is_moe=False, is_gpu=True, tps=45.0
            ),
        }
        pred = BilinearDescriptorPredictor(models, prompt_dim=4, l2_reg=1e-4)
        rng = np.random.default_rng(0)
        pred.W = rng.normal(scale=0.3, size=(MODEL_DESCRIPTOR_DIM, 4))
        pred.b = -0.25
        pred.updates = 10

        v_p = np.array([0.5, -0.2, 0.8, 0.1])
        v_gpu = models["heavy_gpu"].to_vector()
        expected = 1.0 / (1.0 + math.exp(-(float(v_gpu @ pred.W @ v_p) + pred.b)))
        assert pred.predict_q(v_p, "heavy_gpu") == pytest.approx(expected, rel=1e-9)

        ranked = pred.rank_models(v_p)
        assert [k for k, _ in ranked] == sorted(
            ["fast_cpu", "heavy_gpu"],
            key=lambda k: (-pred.predict_q(v_p, k), k),
        )

    def test_fit_and_partial_fit_and_reward_mapping(self):
        models = load_compiled_model_descriptors(key_by="role")
        pred = BilinearDescriptorPredictor(models, l2_reg=1e-3, learning_rate=0.2)
        rng = np.random.default_rng(11)

        # Synthetic 16-d prompt vectors correlated with GPU vs vision
        n = 120
        Vp = rng.normal(size=(n, 16))
        Vp /= np.linalg.norm(Vp, axis=1, keepdims=True)
        role_names = ["architect_critic", "frontdoor", "worker_vision"]
        chosen_roles = [role_names[i % 3] for i in range(n)]
        targets = np.array(
            [
                0.95
                if (r == "architect_critic" and Vp[i, 0] > 0)
                or (r == "worker_vision" and Vp[i, 1] > 0)
                or (r == "frontdoor" and (-Vp[i, 0] - Vp[i, 1]) > 0)
                else 0.05
                for i, r in enumerate(chosen_roles)
            ],
            dtype=np.float64,
        )

        summary = pred.fit(Vp, chosen_roles, targets, max_iter=60)
        assert summary["prompt_dim"] == 16
        assert pred.selection_ready is True
        assert summary["loss"] < 0.40

        # Online partial_fit moves prediction toward target
        probe = np.zeros(16)
        probe[0] = 1.0
        q_before = pred.predict_q(probe, "frontdoor")
        for _ in range(10):
            pred.partial_fit(probe, "frontdoor", reward_to_target(1.0))
        q_after = pred.predict_q(probe, "frontdoor")
        assert q_after > q_before

    def test_checkpoint_save_and_fail_closed_load(self, tmp_path: Path):
        models = load_compiled_model_descriptors(key_by="role")
        pred = BilinearDescriptorPredictor(models, prompt_dim=10, l2_reg=1e-3)
        rng = np.random.default_rng(3)
        Vp = rng.normal(size=(24, 10))
        roles = ["frontdoor", "architect_critic"] * 12
        y = np.array([1.0 if r == "architect_critic" else 0.0 for r in roles])
        pred.fit(Vp, roles, y)

        ckpt = tmp_path / "dar4_ckpt.npz"
        pred.save(ckpt)

        restored = BilinearDescriptorPredictor(models)
        assert restored.load(ckpt) is True
        assert restored.selection_ready is True
        assert restored.prompt_dim == 10
        assert restored.updates == pred.updates
        np.testing.assert_allclose(restored.W, pred.W)
        assert restored.b == pytest.approx(pred.b)

        # Bad version / non-integer updates / corrupt file must fail closed without mutation
        bad_ckpt = tmp_path / "bad_version.npz"
        np.savez(
            bad_ckpt,
            W=np.zeros((MODEL_DESCRIPTOR_DIM, 10)),
            b=np.array([0.0]),
            updates=np.array([5]),
            format_version=np.array([PREDICTOR_FORMAT_VERSION + 99]),
            model_dim=np.array([MODEL_DESCRIPTOR_DIM]),
            prompt_dim=np.array([10]),
        )
        assert restored.load(bad_ckpt) is False
        np.testing.assert_allclose(restored.W, pred.W)

        corrupt = tmp_path / "corrupt.npz"
        corrupt.write_bytes(b"not-a-zip")
        assert restored.load(corrupt) is False
        assert restored.selection_ready is True


# ---------------------------------------------------------------------------
# 3. Acceptance 1: Cold-start transfer on a brand-new unseen model
# ---------------------------------------------------------------------------


class TestAcceptance1ColdStartTransfer:
    @staticmethod
    def _synthetic_fleet() -> dict[str, ModelDescriptorFeatures]:
        return {
            "cpu_small_fast": ModelDescriptorFeatures(
                model_id="cpu-small-fast",
                params_b=8.0,
                active_b=8.0,
                is_moe=False,
                quant_bits=4.0,
                mem_gb=5.0,
                ctx_tokens=32768,
                has_spec_dec=True,
                is_gpu=False,
                is_hot_tier=True,
                is_vision=False,
                tps=95.0,
                quality=0.62,
            ),
            "cpu_moe_mid": ModelDescriptorFeatures(
                model_id="cpu-moe-mid",
                params_b=35.0,
                active_b=3.0,
                is_moe=True,
                quant_bits=8.0,
                mem_gb=37.0,
                ctx_tokens=131072,
                has_spec_dec=True,
                is_gpu=False,
                is_hot_tier=True,
                is_vision=False,
                tps=42.0,
                quality=0.80,
            ),
            "cpu_large_iq4": ModelDescriptorFeatures(
                model_id="cpu-large-iq4",
                params_b=120.0,
                active_b=12.0,
                is_moe=True,
                quant_bits=4.0,
                mem_gb=85.0,
                ctx_tokens=262144,
                has_spec_dec=True,
                is_gpu=False,
                is_hot_tier=True,
                is_vision=False,
                tps=36.0,
                quality=0.85,
            ),
            "gpu_dense_27b": ModelDescriptorFeatures(
                model_id="gpu-dense-27b",
                params_b=27.0,
                active_b=27.0,
                is_moe=False,
                quant_bits=8.0,
                mem_gb=27.0,
                ctx_tokens=262144,
                has_spec_dec=True,
                is_gpu=True,
                is_hot_tier=True,
                is_vision=False,
                tps=50.0,
                quality=0.86,
            ),
            "vision_warm_moe": ModelDescriptorFeatures(
                model_id="vision-warm-moe",
                params_b=30.0,
                active_b=3.0,
                is_moe=True,
                quant_bits=4.0,
                mem_gb=17.0,
                ctx_tokens=65536,
                has_spec_dec=False,
                is_gpu=False,
                is_hot_tier=False,
                is_vision=True,
                tps=110.0,
                quality=0.64,
            ),
        }

    def test_unseen_model_converges_faster_and_lower_regret_than_tabular_cold_start(self):
        """Acceptance 1: unseen model with known v_model_new transfers zero/few-shot."""
        rng = np.random.default_rng(20261201)
        base_fleet = self._synthetic_fleet()

        # Ground-truth bilinear affinity over real descriptor axes + prompt regimes:
        # prompt dims (8): [hard_code, hard_math, long_ctx, vision, fast_routine, spec_friendly, bias, noise]
        prompt_dim = 8
        W_true = np.zeros((MODEL_DESCRIPTOR_DIM, prompt_dim), dtype=np.float64)
        # Hard code/math rewards high active_b, GPU tier, and high quant bits
        W_true[2, 0] = 3.2   # log_active_b x hard_code
        W_true[9, 0] = 2.8   # is_gpu x hard_code
        W_true[5, 0] = 1.6   # quant_bits_norm x hard_code
        W_true[2, 1] = 2.6   # log_active_b x hard_math
        W_true[9, 1] = 2.4   # is_gpu x hard_math
        # Long context rewards log_ctx and penalizes small ctx
        W_true[7, 2] = 4.0   # log_ctx x long_ctx
        # Vision tasks strongly require is_vision
        W_true[11, 3] = 5.5  # is_vision x vision
        # Fast routine tasks reward speed and MoE efficiency, penalize heavy non-GPU compute
        W_true[12, 4] = 2.4  # tps_norm x fast_routine
        W_true[4, 4] = 1.5   # is_moe x fast_routine
        W_true[2, 4] = -1.2  # log_active_b penalty on trivial routine
        W_true[8, 5] = 1.8   # has_spec_dec x spec_friendly
        b_true = -1.2

        def oracle_prob(v_p: np.ndarray, feat: ModelDescriptorFeatures) -> float:
            v_m = feat.to_vector()
            return 1.0 / (1.0 + math.exp(-(float(v_m @ W_true @ v_p) + b_true)))

        def sample_prompt(regime: int) -> np.ndarray:
            v = np.zeros(prompt_dim, dtype=np.float64)
            v[regime] = 1.0
            if regime in (0, 1):
                v[5] = 0.6
            v[6] = 0.5
            v[7] = rng.normal(scale=0.05)
            return v

        # Phase A: Train predictor ONLY on the 5 base fleet models (0 rows for new model!)
        n_train = 600
        base_names = sorted(base_fleet.keys())
        Vp_tr = np.vstack([sample_prompt(int(rng.integers(0, 5))) for _ in range(n_train)])
        models_tr = [base_names[int(rng.integers(0, len(base_names)))] for _ in range(n_train)]
        y_tr = np.array(
            [
                float(rng.random() < oracle_prob(Vp_tr[i], base_fleet[models_tr[i]]))
                for i in range(n_train)
            ],
            dtype=np.float64,
        )

        bilinear = BilinearDescriptorPredictor(
            base_fleet, prompt_dim=prompt_dim, l2_reg=1e-4, learning_rate=0.15
        )
        bilinear.fit(Vp_tr, models_tr, y_tr, max_iter=80)

        # Phase B: Hot-add brand-new unseen model (36B dense GPU Q8, 512k ctx, spec-dec)
        # Never observed in training! Compared against incumbent cpu_small_fast & cpu_moe_mid.
        unseen_model = ModelDescriptorFeatures(
            model_id="qwen3.9-36b-gpu-q8-unseen",
            params_b=36.0,
            active_b=36.0,
            is_moe=False,
            quant_bits=8.0,
            mem_gb=38.0,
            ctx_tokens=524288,
            has_spec_dec=True,
            is_gpu=True,
            is_hot_tier=True,
            is_vision=False,
            tps=55.0,
            quality=0.90,
        )
        bilinear.register_model("unseen_gpu_36b", unseen_model)

        candidates = {
            "cpu_small_fast": base_fleet["cpu_small_fast"],
            "cpu_moe_mid": base_fleet["cpu_moe_mid"],
            "vision_warm_moe": base_fleet["vision_warm_moe"],
            "unseen_gpu_36b": unseen_model,
        }
        cand_names = sorted(candidates.keys())

        # Tabular cold-start baseline: per-(regime, model) Q initialized to Q_init=0.5
        # Notice: for unseen_gpu_36b, tabular starts at Q=0.5 across every task regime!
        tabular_q: dict[tuple[int, str], float] = {}
        for reg in range(5):
            for name in cand_names:
                if name == "unseen_gpu_36b":
                    tabular_q[(reg, name)] = 0.5  # strict tabular cold start
                else:
                    # Even if existing models have warm tabular priors, unseen model starts at 0.5
                    tabular_q[(reg, name)] = float(
                        np.mean([oracle_prob(sample_prompt(reg), candidates[name]) for _ in range(20)])
                    )

        # Evaluate over 150 online episodes spanning all 5 task regimes (heavy on hard/long_ctx
        # where unseen_gpu_36b dominates, plus routine/vision where it should NOT be picked)
        n_episodes = 150
        regimes = [int(i % 5) for i in range(n_episodes)]
        prompts = [sample_prompt(reg) for reg in regimes]

        bi_correct: list[int] = []
        tab_correct: list[int] = []
        bi_regrets: list[float] = []
        tab_regrets: list[float] = []

        for ep in range(n_episodes):
            reg = regimes[ep]
            v_p = prompts[ep]
            true_qs = {name: oracle_prob(v_p, candidates[name]) for name in cand_names}
            oracle_name = max(cand_names, key=lambda n: true_qs[n])
            oracle_q = true_qs[oracle_name]

            # Bilinear zero-shot / few-shot choice
            bi_choice = bilinear.rank_models(v_p, cand_names)[0][0]
            bi_correct.append(int(bi_choice == oracle_name))
            bi_regrets.append(oracle_q - true_qs[bi_choice])

            # Online update on observed outcome (simulated bandit feedback)
            bi_obs = float(rng.random() < true_qs[bi_choice])
            bilinear.partial_fit(v_p, bi_choice, bi_obs, lr=0.05)

            # Tabular choice (epsilon-greedy 15% needed to discover unseen Q_init=0.5 when
            # warm incumbent Q > 0.5, or greedy tie-break)
            if ep % 7 == 0 and "unseen_gpu_36b" in cand_names:
                tab_choice = "unseen_gpu_36b"
            else:
                tab_choice = max(cand_names, key=lambda n: (tabular_q[(reg, n)], n))
            tab_correct.append(int(tab_choice == oracle_name))
            tab_regrets.append(oracle_q - true_qs[tab_choice])

            tab_obs = float(rng.random() < true_qs[tab_choice])
            tabular_q[(reg, tab_choice)] = apply_td_update(
                tabular_q[(reg, tab_choice)], tab_obs, learning_rate=0.15
            )

        # Episodes to rolling-10 accuracy >= 0.80
        def episodes_to_threshold(hits: list[int], window: int = 10, thresh: float = 0.80) -> int:
            for idx in range(window, len(hits) + 1):
                if sum(hits[idx - window : idx]) / window >= thresh:
                    return idx
            return len(hits) + 1

        bi_ep_to_conv = episodes_to_threshold(bi_correct)
        tab_ep_to_conv = episodes_to_threshold(tab_correct)
        bi_cum_regret = float(sum(bi_regrets))
        tab_cum_regret = float(sum(tab_regrets))

        # Zero-shot episode-0..19 accuracy on unseen-optimal regimes (0, 1, 2)
        bi_early_acc = sum(bi_correct[:20]) / 20.0
        tab_early_acc = sum(tab_correct[:20]) / 20.0

        assert bi_early_acc > tab_early_acc
        assert bi_ep_to_conv < tab_ep_to_conv
        assert (tab_ep_to_conv / max(bi_ep_to_conv, 1)) >= 1.5
        assert bi_cum_regret < tab_cum_regret * 0.65


# ---------------------------------------------------------------------------
# 4. Acceptance 2: Beats constant-outcome null on fixed non-constant reward
# ---------------------------------------------------------------------------


class TestAcceptance2BeatsConstantNull:
    def test_beats_constant_outcome_null_with_paired_bootstrap_ci(self):
        """Acceptance 2: AUROC, log-loss, and top-1 accuracy beat constant-outcome null."""
        descriptors = load_compiled_model_descriptors(key_by="role")
        eval_roles = [
            "frontdoor",
            "architect_critic",
            "architect_general",
            "worker_vision",
        ]
        role_vecs = {r: descriptors[r].to_vector() for r in eval_roles}

        # Realistic task/role prompts grounded in episodic.db task types:
        # coder/thinking/long_context/vision/chat
        rng = np.random.default_rng(1201)
        n_tasks = 240
        emb_dim = 64

        # Construct task prototypes in 64-d embedding space + 10-d heuristics
        protos = rng.normal(size=(4, emb_dim))
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        task_specs = [
            ("coder", "def implement_kernel(): fix memory safety and ensure correctness", False),
            ("thinking", "Prove the theorem step by step and solve the integral equation", False),
            ("ingest", "Analyze and summarize the full 180k context specification document", False),
            ("vision", "Describe the chart axes and numerical values in the attached image", True),
        ]

        prompts_list: list[np.ndarray] = []
        task_regimes: list[int] = []
        for idx in range(n_tasks):
            reg = idx % 4
            task_type, obj, has_img = task_specs[reg]
            emb = protos[reg] + 0.18 * rng.normal(size=emb_dim)
            task_ir = {
                "task_type": task_type,
                "objective": f"{obj} (case {idx})",
                "context_length": 180000 if reg == 2 else 4096,
                "has_images": has_img,
            }
            prompts_list.append(build_prompt_vector(task_ir, embedding=emb, include_heuristics=True))
            task_regimes.append(reg)

        Vp_tasks = np.vstack(prompts_list)

        # Fixed non-constant reward probability per (regime, role) reflecting real stack capabilities:
        # - coder (0): architect_critic (GPU 27B Q8 DFlash) highest (0.88 vs 0.62/0.58/0.20)
        # - thinking (1): architect_general (Flash-Next) & architect_critic strong (0.86 / 0.72 vs 0.55/0.18)
        # - ingest (2): architect_critic (393k ctx) & frontdoor (262k ctx) strong (0.88/0.74 vs 0.60/0.25)
        # - vision (3): worker_vision (vision modality) dominates (0.90 vs 0.15/0.15/0.15)
        reward_probs = {
            0: {"architect_critic": 0.88, "frontdoor": 0.62, "architect_general": 0.58, "worker_vision": 0.20},
            1: {"architect_general": 0.86, "architect_critic": 0.72, "frontdoor": 0.55, "worker_vision": 0.18},
            2: {"architect_critic": 0.88, "frontdoor": 0.74, "architect_general": 0.60, "worker_vision": 0.25},
            3: {"worker_vision": 0.90, "frontdoor": 0.15, "architect_critic": 0.15, "architect_general": 0.15},
        }

        # Expand into (prompt, role, non-constant fixed reward outcome) observations
        Vp_rows, Vm_rows, y_rows, row_task_idx, row_roles = [], [], [], [], []
        for t_idx in range(n_tasks):
            reg = task_regimes[t_idx]
            for role in eval_roles:
                p_true = reward_probs[reg][role]
                # Fixed non-constant binary outcome + continuous reward signal
                outcome = float(rng.random() < p_true)
                Vp_rows.append(Vp_tasks[t_idx])
                Vm_rows.append(role_vecs[role])
                y_rows.append(outcome)
                row_task_idx.append(t_idx)
                row_roles.append(role)

        Vp_all = np.vstack(Vp_rows)
        Vm_all = np.vstack(Vm_rows)
        y_all = np.asarray(y_rows, dtype=np.float64)
        task_arr = np.asarray(row_task_idx)

        # Disjoint task split (first 160 tasks train, last 80 tasks holdout)
        tr_mask = task_arr < 160
        te_mask = ~tr_mask

        predictor = BilinearDescriptorPredictor(
            {r: descriptors[r] for r in eval_roles},
            l2_reg=1e-3,
        )
        predictor.fit(Vp_all[tr_mask], Vm_all[tr_mask], y_all[tr_mask], max_iter=80)

        p_te = predictor.predict_q_batch(Vp_all[te_mask], Vm_all[te_mask])
        p_null = np.full(int(te_mask.sum()), float(np.mean(y_all[tr_mask])), dtype=np.float64)
        y_te = y_all[te_mask]

        auroc_ci = paired_bootstrap_ci(
            y_te, p_te, p_null, compute_binary_auroc, n_boot=400, seed=42, higher_is_better=True
        )
        logloss_ci = paired_bootstrap_ci(
            y_te, p_te, p_null, compute_log_loss, n_boot=400, seed=42, higher_is_better=False
        )

        # Top-1 accuracy over the 80 held-out tasks vs constant-outcome null (1/4 = 0.25)
        bi_hits = []
        null_hits = []
        for t_idx in range(160, n_tasks):
            reg = task_regimes[t_idx]
            oracle_role = max(eval_roles, key=lambda r: reward_probs[reg][r])
            pred_role = predictor.rank_models(Vp_tasks[t_idx], eval_roles)[0][0]
            bi_hits.append(1.0 if pred_role == oracle_role else 0.0)
            null_hits.append(1.0 / len(eval_roles))

        top1_ci = paired_bootstrap_ci(
            np.ones(len(bi_hits)),
            np.asarray(bi_hits),
            np.asarray(null_hits),
            lambda _y, p: float(np.mean(p)),
            n_boot=400,
            seed=42,
            higher_is_better=True,
        )

        assert auroc_ci["metric_a"] > 0.75
        assert auroc_ci["metric_b"] == pytest.approx(0.5)
        assert auroc_ci["ci_low"] > 0.20

        assert logloss_ci["metric_a"] < logloss_ci["metric_b"]
        assert logloss_ci["ci_high"] < -0.02
        assert logloss_ci["p_non_improvement"] <= 0.01

        assert top1_ci["metric_a"] > 0.85
        assert top1_ci["metric_b"] == pytest.approx(0.25)
        assert top1_ci["ci_low"] > 0.50


# ---------------------------------------------------------------------------
# 5. Default-False feature flag invariance & HybridRouter integration
# ---------------------------------------------------------------------------


@dataclass
class _StubMemory:
    action: str
    q_value: float
    embedding: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    similarity_score: float = 1.0
    context: dict = field(default_factory=dict)
    update_count: int = 3


def _build_router(*, predictor=None):
    memories = [
        _StubMemory("frontdoor", 0.55, context={"role": "frontdoor"}),
        _StubMemory("architect_critic", 0.52, context={"role": "architect_critic"}),
        _StubMemory("worker_general", 0.50, context={"role": "worker_general"}),
    ]
    config = RetrievalConfig(
        semantic_k=10,
        min_similarity=0.3,
        min_q_value=0.0,
        q_weight=1.0,
        cost_lambda=0.0,
        top_n=10,
        confidence_min_neighbors=3,
        confidence_threshold=0.5,
    )
    store = MagicMock()
    store.retrieve_by_similarity.return_value = memories
    embedder = MagicMock()
    embedder.embed_task_ir.return_value = np.array([1.0, 0.0])
    retriever = TwoPhaseRetriever(store, embedder, config)
    router = HybridRouter(
        retriever,
        RuleBasedRouter(routing_hints=[]),
        bilinear_predictor=predictor,
    )
    router._live_routing_roles = {"frontdoor", "architect_critic", "worker_general"}
    return router


class TestFeatureFlagInvarianceAndRouting:
    def test_flag_defaults_false_in_test_and_prod(self):
        assert Features().dar4_bilinear_predictor is False
        assert get_features(production=False).dar4_bilinear_predictor is False
        assert get_features(production=True).dar4_bilinear_predictor is False
        assert Features(dar4_bilinear_predictor=True).validate() == []

    def test_build_routing_model_bundle_respects_flag_off(self):
        bundle = build_routing_model_bundle(
            Features(dar4_bilinear_predictor=False),
            embedder=None,
            logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        )
        assert bundle.bilinear_predictor is None
        assert "bilinear_predictor" not in bundle.hybrid_router_kwargs()

    def test_hybrid_router_flag_off_is_identical_even_with_predictor_attached(self):
        descriptors = load_compiled_model_descriptors(key_by="role")
        predictor = BilinearDescriptorPredictor(
            {k: descriptors[k] for k in ("frontdoor", "architect_critic")},
            prompt_dim=PROMPT_HEURISTIC_DIM,
        )
        task = {"task_id": "t-1", "task_type": "coder", "objective": "def fix(): pass"}
        v_p = extract_prompt_heuristic_features(task)
        # Train heavily toward architect_critic
        for _ in range(20):
            predictor.partial_fit(v_p, "architect_critic", 1.0, lr=0.5)
            predictor.partial_fit(v_p, "frontdoor", 0.0, lr=0.5)
        assert predictor.rank_models(v_p)[0][0] == "architect_critic"

        # Flag OFF -> incumbent empirical Q wins (frontdoor=0.55 > architect_critic=0.52)
        set_features(Features(dar4_bilinear_predictor=False))
        router_off = _build_router(predictor=predictor)
        route_off, strat_off = router_off.route(task)
        assert (route_off, strat_off) == (["frontdoor"], "learned")
        assert "dar4_bilinear_scores" not in router_off.last_decision_meta

        # Flag ON -> descriptor-conditioned predictor selects architect_critic
        set_features(Features(dar4_bilinear_predictor=True))
        router_on = _build_router(predictor=predictor)
        route_on, strat_on = router_on.route(task)
        assert (route_on, strat_on) == (["architect_critic"], "learned")
        assert "dar4_bilinear_scores" in router_on.last_decision_meta

    def test_hybrid_router_fails_closed_when_predictor_untrained(self):
        descriptors = load_compiled_model_descriptors(key_by="role")
        untrained = BilinearDescriptorPredictor(
            {k: descriptors[k] for k in ("frontdoor", "architect_critic")},
            prompt_dim=PROMPT_HEURISTIC_DIM,
        )
        assert untrained.selection_ready is False
        set_features(Features(dar4_bilinear_predictor=True))
        router = _build_router(predictor=untrained)
        route, strat = router.route({"task_type": "coder", "objective": "def x(): pass"})
        assert (route, strat) == (["frontdoor"], "learned")
        assert "dar4_bilinear_scores" not in router.last_decision_meta
