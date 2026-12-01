"""Unit tests for TB-6-ROUTER GPU concurrency admission & np x budget surface."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from src.features import Features, get_features, reset_features, write_runtime_flag_overrides
from src.routing.gpu_concurrency_admission import (
    ACTION_ADMIT,
    ACTION_QUEUE,
    ACTION_ROUTE_CPU,
    ACTION_SHED_BUDGET,
    OPTIMAL_GPU_SERVING_CATALOG,
    GpuConcurrencyAdmissionController,
    GpuServingSurface,
    SurfacePoint,
    evaluate_gpu_concurrency_admission,
    get_gpu_admission_controller,
    get_gpu_serving_surface,
    gpu_np_budget_admission_enabled,
    lookup_np_policy,
    reset_gpu_admission_controller,
    select_best_gpu_arm,
)


@pytest.fixture(autouse=True)
def _isolated_features(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
        str(tmp_path / "runtime_flags.json"),
    )
    monkeypatch.delenv("ORCHESTRATOR_GPU_NP_BUDGET_ADMISSION", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_GPU_NP_BUDGET_ADMISSION", raising=False)
    reset_features()
    reset_gpu_admission_controller()
    yield
    reset_features()
    reset_gpu_admission_controller()


class TestFeatureFlagAndPassThrough:
    def test_feature_defaults_false_everywhere(self):
        assert Features().gpu_np_budget_admission is False
        assert get_features(production=False).gpu_np_budget_admission is False
        assert get_features(production=True).gpu_np_budget_admission is False
        assert gpu_np_budget_admission_enabled() is False

    def test_feature_runtime_and_env_toggleable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ORCHESTRATOR_GPU_NP_BUDGET_ADMISSION", "1")
        reset_features()
        assert get_features().gpu_np_budget_admission is True
        assert gpu_np_budget_admission_enabled() is True

        monkeypatch.delenv("ORCHESTRATOR_GPU_NP_BUDGET_ADMISSION", raising=False)
        reset_features()
        assert gpu_np_budget_admission_enabled() is False

        runtime_path = tmp_path / "runtime_flags.json"
        write_runtime_flag_overrides(
            {"gpu_np_budget_admission": True},
            set_by="unit-test",
            path=runtime_path,
        )
        reset_features()
        assert get_features().gpu_np_budget_admission is True
        assert gpu_np_budget_admission_enabled() is True

    def test_flag_off_unconditional_admit_passthrough(self):
        ctrl = GpuConcurrencyAdmissionController()
        # Even forbidden MoE np=2 and absurd VRAM budget must pass through ADMIT when flag is off.
        dec_moe = ctrl.evaluate_admission(
            "inkling2_mini",
            reasoning_budget_tokens=1_000_000,
            target_np=2,
        )
        assert dec_moe.action == ACTION_ADMIT
        assert dec_moe.admitted is True
        assert dec_moe.binding_constraint == "flag_off"
        assert dec_moe.reason == "flag_off"
        assert ctrl.active_slots("inkling2_mini") == ()

        dec_hook = evaluate_gpu_concurrency_admission(
            "architect_critic",
            reasoning_budget_tokens=65536,
            target_np=64,
            acquire=True,
        )
        assert dec_hook.action == ACTION_ADMIT
        assert dec_hook.admitted is True
        assert dec_hook.binding_constraint == "flag_off"
        assert get_gpu_admission_controller().active_slots("architect_critic") == ()


class TestNpCeilingEnforcement:
    @pytest.mark.parametrize(
        "budget,expected_ceiling",
        [
            (1024, 16),
            (2048, 16),
            (4096, 16),
            (8192, 16),
            (8193, 8),
            (16384, 8),
            (16385, 1),
            (32768, 1),
            (65536, 1),
        ],
    )
    def test_architect_critic_np_ceiling_buckets(self, budget, expected_ceiling):
        opt_np, agg_tps, per_req_tps, np_ceiling = lookup_np_policy("architect_critic", budget)
        assert np_ceiling == expected_ceiling
        assert 1 <= opt_np <= np_ceiling
        assert agg_tps > 0.0
        assert per_req_tps > 0.0

    def test_enforces_np16_at_8k(self):
        ctrl = GpuConcurrencyAdmissionController()
        for idx in range(16):
            dec = ctrl.acquire_slot("architect_critic", 8192, slot_id=f"s{idx}", enabled=True)
            assert dec.action == ACTION_ADMIT
            assert dec.admitted is True
            assert dec.active_slots == idx + 1

        # 17th slot exceeds np_ceiling(8192) == 16
        overflow = ctrl.evaluate_admission(
            "architect_critic", 8192, prefer_cpu_fallback=False, enabled=True
        )
        assert overflow.admitted is False
        assert overflow.action == ACTION_QUEUE
        assert overflow.binding_constraint == "np_ceiling"
        assert overflow.np_ceiling == 16

    def test_enforces_np8_at_16k(self):
        ctrl = GpuConcurrencyAdmissionController()
        for idx in range(8):
            dec = ctrl.acquire_slot("Qwen3.8-27B-Q8_0", 16384, slot_id=f"s{idx}", enabled=True)
            assert dec.action == ACTION_ADMIT
            assert dec.admitted is True

        overflow = ctrl.evaluate_admission(
            "Qwen3.8-27B-Q8_0", 16384, prefer_cpu_fallback=True, enabled=True
        )
        assert overflow.admitted is False
        assert overflow.action == ACTION_ROUTE_CPU
        assert overflow.fallback_target == "architect_general"
        assert overflow.binding_constraint == "np_ceiling"
        assert overflow.np_ceiling == 8

    def test_enforces_np1_at_32k_and_blocks_mixed_packing(self):
        ctrl = GpuConcurrencyAdmissionController()
        first = ctrl.acquire_slot(":8083", 32768, slot_id="deep-0", enabled=True)
        assert first.action == ACTION_ADMIT
        assert first.np_ceiling == 1

        # Second 32k request refused
        second = ctrl.evaluate_admission(
            "architect_critic", 32768, prefer_cpu_fallback=False, enabled=True
        )
        assert second.admitted is False
        assert second.action == ACTION_QUEUE
        assert second.binding_constraint == "np_ceiling"

        # Mixed-budget short request must also respect active 32k slot's np_ceiling=1
        short_behind = ctrl.evaluate_admission(
            "architect_critic", 2048, prefer_cpu_fallback=False, enabled=True
        )
        assert short_behind.admitted is False
        assert short_behind.binding_constraint == "np_ceiling"

        # Releasing the 32k slot opens admission again
        assert ctrl.release_slot("architect_critic", "deep-0") is True
        after_release = ctrl.acquire_slot("architect_critic", 32768, enabled=True)
        assert after_release.admitted is True


class TestMoeForbiddenNp2:
    @pytest.mark.parametrize("model_key", ["inkling2_mini", "q38fn_hybrid"])
    def test_moe_lookup_never_selects_forbidden_np2(self, model_key):
        surface = get_gpu_serving_surface(model_key)
        assert surface.is_moe is True
        assert 2 in surface.forbidden_nps
        for budget in (1024, 2048, 4096, 8192, 16384, 32768):
            opt_np, _, _, _ = lookup_np_policy(model_key, budget)
            assert opt_np != 2

    @pytest.mark.parametrize("model_key", ["inkling2_mini", "q38fn_hybrid"])
    def test_moe_explicit_np2_is_refused(self, model_key):
        ctrl = GpuConcurrencyAdmissionController()
        dec = ctrl.evaluate_admission(
            model_key, 2048, target_np=2, prefer_cpu_fallback=False, enabled=True
        )
        assert dec.admitted is False
        assert dec.action == ACTION_QUEUE
        assert dec.binding_constraint == "forbidden_np"

        dec_cpu = ctrl.evaluate_admission(
            model_key, 2048, target_np=2, prefer_cpu_fallback=True, enabled=True
        )
        assert dec_cpu.admitted is False
        assert dec_cpu.action == ACTION_ROUTE_CPU
        assert dec_cpu.binding_constraint == "forbidden_np"

    def test_dense_architect_critic_allows_np2(self):
        ctrl = GpuConcurrencyAdmissionController()
        dec = ctrl.evaluate_admission("architect_critic", 2048, target_np=2, enabled=True)
        assert dec.admitted is True
        assert dec.action == ACTION_ADMIT


class TestVramVsBwCollapseSheddingAndFallback:
    def test_bw_collapse_binds_before_vram_cap_sheds_and_falls_back(self):
        # q38fn_hybrid: vram_cap_gib=2.8, bw_collapse_budget_gib=1.5, kv_bytes_per_token=17952.
        # 98,304 tokens -> 98304 * 17952 / 1024^3 = 1.643555 GiB (> 1.5 BW collapse, < 2.8 VRAM cap).
        ctrl = GpuConcurrencyAdmissionController()
        shed = ctrl.evaluate_admission(
            "q38fn_hybrid",
            98304,
            allow_budget_shed=True,
            min_budget_tokens=1024,
            enabled=True,
        )
        assert shed.action == ACTION_SHED_BUDGET
        assert shed.admitted is True
        assert shed.binding_constraint == "bw_collapse"
        assert 1024 <= shed.granted_budget_tokens < 98304
        assert shed.projected_kv_gib <= shed.bw_collapse_budget_gib < shed.vram_cap_gib

        # With shedding disabled, falls back to CPU when prefer_cpu_fallback=True
        cpu_fb = ctrl.evaluate_admission(
            "q38fn_hybrid",
            98304,
            allow_budget_shed=False,
            prefer_cpu_fallback=True,
            enabled=True,
        )
        assert cpu_fb.action == ACTION_ROUTE_CPU
        assert cpu_fb.admitted is False
        assert cpu_fb.binding_constraint == "bw_collapse"
        assert cpu_fb.fallback_target == "architect_general_cpu_48t"

        # With shedding disabled and prefer_cpu_fallback=False, queues
        queued = ctrl.evaluate_admission(
            "q38fn_hybrid",
            98304,
            allow_budget_shed=False,
            prefer_cpu_fallback=False,
            enabled=True,
        )
        assert queued.action == ACTION_QUEUE
        assert queued.admitted is False
        assert queued.binding_constraint == "bw_collapse"

    def test_vram_cap_exceeded_sheds_or_rejects(self):
        # 200,000 tokens * 17952 B = 3.344 GiB > 2.8 GiB vram_cap_gib
        ctrl = GpuConcurrencyAdmissionController()
        shed = ctrl.evaluate_admission(
            "q38fn_hybrid",
            200000,
            allow_budget_shed=True,
            min_budget_tokens=1024,
            enabled=True,
        )
        assert shed.action == ACTION_SHED_BUDGET
        assert shed.admitted is True
        assert shed.binding_constraint == "vram_cap"
        assert shed.granted_budget_tokens < 200000

        rejected = ctrl.evaluate_admission(
            "q38fn_hybrid",
            200000,
            allow_budget_shed=False,
            prefer_cpu_fallback=True,
            enabled=True,
        )
        assert rejected.action == ACTION_ROUTE_CPU
        assert rejected.admitted is False
        assert rejected.binding_constraint == "vram_cap"

    def test_multi_slot_bw_collapse_below_vram_cap_on_custom_surface(self):
        # Custom surface where np_ceiling=16 at 16k allows packing until BW collapse binds before VRAM cap.
        custom = GpuServingSurface(
            model_id="test-27b-custom",
            role="test_role",
            port=9999,
            is_moe=False,
            kv_bytes_per_token=65536,
            vram_cap_gib=24.0,
            bw_collapse_budget_gib=4.0,
            np_ceiling_by_budget={16384: 16},
            surface_points=(
                SurfacePoint(16384, 1, 50.0, 50.0),
                SurfacePoint(16384, 4, 110.0, 27.5),
            ),
            cpu_fallback_role="cpu_fallback",
        )
        ctrl = GpuConcurrencyAdmissionController(catalog={"test": custom})
        # 4 slots * 16384 * 65536 = 4.0 GiB exact
        for i in range(4):
            dec = ctrl.acquire_slot("test", 16384, slot_id=f"c{i}", enabled=True)
            assert dec.action == ACTION_ADMIT
        assert ctrl.active_kv_gib("test") == pytest.approx(4.0, rel=1e-6)

        # 5th slot exceeds bw_collapse_budget_gib=4.0 while far under vram_cap_gib=24.0
        fifth = ctrl.evaluate_admission(
            "test", 16384, allow_budget_shed=True, min_budget_tokens=1024, enabled=True
        )
        assert fifth.action == ACTION_ROUTE_CPU
        assert fifth.admitted is False
        assert fifth.binding_constraint == "bw_collapse"
        assert fifth.fallback_target == "cpu_fallback"


class TestC27R5SurfaceConsistencyAndHook:
    def test_catalog_surfaces_are_frozen(self):
        surface = get_gpu_serving_surface("architect_critic")
        with pytest.raises(dataclasses.FrozenInstanceError):
            surface.port = 9999  # type: ignore[misc]
        with pytest.raises(TypeError):
            surface.np_ceiling_by_budget[8192] = 99  # type: ignore[index]
        assert set(OPTIMAL_GPU_SERVING_CATALOG.keys()) == {
            "architect_critic",
            "inkling2_mini",
            "q38fn_hybrid",
            "frontdoor_mi210_vram",
        }

    def test_c27_r5_verified_numbers_match_catalog(self):
        ac = get_gpu_serving_surface("architect_critic")
        assert ac.model_id == "Qwen3.8-27B-Q8_0"
        assert ac.port == 8083
        assert ac.is_moe is False

        ink2 = get_gpu_serving_surface("inkling2_mini")
        assert ink2.model_id == "Inkling-2-Mini-GSQ-RCO-IQ3_S"
        assert ink2.is_moe is True
        assert ink2.forbidden_nps == (2,)

        q38fn = get_gpu_serving_surface("q38fn_hybrid")
        assert q38fn.model_id == "Qwen3.8-Flash-Next-UD-IQ4_XS"
        assert q38fn.port == 8074
        assert q38fn.is_moe is True
        assert q38fn.forbidden_nps == (2,)

        # Cross-verify against the live workspace C27-r5 matrix JSON when available
        matrix_path = Path(
            "/workspace/repos/epyc-inference-research/data/c26-campaign-20261130/"
            "C27-R5-MI210-PPL-ROUTES-AND-SERVING-MATRIX.json"
        )
        if matrix_path.exists():
            matrix = json.loads(matrix_path.read_text(encoding="utf-8"))["stage4_serving_np_matrix"]
            ac_pts = {(sp.budget_tokens, sp.np): sp for sp in ac.surface_points}
            assert ac_pts[(8192, 2)].agg_tps == pytest.approx(
                matrix["27b_df2_np2"]["agg_tps"], abs=0.02
            )
            assert ac_pts[(8192, 8)].agg_tps == pytest.approx(
                matrix["27b_df2_np8"]["agg_tps"], abs=0.02
            )
            ink2_pts = {(sp.budget_tokens, sp.np): sp for sp in ink2.surface_points}
            assert ink2_pts[(8192, 8)].agg_tps == pytest.approx(
                matrix["ink2_plain_np8"]["agg_tps"], abs=0.02
            )
            assert ink2_pts[(8192, 16)].agg_tps == pytest.approx(
                matrix["ink2_plain_np16"]["agg_tps"], abs=0.02
            )
            assert ink2_pts[(8192, 32)].agg_tps == pytest.approx(
                matrix["ink2_plain_np32"]["agg_tps"], abs=0.02
            )

    def test_integration_hook_alias_resolution_and_non_gpu_passthrough(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_GPU_NP_BUDGET_ADMISSION", "1")
        reset_features()

        # Non-GPU CPU role passes through safely when flag is ON
        cpu_dec = evaluate_gpu_concurrency_admission("frontdoor", 8192)
        assert cpu_dec.action == ACTION_ADMIT
        assert cpu_dec.admitted is True
        assert cpu_dec.binding_constraint == "non_gpu_surface"

        # GPU role alias resolves to architect_critic (:8083) and enforces policy
        gpu_dec = evaluate_gpu_concurrency_admission(
            "coder_escalation", 32768, acquire=True, slot_id="ce-1"
        )
        assert gpu_dec.action == ACTION_ADMIT
        assert gpu_dec.model_id == "Qwen3.8-27B-Q8_0"
        assert gpu_dec.np_ceiling == 1

        blocked = evaluate_gpu_concurrency_admission(
            "architect_critic", 32768, prefer_cpu_fallback=False
        )
        assert blocked.admitted is False
        assert blocked.action == ACTION_QUEUE
        assert blocked.binding_constraint == "np_ceiling"


class TestFrontdoorMi210Vram:
    ROLE = "frontdoor_mi210_vram"

    def test_surface_metadata_and_kv_geometry(self):
        sf = get_gpu_serving_surface(self.ROLE)
        assert sf.model_id == "Qwen3.6-35B-A3B-MTP-Q8_0"
        assert sf.is_moe is True
        assert sf.forbidden_nps == (2,)
        assert sf.draft_p_min == 0.0
        # 10 full-attn layers * 2(K+V) * 2 kv_heads * 256 dim * 34/32 (q8_0)
        assert sf.kv_bytes_per_token == 10 * 2 * 2 * 256 * 34 // 32 == 10880
        for alias in ("Qwen3.6-35B-A3B-MTP-Q8_0", "qwen36_35b_a3b_mtp_q8_local"):
            assert get_gpu_serving_surface(alias) is sf
        # bare "frontdoor" stays a non-GPU CPU role
        assert dataclasses.replace(sf).role == self.ROLE
        with pytest.raises(KeyError):
            get_gpu_serving_surface("frontdoor")

    def test_wave8_receipt_numbers(self):
        pts = {
            (sp.budget_tokens, sp.np): sp
            for sp in get_gpu_serving_surface(self.ROLE).surface_points
        }
        assert pts[(1536, 1)].agg_tps == pytest.approx(153.56, abs=0.01)
        assert pts[(1536, 4)].agg_tps == pytest.approx(306.75, abs=0.01)
        assert pts[(1536, 8)].agg_tps == pytest.approx(273.58, abs=0.01)
        assert pts[(1536, 16)].agg_tps == pytest.approx(334.77, abs=0.01)
        assert pts[(32768, 1)].agg_tps == pytest.approx(151.59, abs=0.01)
        assert pts[(65536, 1)].agg_tps == pytest.approx(121.31, abs=0.01)
        for (_, n), sp in pts.items():
            assert sp.per_req_tps == pytest.approx(sp.agg_tps / n, rel=1e-6)

    def test_lookup_policy_by_budget(self):
        assert lookup_np_policy(self.ROLE, 1024)[0] == 16
        assert lookup_np_policy(self.ROLE, 1024)[1] == pytest.approx(334.768163)
        np_, agg, _, ceil = lookup_np_policy(self.ROLE, 32768)
        assert (np_, ceil) == (1, 1) and agg == pytest.approx(151.585489)
        np_, agg, _, ceil = lookup_np_policy(self.ROLE, 65536)
        assert (np_, ceil) == (1, 1) and agg == pytest.approx(121.313331)

    def test_admission_flag_on_ceiling_and_forbidden_np(self):
        ctrl = GpuConcurrencyAdmissionController()
        ok = ctrl.evaluate_admission(self.ROLE, 1024, enabled=True, acquire=True, slot_id="a")
        assert ok.action == ACTION_ADMIT and ok.np_ceiling == 16
        forbidden = ctrl.evaluate_admission(
            self.ROLE, 1024, target_np=2, enabled=True, prefer_cpu_fallback=False
        )
        assert forbidden.admitted is False
        assert forbidden.binding_constraint == "forbidden_np"
        long_first = ctrl.evaluate_admission(
            self.ROLE, 65536, enabled=True, acquire=True, slot_id="L"
        )
        assert long_first.np_ceiling == 1
        blocked = ctrl.evaluate_admission(self.ROLE, 65536, enabled=True)
        assert blocked.binding_constraint == "np_ceiling"
        assert blocked.fallback_target == "frontdoor"

    def test_flag_off_pass_through_unchanged(self):
        dec = evaluate_gpu_concurrency_admission(self.ROLE, 65536, target_np=2)
        assert dec.action == ACTION_ADMIT and dec.admitted is True
        assert dec.binding_constraint == "flag_off" and dec.reason == "flag_off"
        assert dec.optimal_np == 0 and dec.np_ceiling == 0 and dec.slot_id is None


class TestSelectBestGpuArm:
    def test_short_budget_idle_prefers_a3b(self):
        sel = select_best_gpu_arm(1024, 0)
        assert sel is not None
        assert sel.role == "frontdoor_mi210_vram"
        assert sel.expected_agg_tps == pytest.approx(153.561769)
        assert len(sel.evaluations) == len(OPTIMAL_GPU_SERVING_CATALOG)

    def test_short_budget_high_load_prefers_a3b_np16(self):
        sel = select_best_gpu_arm(1024, 15)
        assert sel is not None and sel.role == "frontdoor_mi210_vram"
        assert sel.projected_np == sel.operating_np == 16
        assert sel.expected_agg_tps == pytest.approx(334.768163)

    def test_forbidden_np2_skips_moe_arms(self):
        sel = select_best_gpu_arm(1024, 1)
        assert sel is not None
        by_role = {e.role: e for e in sel.evaluations}
        for moe in ("frontdoor_mi210_vram", "inkling2_mini", "architect_general"):
            assert by_role[moe].feasible is False
            assert by_role[moe].reason == "forbidden_np"
        assert sel.role == "architect_critic"
        assert sel.projected_np == 2

    def test_medium_budget_load(self):
        sel = select_best_gpu_arm(8192, 0)
        assert sel is not None and sel.role == "frontdoor_mi210_vram"
        # A3B ceiling is 1 at 8k: second request must go elsewhere.
        sel2 = select_best_gpu_arm(8192, 2)
        assert sel2 is not None and sel2.role != "frontdoor_mi210_vram"
        by_role = {e.role: e for e in sel2.evaluations}
        assert by_role["frontdoor_mi210_vram"].reason == "np_ceiling"

    def test_long_budget(self):
        sel = select_best_gpu_arm(32768, 0)
        assert sel is not None and sel.role == "frontdoor_mi210_vram"
        assert sel.expected_agg_tps == pytest.approx(151.585489)
        sel64 = select_best_gpu_arm(65536, 0, candidates=["frontdoor_mi210_vram"])
        assert sel64 is not None and sel64.expected_agg_tps == pytest.approx(121.313331)
        assert select_best_gpu_arm(65536, 1, candidates=["frontdoor_mi210_vram"]) is None

    def test_candidates_subset_alias_and_errors(self):
        sel = select_best_gpu_arm(1024, 0, candidates=["architect_critic", "inkling2_mini"])
        assert sel is not None and sel.role == "inkling2_mini"
        sel = select_best_gpu_arm(1024, 0, candidates=[":8083", "qwen36_35b_a3b_mtp_q8_local"])
        assert sel is not None and sel.role == "frontdoor_mi210_vram"
        with pytest.raises(KeyError):
            select_best_gpu_arm(1024, 0, candidates=["nope"])
        with pytest.raises(ValueError):
            select_best_gpu_arm(-1, 0)
        with pytest.raises(ValueError):
            select_best_gpu_arm(1024, -1)

    def test_selector_ignores_feature_flag(self, monkeypatch):
        off = select_best_gpu_arm(2048, 3)
        monkeypatch.setenv("ORCHESTRATOR_GPU_NP_BUDGET_ADMISSION", "1")
        reset_features()
        assert select_best_gpu_arm(2048, 3) == off
