"""Unit tests for P12 TRACE Conformal Risk Control calibration in tool_picker_crc.py."""

from __future__ import annotations

import pytest

from src.features import Features, get_features, reset_features, set_features
from src.prompt_builders import tool_picker as tp
from src.prompt_builders.tool_picker_crc import (
    CalibrationEpisode,
    calibrate_crc_k,
    compute_pointwise_monotone_majorant,
    episodes_from_tool_picker_logs,
    verify_stable_prefix_invariance,
)


@pytest.fixture(autouse=True)
def _reset_flags():
    reset_features()
    yield
    reset_features()


class TestTraceConformalRiskControl:
    def test_crc_flag_default_false_and_config_unchanged_when_off(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv(
            "ORCHESTRATOR_RUNTIME_FLAGS_PATH",
            str(tmp_path / "missing-runtime-flags.json"),
        )
        assert get_features(production=False).tool_picker_crc_calibration is False
        assert get_features(production=True).tool_picker_crc_calibration is False

        cfg = tp.PickerConfig.from_env({tp.ENV_CRC_K_OVERRIDE: "3"})
        assert cfg.k_max == tp.DEFAULTS["k_max"]

        set_features(Features(tool_picker_crc_calibration=True))
        cfg_on = tp.PickerConfig.from_env({tp.ENV_CRC_K_OVERRIDE: "5"})
        assert cfg_on.k_max == 5

    def test_pointwise_monotone_majorant_fixes_non_monotone_jitter(self) -> None:
        losses = {2: 0.2, 4: 0.0, 8: 0.3, 12: 0.0}
        mono = compute_pointwise_monotone_majorant(losses, (2, 4, 8, 12))
        assert mono == {2: 0.3, 4: 0.3, 8: 0.3, 12: 0.0}
        assert mono[2] >= mono[4] >= mono[8] >= mono[12]

    def test_crc_calibration_alpha_010_and_breakage_check(self) -> None:
        # 25 episodes: baseline passes on 24; k=2 breaks 3, k=4 breaks 0, k=8 breaks 0
        # At n=25, 0 failures gives CRC bound = (0 + 1) / 26 = 0.0385 <= 0.10.
        # At k=2, 3 failures -> (3 + 1) / 26 = 0.1538 > 0.10 -> rejected!
        episodes = []
        for i in range(25):
            base_ok = i < 24
            ok_k2 = base_ok and (i >= 3)
            ok_k4 = base_ok
            ok_k8 = base_ok
            episodes.append(
                CalibrationEpisode(
                    episode_id=f"ep_{i}",
                    role="frontdoor",
                    baseline_passed=base_ok,
                    k_outcomes={2: ok_k2, 4: ok_k4, 8: ok_k8, 12: ok_k8},
                    n_tools_full=56,
                    prefix_tokens_full=600 + 56 * 170,
                    prefix_tokens_by_k={
                        2: 600 + 5 * 170,
                        4: 600 + 7 * 170,
                        8: 600 + 11 * 170,
                        12: 600 + 15 * 170,
                    },
                )
            )

        res = calibrate_crc_k(
            episodes,
            k_grid=(2, 4, 8, 12),
            alpha=0.10,
            breakage_alpha=0.10,
            require_breakage_check=True,
        )
        assert res.abstained is False
        assert res.calibrated_k == 4
        assert res.recommended_mode == "narrow"
        assert res.retained_prefix_token_ratio is not None
        assert res.retained_prefix_token_ratio < 0.25

        # At tiny sample size n=5, (0 + 1) / 6 = 0.1667 > 0.10 -> must abstain!
        res_small = calibrate_crc_k(episodes[:5], k_grid=(2, 4, 8, 12), alpha=0.10)
        assert res_small.abstained is True
        assert res_small.calibrated_k is None
        assert res_small.recommended_mode == "full"

    def test_crc_k_monotone_in_alpha(self) -> None:
        episodes = []
        for i in range(40):
            episodes.append(
                CalibrationEpisode(
                    episode_id=f"ep_{i}",
                    role="coder",
                    baseline_passed=True,
                    k_outcomes={
                        2: i >= 8,   # 8/40 fail
                        4: i >= 3,   # 3/40 fail
                        8: i >= 1,   # 1/40 fail
                        12: True,    # 0/40 fail
                    },
                )
            )
        r_strict = calibrate_crc_k(episodes, k_grid=(2, 4, 8, 12), alpha=0.05, breakage_alpha=0.05)
        r_mid = calibrate_crc_k(episodes, k_grid=(2, 4, 8, 12), alpha=0.10, breakage_alpha=0.10)
        r_loose = calibrate_crc_k(episodes, k_grid=(2, 4, 8, 12), alpha=0.30, breakage_alpha=0.30)
        assert r_strict.calibrated_k == 8  # (1+1)/41 = 0.0488 <= 0.05
        assert r_mid.calibrated_k == 4     # (3+1)/41 = 0.0976 <= 0.10
        assert r_loose.calibrated_k == 2   # (8+1)/41 = 0.2195 <= 0.30
        assert r_loose.calibrated_k <= r_mid.calibrated_k <= r_strict.calibrated_k

    def test_episodes_from_picker_logs_pairing(self) -> None:
        rows = [
            {
                "type": "selection",
                "request_id": "r1",
                "role": "frontdoor",
                "n_tools_in": 40,
                "core": ["read_file", "write_file", "list_dir"],
                "scores_top16": [["t_a", 0.9], ["t_b", 0.8], ["t_c", 0.7], ["t_d", 0.6]],
            },
            {
                "type": "outcome",
                "request_id": "r1",
                "called": ["read_file", "t_c"],
                "passed": True,
            },
        ]
        eps = episodes_from_tool_picker_logs(rows, k_grid=(2, 4))
        assert len(eps) == 1
        assert eps[0].k_outcomes[2] is False  # t_c is at rank 3
        assert eps[0].k_outcomes[4] is True

    def test_prompt_stable_prefix_invariance_preserved(self) -> None:
        inv = verify_stable_prefix_invariance(
            system="You are an engineer.",
            tools="read_file, write_file, list_dir",
            rules="Follow tests.",
            task="Fix the parser bug.",
            instruction="End with FINAL().\n\n",
            selected_tools_turn1="Tool A\nTool B",
            selected_tools_turn2="Tool A\nTool B\nTool C",
            history_turn1="Turn 1 history",
            history_turn2="Turn 1 history\nTurn 2 history",
            state_turn1="vars={}",
            state_turn2="vars={'x': 1}",
        )
        assert inv["core_prefix_preserved"] is True
        assert inv["shared_prefix_chars"] > 0
        assert 0.0 < inv["retained_prefix_char_ratio_turn1"] <= 1.0
