"""Regression coverage for multimodal reserves, metadata parity and KV guards."""

import pytest

from src.vision import (
    ModalityCaps,
    clamp_image_span_visibility,
    clamp_request_shape,
    check_qwen4_metadata_parity,
    synthetic_max_resolution_reserve_check,
    validate_reserve_budget,
    worst_case_encoder_scratch_bytes,
)
from src.vision.reserve_caps_and_qwen4_parity import image_placeholder_index


def test_reserve_uses_the_same_pixel_and_frame_caps_as_preprocessing() -> None:
    caps = ModalityCaps(max_pixels=1_000_000, max_frames=8, bytes_per_pixel=4, scratch_multiplier=1.5)
    assert clamp_request_shape(9_000_000, 99, caps) == (1_000_000, 8)
    expected = 1_000_000 * 8 * 4 * 1.5
    assert worst_case_encoder_scratch_bytes(caps) == expected
    assert validate_reserve_budget(caps, declared_reserve_bytes=int(expected),
                                   vram_budget_bytes=int(expected)) == expected
    with pytest.raises(ValueError, match="below required"):
        validate_reserve_budget(caps, declared_reserve_bytes=int(expected) - 1,
                                vram_budget_bytes=int(expected))


def test_qwen4_parity_flags_token_video_and_mi210_quantization_drift() -> None:
    official_tokens = {"vision_start": 10, "image_pad": 11}
    official_exclusions = {"visual", "lm_head"}
    metadata = {
        "control_token_ids": {"vision_start": 10, "image_pad": 99},
        "video": {"max_frames": 4, "longest_edge": 123},
        "quantization": {"modules_to_not_convert": ["visual"]},
        "device": "MI210",
        "native_fp8_gemm": True,
    }
    differences = check_qwen4_metadata_parity(
        metadata,
        official_token_ids=official_tokens,
        official_max_frames=8,
        official_longest_edge=469_762_048,
        official_quant_exclusions=official_exclusions,
    )
    assert any("control_token_ids.image_pad" in item for item in differences)
    assert any("video.max_frames" in item for item in differences)
    assert any("video.longest_edge" in item for item in differences)
    assert "quantization exclusion missing: lm_head" in differences
    assert any("no native FP8 GEMM" in item for item in differences)


def test_vllm_guards_missing_placeholder_partial_image_span_and_max_resolution() -> None:
    vocab = {"<|image_pad|>": 71}
    assert image_placeholder_index("<|image_pad|>", vocab, fallback=4) == 71
    assert image_placeholder_index("<|missing|>", vocab, fallback=4) == 4
    assert image_placeholder_index("<|missing|>", vocab) is None
    assert clamp_image_span_visibility(90, 20, 100, 18) == 10
    assert clamp_image_span_visibility(90, 20, 150, 8) == 8

    caps = ModalityCaps(max_pixels=16_777_216, max_frames=4, bytes_per_pixel=4, scratch_multiplier=1.25)
    reserve = worst_case_encoder_scratch_bytes(caps)
    result = synthetic_max_resolution_reserve_check(
        caps, declared_reserve_bytes=reserve, vram_budget_bytes=reserve
    )
    assert result == {"pixels": 16_777_216, "frames": 4, "required_bytes": reserve, "oom": False}
