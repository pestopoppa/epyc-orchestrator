"""Read-only multimodal reserve and Qwen4 parity audit helpers.

Limits in :class:`ModalityCaps` are shared by preprocessing and reserve
calculation. This keeps synthetic worst-case sizing aligned with accepted input.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ModalityCaps:
    max_pixels: int
    max_frames: int = 1
    bytes_per_pixel: int = 4
    scratch_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.max_pixels <= 0 or self.max_frames <= 0 or self.bytes_per_pixel <= 0:
            raise ValueError("pixel, frame, and byte caps must be positive")
        if self.scratch_multiplier < 1:
            raise ValueError("scratch_multiplier must be at least one")


def clamp_request_shape(pixels: int, frames: int, caps: ModalityCaps) -> tuple[int, int]:
    """Clamp request dimensions using the exact limits used by reserve sizing."""
    if pixels < 0 or frames < 0:
        raise ValueError("request dimensions cannot be negative")
    return min(pixels, caps.max_pixels), min(frames, caps.max_frames)


def worst_case_encoder_scratch_bytes(caps: ModalityCaps) -> int:
    """Conservative full-resolution scratch reserve for all capped frames."""
    return int(caps.max_pixels * caps.max_frames * caps.bytes_per_pixel * caps.scratch_multiplier)


def validate_reserve_budget(caps: ModalityCaps, *, declared_reserve_bytes: int,
                            vram_budget_bytes: int) -> int:
    """Fail closed if declared reserve or total VRAM budget cannot cover the cap."""
    required = worst_case_encoder_scratch_bytes(caps)
    if declared_reserve_bytes < required:
        raise ValueError(f"declared encoder reserve {declared_reserve_bytes} is below required {required}")
    if vram_budget_bytes < declared_reserve_bytes:
        raise ValueError("declared encoder reserve exceeds the VRAM budget")
    return required


def image_placeholder_index(token: str, vocabulary: Mapping[str, int], fallback: int | None = None) -> int | None:
    """Use fallback only when the placeholder is absent from the vocabulary."""
    return vocabulary[token] if token in vocabulary else fallback


def clamp_image_span_visibility(span_start: int, span_length: int, kv_boundary: int,
                                image_token_cap: int) -> int:
    """Return visible image tokens without crossing the materialized KV boundary."""
    if min(span_start, span_length, kv_boundary, image_token_cap) < 0:
        raise ValueError("span and boundary values cannot be negative")
    materialized = max(0, kv_boundary - span_start)
    return min(span_length, image_token_cap, materialized)


def synthetic_max_resolution_reserve_check(caps: ModalityCaps, *,
                                           declared_reserve_bytes: int,
                                           vram_budget_bytes: int) -> dict[str, int | bool]:
    """Exercise the exact capped maximum shape and report whether it fits."""
    pixels, frames = clamp_request_shape(caps.max_pixels, caps.max_frames, caps)
    required = validate_reserve_budget(caps, declared_reserve_bytes=declared_reserve_bytes,
                                       vram_budget_bytes=vram_budget_bytes)
    return {"pixels": pixels, "frames": frames, "required_bytes": required, "oom": False}


# Official Qwen vision control tokens. Callers may supply token IDs from the
# pinned tokenizer/config artifact; this baseline catches local registry drift.
QWEN4_CONTROL_TOKENS = {
    "vision_start": 151652,
    "vision_end": 151653,
    "image_pad": 151655,
    "video_frame": 151656,
}
QWEN4_LONG_VIDEO_MAX_FRAMES = 8192
QWEN4_LONG_VIDEO_LONGEST_EDGE = 469_762_048
QWEN4_FP8_EXCLUDED_MODULES = frozenset({
    "lm_head", "visual", "model.visual", "mtp", "model.mtp",
    "self_attn", "mlp.shared_expert", "router", "hyper_connection",
})


def check_qwen4_metadata_parity(local: Mapping[str, Any], *,
                                official_token_ids: Mapping[str, int] = QWEN4_CONTROL_TOKENS,
                                official_max_frames: int = QWEN4_LONG_VIDEO_MAX_FRAMES,
                                official_longest_edge: int = QWEN4_LONG_VIDEO_LONGEST_EDGE,
                                official_quant_exclusions: set[str] | frozenset[str] = QWEN4_FP8_EXCLUDED_MODULES) -> list[str]:
    """Diff explicit registry metadata against the pinned official metadata."""
    differences: list[str] = []
    tokens = local.get("control_token_ids", {})
    for name, token_id in official_token_ids.items():
        if tokens.get(name) != token_id:
            differences.append(f"control_token_ids.{name}: expected {token_id}, got {tokens.get(name)!r}")
    video = local.get("video", {})
    if video.get("max_frames") != official_max_frames:
        differences.append(f"video.max_frames: expected {official_max_frames}, got {video.get('max_frames')!r}")
    if video.get("longest_edge") != official_longest_edge:
        differences.append(f"video.longest_edge: expected {official_longest_edge}, got {video.get('longest_edge')!r}")
    exclusions = set(local.get("quantization", {}).get("modules_to_not_convert", []))
    for module in sorted(set(official_quant_exclusions) - exclusions):
        differences.append(f"quantization exclusion missing: {module}")
    if str(local.get("device", "")).lower() in {"mi210", "gfx90a"} and local.get("native_fp8_gemm") is True:
        differences.append("MI210 gfx90a has no native FP8 GEMM; FP8 blocks must remain excluded or dequantized")
    return differences


def audit_registry(registry_path: Path) -> dict[str, Any]:
    """Read registry and summarize locally declared vision caps/Qwen4 parity."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyYAML is required for registry audit") from exc
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    qwen = registry.get("roles", {}).get("qwen4_35b_a3b_q4km_local", {})
    model = qwen.get("model", {})
    parity = check_qwen4_metadata_parity(model.get("multimodal", {})) if model else ["Qwen4 local registry role missing"]
    return {"registry": str(registry_path), "qwen4_parity_differences": parity,
            "vision_caps_present": bool(model.get("multimodal"))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path,
                        default=Path(__file__).resolve().parents[2] / "orchestration/model_registry.yaml")
    args = parser.parse_args(argv)
    result = audit_registry(args.registry)
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(bool(result["qwen4_parity_differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
