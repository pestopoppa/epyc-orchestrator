"""zero_gemma runtime guard: validator, launcher guard, review-plane loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.registry.registry_validator import (
    ZeroGemmaViolationError,
    assert_zero_gemma_role,
    check_zero_gemma_roles,
    is_embedder_gemma_exempt,
    is_gemma_model_ref,
    load_zero_gemma_policy,
    validate_all,
)

REPO = Path(__file__).resolve().parents[2]
BAD_ROLES = ["frontdoor", "architect_critic", "reviewer", "judge", "coder_escalation", "worker_fast"]
BAD_REFS = ["gemma-3-27b-it-Q8_0.gguf", "/m/gemma-4-26B-A4B.gguf", "/m/Gemma-27B.gguf"]


def test_is_gemma_model_ref():
    assert is_gemma_model_ref("/x/Gemma-27B.gguf")
    assert not is_gemma_model_ref("Qwen4-35B-A3B.gguf")
    assert not is_gemma_model_ref(None)


@pytest.mark.parametrize("role", ["embedder", "embedder_gpu", "embedder_x"])
@pytest.mark.parametrize("ref", ["embeddinggemma-2-BF16.gguf", "/m/embeddinggemma-300m.gguf", None])
def test_embedder_exempt(role, ref):
    assert is_embedder_gemma_exempt(role, ref)
    assert_zero_gemma_role(role, ref, zero_gemma_enabled=True)


@pytest.mark.parametrize("role", BAD_ROLES + ["architect_general", "worker", "ingest_long_context"])
def test_generative_roles_never_exempt(role):
    assert not is_embedder_gemma_exempt(role, "embeddinggemma-2-BF16.gguf")


@pytest.mark.parametrize("role", BAD_ROLES)
@pytest.mark.parametrize("ref", BAD_REFS)
def test_assert_raises(role, ref):
    with pytest.raises(ZeroGemmaViolationError):
        assert_zero_gemma_role(role, ref, zero_gemma_enabled=True)
    assert_zero_gemma_role(role, ref, zero_gemma_enabled=False)


def test_policy_loading(tmp_path):
    assert load_zero_gemma_policy() is True
    off = tmp_path / "k.yaml"
    off.write_text("promoted_profile:\n  zero_gemma: false\n")
    assert load_zero_gemma_policy(off) is False
    assert load_zero_gemma_policy(tmp_path / "missing.yaml") is True


def test_check_roles_mapping():
    errs = check_zero_gemma_roles(
        {
            "frontdoor": {"model_path": "/m/gemma-3.gguf"},
            "embedder": {"model_path": "/m/embeddinggemma-2-BF16.gguf"},
            "embedder_gpu": "embeddinggemma-300m",
        },
        zero_gemma_enabled=True,
    )
    assert len(errs) == 1 and "frontdoor" in errs[0]


def test_validator_flags_registry(tmp_path):
    reg = tmp_path / "r.yaml"
    reg.write_text(yaml.safe_dump({
        "roles": {"judge": {"model_path": "/m/gemma-4.gguf"}},
        "server_mode": {"embedder_gpu": {"model_path": "/m/embeddinggemma-2.gguf"}},
    }))
    errors = validate_all(reg, strict_artifact_pins=False)
    gem = [e for e in errors if "zero_gemma" in e]
    assert len(gem) == 1 and "judge" in gem[0]


def test_live_registry_clean():
    errors = validate_all(REPO / "orchestration/model_registry.yaml")
    assert [e for e in errors if "zero_gemma" in e] == []


@pytest.mark.parametrize("role", BAD_ROLES)
@pytest.mark.parametrize("ref", BAD_REFS)
def test_launcher_guard(role, ref):
    from scripts.server.orchestrator_stack import _assert_zero_gemma_launch

    with pytest.raises(ZeroGemmaViolationError):
        _assert_zero_gemma_launch(["llama-server", "-m", ref], role)


def test_launcher_guard_embedder_ok():
    from scripts.server.orchestrator_stack import _assert_zero_gemma_launch

    _assert_zero_gemma_launch(["llama-server", "-m", "/m/embeddinggemma-2-BF16.gguf"], "embedder_gpu")


@pytest.mark.parametrize("role", BAD_ROLES)
def test_review_plane_loader(tmp_path, role):
    from scripts.autopilot.config_applicator import (
        load_review_plane_knob_manifest,
        review_plane_zero_gemma_status,
    )

    p = tmp_path / "k.yaml"
    p.write_text(yaml.safe_dump({"promoted_profile": {
        "zero_gemma": True, "reviewer_role": role, "reviewer_model": "gemma-3-27b.gguf"}}))
    assert review_plane_zero_gemma_status(p)["violations"]
    with pytest.raises(ZeroGemmaViolationError):
        load_review_plane_knob_manifest(p)


def test_review_plane_live_clean():
    from scripts.autopilot.config_applicator import (
        load_review_plane_knob_manifest,
        review_plane_zero_gemma_status,
    )

    st = review_plane_zero_gemma_status()
    assert st == {"zero_gemma": True, "violations": []}
    assert load_review_plane_knob_manifest()
