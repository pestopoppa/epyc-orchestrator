"""Offline checks for the QWEN4-GEN-DEFAULTS-1 audit receipt."""

import json
from pathlib import Path

import yaml

from src.backends.llama_server import resolve_sampler_params
from src.registry.registry_loader import GenerationDefaults

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "docs/reports/qwen4-gen-defaults-audit-20261218.json"
REGISTRY = ROOT / "orchestration/model_registry.yaml"
KEYS = {
    "canonical_source_sha", "stale_checkout_sha", "model_registry_entries", "runtime_consumers",
    "current_effective_request_settings", "target_official_sampling", "proposed_registry_diff",
    "paired_trial_conditions", "live_8070_modified",
}


def _receipt():
    return json.loads(RECEIPT.read_text())


def test_schema_and_live_flag():
    r = _receipt()
    assert KEYS <= set(r)
    assert r["live_8070_modified"] is False
    assert isinstance(r["proposed_registry_diff"]["unified_diff"], str)
    assert r["proposed_registry_diff"]["applied"] is False
    for c in r["runtime_consumers"]:
        assert c["file"] and isinstance(c["line"], int)


def test_official_table_complete():
    t = _receipt()["target_official_sampling"]
    assert {"think", "non_think", "loop_guard_le_UD_IQ2_XXS"} <= set(t)
    assert t["think"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                          "presence_penalty": 0.0, "output_cap": 262144}
    assert t["non_think"]["temperature"] == 0.7 and t["non_think"]["output_cap"] == 131072
    assert t["loop_guard_le_UD_IQ2_XXS"]["min_p"] == 0.01
    assert t["loop_guard_le_UD_IQ2_XXS"]["applies_to_live_8070"] is False


def test_registry_frontdoor_is_qwen4_on_8070():
    reg = yaml.safe_load(REGISTRY.read_text())
    fd = reg["roles"]["frontdoor"]
    assert "Qwen4-35B-A3B" in fd["model"]["name"]
    assert reg["server_mode"]["frontdoor"]["port"] == 8070
    assert _receipt()["canonical_source_sha"].startswith("d9aea9b6")


def test_effective_sampling_matches_receipt():
    reg = yaml.safe_load(REGISTRY.read_text())
    gd = GenerationDefaults(**reg["roles"]["frontdoor"]["generation_defaults"])

    class Acc:
        temperature = None

    class Role:
        acceleration = Acc()
        generation_defaults = gd

    class Req:
        temperature = None
        top_k = None
        top_p = None

    s = resolve_sampler_params(Role(), Req())
    r = _receipt()
    # Immutable pre-application (d9aea9b6) receipt keeps the old effective values.
    old = r["current_effective_request_settings"]["frontdoor"]
    assert old["temperature"] == 1.0 and old["top_p"] == 0.95 and old["presence_penalty"] == 0.0
    # Wave BQ applied the proposed diff on top of that receipt: non-think profile.
    want = r["target_official_sampling"]["non_think"]
    assert (want["temperature"], want["top_p"], want["top_k"], want["presence_penalty"]) == (0.7, 0.8, 20, 1.5)
    for k in ("temperature", "top_p", "top_k", "presence_penalty"):
        assert s[k] == want[k], k
    assert s["min_p"] == 0.0 and s["repeat_penalty"] == 1.0
