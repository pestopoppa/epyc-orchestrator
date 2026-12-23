"""Offline regression coverage for Tier-4 release and probe wiring."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

import autopilot
import collect_multitier_incumbent_baseline as collector
import start_authority_daemon as launcher
import t4_eval

from src.api.routes import dashboard_autopilot as dashboard


def test_oracle_root_prefers_view_with_oracle_and_honors_override(tmp_path, monkeypatch):
    view = tmp_path / "view"
    oracle = view / "scripts/benchmark/t4_live_work/oracles.py"
    monkeypatch.setattr(t4_eval, "RESEARCH_VIEW_ROOT", str(view))
    monkeypatch.delenv("ORCHESTRATOR_T4_RESEARCH_ROOT", raising=False)
    assert t4_eval._research_root() == t4_eval.DEFAULT_RESEARCH_ROOT

    oracle.parent.mkdir(parents=True)
    oracle.touch()
    assert t4_eval._research_root() == str(view)

    override = str(tmp_path / "explicit")
    monkeypatch.setenv("ORCHESTRATOR_T4_RESEARCH_ROOT", override)
    assert t4_eval._research_root() == override


def test_authority_root_default_and_override(monkeypatch):
    monkeypatch.setattr(launcher, "apply_roster", lambda env, _: env)
    monkeypatch.setattr(launcher, "validate_active_environment", lambda _: None)
    monkeypatch.setattr(launcher, "latest_repo_readiness_pickup", lambda _: None)
    key = "ORCHESTRATOR_T4_RESEARCH_ROOT"
    assert launcher.authority_env({})[key] == t4_eval.RESEARCH_VIEW_ROOT
    assert launcher.authority_env({key: "/explicit"})[key] == "/explicit"


@pytest.fixture
def sealed_dataset(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_T4_DATASET", raising=False)
    path = t4_eval.default_dataset_path()
    if not path.is_file():
        pytest.skip(f"sealed release unavailable at {path}")
    return path


def test_real_release_passes_manifest_verification(sealed_dataset):
    questions, meta = t4_eval.load_t4_questions(sealed_dataset, strict_manifest=True)
    assert len(questions) == 179
    assert meta["dataset_sha256"] == (
        "9166aa3abf7d10d2fc6049cf9b2958d3b0035b148bff8f3af65706a9024fd3f6"
    )


@pytest.mark.parametrize("extra", [b"", b"\n"])
def test_tampered_sealed_filename_fails_closed(tmp_path, sealed_dataset, extra):
    path = tmp_path / sealed_dataset.name
    raw = sealed_dataset.read_bytes()
    path.write_bytes(b"!" + raw[1:] + extra)
    with pytest.raises(RuntimeError, match="release manifest mismatch"):
        t4_eval.load_t4_questions(path)


def test_unlisted_dataset_is_allowed_only_in_non_strict_mode(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    path.write_text('{"task_id": "example"}\n')
    questions, _ = t4_eval.load_t4_questions(path)
    assert [question["qid"] for question in questions] == ["example"]
    with pytest.raises(RuntimeError, match="absent from the release manifest"):
        t4_eval.load_t4_questions(path, strict_manifest=True)


@pytest.mark.parametrize(
    ("dataset_path", "new_filename"),
    [("/releases/t4_v1.2.jsonl", "t4_baseline_new.json"), (None, "t4v12_baseline_179q_new.json")],
)
def test_dashboard_selects_newest_valid_baseline(tmp_path, monkeypatch, dataset_path, new_filename):
    monkeypatch.delenv("ORCHESTRATOR_T4_SEALED_BASELINE_PATH", raising=False)
    monkeypatch.setattr(dashboard, "_T4_BASELINE_DIRS", (tmp_path,))
    old = tmp_path / "t4v11_baseline_178q_old.json"
    new = tmp_path / new_filename
    bad = tmp_path / "t4v12_baseline_179q_incomplete.json"
    for path, n_questions, meta_path, mtime in (
        (old, 178, "/releases/t4_v1.1.jsonl", 100),
        (new, 179, dataset_path, 200),
    ):
        path.write_text(
            json.dumps(
                {
                    "meta": {"dataset_path": meta_path},
                    "result": {
                        "quality": 0.8,
                        "speed": 55.0,
                        "reliability": 1.0,
                        "n_questions": n_questions,
                    },
                }
            )
        )
        os.utime(path, (mtime, mtime))
    bad.write_text('{"result": {}}')
    os.utime(bad, (300, 300))

    baseline = dashboard._load_t4_sealed_baseline()
    assert baseline["artifact_path"] == str(new)
    assert baseline["label"] == "T4-v1.2 sealed baseline"
    assert baseline["n_questions"] == 179

    monkeypatch.setenv("ORCHESTRATOR_T4_SEALED_BASELINE_PATH", str(old))
    assert dashboard._load_t4_sealed_baseline()["label"] == "T4-v1.1 sealed baseline"


def test_collector_expected_count_for_full_tier4_release():
    assert collector.EXPECTED_N[4] == 179


def test_forced_tier4_probe_uses_dev_split(monkeypatch):
    monkeypatch.setattr(autopilot, "HIGHER_TIER_PROBE_GUARD", True)
    original = {"type": "seed_batch"}
    state = {}
    forced, rationale = autopilot._maybe_force_higher_tier_probe(original, state, tiers=(4,))
    assert forced == {"type": "deep_eval", "tier": 4, "split": "dev"}
    assert rationale["higher_tier_probe_tier"] == 4
    assert state["higher_tier_probe_guard"]["forced_action"] == forced

    blocked, _ = autopilot._maybe_force_higher_tier_probe(
        original, {}, tiers=(4,), blacklist=[{"pattern": forced}]
    )
    assert blocked == original


def test_planner_pressure_respects_configured_probe_tiers(monkeypatch):
    archive = SimpleNamespace(summary=lambda *, tier: {"frontier_size": 0})
    expected_default = autopilot._build_higher_tier_planner_pressure(archive, None, tiers=(2, 3))
    env_key = "AUTOPILOT_HIGHER_TIER_PROBE_TIERS"

    monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setattr(
        autopilot,
        "HIGHER_TIER_PROBE_TIERS",
        autopilot.AutopilotSettings.from_env().higher_tier_probe_tiers,
    )
    assert autopilot._build_higher_tier_planner_pressure(archive, None) == expected_default
    assert "- T4:" not in expected_default

    monkeypatch.setenv(env_key, "2,3,4")
    monkeypatch.setattr(
        autopilot,
        "HIGHER_TIER_PROBE_TIERS",
        autopilot.AutopilotSettings.from_env().higher_tier_probe_tiers,
    )
    enabled = autopilot._build_higher_tier_planner_pressure(archive, None)
    for tier in (2, 3, 4):
        assert f"- T{tier}: empty frontier" in enabled
    assert '"split": "dev"' in enabled
