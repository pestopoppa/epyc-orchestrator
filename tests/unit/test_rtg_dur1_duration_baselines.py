"""RTG-DUR-1 acceptance tests: model-identity keying, refresh rule, compiler check, and staleness warnings."""

from __future__ import annotations

import importlib.util
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orchestration.repl_memory.q_scorer import (
    load_duration_baselines_by_model,
    load_duration_baselines_by_role,
)
from src.registry import duration_baseline_freshness as fresh
from src.registry.stack_priors import (
    StackPriorsCompileError,
    check_duration_baselines_against_priors,
    compile_stack_priors,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
E18_FLOOR = datetime(2026, 9, 24, 10, 2, 39, tzinfo=timezone.utc)


def _load_derive():
    spec = importlib.util.spec_from_file_location(
        "derive_duration_baselines_rtg_dur1",
        REPO_ROOT / "scripts" / "analysis" / "derive_duration_baselines.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_logs(dirpath: Path, day: str, rows: list[tuple[str, str, str, float]]) -> None:
    lines: list[str] = []
    for tid, role, start_iso, wall_s in rows:
        t0 = datetime.fromisoformat(start_iso)
        lines.append(
            json.dumps(
                {
                    "event_type": "task_started",
                    "task_id": tid,
                    "timestamp": t0.isoformat(),
                    "data": {},
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "event_type": "task_completed",
                    "task_id": tid,
                    "timestamp": (t0 + timedelta(seconds=wall_s)).isoformat(),
                    "data": {"producer_role": role},
                }
            )
        )
    (dirpath / f"{day}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_stack_fixtures(
    tmp_path: Path,
    *,
    architect_model: str = "qwen3.8-flash-next-ud-iq4_xs",
    coder_model: str = "qwen3.8-27b-q8_0",
    frontdoor_model: str = "qwen3.6-35b-a3b-mtp-q8_0",
    era_from: str = "2026-09-24T10:02:39Z",
) -> tuple[Path, Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    priors_path = tmp_path / "stack_priors.yaml"
    priors_path.write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "architect_general": {
                        "role": "architect_general",
                        "deployment_status": "live_stack",
                        "model_id": architect_model,
                    },
                    "coder_escalation": {
                        "role": "coder_escalation",
                        "deployment_status": "live_stack",
                        "model_id": coder_model,
                    },
                    "frontdoor": {
                        "role": "frontdoor",
                        "deployment_status": "live_stack",
                        "model_id": frontdoor_model,
                    },
                    "worker_general": {
                        "role": "worker_general",
                        "deployment_status": "live_stack",
                        "model_id": frontdoor_model,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    descriptors_path = tmp_path / "model_descriptors.yaml"
    descriptors_path.write_text(
        yaml.safe_dump(
            {
                "descriptor_version": 3,
                "models": [
                    {
                        "model_id": architect_model,
                        "role_bindings": {"roles": ["architect_general"]},
                    },
                    {
                        "model_id": coder_model,
                        "role_bindings": {"roles": ["coder_escalation"]},
                    },
                    {
                        "model_id": frontdoor_model,
                        "role_bindings": {"roles": ["frontdoor", "worker_general"]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    registry_path = tmp_path / "model_registry.yaml"
    registry_path.write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "architect_general": {
                        "model": {"name": architect_model, "quant": None},
                    },
                    "coder_escalation": {
                        "model": {"name": coder_model, "quant": None},
                    },
                    "frontdoor": {
                        "model": {"name": frontdoor_model, "quant": None},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    eras_path = tmp_path / "instrument_eras.yaml"
    eras_path.write_text(
        yaml.safe_dump(
            {
                "eras": [
                    {
                        "id": "E18-routing-reward-duration-axis",
                        "scope": "routing_reward",
                        "from": era_from,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return priors_path, descriptors_path, registry_path, eras_path


# ---------------------------------------------------------------------------
# (a) Model-identity keying and invalidation on model change
# ---------------------------------------------------------------------------


def test_architect_general_model_switch_invalidates_pre_archswap_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Acceptance test: fails/flags invalidation when architect_general switches to Flash-Next."""
    priors_p, desc_p, reg_p, eras_p = _write_stack_fixtures(
        tmp_path, architect_model="qwen3.8-flash-next-ud-iq4_xs"
    )
    baseline_p = tmp_path / "baselines.json"
    baseline_p.write_text(
        json.dumps(
            {
                "protocol_id": "RTG09-DURATION-BASELINE-v2",
                "generated_at_utc": NOW.isoformat(),
                "descriptor_version": 3,
                "roles": {
                    "architect_general": {
                        "n": 14543,
                        "p50_s": 13.445,
                        "p90_s": 91.663,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-09-26T23:59:00+00:00",
                        "bound_model_id": "qwen3.5-122b-a10b-q4_k_m",
                    },
                    "frontdoor": {
                        "n": 47,
                        "p50_s": 2.017,
                        "p90_s": 13.28,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-10-01T03:08:08+00:00",
                        "bound_model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                    },
                },
                "models": {
                    "qwen3.6-35b-a3b-mtp-q8_0": {
                        "model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                        "n": 47,
                        "p50_s": 2.017,
                        "p90_s": 13.28,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-10-01T03:08:08+00:00",
                        "bound_roles": ["frontdoor"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    report = fresh.check_files(
        baseline_p,
        priors_p,
        eras_p,
        now=NOW,
        descriptors_path=desc_p,
        registry_path=reg_p,
    )
    assert not report.ok
    assert "model_changed" in report.stale_roles["architect_general"]
    assert report.verdicts["architect_general"].detail == {
        "stamped_model": "qwen3.5-122b-a10b-q4_k_m",
        "current_model": "qwen3.8-flash-next-ud-iq4_xs",
    }

    monkeypatch.setenv("ORCHESTRATOR_DURATION_BASELINE_FRESHNESS", "enforce")
    with caplog.at_level(logging.WARNING):
        by_role, reason = load_duration_baselines_by_role(
            baseline_p,
            stack_priors_path=priors_p,
            eras_path=eras_p,
            descriptors_path=desc_p,
            registry_path=reg_p,
            now=NOW,
        )
    assert "architect_general" not in by_role
    assert "frontdoor" in by_role
    assert reason is not None and "model_changed" in reason
    assert any(
        getattr(rec, "duration_baseline_warning", {}).get("role") == "architect_general"
        and "model_changed"
        in getattr(rec, "duration_baseline_warning", {}).get("reasons", [])
        for rec in caplog.records
    )


def test_coder_escalation_model_switch_is_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching coder_escalation in stack_priors/registry invalidates cached baseline."""
    priors_p, desc_p, reg_p, eras_p = _write_stack_fixtures(
        tmp_path, coder_model="qwen3.8-27b-q8_0"
    )
    baseline_p = tmp_path / "baselines.json"
    baseline_p.write_text(
        json.dumps(
            {
                "protocol_id": "RTG09-DURATION-BASELINE-v2",
                "generated_at_utc": NOW.isoformat(),
                "roles": {
                    "coder_escalation": {
                        "n": 13039,
                        "p50_s": 9.13,
                        "p90_s": 75.396,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-10-01T00:00:00+00:00",
                        "bound_model_id": "qwen3.6-35b-a3b-mtp-q8_0",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("ORCHESTRATOR_DURATION_BASELINE_FRESHNESS", "enforce")
    by_role, reason = load_duration_baselines_by_role(
        baseline_p,
        stack_priors_path=priors_p,
        eras_path=eras_p,
        descriptors_path=desc_p,
        registry_path=reg_p,
        now=NOW,
    )
    assert "coder_escalation" not in by_role
    assert reason is not None and "coder_escalation: model_changed" in reason


def test_descriptor_v3_and_registry_bindings_resolve_when_priors_absent(
    tmp_path: Path,
) -> None:
    """Bindings resolve cleanly from descriptor v3 or model_registry.yaml and cross-check mismatches."""
    priors_p, desc_p, reg_p, _ = _write_stack_fixtures(tmp_path)
    desc_bindings = fresh.descriptor_role_bindings(desc_p)
    assert desc_bindings["architect_general"] == "qwen3.8-flash-next-ud-iq4_xs"
    assert desc_bindings["worker_general"] == "qwen3.6-35b-a3b-mtp-q8_0"

    reg_bindings = fresh.registry_role_bindings(reg_p)
    assert reg_bindings["coder_escalation"] == "qwen3.8-27b-q8_0"

    resolved, mismatches = fresh.resolve_role_bindings(
        tmp_path / "missing_stack_priors.yaml",
        descriptors_path=desc_p,
        registry_path=reg_p,
    )
    assert resolved["architect_general"] == "qwen3.8-flash-next-ud-iq4_xs"
    assert mismatches == {}

    # Introducing a disagreement between stack_priors and model_registry surfaces a mismatch
    priors_p2, desc_p2, reg_p2, _ = _write_stack_fixtures(
        tmp_path / "sub", architect_model="flash-next-v2"
    )
    # Keep model_registry pointing to old model
    reg_p2.write_text(
        yaml.safe_dump(
            {
                "roles": {
                    "architect_general": {"model": {"name": "old-architect-model", "quant": None}}
                }
            }
        ),
        encoding="utf-8",
    )
    _, mismatches2 = fresh.resolve_role_bindings(
        priors_p2, descriptors_path=desc_p2, registry_path=reg_p2
    )
    assert "architect_general" in mismatches2
    assert mismatches2["architect_general"]["model_registry"] == "old-architect-model"


def test_model_identity_keying_derive_and_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Derive populates descriptor v3 `models` alongside `roles`, and shared roles resolve cleanly."""
    log_dir = tmp_path / "progress"
    log_dir.mkdir()
    rows = [
        (f"f{i}", "frontdoor", "2026-11-10T00:00:00+00:00", 5.0 + (i % 5))
        for i in range(35)
    ] + [
        (f"w{i}", "worker_general", "2026-11-11T00:00:00+00:00", 8.0 + (i % 4))
        for i in range(15)
    ]
    _write_logs(log_dir, "2026-11-10", rows)

    mod = _load_derive()
    bindings = {
        "frontdoor": "qwen3.6-35b-a3b-mtp-q8_0",
        "worker_general": "qwen3.6-35b-a3b-mtp-q8_0",
        "worker_explore": "qwen3.6-35b-a3b-mtp-q8_0",
    }
    doc = mod.derive(
        log_dir,
        since=E18_FLOOR,
        bindings=bindings,
        era_floor_utc=E18_FLOOR,
        era_floor_id="E18-test",
        descriptor_version=3,
    )
    assert doc["model_keying"] == "descriptor_v3.model_id"
    assert doc["descriptor_version"] == 3
    assert "frontdoor" in doc["roles"]
    assert doc["excluded_low_n_roles"] == {"worker_general": 15}
    # Aggregated per physical model_id: 35 + 15 = 50 >= 30
    model_entry = doc["models"]["qwen3.6-35b-a3b-mtp-q8_0"]
    assert model_entry["n"] == 50
    assert model_entry["bound_roles"] == ["frontdoor", "worker_general"]
    assert set(model_entry["role_windows"]) == {"frontdoor", "worker_general"}

    priors_p, desc_p, reg_p, eras_p = _write_stack_fixtures(tmp_path)
    # Restrict priors to the shared-model roles so report is clean
    priors_p.write_text(
        yaml.safe_dump(
            {
                "roles": {
                    r: {"role": r, "deployment_status": "live_stack", "model_id": m}
                    for r, m in bindings.items()
                }
            }
        ),
        encoding="utf-8",
    )
    art_p = tmp_path / "model_baselines.json"
    doc["generated_at_utc"] = NOW.isoformat()
    art_p.write_text(json.dumps(doc), encoding="utf-8")

    monkeypatch.setenv("ORCHESTRATOR_DURATION_BASELINE_FRESHNESS", "enforce")
    by_model, reason_m = load_duration_baselines_by_model(
        art_p, stack_priors_path=priors_p, eras_path=eras_p, now=NOW
    )
    assert reason_m is None
    assert "qwen3.6-35b-a3b-mtp-q8_0" in by_model

    by_role, reason_r = load_duration_baselines_by_role(
        art_p, stack_priors_path=priors_p, eras_path=eras_p, now=NOW
    )
    assert reason_r is None
    assert "frontdoor" in by_role
    # Shared-model role absent from `roles` resolves via `models[model_id]`
    assert by_role["worker_explore"] == by_model["qwen3.6-35b-a3b-mtp-q8_0"]


# ---------------------------------------------------------------------------
# (b) Refresh rule (lineup change, min_n, expiry age) & stack_priors compiler check
# ---------------------------------------------------------------------------


def test_refresh_rule_lineup_min_n_and_expiry(tmp_path: Path) -> None:
    """Refresh rule enforces lineup-date windowing, configurable min_n, and expiry age."""
    lineup_dt = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    bindings = {"architect_general": "qwen3.8-flash-next-ud-iq4_xs"}
    doc = {
        "generated_at_utc": (NOW - timedelta(days=10)).isoformat(),
        "roles": {
            "architect_general": {
                "n": 25,
                "p50_s": 10.0,
                "p90_s": 30.0,
                "first_ts": "2026-10-15T00:00:00+00:00",
                "last_ts": "2026-11-10T00:00:00+00:00",
                "bound_model_id": "qwen3.8-flash-next-ud-iq4_xs",
            }
        },
        "models": {
            "qwen3.8-flash-next-ud-iq4_xs": {
                "n": 25,
                "p50_s": 10.0,
                "p90_s": 30.0,
                "first_ts": "2026-10-15T00:00:00+00:00",
                "last_ts": "2026-11-10T00:00:00+00:00",
            }
        },
    }

    rep = fresh.evaluate(
        doc,
        bindings,
        floor=E18_FLOOR,
        floor_id="E18",
        now=NOW,
        max_age_days=5.0,
        min_n=30,
        lineup_dates={"architect_general": lineup_dt, "qwen3.8-flash-next-ud-iq4_xs": lineup_dt},
    )
    assert not rep.ok
    assert set(rep.stale_roles["architect_general"]) == {
        "window_before_lineup",
        "expired",
        "low_n",
    }
    assert set(rep.stale_models["qwen3.8-flash-next-ud-iq4_xs"]) == {
        "window_before_lineup",
        "expired",
        "low_n",
    }

    # With refreshed post-lineup window, sufficient min_n, and larger max_age_days -> usable
    doc_fresh = {
        "generated_at_utc": (NOW - timedelta(days=2)).isoformat(),
        "roles": {
            "architect_general": {
                "n": 35,
                "p50_s": 8.0,
                "p90_s": 22.0,
                "first_ts": "2026-11-05T00:00:00+00:00",
                "last_ts": "2026-11-15T00:00:00+00:00",
                "bound_model_id": "qwen3.8-flash-next-ud-iq4_xs",
            }
        },
        "models": {
            "qwen3.8-flash-next-ud-iq4_xs": {
                "n": 35,
                "p50_s": 8.0,
                "p90_s": 22.0,
                "first_ts": "2026-11-05T00:00:00+00:00",
                "last_ts": "2026-11-15T00:00:00+00:00",
            }
        },
    }
    rep_ok = fresh.evaluate(
        doc_fresh,
        bindings,
        floor=E18_FLOOR,
        floor_id="E18",
        now=NOW,
        max_age_days=30.0,
        min_n=30,
        lineup_dates={"architect_general": lineup_dt, "qwen3.8-flash-next-ud-iq4_xs": lineup_dt},
    )
    assert rep_ok.ok


def test_stack_priors_compile_check_surfaces_and_can_enforce_staleness(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """stack_priors compiler helper surfaces stale/model-mismatched baselines automatically."""
    priors_p, desc_p, reg_p, eras_p = _write_stack_fixtures(
        tmp_path, architect_model="qwen3.8-flash-next-ud-iq4_xs"
    )
    baseline_p = tmp_path / "baselines.json"
    baseline_p.write_text(
        json.dumps(
            {
                "generated_at_utc": NOW.isoformat(),
                "roles": {
                    "architect_general": {
                        "n": 100,
                        "p50_s": 12.0,
                        "p90_s": 40.0,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-09-26T00:00:00+00:00",
                        "bound_model_id": "legacy-model",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        report = check_duration_baselines_against_priors(
            priors_p,
            baselines_path=baseline_p,
            eras_path=eras_p,
            descriptors_path=desc_p,
            registry_path=reg_p,
            lineup_dates={"architect_general": "2026-09-27T00:00:00Z"},
            now=NOW,
        )
    assert not report.ok
    assert set(report.stale_roles["architect_general"]) == {
        "model_changed",
        "window_before_lineup",
    }
    assert any("stack_priors duration_baseline check" in rec.message for rec in caplog.records)

    # Integrated into compile_stack_priors against real registry/descriptors
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        priors = compile_stack_priors(
            active_roles={"architect_general"},
            allow_incomplete=True,
            check_duration_baselines=True,
            duration_baselines_path=baseline_p,
            eras_path=eras_p,
            duration_lineup_dates={"architect_general": "2026-09-27T00:00:00Z"},
        )
    assert "architect_general" in priors["roles"]
    assert any("stack_priors duration_baseline check" in rec.message for rec in caplog.records)

    with pytest.raises(StackPriorsCompileError) as exc_info:
        compile_stack_priors(
            active_roles={"architect_general"},
            allow_incomplete=True,
            check_duration_baselines=True,
            duration_baselines_path=baseline_p,
            eras_path=eras_p,
            strict_duration_baselines=True,
        )
    assert "architect_general" in exc_info.value.gaps_by_role


# ---------------------------------------------------------------------------
# (c) Regenerated candidate artifact + backward compatibility
# ---------------------------------------------------------------------------


def test_candidate_artifact_present_and_live_baseline_preserved() -> None:
    """Candidate artifact carries model-keyed windows & n; live artifact remains untouched."""
    candidate_path = (
        REPO_ROOT / "orchestration" / "derived" / "duration_baselines_by_model.candidate.json"
    )
    live_path = REPO_ROOT / "orchestration" / "derived" / "duration_baselines_by_role.json"
    assert candidate_path.exists()
    assert live_path.exists()

    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    assert cand["protocol_id"] == "RTG09-DURATION-BASELINE-v2"
    assert cand["model_keying"] == "descriptor_v3.model_id"
    assert cand["descriptor_version"] == 3
    assert "models" in cand and "qwen3.6-35b-a3b-mtp-q8_0" in cand["models"]
    m_entry = cand["models"]["qwen3.6-35b-a3b-mtp-q8_0"]
    assert m_entry["n"] >= 30
    assert m_entry["first_ts"] and m_entry["last_ts"]
    assert cand["roles"]["frontdoor"]["bound_model_id"] == "qwen3.6-35b-a3b-mtp-q8_0"

    # Live artifact remains the v1 E18 baseline so reward tests stay unchanged
    live = json.loads(live_path.read_text(encoding="utf-8"))
    assert live["protocol_id"] == "RTG09-DURATION-BASELINE-v1"
    assert len(live["roles"]) == 10


# ---------------------------------------------------------------------------
# (d) Structured staleness warning in default/warn/enforce loader modes
# ---------------------------------------------------------------------------


def test_loader_emits_structured_staleness_warning_even_when_mode_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """load_duration_baselines_by_role emits structured warnings when window predates lineup."""
    priors_p, desc_p, reg_p, eras_p = _write_stack_fixtures(
        tmp_path, architect_model="qwen3.8-flash-next-ud-iq4_xs"
    )
    baseline_p = tmp_path / "baselines.json"
    baseline_p.write_text(
        json.dumps(
            {
                "generated_at_utc": NOW.isoformat(),
                "roles": {
                    "architect_general": {
                        "n": 100,
                        "p50_s": 13.4,
                        "p90_s": 91.6,
                        "first_ts": "2026-09-25T00:00:00+00:00",
                        "last_ts": "2026-09-26T12:00:00+00:00",
                        "bound_model_id": "qwen3.8-flash-next-ud-iq4_xs",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("ORCHESTRATOR_DURATION_BASELINE_FRESHNESS", raising=False)
    with caplog.at_level(logging.WARNING):
        out, reason = load_duration_baselines_by_role(
            baseline_p,
            stack_priors_path=priors_p,
            eras_path=eras_p,
            descriptors_path=desc_p,
            registry_path=reg_p,
            lineup_dates={"architect_general": "2026-09-27T00:00:00Z"},
            now=NOW,
        )
    # Mode "off" preserves returned baselines for backward compatibility while still warning
    assert reason is None
    assert "architect_general" in out
    structured_records = [
        getattr(rec, "duration_baseline_warning", None)
        for rec in caplog.records
        if getattr(rec, "duration_baseline_warning", None)
    ]
    assert any(
        w.get("role") == "architect_general"
        and "window_before_lineup" in (w.get("reasons") or [])
        and w.get("lineup_date") == "2026-09-27T00:00:00+00:00"
        for w in structured_records
    )
