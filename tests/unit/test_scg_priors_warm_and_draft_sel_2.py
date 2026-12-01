"""Tests for SCG-PRIORS-WARM, SCG-PRIORS-WARM-b, and DRAFT-SEL-2."""

from __future__ import annotations

import asyncio
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from scripts.autopilot import autopilot, host_health, kv_compress, preflight_audit
from scripts.benchmark import corpus_quality_gate, seeding_types
from scripts.server import stack_commands
from scripts.validate import stack_change_guard as scg
from src import cli_orch
from src.api.routes import health as health_route
from src.registry import registry_validator as rv
from src.registry.drafter_selection import (
    DRAFTER_FIELDS,
    audit_legacy_drafter_fields,
    check_lean,
    check_legacy_drafter_conflicts,
    load_drafter_selection,
    resolve,
)
from src.registry.registry_compiler import active_roles_from_launch_meta, compile_lean
from src.registry.registry_loader import RegistryLoader
from src.registry.stack_priors import (
    _serving_record,
    _stack_manifest_info,
    compile_stack_priors,
    live_stack_default_launch_role_records,
    live_stack_role_records,
    live_stack_slot_query_ports,
    stack_prior_default_launched,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_REGISTRY_PATH = REPO_ROOT / "orchestration" / "model_registry.yaml"
LIVE_TOPOLOGY_PATH = REPO_ROOT / "orchestration" / "stack_topology.yaml"


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _priors_with_hot_and_warm(
    tmp_path: Path,
    *,
    include_flag: bool = True,
) -> Path:
    def _serving(
        *,
        endpoint: str,
        ports: list[int],
        tier: str,
        default_launch: bool,
        model_path: str,
        alias: bool = False,
        primary_role: str,
        slot_save_path: str | None = None,
    ) -> dict:
        block: dict = {
            "endpoint": endpoint,
            "server_role": primary_role,
            "binding": "unit",
            "ports": ports,
            "slots": 1,
            "tier": tier,
            "effective_context_tokens": 32768,
            "binary": "llama.cpp",
            "binary_dir": None,
            "numa_policy": "unit",
            "shared_mmap": False,
            "launch": {
                "entries": [{"port": ports[0], "primary_role": primary_role, "mode": "default", "alias": alias}],
                "primary_roles": [primary_role],
                "modes": ["default"],
                "requirements": {"model_path": model_path},
                "runtime": {"cache": {"slot_save_path": slot_save_path}} if slot_save_path else {},
            },
        }
        if include_flag:
            block["default_launch"] = default_launch
        return block

    payload = {
        "stack_priors_version": 4,
        "contract": {"schema": "epyc.stack_priors", "version": 4},
        "compiled_at": "2026-12-01T00:00:00Z",
        "status": "compiled",
        "coverage_scope": "unit",
        "precedence_spec": "docs/reference/stack-truth-precedence.md",
        "source_artifacts": {},
        "known_global_gaps": {},
        "roles": {
            "frontdoor": {
                "role": "frontdoor",
                "deployment_status": "live_stack",
                "status": "compiled",
                "model_id": "qwen36-35b",
                "display_name": "Frontdoor",
                "serving": _serving(
                    endpoint="http://localhost:8070",
                    ports=[8070, 8080, 8180],
                    tier="hot",
                    default_launch=True,
                    model_path="/models/frontdoor.gguf",
                    primary_role="frontdoor",
                    slot_save_path="/tmp/slots-frontdoor",
                ),
                "priors": {"throughput_tps": 40.0, "quality_overall": 0.8, "memory_cost": 1.0},
                "acceleration": {},
                "model": {"mem_gb": 35.2, "n_layers": 40},
                "evidence": {},
                "known_gaps": [],
            },
            "worker_general": {
                "role": "worker_general",
                "deployment_status": "live_stack",
                "status": "compiled",
                "model_id": "qwen36-35b",
                "display_name": "Worker General",
                "serving": _serving(
                    endpoint="http://localhost:8070",
                    ports=[8070, 8080, 8180],
                    tier="hot",
                    default_launch=True,
                    model_path="/models/frontdoor.gguf",
                    alias=True,
                    primary_role="frontdoor",
                    slot_save_path="/tmp/slots-frontdoor",
                ),
                "priors": {"throughput_tps": 40.0, "quality_overall": 0.8, "memory_cost": 1.0},
                "acceleration": {},
                "model": {"mem_gb": 35.2, "n_layers": 40},
                "evidence": {},
                "known_gaps": [],
            },
            "worker_vision": {
                "role": "worker_vision",
                "deployment_status": "live_stack",
                "status": "compiled",
                "model_id": "qwen3-vl-30b",
                "display_name": "Worker Vision",
                "serving": _serving(
                    endpoint="http://localhost:8086",
                    ports=[8086],
                    tier="warm",
                    default_launch=False,
                    model_path="/models/vision.gguf",
                    primary_role="worker_vision",
                    slot_save_path="/tmp/slots-vision",
                ),
                "priors": {"throughput_tps": 20.0, "quality_overall": 0.7, "memory_cost": 2.0},
                "acceleration": {},
                "model": {"mem_gb": 18.3, "n_layers": 48},
                "evidence": {},
                "known_gaps": [],
            },
            "vision_escalation": {
                "role": "vision_escalation",
                "deployment_status": "live_stack",
                "status": "compiled",
                "model_id": "qwen3-vl-30b",
                "display_name": "Vision Escalation",
                "serving": _serving(
                    endpoint="http://localhost:8086",
                    ports=[8086],
                    tier="warm",
                    default_launch=False,
                    model_path="/models/vision.gguf",
                    alias=True,
                    primary_role="worker_vision",
                    slot_save_path="/tmp/slots-vision",
                ),
                "priors": {"throughput_tps": 20.0, "quality_overall": 0.7, "memory_cost": 2.0},
                "acceleration": {},
                "model": {"mem_gb": 18.3, "n_layers": 48},
                "evidence": {},
                "known_gaps": [],
            },
        },
    }
    return _write_yaml(tmp_path / "stack_priors.yaml", payload)


# ---------------------------------------------------------------------------
# SCG-PRIORS-WARM: compiler default_launch + seeding readers + guard checks
# ---------------------------------------------------------------------------


def test_compiler_stamps_default_launch_false_on_warm_and_true_on_hot() -> None:
    from scripts.server.stack_manifest import HOT_SERVERS, _filter_by_numa_mode

    _, roles = _stack_manifest_info(numa_mode="both")
    assert roles
    hot_ports = {
        server["port"]
        for server in _filter_by_numa_mode(HOT_SERVERS, "both")
        if isinstance(server, dict) and isinstance(server.get("port"), int)
    }
    warm_roles = [r for r, cfg in roles.items() if cfg.get("tier") == "warm"]
    assert {"worker_vision", "vision_escalation"} <= set(warm_roles)

    for role, cfg in roles.items():
        expected = bool(not cfg.get("launcher_only_tenant") and (set(cfg.get("ports") or []) & hot_ports))
        assert cfg["default_launch"] is expected, role
        serving = _serving_record(role, {}, None, role, None, "unit", cfg)
        assert serving["default_launch"] is expected, role

    for warm_role in warm_roles:
        assert roles[warm_role]["default_launch"] is False


def test_default_launch_helpers_preserve_live_stack_and_filter_warm(tmp_path: Path) -> None:
    priors = _priors_with_hot_and_warm(tmp_path, include_flag=True)
    assert set(live_stack_role_records(priors)) == {
        "frontdoor",
        "worker_general",
        "worker_vision",
        "vision_escalation",
    }
    assert set(live_stack_default_launch_role_records(priors)) == {
        "frontdoor",
        "worker_general",
    }
    assert seeding_types._read_stack_prior_default_roles(priors) == [
        "frontdoor",
        "worker_general",
    ]
    assert [r["name"] for r in seeding_types._read_stack_prior_active_roles(priors)] == [
        "frontdoor",
        "worker_general",
    ]

    # Pre-flag artifact falls back to tier != "warm"
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_priors = _priors_with_hot_and_warm(legacy_dir, include_flag=False)
    assert set(live_stack_default_launch_role_records(legacy_priors)) == {
        "frontdoor",
        "worker_general",
    }
    assert stack_prior_default_launched({"serving": {"tier": "warm", "default_launch": True}}) is True
    assert stack_prior_default_launched({"serving": {"tier": "hot", "default_launch": False}}) is False


def test_guard_rejects_warm_role_marked_default_launch(tmp_path: Path) -> None:
    priors_path = _priors_with_hot_and_warm(tmp_path, include_flag=True)
    priors = yaml.safe_load(priors_path.read_text(encoding="utf-8"))
    priors["roles"]["worker_vision"]["serving"]["default_launch"] = True

    targets = {
        "frontdoor": {
            "port": 8070,
            "ports": [8070, 8080, 8180],
            "tier": "hot",
            "default_launch": True,
        },
        "worker_vision": {
            "port": 8086,
            "ports": [8086],
            "tier": "warm",
            "default_launch": False,
        },
    }
    align_errors = scg.validate_launch_manifest_serving_alignment(
        priors,
        launch_manifest_targets=targets,
    )
    assert any("worker_vision" in e and "default_launch" in e for e in align_errors), align_errors

    bad_path = _write_yaml(tmp_path / "bad_priors.yaml", priors)
    guard_res = scg.validate_stack_priors(
        bad_path,
        launch_manifest_targets=targets,
        accepted_gaps_path=None,
    )
    assert any("live WARM role 'worker_vision'" in e for e in guard_res.errors), guard_res.errors


# ---------------------------------------------------------------------------
# SCG-PRIORS-WARM-b: 8 resident default-start consumers exclude WARM roles
# ---------------------------------------------------------------------------


def test_health_route_does_not_degrade_when_warm_vision_is_down_by_design(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    priors = _priors_with_hot_and_warm(tmp_path, include_flag=True)

    # Simulate runtime_facts where only default-launched :8070 is running and :8086 is down.
    monkeypatch.setitem(
        sys.modules,
        "scripts.server.runtime_facts_manifest",
        SimpleNamespace(
            read_runtime_stack_selected_servers=lambda: [
                {"port": 8070, "roles": ["frontdoor", "worker_general"]},
            ]
        ),
    )

    urls, missing = health_route._runtime_selected_backend_urls(priors) or ({}, set())
    assert urls == {"frontdoor/worker_general": "http://localhost:8070"}
    assert missing == set()
    assert health_route._stack_prior_backend_urls(priors) == {
        "frontdoor/worker_general": "http://localhost:8070"
    }

    async def fake_probe(url: str, timeout: float = 2.0) -> dict:
        return {
            "ok": True,
            "latency_ms": 1.0,
            "url": url,
            "status_code": 200,
            "failure_reason": "",
            "failure_detail": "",
        }

    monkeypatch.setattr(health_route, "_DEFAULT_STACK_PRIORS_PATH", priors)
    monkeypatch.setattr(health_route, "_probe_backend", fake_probe)
    monkeypatch.setattr(health_route, "_check_knowledge_tools", lambda: {})
    tracker = SimpleNamespace(get_status=lambda: {})
    resp = asyncio.run(health_route.health(tracker))
    assert resp.status == "ok"
    assert resp.models_loaded == 1


def test_remaining_default_start_consumers_exclude_warm_roles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    priors = _priors_with_hot_and_warm(tmp_path, include_flag=True)

    # 1. cli_orch status
    assert cli_orch._stack_status_targets(priors) == [("frontdoor/worker_general", 8070)]

    # 2. stack_commands _declared_non_optional_services
    with patch.object(
        stack_commands,
        "live_stack_default_launch_role_records",
        return_value=live_stack_default_launch_role_records(priors),
    ), patch.object(stack_commands, "DOCKER_SERVICES", []):
        assert stack_commands._declared_non_optional_services() == [
            ("frontdoor/worker_general", 8070, "/health"),
            ("frontdoor/worker_general", 8080, "/health"),
            ("frontdoor/worker_general", 8180, "/health"),
        ]

    # 3. autopilot/preflight_audit
    preflight_targets = preflight_audit._model_server_targets(priors, "http://localhost:8000")
    assert ("API", "http://localhost:8000/health") in preflight_targets
    assert ("frontdoor/worker_general", "http://localhost:8070/health") in preflight_targets
    assert all("8086" not in url for _, url in preflight_targets)

    # 4. host_health fallback rewarm + _stack_rewarm_ggufs
    assert host_health._fallback_rewarm_ggufs_from_stack_priors(priors) == ("/models/frontdoor.gguf",)
    seen_server_ports: list[int] = []

    def _fake_collect(servers, *_args, **_kwargs):
        seen_server_ports.extend(s["port"] for s in servers if isinstance(s, dict))
        return {"k": {"path": Path("/models/frontdoor.gguf"), "size_bytes": 100}}

    monkeypatch.setattr("scripts.server.stack_prewarm.collect_targets", _fake_collect)
    monkeypatch.setattr("scripts.server.orchestrator_stack.build_server_command", lambda *a, **k: [])
    monkeypatch.setattr("src.registry.registry_loader.RegistryLoader", lambda *a, **k: SimpleNamespace())
    assert host_health._stack_rewarm_ggufs() == ("/models/frontdoor.gguf",)
    assert 8086 not in seen_server_ports

    # 5. corpus_quality_gate
    models = corpus_quality_gate._load_live_models(priors)
    assert set(models) == {"frontdoor", "worker_general"}

    # 6. kv_compress compress-all (while explicit role lookup still finds warm layer count)
    assert kv_compress.production_ports_from_stack_priors(priors) == {"frontdoor": 8070}
    assert kv_compress._stack_prior_layer_count_for_role("worker_vision", priors) == 48

    # 7. autopilot /slots polling
    assert live_stack_slot_query_ports(priors, default_launch_only=False) == {
        "frontdoor": [8070],
        "worker_vision": [8086],
    }
    assert autopilot._slot_query_ports_from_stack_priors(priors) == {"frontdoor": [8070]}


# ---------------------------------------------------------------------------
# DRAFT-SEL-2: deterministic audit + conflict validation
# ---------------------------------------------------------------------------


def test_live_lean_registry_passes_validation_and_audit_has_zero_conflicts() -> None:
    assert rv.validate_all(LIVE_REGISTRY_PATH) == []
    lean = yaml.safe_load(LIVE_REGISTRY_PATH.read_text(encoding="utf-8"))
    report_a = audit_legacy_drafter_fields(lean, topology_path=LIVE_TOPOLOGY_PATH)
    report_b = audit_legacy_drafter_fields(lean, topology_path=LIVE_TOPOLOGY_PATH)
    assert report_a == report_b
    assert report_a["summary"]["conflicts_count"] == 0
    assert report_a["summary"]["legacy_hand_carried_servers"] == 0
    assert report_a["summary"]["legacy_hand_carried_roles"] == 0
    assert report_a["summary"]["deprecated_legacy_roles"] == 0
    assert report_a["summary"]["modern_drafters_models"] == 3
    assert report_a["summary"]["projected_servers"] == 6
    for owner in (
        "qwen38_27b_q8_local",
        "qwen38_flash_next_ud_iq4xs_local",
        "qwen36_35b_a3b_mtp_q8_local",
    ):
        assert report_a["roles"][owner]["classification"] == "modern_drafters_owner"
    for projected_server in (
        "architect_critic",
        "architect_general",
        "coder_escalation",
        "frontdoor",
        "ingest_long_context",
        "worker",
    ):
        assert report_a["server_mode"][projected_server]["classification"] == "modern_projected"
    # Frontdoor aliases must no longer carry stale draft_qwen25 / draft_qwen3_coder_0_75b fields
    for alias in ("worker_math", "toolrunner", "worker_general", "worker_summarize"):
        acc = lean["roles"][alias]["acceleration"]
        assert "draft_role" not in acc
        assert acc["inherits_spec_from"] == "frontdoor"
        assert acc["draft_max"] == 4 and acc["k"] == 4
        assert acc["drafter_selection"]["drafter"] == "mtp"
        assert acc["drafter_selection"]["inherited_by"] == alias


def test_draft_sel_2_zero_legacy_warnings_and_topology_selection(tmp_path: Path) -> None:
    """Master view extracted from live lean compiles with 0 LEGACY drafter warnings."""
    from scripts.server.stack_manifest import ROLE_LAUNCH_META

    lean = yaml.safe_load(LIVE_REGISTRY_PATH.read_text(encoding="utf-8"))
    topology = yaml.safe_load(LIVE_TOPOLOGY_PATH.read_text(encoding="utf-8"))
    selection = load_drafter_selection(LIVE_TOPOLOGY_PATH)
    assert selection == {
        "architect_critic": "dflash2",
        "architect_general": "mtp",
        "frontdoor": "mtp",
    }
    assert "spec_overrides" not in (topology.get("numa_config") or {}).get("architect_general", {})
    assert check_lean(lean, selection) == []

    # Reconstruct pre-projection master view (same stripping contract as autokernel_enrollment).
    master = copy.deepcopy(lean)
    for section in ("server_mode", "roles"):
        for row in (master.get(section) or {}).values():
            accel = row.get("acceleration") if isinstance(row, dict) else None
            if not isinstance(accel, dict) or "drafter_selection" not in accel:
                continue
            launching = "inherited_by" not in accel["drafter_selection"]
            for key in (*DRAFTER_FIELDS, "drafter_selection", "inherits_spec_from"):
                accel.pop(key, None)
            if section == "server_mode" and launching:
                row.pop("draft_model", None)

    active = active_roles_from_launch_meta(ROLE_LAUNCH_META)
    res = resolve(master, active, selection)
    assert res.errors == []
    assert res.warnings == []
    assert [w for w in res.warnings if "LEGACY drafter" in w] == []
    assert res.selected == {
        "architect_critic": {
            "model_role": "qwen38_27b_q8_local",
            "drafter": "dflash2",
            "source": "stack_topology.drafter_selection",
        },
        "architect_general": {
            "model_role": "qwen38_flash_next_ud_iq4xs_local",
            "drafter": "mtp",
            "source": "stack_topology.drafter_selection",
        },
        "frontdoor": {
            "model_role": "qwen36_35b_a3b_mtp_q8_local",
            "drafter": "mtp",
            "source": "stack_topology.drafter_selection",
        },
    }
    master_path = _write_yaml(tmp_path / "master.yaml", master)
    compiled = compile_lean(master_path, active, LIVE_TOPOLOGY_PATH)
    assert compiled["server_mode"] == lean["server_mode"]
    assert compiled["roles"] == lean["roles"]
    assert compiled == lean


def test_draft_sel_2_launch_argv_parity_for_migrated_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Migrated drafters: declarations produce exact launch-argv parity for
    architect_general, frontdoor, and worker/worker_general without mutating stack_priors.yaml.
    """
    from scripts.server import orchestrator_stack as oss

    live_priors_path = REPO_ROOT / "orchestration" / "derived" / "stack_priors.yaml"
    live_priors = yaml.safe_load(live_priors_path.read_text(encoding="utf-8"))
    reg = RegistryLoader(LIVE_REGISTRY_PATH, validate_paths=False)

    def _spec_flags(cmd: list[str]) -> dict[str, str | None]:
        def _val(flag: str) -> str | None:
            if flag not in cmd:
                return None
            idx = cmd.index(flag)
            return cmd[idx + 1] if idx + 1 < len(cmd) else None

        return {
            "spec_type": _val("--spec-type"),
            "draft_model": _val("-md"),
            "draft_n_max": _val("--spec-draft-n-max"),
            "draft_p_min": _val("--draft-p-min"),
        }

    baseline_cmds = {
        "architect_general": oss.build_server_command(
            reg.get_role("architect_general"), 8074, numa_instance=0, prepare_runtime_dirs=False
        ),
        "frontdoor_8070": oss.build_server_command(
            reg.get_role("frontdoor"), 8070, numa_instance=0, prepare_runtime_dirs=False
        ),
        "frontdoor_8080": oss.build_server_command(
            reg.get_role("frontdoor"), 8080, numa_instance=1, prepare_runtime_dirs=False
        ),
        "frontdoor_8180": oss.build_server_command(
            reg.get_role("frontdoor"), 8180, numa_instance=2, prepare_runtime_dirs=False
        ),
        "worker_general": oss.build_server_command(
            reg.get_role("worker_general"), 8070, numa_instance=0, prepare_runtime_dirs=False
        ),
    }

    assert _spec_flags(baseline_cmds["architect_general"]) == {
        "spec_type": "draft-mtp",
        "draft_model": "/mnt/raid0/llm/models/unsloth/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        "draft_n_max": "4",
        "draft_p_min": "0.5",
    }
    for fd_key in ("frontdoor_8070", "frontdoor_8080", "frontdoor_8180"):
        assert _spec_flags(baseline_cmds[fd_key]) == {
            "spec_type": "draft-mtp",
            "draft_model": None,  # self-draft MTP shares -m path; -md suppressed
            "draft_n_max": "4",
            "draft_p_min": "0.75",
        }
    assert _spec_flags(baseline_cmds["worker_general"]) == {
        "spec_type": None,
        "draft_model": None,
        "draft_n_max": None,
        "draft_p_min": None,
    }

    # Recompile stack_priors into tmp_path from migrated registry + descriptors and verify parity.
    compiled_priors = compile_stack_priors(
        registry_path=LIVE_REGISTRY_PATH,
        descriptor_path=REPO_ROOT / "orchestration" / "model_descriptors.yaml",
        allow_incomplete=True,
        check_duration_baselines=False,
    )
    for role in (
        "architect_general",
        "frontdoor",
        "worker",
        "worker_general",
        "worker_math",
        "toolrunner",
        "worker_summarize",
    ):
        assert (
            compiled_priors["roles"][role]["serving"]["launch"]["runtime"]["flags"]["spec"]
            == live_priors["roles"][role]["serving"]["launch"]["runtime"]["flags"]["spec"]
        ), role
    assert compiled_priors["roles"]["worker"]["serving"]["launch"]["primary_roles"] == ["frontdoor"]

    temp_priors_path = _write_yaml(tmp_path / "stack_priors.yaml", compiled_priors)
    monkeypatch.setattr(oss, "STACK_PRIORS_PATH", temp_priors_path)
    migrated_cmds = {
        "architect_general": oss.build_server_command(
            reg.get_role("architect_general"), 8074, numa_instance=0, prepare_runtime_dirs=False
        ),
        "frontdoor_8070": oss.build_server_command(
            reg.get_role("frontdoor"), 8070, numa_instance=0, prepare_runtime_dirs=False
        ),
        "frontdoor_8080": oss.build_server_command(
            reg.get_role("frontdoor"), 8080, numa_instance=1, prepare_runtime_dirs=False
        ),
        "frontdoor_8180": oss.build_server_command(
            reg.get_role("frontdoor"), 8180, numa_instance=2, prepare_runtime_dirs=False
        ),
        "worker_general": oss.build_server_command(
            reg.get_role("worker_general"), 8070, numa_instance=0, prepare_runtime_dirs=False
        ),
    }
    assert migrated_cmds == baseline_cmds


def _base_legacy_registry() -> dict:
    return {
        "runtime_defaults": {},
        "server_mode": {
            "frontdoor": {
                "port": 8070,
                "model_role": "qwen36_local",
                "model": "/models/frontdoor.gguf",
                "draft_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                "shared_with": ["worker_math"],
                "acceleration": {
                    "type": "speculative_decoding",
                    "spec_type": "draft-mtp",
                    "draft_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                    "draft_max": 4,
                    "k": 4,
                },
            }
        },
        "roles": {
            "frontdoor": {
                "model": {"path": "/models/frontdoor.gguf"},
                "acceleration": {
                    "type": "speculative_decoding",
                    "spec_type": "draft-mtp",
                    "draft_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                    "draft_max": 4,
                    "k": 4,
                },
            },
            "worker_math": {
                "model": {"path": "/models/frontdoor.gguf"},
                "acceleration": {
                    "type": "none",
                    "inherits_spec_from": "frontdoor",
                    "spec_type": "draft-mtp",
                    "draft_model": "Qwen3.6-35B-A3B-MTP-Q8_0.gguf",
                    "draft_max": 4,
                    "k": 4,
                },
            },
            "qwen36_local": {"model": {"path": "/models/frontdoor.gguf"}},
        },
    }


@pytest.mark.parametrize(
    "mutator,expected_fragment",
    [
        (
            lambda r: r["server_mode"]["frontdoor"].__setitem__("draft_model", "OTHER-DRAFT.gguf"),
            "disagrees with server_mode.frontdoor.acceleration.draft_model",
        ),
        (
            lambda r: r["roles"]["frontdoor"]["acceleration"].__setitem__("draft_max", 8),
            "draft_max=8 disagrees with k=4",
        ),
        (
            lambda r: r["roles"]["frontdoor"]["acceleration"].update({"draft_max": 8, "k": 8}),
            "server_mode.frontdoor.acceleration.draft_max=4 disagrees with roles.frontdoor.acceleration.draft_max=8",
        ),
        (
            lambda r: r["roles"]["worker_math"]["acceleration"].update(
                {"type": "speculative_decoding", "draft_role": "draft_qwen25", "k": 8}
            ),
            "alias 'worker_math' (host 'frontdoor')",
        ),
        (
            lambda r: r["roles"]["frontdoor"]["acceleration"].__setitem__(
                "speculative_decoding", {"k": 16}
            ),
            "disagrees with speculative_decoding.k=16",
        ),
        (
            lambda r: r["roles"].__setitem__(
                "orphan",
                {
                    "model": {"path": "/models/x.gguf"},
                    "acceleration": {"type": "speculative_decoding", "draft_role": "missing_draft", "k": 8},
                },
            ),
            "draft_role='missing_draft' is missing from roles",
        ),
        (
            lambda r: r["roles"]["worker_math"]["acceleration"].pop("inherits_spec_from"),
            "type='none' without inherits_spec_from",
        ),
    ],
)
def test_conflicting_legacy_drafter_fields_fail_validation(
    tmp_path: Path, mutator, expected_fragment: str
) -> None:
    reg = copy.deepcopy(_base_legacy_registry())
    assert check_legacy_drafter_conflicts(reg, topology_path=tmp_path / "missing_topo.yaml") == []

    mutator(reg)
    errors = check_legacy_drafter_conflicts(reg, topology_path=tmp_path / "missing_topo.yaml")
    assert any(expected_fragment in err for err in errors), errors

    # Verify validate_all catches the conflict end-to-end too.
    reg_path = _write_yaml(tmp_path / "registry.yaml", reg)
    all_errors = rv.validate_all(reg_path, strict_artifact_pins=False)
    assert any(expected_fragment in err for err in all_errors), all_errors


def test_topology_spec_overrides_conflict_is_rejected(tmp_path: Path) -> None:
    reg = _base_legacy_registry()
    topo = _write_yaml(
        tmp_path / "topology.yaml",
        {"numa_config": {"frontdoor": {"spec_overrides": {"draft_max": 16}}}},
    )
    errors = check_legacy_drafter_conflicts(reg, topology_path=topo)
    assert any("spec_overrides.draft_max=16" in err for err in errors), errors


def test_registry_loader_reads_draft_max_when_k_is_omitted(tmp_path: Path) -> None:
    (tmp_path / "m.gguf").touch()
    reg_path = _write_yaml(
        tmp_path / "reg.yaml",
        {
            "runtime_defaults": {"model_base_path": str(tmp_path)},
            "roles": {
                "frontdoor": {
                    "tier": "A",
                    "model": {"name": "m", "path": "m.gguf", "quant": "Q8_0", "size_gb": 1.0},
                    "acceleration": {"type": "speculative_decoding", "draft_max": 4},
                    "memory": {"residency": "hot"},
                }
            },
        },
    )
    loader = RegistryLoader(reg_path, validate_paths=True)
    assert loader.get_role("frontdoor").acceleration.k == 4
