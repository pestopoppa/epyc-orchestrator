"""DRAFT-SEL-2b: guard and verify disposition of all four STACKCHG-HYGIENE §8 A-5 residuals.

1. Top-level ``dflash_drafters:`` (Qwen3-8B, Qwen3-Coder-30B-A3B) retired & rejected.
2. ``qwen3.8-27b-q8-gpu-mtp.json`` reconciled from sidecar MTP to self-drafting MTP.
3. Stale alias ``server_mode.worker.draft_model`` deleted & rejected across validators.
4. Gemma rows named in PACKAGE §8 A-5 (``gemma4_31b_q4km_mtp``,
   ``gemma4_26b_a4b_q4km_mtp``, ``gemma4_26b_a4b_orig_q4km_local``,
   ``supergemma4_31b_q4km``) verified explicitly declined/unserved and absent from lean.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from src.registry import registry_compiler as rc
from src.registry import registry_validator as rv
from src.registry.drafter_selection import (
    DrafterSelectionError,
    check_lean,
    project,
    resolve,
)

ORCH_ROOT = Path(__file__).resolve().parents[2]
LEAN_REGISTRY_PATH = ORCH_ROOT / "orchestration" / "model_registry.yaml"
TOPOLOGY_PATH = ORCH_ROOT / "orchestration" / "stack_topology.yaml"
MASTER_REGISTRY_PATH = rc.DEFAULT_MASTER_PATH
RESEARCH_ROOT = MASTER_REGISTRY_PATH.parents[1]
MTP_RECIPE_PATH = (
    RESEARCH_ROOT / "artifacts" / "serving-recipes" / "qwen3.8-27b-q8-gpu-mtp.json"
)
RESEARCH_VALIDATOR_PATH = RESEARCH_ROOT / "scripts" / "validate_model_registry.py"

RETIRED_GEMMA_ROWS = (
    "gemma4_26b_a4b_q4km_mtp",
    "gemma4_26b_a4b_orig_q4km_local",
    "supergemma4_31b_q4km",
)
UNSERVED_CATALOGUE_GEMMA_ROW = "gemma4_31b_q4km_mtp"
ALL_PACKAGE_GEMMA_ROWS = (*RETIRED_GEMMA_ROWS, UNSERVED_CATALOGUE_GEMMA_ROW)


def _load_module(name: str, path: Path, extra_sys_path: Path | None = None):
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _minimal_master() -> dict:
    model_path = "/models/Qwen3.8-27B-Q8_0.gguf"
    return {
        "runtime_defaults": {},
        "server_mode": {
            "frontdoor": {
                "port": 8070,
                "model_role": "qwen36_local",
                "model": model_path,
                "shared_with": ["worker"],
                "acceleration": {"type": "speculative_decoding"},
            },
            "worker": {
                "port": 8070,
                "alias_of": "frontdoor",
                "model_role": "qwen36_local",
                "model": model_path,
                "acceleration": {"type": "none", "inherits_spec_from": "frontdoor"},
            },
        },
        "roles": {
            "frontdoor": {"model": {"path": model_path}},
            "worker": {"model": {"path": model_path}},
            "qwen36_local": {
                "model": {"path": model_path},
                "drafters": {
                    "mtp": {
                        "spec_type": "draft-mtp",
                        "draft_model": model_path,
                        "draft_max": 4,
                    }
                },
            },
        },
    }


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Top-level dflash_drafters: retired & guarded
# ---------------------------------------------------------------------------


def test_dflash_drafters_removed_from_live_master_and_lean() -> None:
    master = yaml.safe_load(MASTER_REGISTRY_PATH.read_text(encoding="utf-8"))
    lean = yaml.safe_load(LEAN_REGISTRY_PATH.read_text(encoding="utf-8"))
    assert "dflash_drafters" not in master
    assert "dflash_drafters" not in lean
    assert "dflash_drafters" not in rc._KEEP_SECTIONS_FULL
    # Confirm neither legacy DFlash target model is rostered in server_mode or process_layout.
    pl_roles = {
        r
        for members in (master.get("process_layout") or {}).values()
        if isinstance(members, list)
        for r in members
    }
    assert "qwen3_8b" not in (master.get("server_mode") or {})
    assert "qwen3_coder_30b_a3b" not in (master.get("server_mode") or {})
    assert "coder_qwen3_coder_30b_a3b" not in pl_roles


def test_dflash_drafters_rejected_by_resolve_compile_and_validator(tmp_path: Path) -> None:
    master = _minimal_master()
    master["dflash_drafters"] = {
        "Qwen3-8B-DFlash-b16": {"path": "/cache/dflash", "target_model": "Qwen3-8B"}
    }

    res = resolve(master, {"frontdoor", "worker"}, {})
    assert any("dflash_drafters" in err for err in res.errors)

    m_path = _write_yaml(tmp_path / "master.yaml", master)
    t_path = _write_yaml(tmp_path / "topology.yaml", {"schema_version": "stack_topology.v1"})
    with pytest.raises(DrafterSelectionError, match="dflash_drafters"):
        rc.compile_lean(m_path, {"frontdoor", "worker"}, t_path)

    lean = yaml.safe_load(LEAN_REGISTRY_PATH.read_text(encoding="utf-8"))
    lean["dflash_drafters"] = master["dflash_drafters"]
    lean_path = _write_yaml(tmp_path / "lean.yaml", lean)
    assert any("dflash_drafters" in err for err in rv.validate_all(lean_path))

    vmr = _load_module("vmr_draft_sel_2b", RESEARCH_VALIDATOR_PATH, RESEARCH_ROOT / "scripts" / "lib")
    errs = vmr.check_retired_drafter_residuals(master)
    assert any(code == "RETIRED_DFLASH_DRAFTERS" for code, _ in errs)


# ---------------------------------------------------------------------------
# 2. qwen3.8-27b-q8-gpu-mtp.json sidecar-MTP recipe reconciled to self-draft
# ---------------------------------------------------------------------------


def test_qwen38_27b_mtp_recipe_reconciled_to_self_draft_production_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe_data = json.loads(MTP_RECIPE_PATH.read_text(encoding="utf-8"))
    master = yaml.safe_load(MASTER_REGISTRY_PATH.read_text(encoding="utf-8"))
    q38 = master["roles"]["qwen38_27b_q8_local"]
    mtp_entry = q38["drafters"]["mtp"]

    assert recipe_data["model"] == q38["model"]["path"]
    assert recipe_data["model"] == mtp_entry["draft_model"]
    assert recipe_data["spec_decode"] == {
        "type": mtp_entry["spec_type"],
        "draft_n_max": mtp_entry["draft_max"],
    }
    assert "drafter" not in recipe_data["spec_decode"]
    assert "ngld" not in recipe_data["spec_decode"]

    monkeypatch.syspath_prepend(str(RESEARCH_ROOT / "scripts" / "kernel_rnd"))
    serving = importlib.import_module("autokernel.loop.serving")
    recipe_obj = serving.Recipe.from_dict(recipe_data)
    argv = recipe_obj.server_argv("/mnt/raid0/llm/llama.cpp/build-hip", 18083)
    assert "-md" not in argv
    assert "-ngld" not in argv
    assert "--spec-type" in argv and argv[argv.index("--spec-type") + 1] == "draft-mtp"
    assert "--spec-draft-n-max" in argv and argv[argv.index("--spec-draft-n-max") + 1] == "4"


# ---------------------------------------------------------------------------
# 3. Unused alias server_mode.worker.draft_model deleted & guarded
# ---------------------------------------------------------------------------


def test_live_server_mode_aliases_carry_no_top_level_draft_model() -> None:
    for reg_path in (MASTER_REGISTRY_PATH, LEAN_REGISTRY_PATH):
        reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        server_mode = reg.get("server_mode") or {}
        assert "draft_model" not in server_mode["worker"]
        assert "draft_model_path" not in server_mode["worker"]
        aliases = {
            alias
            for cfg in server_mode.values()
            if isinstance(cfg, dict)
            for alias in (cfg.get("shared_with") or [])
        } | {
            role
            for role, cfg in server_mode.items()
            if isinstance(cfg, dict) and cfg.get("alias_of")
        }
        for alias in sorted(aliases):
            row = server_mode.get(alias)
            if isinstance(row, dict):
                assert "draft_model" not in row, f"{reg_path}: {alias} has draft_model"
                assert "draft_model_path" not in row, f"{reg_path}: {alias} has draft_model_path"


@pytest.mark.parametrize("field", ["draft_model", "draft_model_path"])
@pytest.mark.parametrize("via", ["shared_with", "alias_of"])
def test_alias_draft_model_rejected_across_resolve_compile_and_validators(
    tmp_path: Path, field: str, via: str
) -> None:
    master = _minimal_master()
    if via == "shared_with":
        master["server_mode"]["worker"].pop("alias_of", None)
    else:
        master["server_mode"]["frontdoor"]["shared_with"] = []
    master["server_mode"]["worker"][field] = "Qwen3.6-35B-A3B-MTP-Q8_0.gguf"

    res = resolve(master, {"frontdoor", "worker"}, {})
    assert any("server_mode.worker" in err and field in err for err in res.errors)

    m_path = _write_yaml(tmp_path / "master.yaml", master)
    t_path = _write_yaml(tmp_path / "topology.yaml", {"schema_version": "stack_topology.v1"})
    with pytest.raises(DrafterSelectionError, match=f"server_mode\\.worker\\.{field}"):
        rc.compile_lean(m_path, {"frontdoor", "worker"}, t_path)

    assert any("server_mode.worker" in err and field in err for err in check_lean(master, {}))

    lean = yaml.safe_load(LEAN_REGISTRY_PATH.read_text(encoding="utf-8"))
    lean["server_mode"]["worker"][field] = "Qwen3.6-35B-A3B-MTP-Q8_0.gguf"
    lean_path = _write_yaml(tmp_path / "lean.yaml", lean)
    assert any("server_mode.worker" in err and field in err for err in rv.validate_all(lean_path))

    vmr = _load_module("vmr_draft_sel_2b", RESEARCH_VALIDATOR_PATH, RESEARCH_ROOT / "scripts" / "lib")
    errs = vmr.check_retired_drafter_residuals(master)
    assert any(code == "STALE_ALIAS_DRAFT_MODEL" and field in msg for code, msg in errs)


def test_project_strips_stale_draft_model_from_shared_with_alias() -> None:
    master = _minimal_master()
    res = resolve(master, {"frontdoor", "worker"}, {})
    assert res.errors == []
    lean = copy.deepcopy(master)
    lean["server_mode"]["worker"]["draft_model"] = "stale.gguf"
    lean["server_mode"]["worker"]["draft_model_path"] = "/stale/draft.gguf"
    project(lean, master, res)
    assert "draft_model" not in lean["server_mode"]["worker"]
    assert "draft_model_path" not in lean["server_mode"]["worker"]


# ---------------------------------------------------------------------------
# 4. Gemma rows named in STACKCHG-HYGIENE PACKAGE §8 A-5
# ---------------------------------------------------------------------------


def test_package_gemma_rows_explicitly_declined_and_excluded_from_lean() -> None:
    master = yaml.safe_load(MASTER_REGISTRY_PATH.read_text(encoding="utf-8"))
    lean = yaml.safe_load(LEAN_REGISTRY_PATH.read_text(encoding="utf-8"))
    master_roles = master.get("roles") or {}
    master_server_mode = master.get("server_mode") or {}

    for row in RETIRED_GEMMA_ROWS:
        assert row in master_roles
        assert master_roles[row].get("deprecated") is True

    assert UNSERVED_CATALOGUE_GEMMA_ROW in master_roles
    assert master_roles[UNSERVED_CATALOGUE_GEMMA_ROW].get("tier") == "B"

    deployed_refs: set[str] = set()
    for members in (master.get("process_layout") or {}).values():
        if isinstance(members, list):
            deployed_refs.update(members)
    for chain in (master.get("escalation_chains") or {}).values():
        if isinstance(chain, dict):
            deployed_refs.update(chain.get("chain") or [])
    for hint in master.get("routing_hints") or []:
        if isinstance(hint, dict):
            deployed_refs.update(hint.get("use") or [])
            if hint.get("escalate_to"):
                deployed_refs.add(hint["escalate_to"])

    for row in ALL_PACKAGE_GEMMA_ROWS:
        assert row not in master_server_mode
        assert row not in deployed_refs
        assert row not in (lean.get("roles") or {})
        assert row not in (lean.get("server_mode") or {})

    assert rv.validate_all(LEAN_REGISTRY_PATH) == []
