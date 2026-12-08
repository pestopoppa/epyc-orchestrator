"""SSU-F4: stack surfaces follow shared_with without alias declarations."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest
import yaml

from scripts.registry import stack_change_pipeline as pipeline
from scripts.registry.sync_procedure_role_enums import sync_procedure_role_enums
from scripts.validate.check_shared_with_derivations import (
    DEFAULT_LAUNCH_MANIFEST,
    DEFAULT_MASTER_REGISTRY,
    DEFAULT_MODELS_PY,
    DEFAULT_STACK_TOPOLOGY,
    check_all,
    load_sources,
    main as check_main,
)
from src.registry.registry_compiler import compile_lean, load_or_compile
from src.registry.registry_validator import _check_numa_ports_vs_topology
from src.registry.surface_derivation import alias_hosts, derive_launch_manifest

ROOT = Path(__file__).resolve().parents[2]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


@pytest.fixture
def stack(tmp_path):
    registry = {
        "server_mode": {
            "alpha": {"port": 9000, "model": "alpha.gguf", "shared_with": ["alias"]},
            "beta": {"port": 9001, "model": "beta.gguf"},
        },
        "roles": {
            "alpha": {"model": {"name": "alpha", "path": "/models/alpha.gguf"}},
            "beta": {"model": {"name": "beta", "path": "/models/beta.gguf"}},
            "alias": {"description": "logical routing role"},
        },
    }
    manifest = {
        "port_map": {"alpha": 9000, "beta": 9001, "aux": 9002},
        "role_launch_meta": {"alpha": {"tier": "hot"}, "beta": {"tier": "warm"}},
    }
    master = _write(tmp_path / "master.yaml", registry)
    topology = _write(tmp_path / "topology.yaml", {"numa_config": {"alpha": {}, "beta": {}}})
    return registry, manifest, master, topology


def test_alias_launch_surfaces_follow_host_move(stack):
    registry, manifest, _, _ = stack
    before = deepcopy((registry, manifest))
    derived = derive_launch_manifest(registry, manifest)
    assert derived["port_map"]["alias"] == 9000
    assert derived["port_map"]["aux"] == 9002
    assert derived["role_launch_meta"]["alpha"]["shared_with_first_n"] == ["alias"]
    assert "alias" not in derived["role_launch_meta"]
    assert (registry, manifest) == before
    registry["server_mode"]["alpha"].pop("shared_with")
    registry["server_mode"]["beta"]["shared_with"] = ["alias"]
    moved = derive_launch_manifest(registry, manifest)
    assert moved["port_map"]["alias"] == 9001
    assert "shared_with_first_n" not in moved["role_launch_meta"]["alpha"]
    assert moved["role_launch_meta"]["beta"]["shared_with_first_n"] == ["alias"]


def test_alias_cannot_launch_own_process(stack):
    registry, manifest, _, _ = stack
    manifest["port_map"]["alias"] = 9999
    manifest["role_launch_meta"]["alias"] = {"tier": "hot"}
    derived = derive_launch_manifest(registry, manifest)
    assert derived["port_map"]["alias"] == 9000
    assert "alias" not in derived["role_launch_meta"]


def test_launcher_only_extras_keep_order_without_duplicates(stack):
    registry, manifest, _, _ = stack
    manifest["role_launch_meta"]["alpha"]["launcher_only_aliases"] = ["extra", "alias"]
    meta = derive_launch_manifest(registry, manifest)["role_launch_meta"]["alpha"]
    assert meta["shared_with_first_n"] == ["extra", "alias"]
    assert "launcher_only_aliases" not in meta


@pytest.mark.parametrize("shared", [["alpha"], ["alias", "alias"], "alias", [None]])
def test_invalid_alias_authority_fails_closed(stack, shared):
    registry, _, _, _ = stack
    registry["server_mode"]["alpha"]["shared_with"] = shared
    with pytest.raises(ValueError, match="shared_with"):
        alias_hosts(registry)


def test_multiple_hosts_and_chains_fail_closed(stack):
    registry, _, _, _ = stack
    registry["server_mode"]["beta"]["shared_with"] = ["alias"]
    with pytest.raises(ValueError, match="ambiguous"):
        alias_hosts(registry)
    registry["server_mode"]["beta"]["shared_with"] = ["alpha"]
    with pytest.raises(ValueError, match="cannot themselves"):
        alias_hosts(registry)


def test_lean_derives_omitted_alias_model_and_host_dependency(stack):
    registry, _, master, topology = stack
    lean = compile_lean(master, {"alias"}, topology)
    assert "alpha" in lean["server_mode"]
    assert lean["roles"]["alias"]["model"] == registry["roles"]["alpha"]["model"]
    assert lean["roles"]["alias"]["description"] == "logical routing role"
    registry["server_mode"]["alpha"].pop("shared_with")
    registry["server_mode"]["beta"]["shared_with"] = ["alias"]
    _write(master, registry)
    lean = compile_lean(master, {"alias"}, topology)
    assert lean["roles"]["alias"]["model"] == registry["roles"]["beta"]["model"]


def test_alias_numa_rejected_before_lean_projection(stack):
    _, _, master, topology = stack
    _write(topology, {"numa_config": {"alias": {}}})
    with pytest.raises(ValueError, match="numa_config.alias"):
        compile_lean(master, {"alpha"}, topology)


@pytest.mark.parametrize("section", ["roles", "server_mode"])
def test_inline_alias_numa_rejected(stack, section):
    registry, _, master, topology = stack
    registry[section].setdefault("alias", {})["numa_config"] = {}
    _write(master, registry)
    with pytest.raises(ValueError, match="numa_config"):
        compile_lean(master, {"alpha"}, topology)


def test_topology_only_change_rejected_on_lean_cache_hit(stack, tmp_path):
    _, _, master, topology = stack
    output, cache = tmp_path / "lean.yaml", tmp_path / "cache"
    load_or_compile(master, {"alpha"}, output, cache, topology)
    before = output.read_bytes()
    _write(topology, {"numa_config": {"alpha": {}, "alias": {}}})
    with pytest.raises(ValueError, match="numa_config.alias"):
        load_or_compile(master, {"alpha"}, output, cache, topology)
    assert output.read_bytes() == before


def test_lean_validator_rejects_alias_topology(stack):
    registry, _, _, _ = stack
    errors = _check_numa_ports_vs_topology(registry, {"alpha": {}, "alias": {}})
    assert any("numa_config.alias" in error for error in errors)


def test_pipeline_uses_same_launch_projection(stack, tmp_path):
    registry, manifest, master, _ = stack
    _write(tmp_path / "orchestration/launch_manifest.yaml", manifest)
    cfg = pipeline.StackChangePipelineConfig(
        mode="check", repo_root=tmp_path, research_registry=master
    )
    assert (
        pipeline._launch_meta_from_sources(cfg)
        == derive_launch_manifest(registry, manifest)["role_launch_meta"]
    )


def test_pipeline_materializes_alias_surfaces_without_manual_edits(stack, tmp_path):
    registry, manifest, master, topology = stack
    manifest["role_launch_meta"]["alias"] = {"tier": "hot"}
    target = _write(tmp_path / "orchestration/launch_manifest.yaml", manifest)
    _write(tmp_path / "orchestration/stack_topology.yaml", yaml.safe_load(topology.read_text()))
    cfg = pipeline.StackChangePipelineConfig(
        mode="update", repo_root=tmp_path, research_registry=master
    )
    # Model and fleet checks remain independent; this fixture declares no fleets.
    step = pipeline._shared_with_derivations_step(cfg)
    assert step.ok, step.errors
    derived = yaml.safe_load(target.read_text())
    assert derived["port_map"]["alias"] == 9000
    assert "alias" not in derived["role_launch_meta"]
    registry["server_mode"]["alpha"].pop("shared_with")
    registry["server_mode"]["beta"]["shared_with"] = ["alias"]
    _write(master, registry)
    cfg = replace(cfg, mode="check")
    before = target.read_bytes()
    assert not pipeline._shared_with_derivations_step(cfg).ok
    assert target.read_bytes() == before
    cfg = replace(cfg, mode="update")
    assert pipeline._shared_with_derivations_step(cfg).ok
    assert yaml.safe_load(target.read_text())["port_map"]["alias"] == 9001


def test_production_manifest_sync_is_byte_identical(tmp_path):
    from scripts.registry.sync_launch_manifest_aliases import sync_launch_manifest_aliases

    target = tmp_path / "launch_manifest.yaml"
    before = DEFAULT_LAUNCH_MANIFEST.read_bytes()
    target.write_bytes(before)
    assert sync_launch_manifest_aliases(
        master_path=DEFAULT_MASTER_REGISTRY,
        manifest_path=target,
        topology_path=DEFAULT_STACK_TOPOLOGY,
    )
    assert target.read_bytes() == before


def test_procedure_sync_and_pipeline_check_fail_closed_on_drift(tmp_path):
    priors = _write(
        tmp_path / "priors.yaml",
        {
            "roles": {
                "frontdoor": {"deployment_status": "live_stack"},
                "candidate": {"deployment_status": "candidate"},
                "old": {"deployment_status": "retired"},
            }
        },
    )
    procedure = _write(
        tmp_path / "procedure.yaml",
        {"inputs": [{"name": "role", "validation": {"enum": ["stale"]}}]},
    )
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "properties": {
                    "permissions": {"properties": {"roles": {"items": {"enum": ["stale"]}}}}
                }
            },
            indent=2,
        )
    )
    kwargs = dict(priors_path=priors, procedure_path=procedure, schema_path=schema)
    before = procedure.read_bytes(), schema.read_bytes()
    assert not sync_procedure_role_enums(**kwargs, check=True)
    assert before == (procedure.read_bytes(), schema.read_bytes())
    assert sync_procedure_role_enums(**kwargs)
    assert yaml.safe_load(procedure.read_text())["inputs"][0]["validation"]["enum"] == [
        "candidate",
        "frontdoor",
    ]
    assert json.loads(schema.read_text())["properties"]["permissions"]["properties"]["roles"][
        "items"
    ]["enum"] == ["frontdoor", "admin"]
    assert sync_procedure_role_enums(**kwargs, check=True)
    cfg = pipeline.StackChangePipelineConfig(
        mode="check", stack_priors=priors, procedure=procedure, schema=schema
    )
    assert pipeline._procedure_enums(cfg, check=True).ok
    data = yaml.safe_load(priors.read_text())
    data["roles"]["alias"] = {"deployment_status": "live_stack"}
    _write(priors, data)
    assert not pipeline._procedure_enums(cfg, check=True).ok
    assert sync_procedure_role_enums(**kwargs)
    assert pipeline._procedure_enums(cfg, check=True).ok


def test_live_repo_has_zero_derivation_drift():
    sources = load_sources(
        DEFAULT_MASTER_REGISTRY, DEFAULT_LAUNCH_MANIFEST, DEFAULT_STACK_TOPOLOGY, DEFAULT_MODELS_PY
    )
    assert check_all(sources) == []
    assert check_main([]) == 0


def test_production_launch_projection_is_identical():
    from scripts.server.stack_manifest import PORT_MAP, ROLE_LAUNCH_META

    registry = yaml.safe_load((ROOT / "orchestration/model_registry.yaml").read_text())
    manifest = yaml.safe_load(DEFAULT_LAUNCH_MANIFEST.read_text())
    projected = derive_launch_manifest(registry, manifest)
    assert projected["port_map"] == PORT_MAP
    assert projected["role_launch_meta"] == ROLE_LAUNCH_META
