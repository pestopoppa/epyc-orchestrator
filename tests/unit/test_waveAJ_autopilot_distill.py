from pathlib import Path

import yaml

from scripts.autopilot import config_applicator as ca
from scripts.autopilot import seed_operator_strategies as seeds
from scripts.autopilot.species.numeric_swarm import PARAM_SPACES
from scripts.autopilot.species.structural_lab import StructuralLab
from src.features import _REGISTRY_BY_NAME, Features

FLAGS = ("repl_symbolic_guard", "direct_concise_lookup")
KNOB = "pandora_voi.sigma_scale"
ENV = "ORCHESTRATOR_PANDORA_VOI_SIGMA_SCALE"


def test_flags():
    schema = {r["name"] for r in StructuralLab().flag_schema()}
    for f in FLAGS:
        spec = _REGISTRY_BY_NAME[f]
        assert spec.default_test and spec.default_prod
        assert getattr(Features(), f) is True
        assert f in schema
        assert f in ca.HOT_SWAP_FEATURES


def test_knob():
    specs = {s.name: s for sp in PARAM_SPACES.values() for s in sp}
    s = specs[KNOB]
    assert (s.low, s.high, s.param_type) == (0.25, 2.0, "float")
    assert ca.WAVE_AI_KNOB_SPECS[KNOB].default == 1.0
    for v in (0.25, 1.0, 2.0):
        assert ca.validate_knob_params({KNOB: v}) is None
        res = ca.EnvRestartApplicator(restart=False).apply({KNOB: v})
        assert res.payload["env_changes"] == {ENV: str(v)}
    for v in (0.2, 2.1, float("nan"), True):
        assert ca.validate_knob_params({KNOB: v})
        assert ca.apply_params({KNOB: v}, dry_run=True)["status"] == "error"


def test_seeds():
    path = Path(__file__).resolve().parents[2] / "scripts/autopilot/operator_seed_strategies.yaml"
    rows = {r["slug"]: r for r in yaml.safe_load(path.read_text())}
    for slug in ("repl-symbolic-guard", "direct-concise-lookup", "pandora-voi-sigma-scale"):
        assert rows[slug]["bind_status"] == "live"
    assert seeds.audit_identifiers(seeds.load_seed_rows(path))["ok"]
