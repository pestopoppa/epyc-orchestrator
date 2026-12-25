"""POST1129-NUMA-TOPOLOGY winning rules are recorded; pre-reboot rules retired."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RETIRED = ("E5 Stage-B", "RECIPE-NUMA-1", "PM-IODIE-HALF-RULE")


@pytest.fixture(scope="module")
def matrix():
    return yaml.safe_load((ROOT / "orchestration/contention_matrix.yaml").read_text())["post1129_numa_topology"]


@pytest.fixture(scope="module")
def registry():
    d = yaml.safe_load((ROOT / "orchestration/model_registry.yaml").read_text())
    return d["champion_kernel_profiles"]["post1129_numa_topology_rules"]


def test_matrix_rules(matrix):
    assert matrix["eir"] == "EIR@61b316dd3"
    assert matrix["single_stream_decode_winner"] == "48t_allnodes_interleave_all_spread"
    assert matrix["single_stream_prefill_winner"] == "96t_interleave_all_nommap_close"
    a = matrix["concurrent_aggregate_tg_tps"]["qwen3_6_35b_a3b_q8"]
    assert a["concurrent_4x24t"] > a["concurrent_2x48t"]
    p = matrix["concurrent_p95_tpot_ms"]["qwen3_6_35b_a3b_q8"]
    assert p["concurrent_2x48t"] < p["concurrent_4x24t"]


def test_registry_rules(registry):
    assert registry["eir"] == "EIR@61b316dd3"
    assert registry["placement_policy"]["single_stream_decode_winner"] == "48t_allnodes_interleave_all_spread"
    c = registry["concurrent_aggregate"]["qwen3_6_35b_a3b_q8"]
    assert c["concurrent_2x48t"]["p95_tpot_ms"] == 20.709
    assert c["concurrent_4x24t"]["p95_tpot_ms"] == 36.187


@pytest.mark.parametrize("which", ["matrix", "registry"])
def test_pre_reboot_rules_retired(which, matrix, registry):
    d = (matrix if which == "matrix" else registry)["retired_pre_reboot_rules"]
    for k in RETIRED:
        assert "RETIRED" in d[k] and "POST1129-NUMA-TOPOLOGY" in d[k]


def test_freshness_check_passes():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/validate/check_contention_matrix_fresh.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
