"""Tests for EV-GREEDY-NOISE-RECEIPT-1 (arXiv:2612.01085v1 Study B)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.autopilot_core.greedy_noise_receipt_guard import (
    REQUIRED_PROVENANCE_FIELDS,
    find_global_rng_mutations,
    normalize_device_family,
    validate_comparison_floor,
    validate_receipt_provenance,
)

ROOT = Path(__file__).resolve().parents[2]


def _flat() -> dict:
    return {
        "device": "MI210",
        "concurrency": 4,
        "request_order_seed": 7,
        "cache_state": "warm",
        "same_device_aa_flip_rate_floor": 0.01,
        "same_device_aa_n": 100,
    }


def test_flat_valid():
    assert validate_receipt_provenance(_flat()).valid


def test_nested_valid():
    r = {"provenance": _flat()}
    assert validate_receipt_provenance(r).valid


def test_np_alias_and_dict_floor():
    r = _flat()
    r["np"] = r.pop("concurrency")
    r["same_device_aa_flip_rate_floor"] = {"flip_rate": 0.01, "n": 50}
    del r["same_device_aa_n"]
    assert validate_receipt_provenance(r).valid


@pytest.mark.parametrize("field", REQUIRED_PROVENANCE_FIELDS)
def test_missing_field_fails_closed(field):
    r = _flat()
    del r[field]
    v = validate_receipt_provenance(r)
    assert not v.valid
    assert field in v.missing_fields


def test_bool_concurrency_rejected():
    r = _flat()
    r["concurrency"] = True
    assert not validate_receipt_provenance(r).valid


def test_normalize_device():
    for d in ("MI210", "ROCm0", "gfx90a"):
        assert normalize_device_family(d) == "mi210"
    for d in ("EPYC", "EPYC-9655", "CPU", "zen5"):
        assert normalize_device_family(d) == "epyc_cpu"


@pytest.mark.parametrize("scope", ["same_device", "single_device"])
@pytest.mark.parametrize("pair", [("MI210", "EPYC"), ("ROCm0", "CPU")])
def test_cross_device_single_floor_rejected(pair, scope):
    v = validate_comparison_floor(*pair, floor_scope=scope, same_device_aa_floor_pct=0.01)
    assert not v.allowed and v.is_cross_device
    assert "2612.01085v1" in v.reason


def test_cross_device_ok_with_cross_floor():
    v = validate_comparison_floor(
        "MI210", "EPYC", floor_scope="cross_device", cross_device_floor_pct=4.5
    )
    assert v.allowed


def test_cross_device_without_floor_rejected():
    assert not validate_comparison_floor("MI210", "EPYC", floor_scope="cross_device").allowed


def test_same_device_ok_and_missing_floor():
    assert validate_comparison_floor(
        "MI210", "MI210", floor_scope="same_device", same_device_aa_floor_pct=0.01
    ).allowed
    assert not validate_comparison_floor("MI210", "MI210", floor_scope="same_device").allowed


def _write(tmp_path: Path, body: str, name="m.py") -> Path:
    p = tmp_path / name
    p.write_text(body)
    return p


@pytest.mark.parametrize(
    "body",
    [
        "import random\nrandom.random()\n",
        "import random\nrandom.shuffle([1])\n",
        "from random import choice\nchoice([1])\n",
        "import numpy as np\nnp.random.rand()\n",
        "import random as r\nr.seed(1)\n",
        "from numpy import random as nr\nnr.randn(2)\n",
    ],
)
def test_rng_flagged(tmp_path, body):
    assert len(find_global_rng_mutations([_write(tmp_path, body)])) == 1


def test_rng_allowed(tmp_path):
    body = (
        "import random\nimport numpy as np\n"
        "random.Random(42).sample([1, 2], 1)\n"
        "np.random.default_rng(42).normal()\n"
    )
    assert find_global_rng_mutations([_write(tmp_path, body)]) == []


def test_live_scorer_tree_clean():
    paths = [
        ROOT / "src" / "autopilot_core",
        ROOT / "scripts" / "benchmark",
        ROOT / "scripts" / "autopilot" / "experiment_journal.py",
        ROOT / "scripts" / "autopilot" / "meta_optimizer.py",
    ]
    existing = [p for p in paths if p.exists()]
    assert find_global_rng_mutations(existing) == []


def test_audit_cli_end_to_end(tmp_path):
    path = ROOT / "scripts" / "analysis" / "ev_greedy_noise_receipt_audit.py"
    spec = importlib.util.spec_from_file_location("ev_audit_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rec = tmp_path / "receipts"
    rec.mkdir()
    (rec / "X-ABBA-1.json").write_text(json.dumps(_flat()))
    bad = _flat()
    del bad["cache_state"]
    (rec / "S2-WAVE-2.json").write_text(json.dumps(bad))
    (rec / "other.json").write_text("{}")

    root = tmp_path / "root"
    (root / "src" / "autopilot_core").mkdir(parents=True)
    (root / "src" / "autopilot_core" / "bad.py").write_text("import random\nrandom.random()\n")

    out = tmp_path / "out.json"
    rc = mod.main(
        [
            "--research-receipts-dir",
            str(rec),
            "--orchestrator-root",
            str(root),
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["total_receipts_audited"] == 2
    assert report["fully_compliant"] == 1
    assert report["missing_field_counts"]["cache_state"] == 1
    assert report["scorer_global_rng_clean"] is False
    assert len(report["scorer_global_rng_violations"]) == 1
    assert "2612.01085v1" in report["cross_device_floor_policy"]["source"]
