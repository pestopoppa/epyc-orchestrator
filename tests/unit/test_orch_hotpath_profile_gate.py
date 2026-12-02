"""Tests for the native hot-path gate contract and cProfile harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from src.runtime.native_hotpath_gate import (
    NativePortProvenance,
    evaluate_profile_share_gate,
    is_holdout_index,
    is_kill_switch_active,
    verify_native_candidate,
)

GOOD = NativePortProvenance(True, True, False, "rev")
CORPUS = list(range(25))


def _ref(x):
    return x * 2


def _fake_timer(ref_cost: float, cand_cost: float):
    """Successive start/stop pairs yield the reference then candidate durations."""
    vals = iter([0.0, ref_cost, 0.0, cand_cost])
    return lambda: next(vals)


def test_holdout_partition():
    assert sum(is_holdout_index(k) for k in range(25)) == 5
    assert all(k % 5 == 4 for k in range(25) if is_holdout_index(k))


def test_profile_share_gate():
    go = evaluate_profile_share_gate([{"share_pct": 3.0}, {"share_pct": 10.0}])
    assert go["verdict"] == "GO_HUMAN_REVIEWED_PORT"
    assert go["ranked"][0]["share_pct"] == 10.0
    assert evaluate_profile_share_gate([{"share_pct": 9.9}])["verdict"] == "STOP_ON_FUTILITY"
    assert evaluate_profile_share_gate([])["verdict"] == "STOP_ON_FUTILITY"


def test_verify_pass():
    r = verify_native_candidate(
        _ref,
        lambda x: x + x,
        CORPUS,
        edge_cases=[0, -1],
        provenance=GOOD,
        environ={},
        timer=_fake_timer(1.0, 0.1),
    )
    assert r["ok"] and r["verdict"] == "ACCEPT" and r["parity_ok"]
    assert (r["train_n"], r["holdout_n"], r["edge_n"]) == (20, 5, 2)


def test_provenance_fail_closed():
    for prov in (
        NativePortProvenance(True, True, True),
        NativePortProvenance(False, True),
        NativePortProvenance(True, False),
    ):
        r = verify_native_candidate(_ref, _ref, CORPUS, provenance=prov, environ={})
        assert not r["ok"] and r["verdict"] == "REJECT_PROVENANCE"


def test_parity_mismatch_fail_closed():
    r = verify_native_candidate(
        _ref, lambda x: x * 2 if x != 14 else 0, CORPUS, provenance=GOOD, environ={}
    )
    assert not r["ok"] and r["verdict"] == "REJECT_PARITY"
    assert r["mismatch"] == {"index": 14, "bucket": "holdout"}
    r = verify_native_candidate(
        _ref,
        lambda x: 0 if x == 99 else x * 2,
        CORPUS,
        edge_cases=[99],
        provenance=GOOD,
        environ={},
    )
    assert r["verdict"] == "REJECT_PARITY" and r["mismatch"]["bucket"] == "edge"


def test_slower_rejected():
    r = verify_native_candidate(
        _ref,
        lambda x: x + x,
        CORPUS,
        provenance=GOOD,
        environ={},
        timer=_fake_timer(1.0, 2.0),
    )
    assert not r["ok"] and r["slower"] is True and r["verdict"] == "REJECT_SLOWER"


def test_kill_switch():
    env = {"ORCHESTRATOR_DISABLE_NATIVE_HOTPATH": "1"}
    assert is_kill_switch_active(environ=env)
    assert not is_kill_switch_active(environ={})

    def boom(_):
        raise AssertionError("candidate must not run")

    r = verify_native_candidate(_ref, boom, CORPUS, provenance=GOOD, environ=env)
    assert r["ok"] and r["verdict"] == "BYPASSED_KILL_SWITCH" and r["active"] is False


def test_cprofile_run_profile():
    path = Path(__file__).resolve().parents[2] / "scripts/analysis/orch_hotpath_cprofile.py"
    spec = importlib.util.spec_from_file_location("orch_hotpath_cprofile", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = json.loads(json.dumps(mod.run_profile(iterations=5)))
    assert out["top_hotspots"]
    cums = [h["cumtime_ms"] for h in out["top_hotspots"]]
    assert cums == sorted(cums, reverse=True)
    for key in (
        "function",
        "file",
        "calls",
        "tottime_ms",
        "cumtime_ms",
        "share_of_profile_pct",
        "share_of_request_wall_pct",
    ):
        assert key in out["top_hotspots"][0]
    assert "total_python_ms_per_request" in out
    assert out["gate_verdict"] in {"GO_HUMAN_REVIEWED_PORT", "STOP_ON_FUTILITY"}
