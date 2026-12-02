"""A1-07 Stage 2 prep: unit tests for the decomposed dashboard_region_locks module."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.routes import dashboard_region_locks as drl


def _fake_dash(**over):
    ns = dict(
        time=time,
        active_stack_numa_mode_resolution=lambda: {"mode": "quarter", "source": "test"},
        _dashboard_tmp_dir=lambda: Path("/nonexistent-region-locks"),
        _filter_instance_regions_for_mode=lambda topo, mode: dict(topo),
        _shape_for_regions=lambda regs: "full" if len(regs) >= 4 else "half0",
        _resolve_pid_to_instance_idx=lambda rpr, rib: {},
        _occupancy_tokens=lambda occ: (),
        _occupancy_instance_pairs=lambda occ, shared_only=False: set(),
        _region_lock_blocked_by_roles=lambda role, active, matrix: [],
        _port_roles_cached=lambda: {},
        _gpu_resident_roles=lambda: frozenset(),
        _SPEECH_ROLES=frozenset({"whisper", "tts"}),
        _proc_instance_pairs=lambda by_role: set(),
        _lock_root_provenance=lambda p: {"path": str(p)},
    )
    ns.update(over)
    return SimpleNamespace(**ns)


@pytest.fixture
def empty_runtime(tmp_path, monkeypatch):
    import scripts.server.stack_manifest as sm
    import src.runtime.cpu_region_lock as crl
    import src.runtime.instance_topology as it
    import src.scheduling.contention as cont

    monkeypatch.setattr(sm, "AUX_SERVICES", {})
    monkeypatch.setattr(crl, "_tmp_dir", lambda: tmp_path)
    monkeypatch.setattr(crl, "read_region_occupancy", lambda: {"entries": [], "per_region": {}})
    monkeypatch.setattr(it, "get_instance_regions", lambda: {})
    monkeypatch.setattr(cont, "load_contention_matrix", lambda: None)
    return tmp_path


def test_golden_empty_payload_schema(empty_runtime):
    payload = drl.build_region_locks_payload(_fake_dash())
    json.dumps(payload, default=str)  # JSON-serialisable
    assert payload["stack_numa_mode"] == "quarter"
    assert payload["matrix_loaded"] is False
    assert payload["tmp_dir"] == str(empty_runtime)
    assert payload["entries"] == []
    assert payload["by_role"] == {}
    assert payload["non_lock_roles"] == {}
    assert payload["topology_quartered_roles"] == []
    assert payload["global_lock"] == {
        "regions": [],
        "held": False,
        "holder_pids": [],
        "held_region_count": 0,
    }
    dm = payload["display_matrix"]
    assert [c["key"] for c in dm["columns"]] == ["full", "half0", "half1"]
    assert dm["rows"] == []
    assert dm["row_kind"] == "role"
    assert dm["launch_mode"] == "quarter"
    assert dm["held_regions"] == []
    coh = payload["coherence"]
    assert coh["status"] == "coherent"
    assert coh["retries"] == 0
    assert coh["retry_exhausted"] is False
    assert {"now", "occupancy", "lock_root", "stack_numa_mode_provenance"} <= set(payload)


def test_explicit_numa_mode_governs(empty_runtime):
    payload = drl.build_region_locks_payload(_fake_dash(), "half")
    assert payload["stack_numa_mode"] == "half"


def test_coherence_retry_then_exhausted(empty_runtime):
    calls = {"n": 0}

    def tokens(_occ):
        calls["n"] += 1
        return (calls["n"],)  # always differs between before/after

    payload = drl.build_region_locks_payload(_fake_dash(_occupancy_tokens=tokens))
    assert payload["coherence"]["status"] == "transition"
    assert payload["coherence"]["retries"] == 1
    assert payload["coherence"]["retry_exhausted"] is True


def test_scan_region_lock_files(tmp_path):
    (tmp_path / "cpu_region.frontdoor.q0.lock").write_text("")
    (tmp_path / "cpu_region.frontdoor.q1.lock").write_text("")
    (tmp_path / "cpu_region.GLOBAL.q0.lock").write_text("")
    (tmp_path / "cpu_region.other.q0.lock").write_text("")
    (tmp_path / "cpu_region.bad.lock").write_text("")

    def owners(p):
        return ["42"] if p.name.endswith(("frontdoor.q0.lock", "GLOBAL.q0.lock")) else []

    def payload(p):
        if "frontdoor.q0" in p.name:
            return {"role": "frontdoor", "region": "q0", "pid": 42, "instance_idx": 3}
        return {"x": 1}

    out, glob, rpr = drl._scan_region_lock_files(
        tmp_path, {"frontdoor"}, owner_pids_fn=owners, read_payload_fn=payload
    )
    assert [(e["role"], e["region"]) for e in out] == [("frontdoor", "q0"), ("frontdoor", "q1")]
    assert out[0]["holder_instance_idxs"] == [3] and out[0]["held"] is True
    assert out[1]["held"] is False and out[1]["lock_payload"] is None
    assert rpr == {}  # payload-attributed holder needs no PID resolution
    assert len(glob) == 1 and glob[0]["held"] is True and glob[0]["region"] == "q0"

    # Payload without trustworthy attribution falls back to role_pid_regions.
    _out, _g, rpr2 = drl._scan_region_lock_files(
        tmp_path, {"frontdoor"}, owner_pids_fn=owners, read_payload_fn=lambda p: None
    )
    assert rpr2 == {"frontdoor": {"42": {"q0"}}}


def test_payload_instance_idx_rejects_mismatch():
    ok = {"role": "r", "region": "q0", "pid": 1, "instance_idx": 2}
    assert drl._payload_instance_idx(ok, role="r", region="q0", holders=["1"]) == 2
    assert drl._payload_instance_idx(ok, role="r", region="q1", holders=["1"]) is None
    assert drl._payload_instance_idx(ok, role="r", region="q0", holders=["9"]) is None
    assert drl._payload_instance_idx(None, role="r", region="q0", holders=[]) is None
    neg = {**ok, "instance_idx": -1}
    assert drl._payload_instance_idx(neg, role="r", region="q0", holders=[]) is None


def test_resolve_holders_attributes_and_adds_runtime_only():
    full = {"idx": 0, "regions": ["q0", "q1", "q2", "q3"], "span": 4, "shape": "full"}
    half = {"idx": 1, "regions": ["q0", "q1"], "span": 2, "shape": "half0"}
    dash = _fake_dash(_resolve_pid_to_instance_idx=lambda rpr, rib: {("r", "7"): 1})
    out = [
        {"role": "r", "region": "q0", "holder_pids": ["7"], "holder_instance_idxs": []},
        {"role": "r", "region": "q1", "holder_pids": [], "holder_instance_idxs": []},
    ]
    pid_map, visible = drl._resolve_holders(
        dash,
        out,
        {"r": {"7": {"q0"}}},
        {"r": {}},
        {"r": [full]},
        {"r": [full, half]},
    )
    assert pid_map == {("r", "7"): 1}
    assert out[0]["holder_instance_idxs"] == [1]
    assert out[1]["holder_instance_idxs"] == []
    assert [i["idx"] for i in visible["r"]] == [0, 1]
    assert visible["r"][1]["runtime_only"] is True


def test_synthesize_panel_rows_free_and_active(tmp_path):
    full = {
        "idx": 0,
        "regions": ["q0", "q1", "q2", "q3"],
        "span": 4,
        "shape": "full",
        "launch_selected": True,
    }
    out: list[dict] = []
    by_role, rows, cols, held = drl._synthesize_panel_rows(
        _fake_dash(),
        out,
        panel_roles={"frontdoor"},
        all_regions=["q0", "q1", "q2", "q3"],
        tmp_dir=tmp_path,
        visible_instances={"frontdoor": [full]},
        occupancy={"entries": []},
        occupancy_entries=[],
        instance_topology_all={"frontdoor": [full]},
        matrix=None,
        active_mode="quarter",
    )
    assert len(out) == 4 and all(not e["held"] and e["wired"] for e in out)
    assert out[0]["lock_path"] == str(tmp_path / "cpu_region.frontdoor.q0.lock")
    assert by_role["frontdoor"]["active_instance_idxs"] == []
    assert [c["key"] for c in cols] == ["full", "half0", "half1"]
    states = [c["state"] for c in rows[0]["cells"]]
    assert states == ["ready", "na", "na"]
    assert held == {}

    # Ledger occupancy makes the full shape active.
    ledger = {"entries": [{"role": "frontdoor", "instance_idx": 0, "regions": ["q0"]}]}
    dash = _fake_dash(
        _occupancy_instance_pairs=lambda occ, shared_only=False: (
            set() if shared_only else {("frontdoor", 0)}
        )
    )
    by_role2, rows2, _c, held2 = drl._synthesize_panel_rows(
        dash,
        [],
        panel_roles={"frontdoor"},
        all_regions=["q0"],
        tmp_dir=tmp_path,
        visible_instances={"frontdoor": [full]},
        occupancy=ledger,
        occupancy_entries=ledger["entries"],
        instance_topology_all={"frontdoor": [full]},
        matrix=None,
        active_mode="quarter",
    )
    assert by_role2["frontdoor"]["active_instance_idxs"] == [0]
    assert rows2[0]["cells"][0]["state"] == "active"
    assert "q0" in held2


def test_display_only_rows_gpu_hidden_and_folded_ports(monkeypatch):
    import scripts.server.stack_manifest as sm

    monkeypatch.setattr(sm, "AUX_SERVICES", {})
    dash = _fake_dash(
        _port_roles_cached=lambda: {8080: "worker.q0", 8090: "worker_vision", 9000: "embedder_1"},
        _gpu_resident_roles=lambda: frozenset({"worker_vision"}),
    )
    cols = [dict(c) for c in drl.DISPLAY_COLUMNS]
    by_role = {"locked": {}}
    non_lock, rows = drl._display_only_rows(dash, by_role, {}, cols)
    assert {"worker", "worker_vision", "embedder_1"} <= set(non_lock)
    assert non_lock["worker"]["ports"] == [8080]
    assert non_lock["worker"]["lock_state"] == drl._NO_LOCK_STATE
    names = [r["role"] for r in rows]
    assert "embedder_1" not in names  # hidden from display, kept in payload
    gpu = next(r for r in rows if r["role"] == "worker_vision")
    assert gpu["no_lock_domain"] is True
    assert gpu["cells"][0]["label"].startswith("▣ GPU")
    assert [c["state"] for c in gpu["cells"][1:]] == ["na", "na"]
    # roles already in by_role are skipped
    nl2, rows2 = drl._display_only_rows(
        _fake_dash(_port_roles_cached=lambda: {1: "locked"}), by_role, {}, cols
    )
    assert "locked" not in nl2 and rows2 == []


def test_display_only_rows_discovery_failure_is_fail_open():
    def boom():
        raise RuntimeError("ps failed")

    non_lock, rows = drl._display_only_rows(
        _fake_dash(_port_roles_cached=boom), {}, {}, [dict(c) for c in drl.DISPLAY_COLUMNS]
    )
    assert isinstance(non_lock, dict) and isinstance(rows, list)


@pytest.mark.parametrize(
    ("changed", "proc", "ledger", "expected"),
    [
        (False, {("a", 0)}, {("a", 0)}, "coherent"),
        (False, {("a", 0)}, set(), "mismatch"),
        (True, set(), set(), "transition"),
    ],
)
def test_coherence_block_status(changed, proc, ledger, expected):
    dash = _fake_dash(
        _proc_instance_pairs=lambda by_role: proc,
        _occupancy_instance_pairs=lambda occ, shared_only=False: set() if shared_only else ledger,
    )
    block = drl._coherence_block(
        dash,
        {},
        {"entries": []},
        occupancy_changed_during_scan=changed,
        coherence_retries=0,
        coherence_attempt=2,
        tokens_before=(1,),
        tokens_after=(2,),
        occupancy_before_observed_at=1.0,
        proc_observed_at=2.0,
        occupancy_after_observed_at=3.0,
    )
    assert block["status"] == expected
    assert block["retries"] == 2
    assert block["retry_exhausted"] is changed
    assert block["tokens_before"] == [1] and block["tokens_after"] == [2]
    assert block["proc_pairs"] == [list(p) for p in sorted(proc)]
    assert block["occupancy_pairs"] == [list(p) for p in sorted(ledger)]
    assert block["proc_observed_at"] == 2.0
