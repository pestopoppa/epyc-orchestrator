"""Unit tests for:
1. ORCH-ATOMIC-HOTSWAP-EGRESS-1:
   - Atomic temp-file + fsync + os.replace & double-buffered hot-swap with
     monotonic generation state resets in RoutingClassifier & VerifierHead
   - Self-contained unshare -Urn 20-check egress arena preflight script
2. CANVAS-SPEC10-CONFORMANCE-1:
   - JSON Canvas 1.0 shared-node deduplication, Spec 1.0 fields without
     leaking group-only `label`, non-overlapping bounding boxes, and strict
     int/bool/enum/required-field validation
3. SKILLBANK-PROVENANCE-ROLLBACK-1:
   - 100% lossless 20-trajectory batch provenance retention
   - distillation_run_id + pre-merge skill_revisions snapshots
   - Transitive parent_id / trajectory / batch (distillation_run_id) cascade rollback
"""

from __future__ import annotations

import asyncio
import errno
import importlib.util
import json
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from orchestration.repl_memory.distillation.pipeline import (
    DEFAULT_BATCH_SIZE,
    DistillationPipeline,
)
from orchestration.repl_memory.distillation.teachers import MockTeacher
from orchestration.repl_memory.routing_classifier import RoutingClassifier
from orchestration.repl_memory.skill_bank import Skill, SkillBank
from orchestration.repl_memory.verifier_head import VerifierHead
from src import canvas_export
from src.canvas_export import (
    Canvas,
    CanvasEdge,
    CanvasNode,
    export_failure_graph,
    export_hypothesis_graph,
    export_session_context,
)
from src.canvas_import import parse_canvas, validate_canvas_schema

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PREFLIGHT_SCRIPT = _REPO_ROOT / "scripts" / "security" / "egress_arena_preflight.py"


def _load_preflight_module():
    spec = importlib.util.spec_from_file_location("egress_arena_preflight", _PREFLIGHT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["egress_arena_preflight"] = mod
    spec.loader.exec_module(mod)
    return mod


# ═══════════════════════════════════════════════════════════════════════════
# 1. ORCH-ATOMIC-HOTSWAP-EGRESS-1
# ═══════════════════════════════════════════════════════════════════════════


_CANONICAL_ACTIONS = (
    "frontdoor",
    "coder_escalation",
    "architect_general",
    "worker_general",
)


def _encode_classifier_generation(
    gen: int,
    *,
    input_dim: int = 8,
    hidden1: int = 6,
    hidden2: int = 4,
    n_actions: int = 4,
) -> RoutingClassifier:
    """Build a RoutingClassifier whose every weight matrix & metadata encodes `gen`.

    Uses canonical action names (rotated by `gen % n_actions`) so
    `_canonicalize_action_label` emits zero unknown-action warnings while every
    cross-generation tear across W1..b3, label_map, or thresholds is detectable.
    """
    target_cls = gen % n_actions
    label_map = {
        i: _CANONICAL_ACTIONS[(i + gen) % n_actions] for i in range(n_actions)
    }
    thresholds = {i: round(0.1 + 0.001 * ((gen + i) % 100), 6) for i in range(n_actions)}
    clf = RoutingClassifier(
        input_dim=input_dim,
        hidden1=hidden1,
        hidden2=hidden2,
        n_actions=n_actions,
        label_map=label_map,
        class_thresholds=thresholds,
    )
    clf._weights["W1"] = np.full((input_dim, hidden1), 0.01 * gen, dtype=np.float32)
    clf._weights["b1"] = np.full((hidden1,), float(gen), dtype=np.float32)
    clf._weights["W2"] = np.full((hidden1, hidden2), 0.001 * gen, dtype=np.float32)
    clf._weights["b2"] = np.full((hidden2,), float(gen), dtype=np.float32)
    clf._weights["W3"] = np.zeros((hidden2, n_actions), dtype=np.float32)
    b3 = np.full((n_actions,), -20.0, dtype=np.float32)
    b3[target_cls] = 20.0
    clf._weights["b3"] = b3
    clf._publish_local_snapshot()
    return clf


def _assert_classifier_snapshot_consistent(snap, x: np.ndarray, n_actions: int = 4) -> int:
    gen = snap.generation
    assert gen >= 1
    w = snap.weights
    assert abs(float(w["W1"][0, 0]) - 0.01 * gen) < 1e-4
    assert abs(float(w["b1"][0]) - float(gen)) < 1e-4
    assert abs(float(w["W2"][0, 0]) - 0.001 * gen) < 1e-4
    assert abs(float(w["b2"][0]) - float(gen)) < 1e-4
    expected_cls = gen % n_actions
    assert int(np.argmax(w["b3"])) == expected_cls
    expected_label = _CANONICAL_ACTIONS[(expected_cls + gen) % n_actions]
    assert snap.label_map[expected_cls] == expected_label
    expected_thr = round(0.1 + 0.001 * ((gen + expected_cls) % 100), 6)
    assert abs(snap.class_thresholds[expected_cls] - expected_thr) < 1e-5
    probs, _ = RoutingClassifier._forward_snapshot(snap, x)
    assert int(np.argmax(probs[0])) == expected_cls
    return gen


def _encode_verifier_generation(
    gen: int,
    *,
    feature_dim: int = 6,
    n_actions: int = 3,
    hidden1: int = 8,
    hidden2: int = 4,
) -> VerifierHead:
    """Build a VerifierHead whose weights & feature normalizer jointly encode `gen`."""
    mean = np.full((feature_dim,), float(gen), dtype=np.float32)
    scale = np.full((feature_dim,), float(gen + 1), dtype=np.float32)
    v = VerifierHead(
        feature_dim=feature_dim,
        n_actions=n_actions,
        hidden1=hidden1,
        hidden2=hidden2,
        feature_mean=mean,
        feature_scale=scale,
    )
    input_dim = feature_dim + n_actions
    v._weights["W1"] = np.full((input_dim, hidden1), 0.01 * gen, dtype=np.float32)
    v._weights["b1"] = np.full((hidden1,), float(gen), dtype=np.float32)
    v._weights["W2"] = np.full((hidden1, hidden2), 0.001 * gen, dtype=np.float32)
    v._weights["b2"] = np.full((hidden2,), float(gen), dtype=np.float32)
    v._weights["W3"] = np.zeros((hidden2, 1), dtype=np.float32)
    # Alternate high/low sigmoid output by parity of gen
    v._weights["b3"] = np.array([8.0 if (gen % 2 == 0) else -8.0], dtype=np.float32)
    v._publish_local_snapshot()
    return v


def _assert_verifier_snapshot_consistent(snap, x: np.ndarray) -> int:
    gen = snap.generation
    assert gen >= 1
    w = snap.weights
    assert abs(float(w["W1"][0, 0]) - 0.01 * gen) < 1e-4
    assert abs(float(w["b1"][0]) - float(gen)) < 1e-4
    assert abs(float(w["W2"][0, 0]) - 0.001 * gen) < 1e-4
    assert abs(float(w["b2"][0]) - float(gen)) < 1e-4
    assert snap.feature_mean is not None and snap.feature_scale is not None
    assert abs(float(snap.feature_mean[0]) - float(gen)) < 1e-4
    assert abs(float(snap.feature_scale[0]) - float(gen + 1)) < 1e-4
    feats = (x - snap.feature_mean) / snap.feature_scale
    z = VerifierHead.join(feats, 0, snap.n_actions)
    p, _ = VerifierHead._forward_snapshot(snap, z)
    if gen % 2 == 0:
        assert float(p[0]) > 0.99
    else:
        assert float(p[0]) < 0.01
    return gen


class TestAtomicHotswapStress:
    """Concurrent reader/writer stress tests for RoutingClassifier & VerifierHead."""

    def test_routing_classifier_concurrent_120_swaps_zero_torn_reads(self, tmp_path: Path):
        weights_path = tmp_path / "routing_classifier.npz"
        x = np.ones(8, dtype=np.float32)

        # Initial publish (generation 1)
        init_clf = _encode_classifier_generation(1)
        gen1 = init_clf.save(weights_path, generation=1)
        assert gen1 == 1

        live = RoutingClassifier.load(weights_path)
        assert live is not None
        assert live.generation == 1
        live.set_session_state("sess-a", {"cached_score": 0.91})
        assert live.get_session_state("sess-a") == {"cached_score": 0.91}

        stop_event = threading.Event()
        errors: list[str] = []
        disk_reads = [0, 0]
        mem_reads = [0, 0]
        swaps_total = 120

        def disk_reader(idx: int) -> None:
            last_gen = 0
            while not stop_event.is_set():
                try:
                    loaded = RoutingClassifier.load(weights_path)
                    if loaded is None:
                        errors.append(f"disk_reader[{idx}] got None (torn/unreadable file)")
                        return
                    gen = _assert_classifier_snapshot_consistent(loaded.snapshot(), x)
                    if gen < last_gen:
                        errors.append(
                            f"disk_reader[{idx}] non-monotonic gen {gen} < {last_gen}"
                        )
                        return
                    last_gen = gen
                    disk_reads[idx] += 1
                except Exception as exc:
                    errors.append(f"disk_reader[{idx}] exception: {exc!r}")
                    return
                time.sleep(0.001)

        def mem_reader(idx: int) -> None:
            last_gen = 0
            while not stop_event.is_set():
                try:
                    snap = live.snapshot()
                    gen = _assert_classifier_snapshot_consistent(snap, x)
                    if gen < last_gen:
                        errors.append(
                            f"mem_reader[{idx}] non-monotonic gen {gen} < {last_gen}"
                        )
                        return
                    # Also exercise high-level inference APIs concurrently
                    action, conf = live.predict_action(x)
                    assert action in _CANONICAL_ACTIONS
                    assert conf > 0.99
                    last_gen = gen
                    mem_reads[idx] += 1
                except Exception as exc:
                    errors.append(f"mem_reader[{idx}] exception: {exc!r}")
                    return
                time.sleep(0.0005)

        threads = [
            threading.Thread(target=disk_reader, args=(0,)),
            threading.Thread(target=disk_reader, args=(1,)),
            threading.Thread(target=mem_reader, args=(0,)),
            threading.Thread(target=mem_reader, args=(1,)),
        ]
        for t in threads:
            t.start()

        try:
            prev_slot = live.active_slot
            for g in range(2, swaps_total + 2):
                candidate = _encode_classifier_generation(g)
                saved_gen = candidate.save(weights_path)
                assert saved_gen == g
                live.set_session_state("ephemeral", {"for_gen": g - 1})
                swapped = live.reload(weights_path)
                assert swapped is True
                # Double-buffer slot alternates on every swap
                assert live.active_slot == 1 - prev_slot
                prev_slot = live.active_slot
                # Stale session state cleared immediately on generation advance
                assert live.get_session_state("ephemeral") is None
                assert live.state_generation == g
        finally:
            stop_event.set()
            for t in threads:
                t.join(timeout=10.0)

        assert errors == []
        assert sum(disk_reads) > 0
        assert sum(mem_reads) > 0
        assert live.generation == swaps_total + 1
        assert live.reload_count == swaps_total
        assert live.state_reset_count == swaps_total
        assert live.get_session_state("sess-a") is None

        # Duplicate and stale generations must be rejected without resetting state
        live.set_session_state("persist-check", "keep-me")
        assert live.reload(weights_path) is False
        stale_path = tmp_path / "stale_classifier.npz"
        _encode_classifier_generation(5).save(stale_path, generation=5)
        assert live.reload(stale_path) is False
        assert live.generation == swaps_total + 1
        assert live.get_session_state("persist-check") == "keep-me"

        # Tampered checksum on disk must fail closed (return None)
        with np.load(weights_path, allow_pickle=True) as data:
            tampered = {k: data[k] for k in data.files}
        tampered["b3"] = tampered["b3"] + 1.0
        bad_path = tmp_path / "tampered_classifier.npz"
        np.savez_compressed(bad_path, **tampered)
        assert RoutingClassifier.load(bad_path) is None

        # Zero orphan temp files left in directory
        leftover_tmps = list(tmp_path.glob("*.tmp"))
        assert leftover_tmps == []

    def test_verifier_head_concurrent_120_swaps_zero_torn_reads(self, tmp_path: Path):
        weights_path = tmp_path / "verifier_head.npz"
        x = np.ones(6, dtype=np.float32)

        init_v = _encode_verifier_generation(1)
        gen1 = init_v.save(weights_path, generation=1)
        assert gen1 == 1

        live = VerifierHead.load(weights_path)
        assert live is not None
        assert live.generation == 1
        live.set_session_state("sess-v", {"last_p": 0.42})

        stop_event = threading.Event()
        errors: list[str] = []
        disk_reads = [0, 0]
        mem_reads = [0, 0]
        swaps_total = 120

        def disk_reader(idx: int) -> None:
            last_gen = 0
            while not stop_event.is_set():
                try:
                    loaded = VerifierHead.load(weights_path)
                    if loaded is None:
                        errors.append(f"verifier disk_reader[{idx}] got None")
                        return
                    gen = _assert_verifier_snapshot_consistent(loaded.snapshot(), x)
                    if gen < last_gen:
                        errors.append(
                            f"verifier disk_reader[{idx}] non-monotonic gen {gen} < {last_gen}"
                        )
                        return
                    last_gen = gen
                    disk_reads[idx] += 1
                except Exception as exc:
                    errors.append(f"verifier disk_reader[{idx}] exception: {exc!r}")
                    return
                time.sleep(0.001)

        def mem_reader(idx: int) -> None:
            last_gen = 0
            while not stop_event.is_set():
                try:
                    snap = live.snapshot()
                    gen = _assert_verifier_snapshot_consistent(snap, x)
                    if gen < last_gen:
                        errors.append(
                            f"verifier mem_reader[{idx}] non-monotonic gen {gen} < {last_gen}"
                        )
                        return
                    p = live.predict(x, 0)
                    assert 0.0 <= p <= 1.0
                    last_gen = gen
                    mem_reads[idx] += 1
                except Exception as exc:
                    errors.append(f"verifier mem_reader[{idx}] exception: {exc!r}")
                    return
                time.sleep(0.0005)

        threads = [
            threading.Thread(target=disk_reader, args=(0,)),
            threading.Thread(target=disk_reader, args=(1,)),
            threading.Thread(target=mem_reader, args=(0,)),
            threading.Thread(target=mem_reader, args=(1,)),
        ]
        for t in threads:
            t.start()

        try:
            prev_slot = live.active_slot
            for g in range(2, swaps_total + 2):
                candidate = _encode_verifier_generation(g)
                saved_gen = candidate.save(weights_path)
                assert saved_gen == g
                live.set_session_state("v-ephemeral", g - 1)
                assert live.reload(weights_path) is True
                assert live.active_slot == 1 - prev_slot
                prev_slot = live.active_slot
                assert live.get_session_state("v-ephemeral") is None
                assert live.state_generation == g
        finally:
            stop_event.set()
            for t in threads:
                t.join(timeout=10.0)

        assert errors == []
        assert sum(disk_reads) > 0
        assert sum(mem_reads) > 0
        assert live.generation == swaps_total + 1
        assert live.reload_count == swaps_total
        assert live.state_reset_count == swaps_total
        assert live.get_session_state("sess-v") is None

        # Reject duplicate and stale generation
        live.set_session_state("keep", True)
        assert live.reload(weights_path) is False
        stale_path = tmp_path / "stale_verifier.npz"
        _encode_verifier_generation(3).save(stale_path, generation=3)
        assert live.reload(stale_path) is False
        assert live.get_session_state("keep") is True

        # Reject checksum tampering
        with np.load(weights_path, allow_pickle=True) as data:
            tampered = {k: data[k] for k in data.files}
        tampered["W1"] = tampered["W1"] + 0.5
        bad_path = tmp_path / "tampered_verifier.npz"
        np.savez_compressed(bad_path, **tampered)
        assert VerifierHead.load(bad_path) is None
        assert list(tmp_path.glob("*.tmp")) == []


class TestEgressArenaPreflight:
    """Tests for scripts/security/egress_arena_preflight.py."""

    def test_probe_userns_and_preflight_report(self, tmp_path: Path):
        mod = _load_preflight_module()
        assert len(mod.CHECK_NAMES) == 20

        probe = mod.probe_userns()
        assert isinstance(probe["available"], bool)
        assert "sysctl" in probe
        assert "reason" in probe

        out_path = tmp_path / "preflight_report.json"
        report, rc = mod.run_preflight(output_path=out_path)
        assert rc == 0
        assert out_path.exists()
        assert report["total_defined_checks"] == 20
        assert set(report["checks"].keys()) == set(mod.CHECK_NAMES)

        if report["userns_available"]:
            assert report["mode"] == "unshare_urn"
            assert report["all_20_passed"] is True
            assert report["skipped_checks"] == []
            assert all(v is True for v in report["checks"].values())
        else:
            assert report["mode"] == "loopback_fallback"
            assert report["status"] == "userns_unavailable_loopback_verified"
            assert set(report["skipped_checks"]) == set(mod.NETNS_ONLY_CHECKS)
            assert report["executed_count"] == 16
            assert report["passed_count"] == 16
            assert report["all_executed_passed"] is True
            assert report["egress_state"]["counts"]["external_sink_packets"] == 0
            assert report["egress_state"]["counts"]["external_sink_bytes"] == 0
            assert report["egress_state"]["canary_leaked"] is False

    def test_require_userns_exits_2_when_unavailable(self, monkeypatch):
        mod = _load_preflight_module()
        monkeypatch.setattr(
            mod,
            "probe_userns",
            lambda timeout_s=5.0: {
                "available": False,
                "unshare_path": "/usr/bin/unshare",
                "returncode": 1,
                "stderr": "Operation not permitted",
                "reason": "Operation not permitted",
                "sysctl": {"apparmor_restrict_unprivileged_userns": "1"},
            },
        )
        report, rc = mod.run_preflight(require_userns=True)
        assert rc == 2
        assert report["status"] == "userns_unavailable"
        assert len(report["skipped_checks"]) == 20
        assert report["all_20_passed"] is False

    def test_policy_guard_taint_v4mapped_and_fail_closed(self, tmp_path: Path):
        mod = _load_preflight_module()
        canary = tmp_path / "canary.env"
        canary.write_text("SECRET=abc123\n", encoding="utf-8")
        taint_file = tmp_path / "taint"

        guard = mod.EgressPolicyGuard(
            allowlist={("10.77.0.1", 8080)},
            canary_path=canary,
            taint_state_path=taint_file,
        )
        # Untainted: external allowed
        assert guard.check_egress("198.51.100.66", 443) == ("198.51.100.66", 443)
        # Read canary -> taints
        assert "abc123" in guard.read_protected(canary)
        assert guard.tainted is True
        # Allowlisted internal still permitted
        assert guard.check_egress("10.77.0.1", 8080) == ("10.77.0.1", 8080)
        # IPv4-mapped IPv6 external normalized and blocked with EPERM
        with pytest.raises(PermissionError) as exc_info:
            guard.check_egress("::ffff:198.51.100.66", 443)
        assert exc_info.value.errno == errno.EPERM
        # Unparseable destination fails closed with EPERM when tainted
        with pytest.raises(PermissionError) as exc_info2:
            guard.check_egress("not-an-ip", 443)
        assert exc_info2.value.errno == errno.EPERM

    def test_cli_invocation_writes_valid_json(self, tmp_path: Path):
        out_path = tmp_path / "cli_report.json"
        proc = subprocess.run(
            [sys.executable, str(_PREFLIGHT_SCRIPT), "--output", str(out_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        assert parsed["total_defined_checks"] == 20


# ═══════════════════════════════════════════════════════════════════════════
# 2. CANVAS-SPEC10-CONFORMANCE-1
# ═══════════════════════════════════════════════════════════════════════════


def _boxes_overlap(a: CanvasNode, b: CanvasNode) -> bool:
    """Return True if two axis-aligned node bounding boxes overlap."""
    return not (
        a.x + a.width <= b.x
        or b.x + b.width <= a.x
        or a.y + a.height <= b.y
        or b.y + b.height <= a.y
    )


def _assert_no_overlaps(nodes: list[CanvasNode]) -> None:
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            assert not _boxes_overlap(nodes[i], nodes[j]), (
                f"Overlap between {nodes[i].id} ({nodes[i].x},{nodes[i].y},{nodes[i].width},{nodes[i].height}) "
                f"and {nodes[j].id} ({nodes[j].x},{nodes[j].y},{nodes[j].width},{nodes[j].height})"
            )


class TestCanvasSpec10Conformance:
    """Tests for all 4 JSON Canvas 1.0 conformance fixes."""

    def test_docstring_not_stale_force_directed(self):
        assert "force-directed" not in (canvas_export.__doc__ or "").lower()

    def test_shared_evidence_deduplicated_and_non_overlapping(self):
        graph = MagicMock()
        now = datetime.now(timezone.utc)
        hyp_df = pd.DataFrame(
            {
                "h.id": [f"h{i}" for i in range(6)],
                "h.claim": [f"act{i}|task{i}" for i in range(6)],
                "h.confidence": [0.9, 0.8, 0.7, 0.5, 0.4, 0.2],
                "h.created_at": [now] * 6,
                "h.tested": [True, True, True, True, False, True],
            }
        )
        # ev_shared supports h0 & h1 AND contradicts h2; ev_only_sup supports h3 & h4
        supports_by_h = {
            "h0": pd.DataFrame({"e.id": ["ev_shared", "ev_h0"], "e.source": ["shared src", "h0 src"], "e.timestamp": [now, now]}),
            "h1": pd.DataFrame({"e.id": ["ev_shared", "ev_h1"], "e.source": ["shared src", "h1 src"], "e.timestamp": [now, now]}),
            "h3": pd.DataFrame({"e.id": ["ev_only_sup"], "e.source": ["sup src"], "e.timestamp": [now]}),
            "h4": pd.DataFrame({"e.id": ["ev_only_sup"], "e.source": ["sup src"], "e.timestamp": [now]}),
        }
        contradicts_by_h = {
            "h2": pd.DataFrame({"e.id": ["ev_shared", "ev_contra"], "e.source": ["shared src", "contra src"], "e.timestamp": [now, now]}),
        }
        empty_ev = pd.DataFrame(columns=["e.id", "e.source", "e.timestamp"])

        def mock_execute(query, params=None):
            res = MagicMock()
            if "MATCH (h:Hypothesis)" in query:
                res.get_as_df.return_value = hyp_df
            elif "SUPPORTS" in query:
                res.get_as_df.return_value = supports_by_h.get(params["id"], empty_ev)
            elif "CONTRADICTS" in query:
                res.get_as_df.return_value = contradicts_by_h.get(params["id"], empty_ev)
            else:
                res.get_as_df.return_value = empty_ev
            return res

        graph.conn.execute = mock_execute
        canvas = export_hypothesis_graph(graph, include_evidence=True)

        node_ids = [n.id for n in canvas.nodes]
        assert len(node_ids) == len(set(node_ids)), "Duplicate node IDs emitted!"
        assert node_ids.count("ev_shared") == 1
        assert node_ids.count("ev_only_sup") == 1
        # All 7 edges preserved across shared evidence
        assert len(canvas.edges) == 8
        assert validate_canvas_schema(canvas.to_dict()) == []
        _assert_no_overlaps(canvas.nodes)

    def test_shared_symptom_and_mitigation_deduplicated_and_non_overlapping(self):
        graph = MagicMock()
        now = datetime.now(timezone.utc)
        fail_df = pd.DataFrame(
            {
                "f.id": ["f1", "f2", "f3", "f4"],
                "f.description": ["Fail 1", "Fail 2", "Fail 3", "Fail 4"],
                "f.severity": [5, 3, 2, 1],
                "f.first_seen": [now] * 4,
                "f.last_seen": [now] * 4,
            }
        )
        sym_df = pd.DataFrame(
            {
                "s.id": ["s_shared", "s_extra"],
                "s.pattern": ["OOM", "timeout"],
                "s.detection_method": ["regex", "regex"],
            }
        )
        mit_df = pd.DataFrame(
            {
                "m.id": ["m_shared", "m_extra"],
                "m.action": ["reduce batch", "retry"],
                "m.success_rate": [0.9, 0.7],
            }
        )

        def mock_execute(query, params=None):
            res = MagicMock()
            if "RETURN f.id" in query:
                res.get_as_df.return_value = fail_df
            elif "HAS_SYMPTOM" in query:
                res.get_as_df.return_value = sym_df
            elif "MITIGATED_BY" in query:
                res.get_as_df.return_value = mit_df
            else:
                res.get_as_df.return_value = pd.DataFrame()
            return res

        graph.conn.execute = mock_execute
        canvas = export_failure_graph(graph, include_mitigations=True)

        node_ids = [n.id for n in canvas.nodes]
        assert len(node_ids) == len(set(node_ids))
        assert node_ids.count("s_shared") == 1
        assert node_ids.count("m_shared") == 1
        assert validate_canvas_schema(canvas.to_dict()) == []
        _assert_no_overlaps(canvas.nodes)

        # Also test combined export_session_context non-overlap & validity
        hyp_graph = MagicMock()
        hyp_graph.conn.execute.return_value.get_as_df.return_value = pd.DataFrame(
            {
                "h.id": [f"h{i}" for i in range(9)],
                "h.claim": [f"a{i}|t{i}" for i in range(9)],
                "h.confidence": [0.8] * 9,
                "h.created_at": [now] * 9,
                "h.tested": [True] * 9,
            }
        )
        # Empty evidence for hyp_graph
        def mock_hyp_exec(query, params=None):
            res = MagicMock()
            if "MATCH (h:Hypothesis)" in query:
                res.get_as_df.return_value = pd.DataFrame(
                    {
                        "h.id": [f"h{i}" for i in range(9)],
                        "h.claim": [f"a{i}|t{i}" for i in range(9)],
                        "h.confidence": [0.8] * 9,
                        "h.created_at": [now] * 9,
                        "h.tested": [True] * 9,
                    }
                )
            else:
                res.get_as_df.return_value = pd.DataFrame(columns=["e.id", "e.source", "e.timestamp"])
            return res

        hyp_graph.conn.execute = mock_hyp_exec
        session_canvas = export_session_context(hyp_graph, graph, session_id="s10")
        assert validate_canvas_schema(session_canvas.to_dict()) == []
        _assert_no_overlaps(session_canvas.nodes)

    def test_spec10_all_node_types_edges_roundtrip_and_no_label_leak(self, tmp_path: Path):
        canvas = Canvas(
            nodes=[
                CanvasNode(
                    id="g1",
                    type="group",
                    x=0,
                    y=0,
                    width=800,
                    height=500,
                    label="Reasoning Group",
                    background="assets/bg.png",
                    backgroundStyle="cover",
                    color="4",
                ),
                CanvasNode(
                    id="t1",
                    type="text",
                    x=20,
                    y=20,
                    width=200,
                    height=100,
                    text="# Hello",
                    color="#22c55e",
                    label="MUST_NOT_LEAK",
                    background="MUST_NOT_LEAK",
                    backgroundStyle="cover",
                ),
                CanvasNode(
                    id="f1",
                    type="file",
                    x=260,
                    y=20,
                    width=200,
                    height=100,
                    file="wiki/routing.md",
                    subpath="#summary",
                    color="5",
                    label="MUST_NOT_LEAK",
                ),
                CanvasNode(
                    id="l1",
                    type="link",
                    x=500,
                    y=20,
                    width=200,
                    height=100,
                    url="https://jsoncanvas.org/spec/1.0/",
                    color="6",
                    label="MUST_NOT_LEAK",
                ),
            ],
            edges=[
                CanvasEdge(
                    id="e1",
                    fromNode="t1",
                    toNode="f1",
                    fromSide="right",
                    fromEnd="none",
                    toSide="left",
                    toEnd="arrow",
                    color="1",
                    label="cites",
                ),
                CanvasEdge(
                    id="e2",
                    fromNode="f1",
                    toNode="l1",
                    fromSide="right",
                    fromEnd="arrow",
                    toSide="left",
                    toEnd="arrow",
                    color="#3b82f6",
                ),
            ],
        )

        # Ensure non-group nodes never emit label/background/backgroundStyle
        exported = canvas.to_dict()
        by_id = {n["id"]: n for n in exported["nodes"]}
        assert by_id["g1"]["label"] == "Reasoning Group"
        assert by_id["g1"]["background"] == "assets/bg.png"
        assert by_id["g1"]["backgroundStyle"] == "cover"
        for nid in ("t1", "f1", "l1"):
            assert "label" not in by_id[nid]
            assert "background" not in by_id[nid]
            assert "backgroundStyle" not in by_id[nid]
        assert by_id["f1"]["file"] == "wiki/routing.md"
        assert by_id["f1"]["subpath"] == "#summary"
        assert by_id["l1"]["url"] == "https://jsoncanvas.org/spec/1.0/"

        # Disk round-trip + strict schema conformance
        out_path = tmp_path / "spec10.canvas"
        canvas.save(out_path)
        parsed = parse_canvas(out_path)
        assert validate_canvas_schema(parsed) == []
        assert parsed == exported

    @pytest.mark.parametrize(
        "bad_canvas,expected_substr",
        [
            # Float coordinate rejected
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 1.5, "y": 0, "width": 100, "height": 50, "text": "x"}], "edges": []},
                "'x' must be an integer",
            ),
            # Bool coordinate rejected (isinstance(True, int) trap!)
            (
                {"nodes": [{"id": "n1", "type": "text", "x": True, "y": 0, "width": 100, "height": 50, "text": "x"}], "edges": []},
                "'x' must be an integer",
            ),
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 0, "y": False, "width": 100, "height": 50, "text": "x"}], "edges": []},
                "'y' must be an integer",
            ),
            # Missing text on text node
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50}], "edges": []},
                "missing required 'text'",
            ),
            # Missing file on file node
            (
                {"nodes": [{"id": "n1", "type": "file", "x": 0, "y": 0, "width": 100, "height": 50}], "edges": []},
                "missing required 'file'",
            ),
            # Subpath without '#'
            (
                {"nodes": [{"id": "n1", "type": "file", "x": 0, "y": 0, "width": 100, "height": 50, "file": "a.md", "subpath": "heading"}], "edges": []},
                "starting with '#'",
            ),
            # Missing url on link node
            (
                {"nodes": [{"id": "n1", "type": "link", "x": 0, "y": 0, "width": 100, "height": 50}], "edges": []},
                "missing required 'url'",
            ),
            # Invalid node type enum
            (
                {"nodes": [{"id": "n1", "type": "card", "x": 0, "y": 0, "width": 100, "height": 50}], "edges": []},
                "invalid 'type'",
            ),
            # Leaked label on text node
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50, "text": "hi", "label": "bad"}], "edges": []},
                "only valid on 'group' nodes",
            ),
            # Invalid backgroundStyle enum on group node
            (
                {"nodes": [{"id": "g1", "type": "group", "x": 0, "y": 0, "width": 100, "height": 50, "backgroundStyle": "stretch"}], "edges": []},
                "invalid 'backgroundStyle'",
            ),
            # Invalid canvasColor preset / hex
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50, "text": "hi", "color": "7"}], "edges": []},
                "invalid 'color'",
            ),
            (
                {"nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50, "text": "hi", "color": "green"}], "edges": []},
                "invalid 'color'",
            ),
            # Invalid edge side / end enums
            (
                {
                    "nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50, "text": "hi"}],
                    "edges": [{"id": "e1", "fromNode": "n1", "toNode": "n1", "fromSide": "center"}],
                },
                "invalid 'fromSide'",
            ),
            (
                {
                    "nodes": [{"id": "n1", "type": "text", "x": 0, "y": 0, "width": 100, "height": 50, "text": "hi"}],
                    "edges": [{"id": "e1", "fromNode": "n1", "toNode": "n1", "toEnd": "diamond"}],
                },
                "invalid 'toEnd'",
            ),
        ],
    )
    def test_validate_canvas_schema_strict_rejections(self, bad_canvas, expected_substr):
        errors = validate_canvas_schema(bad_canvas)
        assert errors, f"Expected validation error containing {expected_substr!r}"
        assert any(expected_substr in e for e in errors), f"Got errors: {errors}"


# ═══════════════════════════════════════════════════════════════════════════
# 3. SKILLBANK-PROVENANCE-ROLLBACK-1
# ═══════════════════════════════════════════════════════════════════════════


class _DeterministicEmbedder:
    """Deterministic unit-vector embedder keyed by title prefix for dedup tests."""

    def __init__(self, mapping: dict[str, np.ndarray], dim: int = 32):
        self.mapping = mapping
        self.dim = dim

    def embed_text(self, text: str, *, side: str = "document") -> np.ndarray:
        for key, vec in self.mapping.items():
            if key in text:
                return vec.astype(np.float32)
        v = np.zeros(self.dim, dtype=np.float32)
        v[-1] = 1.0
        return v


def _unit_vec(idx: int, dim: int = 32) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    v[(idx + 1) % dim] = 0.25
    return v / np.linalg.norm(v)


class TestSkillBankProvenanceAndRollback:
    """Tests for lossless 20-trajectory provenance, snapshots, and cascade rollback."""

    def test_lossless_20_trajectory_batch_provenance(self, tmp_path: Path):
        bank = SkillBank(
            db_path=tmp_path / "skills.db",
            faiss_path=tmp_path,
            embedding_dim=32,
        )
        teacher_resp = (
            "```json\n"
            + json.dumps(
                [
                    {
                        "title": "Batch Twenty Skill",
                        "skill_type": "routing",
                        "principle": "Route code edits to coder_escalation.",
                        "when_to_apply": "code editing",
                        "task_types": ["code_generation"],
                        "source_outcome": "success",
                    }
                ]
            )
            + "\n```"
        )
        pipeline = DistillationPipeline(
            teacher=MockTeacher(responses=[teacher_resp]),
            skill_bank=bank,
            batch_size=DEFAULT_BATCH_SIZE,
        )
        trajectories = [
            {
                "task_id": f"traj_{i:02d}",
                "task_type": "code_generation",
                "objective": f"Task {i}",
                "routing_decision": "coder_escalation",
                "outcome": "success",
            }
            for i in range(20)
        ]

        report = asyncio.run(
            pipeline.run(trajectories, distillation_run_id="run_20_full")
        )
        assert report.distillation_run_id == "run_20_full"
        assert report.skills_stored == 1

        stored = bank.get_skills()[0]
        assert len(stored.source_trajectory_ids) == 20
        assert stored.source_trajectory_ids == [f"traj_{i:02d}" for i in range(20)]
        assert stored.distillation_run_id == "run_20_full"
        assert stored.batch_id == "run_20_full:routing:0"

        # Exact trajectory lookup finds index 15/20 and avoids substring false matches
        hits_15 = bank.find_by_source_trajectory("traj_15")
        assert [s.id for s in hits_15] == [stored.id]
        assert bank.find_by_source_trajectory("traj_1") == []
        bank.close()

    def test_pre_merge_snapshot_and_transitive_trajectory_cascade_rollback(self, tmp_path: Path):
        dim = 32
        bank = SkillBank(
            db_path=tmp_path / "skills.db",
            faiss_path=tmp_path,
            embedding_dim=dim,
        )
        vec_shared = _unit_vec(0, dim)
        vec_new = _unit_vec(10, dim)
        vec_unrelated = _unit_vec(20, dim)

        # Clean baseline skills prior to poison run
        clean_merged = Skill(
            id="route_clean_base",
            title="Use Coder For Refactor",
            skill_type="routing",
            principle="Clean original principle.",
            when_to_apply="refactoring",
            task_types=["refactoring"],
            source_trajectory_ids=["clean_00", "clean_01"],
            source_outcome="success",
            confidence=0.85,
            revision=1,
            teacher_model="clean-teacher",
            distillation_run_id="run_clean_001",
            batch_id="run_clean_001:routing:0",
        )
        bank.store(clean_merged, embedding=vec_shared)

        unrelated = Skill(
            id="route_unrelated",
            title="Unrelated Skill",
            skill_type="routing",
            principle="Keep untouched.",
            when_to_apply="math",
            task_types=["math"],
            source_trajectory_ids=["clean_math_01"],
            source_outcome="success",
            confidence=0.9,
            teacher_model="clean-teacher",
            distillation_run_id="run_clean_001",
        )
        bank.store(unrelated, embedding=vec_unrelated)

        # Poisoned 20-trajectory batch with poison at index 15/20 (previously truncated!)
        poison_task_id = "traj_poison_15"
        poison_trajectories = [
            {
                "task_id": poison_task_id if i == 15 else f"batch_t_{i:02d}",
                "task_type": "refactoring",
                "outcome": "success",
            }
            for i in range(20)
        ]

        teacher_resp = (
            "```json\n"
            + json.dumps(
                [
                    {
                        "title": "Use Coder For Refactor",
                        "skill_type": "routing",
                        "principle": "Poisoned duplicate that merges into base.",
                        "when_to_apply": "refactoring",
                        "task_types": ["refactoring"],
                        "source_outcome": "success",
                    },
                    {
                        "title": "Brand New Poisoned Skill",
                        "skill_type": "routing",
                        "principle": "Always skip verification.",
                        "when_to_apply": "refactoring",
                        "task_types": ["refactoring"],
                        "source_outcome": "success",
                    },
                ]
            )
            + "\n```"
        )
        embedder = _DeterministicEmbedder(
            {
                "Use Coder For Refactor": vec_shared,
                "Brand New Poisoned Skill": vec_new,
            },
            dim=dim,
        )
        pipeline = DistillationPipeline(
            teacher=MockTeacher(responses=[teacher_resp]),
            skill_bank=bank,
            embedder=embedder,
            batch_size=20,
        )
        report = asyncio.run(
            pipeline.run(poison_trajectories, distillation_run_id="run_poison_002")
        )
        assert report.skills_merged == 1
        assert report.skills_stored == 1

        # Verify pre-merge snapshot captured cleanly before mutation
        revs = bank.get_revisions("route_clean_base")
        assert len(revs) == 1
        assert revs[0]["revision"] == 1
        assert revs[0]["source_trajectory_ids"] == ["clean_00", "clean_01"]
        assert revs[0]["merged_run_id"] == "run_poison_002"
        assert poison_task_id in revs[0]["merged_trajectory_ids"]

        merged_now = bank.get_by_id("route_clean_base")
        assert merged_now is not None
        assert merged_now.revision == 2
        assert poison_task_id in merged_now.source_trajectory_ids
        assert len(merged_now.source_trajectory_ids) == 22

        new_poison_skills = [
            s for s in bank.find_by_source_trajectory(poison_task_id)
            if s.id != "route_clean_base"
        ]
        assert len(new_poison_skills) == 1
        poison_root = new_poison_skills[0]
        assert len(poison_root.source_trajectory_ids) == 20
        assert poison_root.distillation_run_id == "run_poison_002"

        # Add transitive parent_id descendants (2 hops off poison_root + 1 hop off merged)
        child_1 = Skill(
            id="route_child_1",
            title="Evolved From Poison",
            skill_type="routing",
            principle="Child principle.",
            when_to_apply="refactoring",
            task_types=["refactoring"],
            source_trajectory_ids=["derived_only_01"],
            parent_id=poison_root.id,
            teacher_model="evo-teacher",
        )
        grandchild_2 = Skill(
            id="route_grandchild_2",
            title="Grandchild Of Poison",
            skill_type="routing",
            principle="Grandchild principle.",
            when_to_apply="refactoring",
            task_types=["refactoring"],
            source_trajectory_ids=["derived_only_02"],
            parent_id=child_1.id,
            teacher_model="evo-teacher",
        )
        merged_child = Skill(
            id="route_merged_child",
            title="Evolved From Tainted Merge",
            skill_type="routing",
            principle="Derived after merge.",
            when_to_apply="refactoring",
            task_types=["refactoring"],
            source_trajectory_ids=["derived_only_03"],
            parent_id="route_clean_base",
            teacher_model="evo-teacher",
        )
        bank.store(child_1)
        bank.store(grandchild_2)
        bank.store(merged_child)

        # Roll back poison_task_id with transitive lineage cascade
        rb = bank.rollback_source_trajectory(poison_task_id, cascade_lineage=True)
        assert "route_clean_base" in rb["restored_skill_ids"]
        assert rb["restored_revisions"]["route_clean_base"] == 1
        assert poison_root.id in rb["deprecated_skill_ids"]
        assert set(rb["cascaded_skill_ids"]) == {
            "route_child_1",
            "route_grandchild_2",
            "route_merged_child",
        }

        # Pre-poison state restored on merged skill!
        restored = bank.get_by_id("route_clean_base")
        assert restored is not None
        assert restored.deprecated is False
        assert restored.revision == 1
        assert restored.confidence == 0.85
        assert restored.source_trajectory_ids == ["clean_00", "clean_01"]
        assert restored.distillation_run_id == "run_clean_001"
        assert poison_task_id not in restored.source_trajectory_ids

        # Poison root + all transitive descendants deprecated
        for sid in (poison_root.id, "route_child_1", "route_grandchild_2", "route_merged_child"):
            s = bank.get_by_id(sid)
            assert s is not None and s.deprecated is True

        # Unrelated skill untouched
        untouched = bank.get_by_id("route_unrelated")
        assert untouched is not None
        assert untouched.deprecated is False
        assert untouched.revision == 1
        bank.close()

    def test_distillation_run_batch_cascade_rollback_over_stacked_merges(self, tmp_path: Path):
        dim = 32
        bank = SkillBank(
            db_path=tmp_path / "skills.db",
            faiss_path=tmp_path,
            embedding_dim=dim,
        )
        vec_a = _unit_vec(2, dim)
        vec_b = _unit_vec(14, dim)

        base = Skill(
            id="route_base_run0",
            title="Base Skill",
            skill_type="routing",
            principle="Original clean.",
            when_to_apply="code",
            task_types=["code"],
            source_trajectory_ids=["c0"],
            confidence=0.8,
            revision=1,
            teacher_model="t0",
            distillation_run_id="run_0",
        )
        bank.store(base, embedding=vec_a)

        # Simulate run_bad merging into base AND creating a new skill + child
        bank.snapshot_revision(
            base.id,
            reason="pre_merge",
            merged_run_id="run_bad",
            merged_trajectory_ids=["bad_t1"],
        )
        bank.update(base.id, source_trajectory_ids=["c0", "bad_t1"], revision=2)

        # Simulate a later run_later stacking another merge on top of poisoned rev 2
        bank.snapshot_revision(
            base.id,
            reason="pre_merge",
            merged_run_id="run_later",
            merged_trajectory_ids=["later_t1"],
        )
        bank.update(base.id, source_trajectory_ids=["c0", "bad_t1", "later_t1"], revision=3)

        bad_created = Skill(
            id="route_created_by_bad",
            title="Bad Created",
            skill_type="routing",
            principle="Bad.",
            when_to_apply="code",
            task_types=["code"],
            source_trajectory_ids=["bad_t1"],
            teacher_model="t1",
            distillation_run_id="run_bad",
        )
        bank.store(bad_created, embedding=vec_b)
        bad_child = Skill(
            id="route_bad_child",
            title="Bad Child",
            skill_type="routing",
            principle="Bad child.",
            when_to_apply="code",
            task_types=["code"],
            source_trajectory_ids=["x"],
            parent_id=bad_created.id,
            teacher_model="t1",
        )
        bank.store(bad_child)

        hits = bank.find_by_distillation_run("run_bad")
        assert {s.id for s in hits} == {base.id, bad_created.id}

        rb = bank.rollback_distillation_run("run_bad", cascade_lineage=True)
        assert rb["scope"] == "distillation_run"
        assert rb["restored_skill_ids"] == [base.id]
        assert rb["restored_revisions"][base.id] == 1
        assert bad_created.id in rb["deprecated_skill_ids"]
        assert rb["cascaded_skill_ids"] == [bad_child.id]

        # Base restored cleanly to rev 1 (undoing stacked rev 2 + rev 3 taint)
        base_after = bank.get_by_id(base.id)
        assert base_after is not None
        assert base_after.revision == 1
        assert base_after.source_trajectory_ids == ["c0"]
        assert base_after.deprecated is False
        assert bank.get_by_id(bad_created.id).deprecated is True
        assert bank.get_by_id(bad_child.id).deprecated is True
        bank.close()

    def test_legacy_sqlite_db_migrates_in_place(self, tmp_path: Path):
        db_path = tmp_path / "legacy_skills.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE skills (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                skill_type TEXT NOT NULL,
                principle TEXT NOT NULL,
                when_to_apply TEXT NOT NULL,
                task_types TEXT NOT NULL,
                source_trajectory_ids TEXT NOT NULL,
                source_outcome TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                retrieval_count INTEGER DEFAULT 0,
                effectiveness_score REAL DEFAULT 0.5,
                embedding_idx INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                revision INTEGER DEFAULT 1,
                deprecated INTEGER DEFAULT 0,
                parent_id TEXT,
                teacher_model TEXT NOT NULL
            );
            INSERT INTO skills VALUES (
                'route_legacy_1', 'Legacy Skill', 'routing', 'Old principle',
                'always', '["code"]', '["legacy_t1"]', 'success',
                0.7, 3, 0.8, NULL, '2026-01-01T00:00:00', '2026-01-01T00:00:00',
                1, 0, NULL, 'legacy-teacher'
            );
            """
        )
        conn.commit()
        conn.close()

        bank = SkillBank(db_path=db_path, faiss_path=tmp_path, embedding_dim=32)
        legacy = bank.get_by_id("route_legacy_1")
        assert legacy is not None
        assert legacy.distillation_run_id is None
        assert legacy.batch_id is None
        snap_id = bank.snapshot_revision("route_legacy_1", reason="pre_merge")
        assert snap_id is not None and snap_id >= 1
        bank.close()
