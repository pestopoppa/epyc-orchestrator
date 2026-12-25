import numpy as np

from src.repl_environment.tracebench_moraine_graph import (
    DirectedGraphHypervectorIndex, TraceBenchEpisode, TraceRequest, audit_omega_contamination,
    benchmark_hypervector_vs_csr, normalize_cross_harness_trace, replay_tracebench_closed_loop)


def _eps(n=6):
    sys = ("sys", 4000)
    out = []
    for e in range(n):
        reqs = [TraceRequest("r0", None, (sys,), 200, 5, arrival_ms=e * 50.0)]
        for i in range(1, 4):
            reqs.append(TraceRequest(f"r{i}", "r0", (sys, ("fork", 1000)), 100, 5, think_ms=10))
        out.append(TraceBenchEpisode(f"e{e}", reqs, slo_ttft_ms=400.0))
    return out


def test_prefix_sharing_boosts_goodput_and_is_deterministic():
    kw = dict(prefill_ms_per_token=0.1, decode_ms_per_token=1.0, jitter_ms=20, seed=3)
    a = replay_tracebench_closed_loop(_eps(), prefix_cache=True, **kw)
    b = replay_tracebench_closed_loop(_eps(), prefix_cache=False, **kw)
    assert a == replay_tracebench_closed_loop(_eps(), prefix_cache=True, **kw)
    assert a["prefix_hit_rate"] > 0.5 and b["prefix_hit_rate"] == 0
    assert a["slo_met_rate"] > b["slo_met_rate"]
    assert a["goodput_qph"] > b["goodput_qph"] and a["p95_ttft_ms"] < b["p95_ttft_ms"]


def test_moraine_nested_worker_and_shared_edges():
    g1 = normalize_cross_harness_trace(
        [{"id": "a", "outcome_id": "ws1", "ts": 1, "refs": ["PR#7"]},
         {"id": "b", "parentUuid": "a", "ts": 2, "refs": ["issue#3"]}], harness="claude")
    assert g1.spans["claude:b"]["workstream_id"] == "ws1"
    assert ("claude:a", "parent_of", "claude:b") in g1.edges
    g2 = normalize_cross_harness_trace(
        [{"span_id": "x", "workstream_id": "ws2", "event_ts": 3, "refs": ["PR#7"]}], harness="codex")
    for s in g2.spans.values():
        g1.add_span(s)
    assert g1.shared_refs() == {"PR#7": ["ws1", "ws2"]}
    try:
        normalize_cross_harness_trace([{"id": "z"}], harness="h")
        raise AssertionError
    except ValueError:
        pass


def test_omega_contamination():
    ok = [{"trajectory_id": "t1", "split": "train", "event_ts": 5, "source": "s"}]
    assert audit_omega_contamination(ok, cutoff_ts=10)["ok"]
    bad = ok + [{"trajectory_id": "t1", "split": "test", "event_ts": 50, "source": ""}]
    r = audit_omega_contamination(bad, cutoff_ts=10)
    assert not r["ok"] and r["temporal_leaks"] == ["t1"] and r["cross_split_duplicates"] == ["t1"]
    assert r["unattributed"] == ["t1"]
    assert not audit_omega_contamination([], cutoff_ts=1)["ok"]


def test_hypervector_vs_csr():
    m = benchmark_hypervector_vs_csr()
    print(m)
    assert m["dim"] == 4096 and m["spearman_mean"] > 0.3 and m["topk_overlap_mean"] > 0.3
    assert m["hv_query_s"] > 0 and m["csr_query_s"] > 0
    e = np.array([[0, 1], [1, 2]])
    assert DirectedGraphHypervectorIndex(3, e).graph_vector.shape == (4096,)
