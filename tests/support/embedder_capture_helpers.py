"""Shared embedder-placement capture fixtures (offline snapshots, records, capture windows)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from scripts.server import embedder_placement_capture as cap
from scripts.server import embedder_placement_gate as gate

GATE = Path(gate.__file__).resolve()
T0 = datetime(2026, 9, 27, 10, 0, tzinfo=UTC)
FD = [8070, 8080]


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _proc(port: int, cpus: str = "0-3") -> dict:
    argv = ["/mnt/raid0/llm/kernels/production/cpu/bin/llama-server", "--port", str(port)]
    return {"pid": 1000 + port, "argv": argv, "argv_sha256": cap.content_hash(argv),
            "cpus_allowed_list": cpus, "exe": argv[0], "exe_sha256": "a" * 64,
            "ld_library_path": "/mnt/raid0/llm/kernels/production/cpu/lib",
            "ggml_libs": ["/mnt/raid0/llm/kernels/production/cpu/lib/libggml.so"]}


def _snapshots(*, drift: bool = False, missing: int | None = None, topo: str = "4893e37e00000000"):
    calls = {"n": 0}

    def snap(process_ports, props_ports):
        calls["n"] += 1
        procs = {str(p): (None if p == missing else _proc(p)) for p in process_ports}
        if drift and calls["n"] == 2:
            procs[str(gate.POOL_PORTS[0])] = _proc(gate.POOL_PORTS[0], cpus="0-95")
        return {"processes": procs,
                "frontdoor_props": {str(p): {"build_info": "b10303-ffc1bac82", "model_path": "/m.gguf"}
                                    for p in props_ports},
                "topology_hash": topo}
    return snap


def _record(label: str = "post-cap", load_mode: str = "scheduler", start: datetime = T0) -> dict:
    g1 = {}
    for port in FD:
        q = [50.0, 50.5, 49.8, 50.2]
        s = [47.0, 47.5, 46.9]
        ratios = [si / ((qa + qb) / 2) for si, qa, qb in zip(s, q, q[1:])]
        g1[str(port)] = {"unit": "decode tok/s (timings.predicted_per_second)",
                         "q_samples": q, "s_samples": s, "s_over_q_all": ratios,
                         "s_over_q_median": sorted(ratios)[1],
                         "aa_noise_floor_rel_median": cap.aa_floor(q)}
        if load_mode == "scheduler":
            g1[str(port)]["s_embedding_load"] = [
                {"texts_per_s": v, "counters_delta": {"granted": 10}, "deferred": 0}
                for v in (30.0, 31.0, 29.0)]
    return {
        "schema": cap.RECORD_SCHEMA, "label": label, "load_mode": load_mode,
        "started_at": _iso(start),
        "params": {"fd_ports": FD, "pool_ports": gate.POOL_PORTS, "per_port_in_flight": 4,
                   "load_warmup_s": 3.0, "pairs": 3, "n_predict": 256, "g2_window_s": 60.0,
                   "sched_admission_wait_s": 30.0, "fd_prompt_sha256": "b" * 64,
                   "emb_text_sha256": "c" * 64},
        "scheduler_policy": {"neighbour_cap": {"max_in_flight": 1}},
        "g2_pool_scaling": {"one_port": {"texts": 551, "seconds": 60.0, "texts_per_s": 551 / 60},
                            "whole_pool": {"texts": 2734, "seconds": 60.0, "texts_per_s": 2734 / 60},
                            "scaling_ratio": 2734 / 551},
        "g1_frontdoor_decode": g1,
        "finished_at": _iso(start + timedelta(minutes=20)),
    }


def _window(snap=None, ports=None):
    w = cap.CaptureWindow(ports or gate.POOL_PORTS + FD, FD, snapshot_fn=snap or _snapshots())
    w.begin()
    w.mark("g2", _iso(T0), _iso(T0 + timedelta(minutes=2)))
    w.mark("g1", _iso(T0 + timedelta(minutes=2)), _iso(T0 + timedelta(minutes=20)))
    w.finish()
    return w
