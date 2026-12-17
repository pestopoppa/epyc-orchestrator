import json
import os
import time
from datetime import datetime, timezone

import yaml

from src.runtime import live_lineup as ll


def test_canonical_and_quant():
    p = "/m/exl3-gguf/Qwen3.8-Flash-Next-EXL3-3.05bpw/model-00001-of-00002.gguf"
    assert ll.canonical_model_id(p) == "Qwen3.8-Flash-Next-EXL3-3.05bpw"
    assert ll.canonical_model_id("/m/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf") == "Qwen4-35B-A3B-Q4_K_M"
    assert ll.extract_quant(p, ll.canonical_model_id(p)) == "EXL3-3.05bpw"
    assert ll.extract_quant("/m/x-Q4_K_M.gguf") == "Q4_K_M"
    assert ll.extract_quant("/m/emb-BF16.gguf") == "BF16"
    assert ll.extract_quant("/m/plain.gguf") is None


def _repo(tmp_path):
    o = tmp_path / "orchestration"
    o.mkdir()
    (o / "launch_manifest.yaml").write_text(yaml.safe_dump({
        "port_map": {"frontdoor": 8070, "worker": 8070, "embedder": 8090},
        "models": {"embedding_model_path": "/m/emb-BF16.gguf"},
        "embedding": {"pool_ports": [8090], "extra_recipes": {}},
    }))
    (o / "model_registry.yaml").write_text(yaml.safe_dump({"roles": {
        "frontdoor": {"model": {"path": "/m/Expected-Q4_K_M.gguf"}},
        "worker": {"model": {"path": "/m/Expected-Q4_K_M.gguf"}},
    }}))
    return tmp_path


def test_drift_and_build(tmp_path):
    repo = _repo(tmp_path)
    prog = repo / "logs" / "progress"
    prog.mkdir(parents=True)
    now = time.time()
    ts = datetime.fromtimestamp(now - 10, timezone.utc).isoformat()
    with open(prog / "a.jsonl", "w") as f:
        for _ in range(3):
            f.write(json.dumps({"event_type": "task_completed", "timestamp": ts, "data": {
                "producer_role": "frontdoor", "tokens_generated": 100, "generation_ms": 2000}}) + "\n")
        f.write("garbage\n")
    tps = ll.rolling_median_tps_by_role(prog, now_ts=now)
    assert tps["frontdoor"]["median_tps"] == 50.0 and tps["frontdoor"]["samples"] == 3
    props = {8070: {"model_path": "/m/Other-Q8_0.gguf", "total_slots": 2},
             8090: {"model_path": "/m/emb-BF16.gguf"}}
    d = ll.build_live_lineup(repo, probe_fn=lambda p: props.get(p), proc_fn=lambda: {}, now_ts=now)
    assert d["schema"] == ll.SCHEMA_VERSION and d["status"] == "drift"
    assert d["drift_count"] == 1
    assert d["drift"][0]["message"] == "DRIFT: :8070 (frontdoor, +1) live=Other-Q8_0 != registry=Expected-Q4_K_M"
    assert d["roles"]["frontdoor"]["live_decode_tps"] == 50.0
    assert d["roles"]["frontdoor"]["live_decode_inherited"] is False
    assert d["roles"]["worker"]["live_decode_tps"] == 50.0
    assert d["roles"]["worker"]["live_decode_inherited"] is True
    assert d["ports"]["8070"]["quant"] == "Q8_0"


def test_write_interval_and_load_cache(tmp_path):
    repo = _repo(tmp_path)
    kw = dict(probe_fn=lambda p: None, proc_fn=lambda: {})
    out, d1 = ll.write_live_lineup(repo, **kw)
    mt = out.stat().st_mtime_ns
    _, d2 = ll.write_live_lineup(repo, min_refresh_interval_s=60, **kw)
    assert out.stat().st_mtime_ns == mt and d2["generated_ts"] == d1["generated_ts"]
    assert ll.load_live_lineup(out)["schema"] == ll.SCHEMA_VERSION
    assert ll.load_live_lineup(out) is ll.load_live_lineup(out)
    old = tmp_path / "old.json"
    stale = dict(ll.load_live_lineup(out), generated_ts=time.time() - 3600)
    old.write_text(json.dumps(stale))
    assert ll.load_live_lineup(old, max_age_s=60.0) is None
    assert ll.load_live_lineup(old) is not None
    time.sleep(0.01)
    assert ll.load_live_lineup(out, max_age_s=0.001) is None
    assert ll.load_live_lineup(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "x"}))
    assert ll.load_live_lineup(bad) is None


def test_symlinks(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    target = tmp_path / "real.log"
    target.write_text("live")
    reg = logs / "llama-server-8070.log"
    reg.write_text("old")
    link = ll.sync_canonical_log_symlink(logs, 8070, target)
    assert link.is_symlink() and link.resolve() == target.resolve()
    assert (logs / "archive").iterdir() and any((logs / "archive").iterdir())
    assert ll.sync_canonical_log_symlink(logs, 8070, target) == link
    self_t = logs / "llama-server-8071.log"
    self_t.write_text("x")
    assert ll.sync_canonical_log_symlink(logs, 8071, self_t) == self_t and not self_t.is_symlink()
    assert ll.sync_canonical_log_symlink(logs, 9, tmp_path / "nope") == logs / "llama-server-9.log"
    res = ll.sync_all_live_log_symlinks([logs], procs={8072: {"log_path": str(target)}})
    assert len(res) == 1


def test_publish_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SKIP_LIVE_LINEUP_PROBE", "1")
    assert ll.publish_live_lineup_and_log_drift(tmp_path) is None
    monkeypatch.delenv("ORCHESTRATOR_SKIP_LIVE_LINEUP_PROBE")
    monkeypatch.setattr(ll, "discover_live_llama_processes", lambda: {})
    monkeypatch.setattr(ll, "probe_port_props", lambda p, timeout_s=0.75: None)
    _repo(tmp_path)
    assert ll.publish_live_lineup_and_log_drift(tmp_path)["status"] == "ok"
    assert os.path.exists(tmp_path / ll.DEFAULT_LINEUP_RELPATH)


def _jl(d, mtime):
    d.mkdir(parents=True, exist_ok=True)
    f = d / "x.jsonl"
    f.write_text("{}\n")
    os.utime(f, (mtime, mtime))


def test_resolve_progress_env_and_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    rt = tmp_path / "rt"
    monkeypatch.setenv("AUTOPILOT_RUNTIME_DIR", str(rt))
    _jl(repo / "logs" / "progress", 1000)
    _jl(rt / "logs" / "progress", 2000)
    assert ll._resolve_progress_dir(repo) == rt / "logs" / "progress"
    _jl(repo / "logs" / "progress", 3000)
    assert ll._resolve_progress_dir(repo) == repo / "logs" / "progress"


def test_resolve_progress_live(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPILOT_RUNTIME_DIR", raising=False)
    repo = tmp_path / "repo"
    live = tmp_path / "live" / "logs" / "progress"
    _jl(repo / "logs" / "progress", 1000)
    _jl(live, 2000)
    assert ll._resolve_progress_dir(repo, discover_live=True, orch_dir_fn=lambda: live) == live
    assert ll._resolve_progress_dir(repo, orch_dir_fn=lambda: live) == repo / "logs" / "progress"


def test_build_progress_dir_payload_explicit_and_hermetic(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    rt = tmp_path / "rt"
    monkeypatch.setenv("AUTOPILOT_RUNTIME_DIR", str(rt))
    _jl(rt / "logs" / "progress", 2000)

    def boom(*a, **k):
        raise AssertionError("live discovery invoked")

    monkeypatch.setattr(ll, "_discover_live_orchestrator_progress_dir", boom)
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    d = ll.build_live_lineup(repo, progress_dir=explicit, probe_fn=lambda p: None, proc_fn=lambda: {})
    assert d["progress_dir"] == str(explicit)
    d = ll.build_live_lineup(repo, probe_fn=lambda p: None, proc_fn=lambda: {})
    assert d["progress_dir"] == str(rt / "logs" / "progress")
