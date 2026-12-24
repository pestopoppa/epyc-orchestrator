"""HSF-1 launch-phase receipt tests (no live servers)."""

import json
import threading
from types import SimpleNamespace

from scripts.server import launch_phase_receipt as r
from scripts.server import orchestrator_stack as stack

GPU_CMD = ["/bin/llama-server", "-m", "/m.gguf", "-ngl", "99", "-ctk", "q8_0", "--port", "8080"]


def _rec(path, **kw):
    base = dict(role="x", model_path="/nonexistent.gguf", port=1, argv=GPU_CMD, pid=5,
                t_spawn_monotonic=10.0, t_ready_monotonic=22.5, ready_ok=True,
                env={"HIP_VISIBLE_DEVICES": "1"})
    base.update(kw)
    return r.build_receipt(**base)


def test_schema_and_swap_cost(tmp_path):
    rec = _rec(tmp_path)
    assert rec["schema_version"] == "epyc.orchestrator.gpu_launch_receipt.v1"
    assert rec["swap_cost_c_s"] == 12.5
    assert rec["gpu_device"] == "1" and rec["binary_path"] == "/bin/llama-server"
    assert rec["failure_reason"] is None and rec["extra_flags"]["-ctk"] == "q8_0"
    assert rec["model_size_bytes"] is None


def test_failure_receipt():
    rec = _rec(None, ready_ok=False, failure_reason="health_timeout")
    assert rec["ready_ok"] is False and rec["failure_reason"] == "health_timeout"


def test_atomic_append_concurrent(tmp_path):
    p = tmp_path / "sub" / "r.jsonl"
    ts = [threading.Thread(target=r.write_receipt, args=(_rec(None, pid=i), p)) for i in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lines = p.read_text().splitlines()
    assert sorted(json.loads(x)["pid"] for x in lines) == list(range(20))


def test_write_error_nonfatal(tmp_path, monkeypatch):
    blocker = tmp_path / "f"
    blocker.write_text("x")
    monkeypatch.setenv(r.ENV_PATH, str(blocker / "r.jsonl"))
    assert r.record_gpu_launch(role="x", model_path="/m", port=1, argv=GPU_CMD, pid=1,
                               t_spawn_monotonic=0.0, ready_ok=True) is False


def test_env_path_override(tmp_path, monkeypatch):
    p = tmp_path / "o.jsonl"
    monkeypatch.setenv(r.ENV_PATH, str(p))
    assert r.record_gpu_launch(role="x", model_path="/m", port=1, argv=GPU_CMD, pid=1,
                               t_spawn_monotonic=0.0, ready_ok=False, failure_reason="boom")
    assert json.loads(p.read_text())["failure_reason"] == "boom"


def test_stack_hook_gpu_only(tmp_path, monkeypatch):
    p = tmp_path / "h.jsonl"
    monkeypatch.setenv(r.ENV_PATH, str(p))
    proc = SimpleNamespace(pid=42)
    stack._hsf1_receipt("frontdoor", "/m.gguf", 8080, GPU_CMD, proc, 0.0, True, None, {})
    stack._hsf1_receipt("cpu", "/m.gguf", 8081, ["/bin/llama-server", "-m", "/m.gguf"], proc,
                        0.0, True, None, {})
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    assert [x["role"] for x in rows] == ["frontdoor"] and rows[0]["pid"] == 42


def test_stack_launch_paths_wired():
    src = open(stack.__file__).read()
    assert src.count("_hsf1_receipt(") == 3  # def + shadow lane + generic role
