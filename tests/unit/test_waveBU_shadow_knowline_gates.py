"""Shadow KnowLine gate logger: offline, injected transport only."""

import json
import threading
from types import SimpleNamespace

from src.graph import decision_gates as dg


def _ctx(err="x" * 900):
    st = SimpleNamespace(task_id="r1", current_role="frontdoor", turns=2,
                         consecutive_failures=1, last_error=err)
    return SimpleNamespace(state=st)


def test_default_off(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_GATE_SHADOW_KNOWLINE", raising=False)
    assert dg.shadow_knowline_enabled() is False
    monkeypatch.setenv("ORCHESTRATOR_GATE_SHADOW_KNOWLINE", "1")
    assert dg.shadow_knowline_enabled() is True


def test_snapshot_capped():
    snap = dg.shadow_state_snapshot(_ctx(), "timeout", "retry")
    assert len(snap["error"]) == 400 and snap["request_id"] == "r1"
    assert snap["heuristic_action"] == "retry"


def test_queue_full_drops_without_blocking():
    sh = dg.ShadowGateLogger(transport=lambda s: "retry", maxsize=2, autostart=False)
    assert [sh.submit({"a": i}) for i in range(4)] == [True, True, False, False]
    assert sh.dropped == 2


def test_breaker_trip_and_recovery(tmp_path):
    now = [0.0]
    calls = []

    def boom(s):
        calls.append(1)
        raise OSError("down")

    sh = dg.ShadowGateLogger(transport=boom, log_path=tmp_path / "l.jsonl",
                             clock=lambda: now[0], autostart=False)
    for _ in range(3):
        sh.process_one({"heuristic_action": "retry"})
    assert sh.breaker_open()
    sh.process_one({"heuristic_action": "retry"})
    assert len(calls) == 3
    now[0] = 61.0
    assert not sh.breaker_open()
    sh.process_one({"heuristic_action": "retry"})
    assert len(calls) == 4


def test_paired_jsonl_and_wrapper_preserves_result(tmp_path):
    path = tmp_path / "g.jsonl"
    sh = dg.ShadowGateLogger(transport=lambda s: "escalate", log_path=path, autostart=False)
    wrapped = dg._shadow_wrap(lambda ctx, cat: False, "escalate", sink=sh)
    assert wrapped(_ctx(), "timeout") is False
    sh.process_one(sh._q.get_nowait())
    row = json.loads(path.read_text().splitlines()[0])
    assert row["heuristic_action"] == "continue"
    assert row["shadow_action"] == "escalate" and row["agreed"] is False
    assert "latency_ms" in row


def test_wrapper_survives_sink_failure():
    class Bad:
        def submit(self, s):
            raise RuntimeError

    wrapped = dg._shadow_wrap(lambda ctx, cat: True, "retry", sink=Bad())
    assert wrapped(_ctx(), "timeout") is True


def test_worker_thread_end_to_end(tmp_path):
    path = tmp_path / "w.jsonl"
    done = threading.Event()

    def tr(s):
        done.set()
        return "retry"

    sh = dg.ShadowGateLogger(transport=tr, log_path=path)
    sh.submit({"heuristic_action": "retry"})
    assert done.wait(2)
