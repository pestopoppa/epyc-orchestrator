"""DCP-6 delegation assembly telemetry preparation tests.

Covers:
  * All 4 _maybe_dcp_seed_context statuses: disabled, empty, failed, succeeded
    with monotonic dcp_assembly_ms / dcp_render_ms / dcp_total_ms and
    TOC-CMP-13 dcp_prior_decisions compatibility.
  * Strict request-scoped isolation under concurrent requests (no shared mutable
    state on worker primitives).
  * Reactive search/read call counting excluding DCP seed discovery calls.
  * Propagation through _architect_delegated_answer -> _delegation_diagnostics
    -> scripts/benchmark/dcp_j7_ab.py::_summarize_response (including
    top_up_count=None, top_up_observable=False).
  * End-to-end dcp_j7_ab.py --stub CLI run.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.benchmark import dcp_j7_ab as dcp
from src.api.routes import chat_delegation as CD
from src.api.routes.chat_pipeline.delegation_stage import _delegation_diagnostics
from src.features import Features


# ─── _maybe_dcp_seed_context: 4 statuses & monotonic timing ──────────────────


def test_seed_telemetry_disabled_returns_zero_ms(monkeypatch):
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(dcp_pre_assembly=False, dcp_colbert_prior_decisions=False),
    )

    def _boom(*_a, **_k):
        raise AssertionError("code_search_fn must not run when disabled")

    prior_tele: dict = {}
    seed_tele: dict = {}
    out = CD._maybe_dcp_seed_context(
        "anything",
        code_search_fn=_boom,
        base_ctx="BASE",
        telemetry_out=prior_tele,
        seed_telemetry_out=seed_tele,
    )
    assert out == "BASE"
    assert prior_tele == {}
    assert seed_tele == {
        "dcp_seed_status": "disabled",
        "dcp_seed_duration_ms": 0.0,
        "dcp_assembly_ms": 0.0,
        "dcp_render_ms": 0.0,
        "dcp_total_ms": 0.0,
        "dcp_seed_tokens": 0,
        "dcp_seed_files_count": 0,
    }


def test_seed_telemetry_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(dcp_pre_assembly=True, dcp_colbert_prior_decisions=False),
    )
    seed_tele: dict = {}
    prior_tele: dict = {}
    out = CD._maybe_dcp_seed_context(
        "no_hits",
        code_search_fn=lambda q, limit=20: [],
        base_ctx="BASE",
        telemetry_out=prior_tele,
        seed_telemetry_out=seed_tele,
    )
    assert out == "BASE"
    assert prior_tele == {}
    assert seed_tele["dcp_seed_status"] == "empty"
    assert seed_tele["dcp_seed_tokens"] == 0
    assert seed_tele["dcp_seed_files_count"] == 0
    assert seed_tele["dcp_assembly_ms"] >= 0.0
    assert seed_tele["dcp_render_ms"] >= 0.0
    assert seed_tele["dcp_total_ms"] >= seed_tele["dcp_assembly_ms"] + seed_tele["dcp_render_ms"]
    assert seed_tele["dcp_seed_duration_ms"] == seed_tele["dcp_total_ms"]


def test_seed_telemetry_failed_on_search_error(monkeypatch):
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(dcp_pre_assembly=True, dcp_colbert_prior_decisions=False),
    )

    def _fail(*_a, **_k):
        time.sleep(0.002)
        raise RuntimeError("colgrep crashed")

    seed_tele: dict = {}
    out = CD._maybe_dcp_seed_context(
        "broken",
        code_search_fn=_fail,
        base_ctx="BASE",
        seed_telemetry_out=seed_tele,
    )
    assert out == "BASE"
    assert seed_tele["dcp_seed_status"] == "failed"
    assert seed_tele["dcp_seed_tokens"] == 0
    assert seed_tele["dcp_seed_files_count"] == 0
    assert seed_tele["dcp_assembly_ms"] >= 1.0
    assert seed_tele["dcp_total_ms"] >= seed_tele["dcp_assembly_ms"]
    assert seed_tele["dcp_seed_duration_ms"] == seed_tele["dcp_total_ms"]


def test_seed_telemetry_failed_on_render_error(monkeypatch, tmp_path):
    (tmp_path / "mod.py").write_text("X = 1\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(dcp_pre_assembly=True, dcp_colbert_prior_decisions=False),
    )

    def _boom_render(*_a, **_k):
        time.sleep(0.002)
        raise ValueError("content changed after context planning")

    monkeypatch.setattr("src.context_discovery.render_bundle", _boom_render)
    seed_tele: dict = {}
    out = CD._maybe_dcp_seed_context(
        "mod",
        code_search_fn=lambda q, limit=20: [{"path": "mod.py", "score": 0.9}],
        base_ctx="BASE",
        seed_telemetry_out=seed_tele,
    )
    assert out == "BASE"
    assert seed_tele["dcp_seed_status"] == "failed"
    assert seed_tele["dcp_render_ms"] >= 1.0
    assert seed_tele["dcp_total_ms"] >= seed_tele["dcp_assembly_ms"] + seed_tele["dcp_render_ms"]


def test_seed_telemetry_succeeded_and_prior_decisions_preserved(monkeypatch, tmp_path):
    (tmp_path / "alpha.py").write_text("def alpha():\n    return 7\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: SimpleNamespace(dcp_pre_assembly=True, dcp_colbert_prior_decisions=True),
    )

    def _search(q: str, limit: int = 20):
        time.sleep(0.002)
        return [{"path": "alpha.py", "score": 0.95}]

    def _kb(q: str, top_k: int):
        return [{"file": "handoffs/x.md", "snippet": "Keep pre-assembly bounded.", "score": 0.8}]

    prior_tele: dict = {}
    seed_tele: dict = {}
    out = CD._maybe_dcp_seed_context(
        "alpha",
        code_search_fn=_search,
        base_ctx="BASE",
        prior_decisions_fn=_kb,
        telemetry_out=prior_tele,
        seed_telemetry_out=seed_tele,
    )
    assert "def alpha():" in out
    assert "[DCP prior decisions]" in out
    assert prior_tele["prior_decisions_status"] == "ok"
    assert prior_tele["prior_decisions_count"] == 1
    assert seed_tele["dcp_seed_status"] == "succeeded"
    assert seed_tele["dcp_seed_files_count"] == 1
    assert seed_tele["dcp_seed_tokens"] > 0
    assert seed_tele["dcp_assembly_ms"] >= 1.0
    assert seed_tele["dcp_render_ms"] >= 0.0
    assert seed_tele["dcp_total_ms"] >= seed_tele["dcp_assembly_ms"] + seed_tele["dcp_render_ms"]
    assert seed_tele["dcp_seed_duration_ms"] == seed_tele["dcp_total_ms"]


# ─── Request-scoped isolation & reactive search/read counting ────────────────


class _SharedFakePrimitives:
    """Shared primitives double with NO DCP mutable state."""

    def __init__(self) -> None:
        self._backends = {"test": True}
        self._lock = threading.Lock()
        self.total_tokens_generated = 0
        self._early_stop_check = None
        self._tl = threading.local()

    def request_context(self, **_kwargs):
        return contextlib.nullcontext()

    def get_request_task_id(self) -> str:
        return getattr(self._tl, "task_id", "task-shared")

    def get_request_id(self) -> str:
        return getattr(self._tl, "request_id", "req-shared")

    def get_request_priority(self) -> str:
        return "interactive"

    def get_request_cancel_check(self):
        return None

    def get_request_workload_class(self):
        return None

    def llm_call(self, prompt: str, role: str = "", **_kwargs) -> str:
        with self._lock:
            self.total_tokens_generated += 10
        # Return FINAL immediately for specialist calls
        if "Architect guidance" in prompt or role == "coder_escalation":
            return getattr(self._tl, "specialist_code", 'FINAL("done")')
        return 'I|brief:inspect target|to:coder_escalation|mode:repl'


def test_specialist_loop_excludes_seed_discovery_from_reactive_count(monkeypatch, tmp_path):
    (tmp_path / "target.py").write_text("VALUE = 123\n")
    (tmp_path / "other.py").write_text("OTHER = 456\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: Features(dcp_pre_assembly=True, dcp_colbert_prior_decisions=False),
    )

    # Simulate _code_search logging an ExplorationEvent on seed discovery, just like
    # ColGREP/NextPLAID do in production.
    def _fake_code_search(self, query: str, limit: int = 5) -> str:
        self._exploration_log.add_event(
            "code_search",
            {"query": query},
            json.dumps([{"path": "target.py", "score": 0.9}]),
        )
        return json.dumps([{"path": "target.py", "score": 0.9}])

    monkeypatch.setattr(CD.REPLEnvironment, "_code_search", _fake_code_search)

    # Case A: specialist runs NO reactive search/read tools -> reactive_search_read_calls == 0
    prims_a = _SharedFakePrimitives()
    prims_a._tl.specialist_code = 'FINAL("answered from seed")'
    report, _inv, _tc, timings, _to, _res, _meta, _errs = CD._run_specialist_loop(
        question="Find VALUE in target.py",
        context="",
        brief="check VALUE",
        delegate_to="coder_escalation",
        delegate_mode="repl",
        primitives=prims_a,
        tool_registry=None,
    )
    assert report == "answered from seed"
    seed_entries = [t["dcp_seed_telemetry"] for t in timings if t.get("tool_name") == "_dcp_seed_telemetry"]
    assert len(seed_entries) == 1
    assert seed_entries[0]["dcp_seed_status"] == "succeeded"
    assert seed_entries[0]["dcp_seed_discovery_calls"] == 1
    assert seed_entries[0]["reactive_search_read_calls"] == 0

    # Case B: specialist executes reactive code_search + peek + grep -> reactive_search_read_calls == 3
    prims_b = _SharedFakePrimitives()

    def _llm_exec(prompt: str, role: str = "", **_kwargs) -> str:
        return (
            'x = code_search("OTHER")\n'
            'y = peek(20, file_path="other.py")\n'
            'z = grep("OTHER", file_path="other.py")\n'
            'FINAL("done")'
        )

    prims_b.llm_call = _llm_exec  # type: ignore[method-assign]
    report_b, _inv_b, _tc_b, timings_b, *_ = CD._run_specialist_loop(
        question="Find OTHER in other.py",
        context="",
        brief="check OTHER",
        delegate_to="coder_escalation",
        delegate_mode="repl",
        primitives=prims_b,
        tool_registry=None,
    )
    assert report_b == "done"
    seed_entries_b = [
        t["dcp_seed_telemetry"] for t in timings_b if t.get("tool_name") == "_dcp_seed_telemetry"
    ]
    assert len(seed_entries_b) == 1
    assert seed_entries_b[0]["dcp_seed_status"] == "succeeded"
    assert seed_entries_b[0]["dcp_seed_discovery_calls"] == 1
    assert seed_entries_b[0]["reactive_search_read_calls"] == 3


def test_concurrent_requests_isolated_without_shared_primitives_state(monkeypatch, tmp_path):
    (tmp_path / "good.py").write_text("GOOD = 1\n")
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: Features(dcp_pre_assembly=True, dcp_colbert_prior_decisions=False),
    )

    def _branching_search(self, query: str, limit: int = 5) -> str:
        if "FAIL_SEED" in query:
            raise RuntimeError("search backend error")
        if "EMPTY_SEED" in query:
            return "[]"
        time.sleep(0.005)
        self._exploration_log.add_event("code_search", {"query": query}, '[{"path":"good.py"}]')
        return json.dumps([{"path": "good.py", "score": 0.9}])

    monkeypatch.setattr(CD.REPLEnvironment, "_code_search", _branching_search)

    shared_primitives = _SharedFakePrimitives()
    before_attrs = set(vars(shared_primitives).keys())

    # Isolate delegation cache per test
    fake_cache = MagicMock()
    fake_cache.make_key.side_effect = lambda brief, target: f"{brief}|{target}"
    fake_cache.get.return_value = None

    def _run_one(kind: str, idx: int) -> tuple[str, dict]:
        shared_primitives._tl.task_id = f"task-{idx}"
        shared_primitives._tl.request_id = f"req-{idx}"
        if kind == "succeeded_with_reactive":
            shared_primitives._tl.specialist_code = 'y = peek(10, file_path="good.py")\nFINAL("ok")'
            q = f"GOOD_SEED_{idx}"
        elif kind == "empty":
            shared_primitives._tl.specialist_code = 'FINAL("ok")'
            q = f"EMPTY_SEED_{idx}"
        else:
            shared_primitives._tl.specialist_code = 'FINAL("ok")'
            q = f"FAIL_SEED_{idx}"

        with patch("src.delegation_cache.get_delegation_cache", return_value=fake_cache):
            _ans, stats = CD._architect_delegated_answer(
                question=q,
                context="",
                primitives=shared_primitives,
                state=SimpleNamespace(tool_registry=None),
                max_loops=1,
            )
        diag = _delegation_diagnostics(
            "architect_general",
            ["architect_general", "coder_escalation"],
            stats.get("delegation_events", []),
            stats,
        )
        return kind, diag

    specs = [
        ("succeeded_with_reactive", 0),
        ("empty", 1),
        ("failed", 2),
        ("succeeded_with_reactive", 3),
        ("empty", 4),
        ("failed", 5),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: _run_one(*item), specs))

    after_attrs = set(vars(shared_primitives).keys())
    assert after_attrs == before_attrs
    assert not any("dcp" in attr for attr in after_attrs)

    for kind, diag in results:
        assert diag["top_up_count"] is None
        assert diag["top_up_observable"] is False
        if kind == "succeeded_with_reactive":
            assert diag["dcp_seed_status"] == "succeeded"
            assert diag["dcp_seed_tokens"] > 0
            assert diag["dcp_seed_files_count"] == 1
            assert diag["reactive_search_read_calls"] == 1
        elif kind == "empty":
            assert diag["dcp_seed_status"] == "empty"
            assert diag["dcp_seed_tokens"] == 0
            assert diag["dcp_seed_files_count"] == 0
            assert diag["reactive_search_read_calls"] == 0
        else:
            assert diag["dcp_seed_status"] == "failed"
            assert diag["dcp_seed_tokens"] == 0
            assert diag["dcp_seed_files_count"] == 0
            assert diag["reactive_search_read_calls"] == 0


# ─── _summarize_response & dcp_j7_ab.py --stub ───────────────────────────────


def test_summarize_response_top_up_and_reactive_counting():
    # Case 1: delegation_diagnostics provides explicit request-scoped counts
    data_diag = {
        "elapsed_seconds": 4.2,
        "turns": 2,
        "tokens_used": 50,
        "tokens_generated": 20,
        "tools_used": 3,
        "tools_called": ["code_search", "read_file", "run_python_code"],
        "delegation_success": True,
        "delegation_diagnostics": {
            "break_reason": "specialist_report",
            "report_handles_count": 1,
            "delegation_inference_hops": 1,
            "dcp_seed_status": "succeeded",
            "dcp_seed_duration_ms": 12.345,
            "dcp_assembly_ms": 9.1,
            "dcp_render_ms": 3.245,
            "dcp_total_ms": 12.345,
            "dcp_seed_tokens": 240,
            "dcp_seed_files_count": 2,
            "dcp_seed_discovery_calls": 1,
            "reactive_search_read_calls": 2,
            "top_up_count": None,
            "top_up_observable": False,
        },
        "delegation_events": [],
        "answer": "ok",
    }
    summary = dcp._summarize_response(data_diag, elapsed_s=4.5, status=200)
    assert summary["top_up_count"] is None
    assert summary["top_up_observable"] is False
    assert summary["reactive_search_read_calls"] == 2
    assert summary["dcp_seed_discovery_calls"] == 1
    assert summary["dcp_seed_status"] == "succeeded"
    assert summary["dcp_seed_duration_ms"] == 12.345
    assert summary["dcp_assembly_ms"] == 9.1
    assert summary["dcp_render_ms"] == 3.245
    assert summary["dcp_total_ms"] == 12.345
    assert summary["dcp_seed_tokens"] == 240
    assert summary["dcp_seed_files_count"] == 2

    # Case 2: fallback when diagnostics lacks reactive_search_read_calls;
    # generic retrieval tools are counted in reactive_search_read_calls (never as top-ups),
    # and seed discovery markers + non-search tools are excluded.
    data_fallback = {
        "tools_called": [
            "_dcp_seed_discovery",
            "code_search",
            "grep",
            "read_file",
            "run_python_code",
        ],
        "delegation_diagnostics": {"break_reason": "synthesis_complete"},
        "delegation_events": [],
        "answer": "done",
    }
    summary_fb = dcp._summarize_response(data_fallback, elapsed_s=1.0, status=200)
    assert summary_fb["top_up_count"] is None
    assert summary_fb["top_up_observable"] is False
    assert summary_fb["reactive_search_read_calls"] == 3


def test_dcp_j7_ab_stub_end_to_end(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = tmp_path / "stub_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark/dcp_j7_ab.py",
            "--stub",
            "--reps",
            "1",
            "--output",
            str(out_dir),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(line) for line in (out_dir / "results.jsonl").read_text().splitlines() if line]
    assert len(rows) == len(dcp.PROMPTS) * 2
    for row in rows:
        summary = row["summary"]
        assert summary["top_up_count"] is None
        assert summary["top_up_observable"] is False
        assert summary["reactive_search_read_calls"] == 0
        assert summary["dcp_seed_status"] == ("succeeded" if row["arm"] == "on" else "disabled")
        assert summary["dcp_seed_duration_ms"] == 0.0
    agg = json.loads((out_dir / "summary.json").read_text())
    assert agg["decision"]["schema_version"] == "dcp_j7_decision.v1"


def test_delegation_diagnostics_disabled_defaults_to_zero_ms(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "src.features.features",
        lambda: Features(dcp_pre_assembly=False, dcp_colbert_prior_decisions=False),
    )

    prims = _SharedFakePrimitives()
    prims._tl.specialist_code = 'FINAL("done")'
    fake_cache = MagicMock()
    fake_cache.make_key.return_value = "k-disabled"
    fake_cache.get.return_value = None

    with patch("src.delegation_cache.get_delegation_cache", return_value=fake_cache):
        _ans, stats = CD._architect_delegated_answer(
            question="Disabled check",
            context="",
            primitives=prims,
            state=SimpleNamespace(tool_registry=None),
            max_loops=1,
        )
    diag = _delegation_diagnostics(
        "architect_general",
        ["architect_general", "coder_escalation"],
        stats.get("delegation_events", []),
        stats,
    )
    assert diag["dcp_seed_status"] == "disabled"
    assert diag["dcp_seed_duration_ms"] == 0.0
    assert diag["dcp_assembly_ms"] == 0.0
    assert diag["dcp_render_ms"] == 0.0
    assert diag["dcp_total_ms"] == 0.0
    assert diag["dcp_seed_tokens"] == 0
    assert diag["dcp_seed_files_count"] == 0
    assert diag["reactive_search_read_calls"] == 0
    assert diag["top_up_count"] is None
    assert diag["top_up_observable"] is False
