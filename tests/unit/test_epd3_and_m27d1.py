"""Tests for EPD-3 canonical single-convention embedding text and M-27d.1 source audit/filter."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orchestration.repl_memory import seed_loader as seed_loader_mod  # noqa: E402
from orchestration.repl_memory.distillation.memory_probes import FIXED_RECALL_QUERIES  # noqa: E402
from orchestration.repl_memory.embedder import TaskEmbedder  # noqa: E402
from orchestration.repl_memory.episodic_store import EpisodicStore, MemoryEntry  # noqa: E402
from orchestration.repl_memory.memory_record import (  # noqa: E402
    EMBED_TEXT_MAX_CHARS,
    MemoryRecord,
    build_memory_record,
    canonical_embedding_text,
    embedding_text_for,
    verify_single_convention,
)
from orchestration.repl_memory.retrieval_config import RetrievalConfig  # noqa: E402
from orchestration.repl_memory.retriever import (  # noqa: E402
    GraphEnhancedRetriever,
    TwoPhaseRetriever,
)
from orchestration.repl_memory.source_filter import (  # noqa: E402
    context_matches_source_filter,
    filter_memories_by_source,
)
from scripts.analysis import m27d1_source_composition_probe as probe_mod  # noqa: E402
from scripts.benchmark import seeding_injection as seeding_injection_mod  # noqa: E402
from scripts.graph_router import reembed_episodic_store as reembed_store_mod  # noqa: E402
from src import flag_env as flag_env_mod  # noqa: E402
from src.features import _REGISTRY_BY_NAME, reset_features  # noqa: E402
from src.flag_env import epd3_canonical_embedding_text_on, episodic_source_filter_on  # noqa: E402
from src.typed_decisions.routing_counterfactual import embedding_text_for_context  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_epd3_and_m27d1_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "runtime_flags.json"))
    for key in (
        "ORCHESTRATOR_EPD3_CANONICAL_EMBEDDING_TEXT",
        "ORCHESTRATOR_FEATURE_EPD3_CANONICAL_EMBEDDING_TEXT",
        "ORCHESTRATOR_EPISODIC_SOURCE_FILTER",
        "ORCHESTRATOR_FEATURE_EPISODIC_SOURCE_FILTER",
        "ORCHESTRATOR_EPISODIC_ALLOWED_SOURCES",
        "ORCHESTRATOR_EPISODIC_EXCLUDED_SOURCES",
    ):
        monkeypatch.delenv(key, raising=False)
    reset_features()
    flag_env_mod.reset_cache()
    yield
    reset_features()
    flag_env_mod.reset_cache()


# ── Flag defaults ─────────────────────────────────────────────────────────────


def test_new_flags_registered_and_default_off():
    for name, fn in (
        ("epd3_canonical_embedding_text", epd3_canonical_embedding_text_on),
        ("episodic_source_filter", episodic_source_filter_on),
    ):
        spec = _REGISTRY_BY_NAME[name]
        assert spec.default_prod is False
        assert spec.default_test is False
        assert fn() is False


def test_env_enables_new_flags(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_EPD3_CANONICAL_EMBEDDING_TEXT", "1")
    monkeypatch.setenv("ORCHESTRATOR_EPISODIC_SOURCE_FILTER", "1")
    assert epd3_canonical_embedding_text_on() is True
    assert episodic_source_filter_on() is True


# ── EPD-3: flag-OFF invariance & flag-ON single-convention parity ─────────────


class TestEpd3CanonicalEmbeddingText:
    def test_flag_off_preserves_legacy_priority_convention_byte_for_byte(self):
        rec = MemoryRecord(
            objective="Answer in one sentence: what is 2+2?",
            task_type="chat",
            priority="interactive",
        )
        expected = "type:chat | objective:Answer in one sentence: what is 2+2? | priority:interactive"
        assert rec.embedding_text() == expected
        assert embedding_text_for("Answer in one sentence: what is 2+2?", "chat", "interactive") == expected
        embedder = TaskEmbedder.__new__(TaskEmbedder)
        assert (
            embedder._serialize_task_ir(
                {
                    "task_type": "chat",
                    "objective": "Answer in one sentence: what is 2+2?",
                    "priority": "interactive",
                }
            )
            == expected
        )
        assert (
            reembed_store_mod.memory_embedding_text(
                action="frontdoor",
                action_type="routing",
                context={"task_type": "chat", "objective": "raw repair text", "priority": "interactive"},
                outcome="success",
            )
            == "raw repair text"
        )

    def test_canonical_helper_drops_priority_and_normalizes_inputs(self):
        out = canonical_embedding_text(
            objective="  solve differential equation  ",
            task_type="  math  ",
            priority="interactive",
        )
        assert out == "type:math | objective:solve differential equation"
        assert "priority:" not in out

        seed_out = canonical_embedding_text(
            objective="  list directory  ",
            task_type="   ",
            priority="batch",
        )
        assert seed_out == "objective:list directory"

        ctx_out = canonical_embedding_text(
            context={"task_description": "legacy key text", "task_type": "coder", "priority": "interactive"}
        )
        assert ctx_out == "type:coder | objective:legacy key text"

        rec_out = canonical_embedding_text(
            record=MemoryRecord(objective="from record", task_type="chat", priority="interactive")
        )
        assert rec_out == "type:chat | objective:from record"

        bounded = canonical_embedding_text(objective="x" * 5000, task_type="chat", priority="interactive")
        assert len(bounded) == EMBED_TEXT_MAX_CHARS
        assert "priority:" not in bounded

    def test_flag_on_unifies_all_live_writer_paths_with_zero_priority_leakage(self, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_EPD3_CANONICAL_EMBEDDING_TEXT", "1")
        objective = "Implement fast binary search"
        task_type = "coder"
        expected = "type:coder | objective:Implement fast binary search"

        # 1. MemoryRecord + embedding_text_for
        rec = build_memory_record(objective=objective, task_type=task_type, priority="interactive")
        assert rec.embedding_text() == expected
        assert embedding_text_for(objective, task_type, "interactive") == expected

        # 2. TaskEmbedder._serialize_task_ir
        embedder = TaskEmbedder.__new__(TaskEmbedder)
        ir_text = embedder._serialize_task_ir(
            {"objective": objective, "task_type": task_type, "priority": "interactive"}
        )
        assert ir_text == expected

        # 3. seeding_injection._precompute_embedding
        seen: list[str] = []

        class _Client:
            def post(self, _url, json=None, timeout=None):  # noqa: A002
                seen.append(json["content"])
                return SimpleNamespace(status_code=200, json=lambda: {"embedding": [0.1, 0.2]})

        seeding_injection_mod._precompute_embedding(objective, _Client(), task_type=task_type)
        assert seen == [expected]

        # 4. seed_loader.seed_memory
        rec_texts: list[str] = []

        class _RecEmbedder:
            def embed_text(self, text: str, *, side: str):
                rec_texts.append(text)
                return np.ones(4, dtype=np.float32)

        class _DummyStore:
            sqlite_path = Path("unused.db")
            storage_dir = Path(".")
            _embedding_store = SimpleNamespace(count=0, save=lambda: None)

            def get_stats(self):
                return {"total_memories": 0, "overall_avg_q": 0.0}

            def store(self, **_kwargs):
                return "id-1"

            def flush(self):
                pass

            def close(self):
                pass

        monkeypatch.setattr(seed_loader_mod, "TaskEmbedder", lambda *a, **k: _RecEmbedder())
        monkeypatch.setattr(seed_loader_mod, "EpisodicStore", lambda *a, **k: _DummyStore())
        monkeypatch.setattr(
            seed_loader_mod,
            "_build_seed_records",
            lambda: [
                {
                    "task": objective,
                    "action": "coder_escalation",
                    "action_type": "routing",
                    "context": {
                        "task_description": objective,
                        "task_type": task_type,
                        "priority": "interactive",
                        "is_seed": True,
                    },
                    "category": "code",
                    "initial_q": 0.8,
                }
            ],
        )
        stats = seed_loader_mod.seed_memory()
        assert stats["loaded"] == 1
        assert rec_texts == [expected]

        # 5. routing_counterfactual.embedding_text_for_context
        cf_text = embedding_text_for_context(
            json.dumps({"objective": objective, "task_type": task_type, "priority": "interactive"})
        )
        assert cf_text == expected

        # 6. scripts/graph_router/reembed_episodic_store.py (repair path)
        repair_text = reembed_store_mod.memory_embedding_text(
            action="coder_escalation",
            action_type="routing",
            context={"objective": objective, "task_type": task_type, "priority": "interactive"},
            outcome="success",
        )
        assert repair_text == expected

        # Verify all emitted texts pass single-convention verification
        res = verify_single_convention(
            [rec.embedding_text(), ir_text, seen[0], rec_texts[0], cf_text, repair_text]
        )
        assert res["ok"] is True
        assert res["priority_leakage"] == 0


class TestReembedStoresEg2SingleConvention:
    def test_verify_single_convention_accepts_canonical_and_rejects_violations(self):
        ok_res = verify_single_convention(
            [
                "type:chat | objective:hello world",
                "objective:seed without type",
            ]
        )
        assert ok_res == {
            "ok": True,
            "checked": 2,
            "with_type": 1,
            "objective_only": 1,
            "priority_leakage": 0,
            "convention_violations": 0,
        }

        with pytest.raises(ValueError, match="priority:"):
            verify_single_convention(["type:chat | objective:hello | priority:interactive"])

        with pytest.raises(ValueError, match="priority:"):
            verify_single_convention(["priority:normal | objective:hello"])

        with pytest.raises(ValueError, match="non-canonical"):
            verify_single_convention(["raw unprefixed text"])

        with pytest.raises(ValueError, match="drifted segment"):
            verify_single_convention(["type:chat | objective:hello | constraints:fast"])

        with pytest.raises(ValueError, match="differs from canonical_embedding_text"):
            verify_single_convention(
                ["type:chat | objective:solve x"],
                contexts=[{"objective": "solve x", "task_type": "math", "priority": "interactive"}],
            )

    def test_eg2_migration_uses_canonical_text_and_fails_closed_on_priority_leak(
        self, tmp_path, capsys, monkeypatch
    ):
        pytest.importorskip("faiss")
        from tests.unit.test_reembed_stores_eg2 import (
            DOC,
            FakeEG2,
            apply_args,
            cli,
            make_episodic,
            make_sessions,
            make_skills,
            tool,
            tree_hash,
        )

        # Build isolated synthetic store layout using tmp_path
        live = tmp_path / "live"
        ep = live / "episodic"
        sk = live / "skills"
        se = live / "sessions"
        out = tmp_path / "out"
        ep_texts = make_episodic(ep, n=6)
        make_skills(sk, n=2)
        make_sessions(se)

        # Even with EPD-3 flag OFF in live env, EG2 migration resolves priority-free canonical text
        assert epd3_canonical_embedding_text_on() is False
        assert all("priority:" not in t for t in ep_texts.values())

        # Start FakeEG2 server manually on ephemeral port
        import http.server
        import threading

        fake = FakeEG2()

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _send(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": m} for m in fake.models]})
                else:
                    self._send(404, {"error": "nope"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, payload = fake.respond(body["input"])
                self._send(code, payload)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        fake.url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            lay = SimpleNamespace(
                live=live,
                ep=ep,
                sk=sk,
                se=se,
                out=out,
                stores=["--episodic-dir", str(ep), "--skill-dir", str(sk), "--session-dir", str(se)],
                snapshot=lambda: tree_hash(live),
            )
            # Negative control: inject a priority-leaking row into verify_single_convention -> fails closed before swap
            before = lay.snapshot()
            real_verify = tool.verify_single_convention

            def _leaking_verify(target, *, contexts=None):
                if isinstance(target, (list, tuple)):
                    return real_verify(
                        [f"{target[0]} | priority:interactive", *target[1:]],
                        contexts=contexts,
                    )
                return real_verify(target, contexts=contexts)

            monkeypatch.setattr(tool, "verify_single_convention", _leaking_verify)
            rc_fail, _out, err_fail = cli(capsys, *apply_args(lay, fake, "neg1"))
            assert rc_fail == 4
            assert "priority:" in err_fail
            assert lay.snapshot() == before

            # Clean pass with real verify_single_convention
            monkeypatch.setattr(tool, "verify_single_convention", real_verify)
            rc_ok, _out2, err_ok = cli(capsys, *apply_args(lay, fake, "ok1"))
            assert rc_ok == 0, err_ok
            manifest = json.loads((out / "manifest-ok1.json").read_text())
            ep_unit = next(u for u in manifest["units"] if u["live"].endswith("episodic"))
            check = ep_unit["validation"]["components"]["episodic"]["single_convention_check"]
            assert check["ok"] is True
            assert check["checked"] == 6
            assert check["priority_leakage"] == 0
            assert all(
                "priority:" not in t[len(DOC) :]
                for t in fake.texts()
                if t.startswith(DOC + "type:") or t.startswith(DOC + "objective:")
            )
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)


# ── M-27d.1: flag-OFF zero-filter invariance, flag-ON filtering, 8-query math ─


def _build_source_test_store(tmp_path: Path) -> tuple[EpisodicStore, np.ndarray]:
    store = EpisodicStore(db_path=tmp_path / "store", embedding_dim=8, use_faiss=False)
    base = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rows = [
        ("seed-1", "seed", 0.90),
        ("ext-1", "external", 0.95),
        ("prog-1", "progress_log", 0.85),
        ("leg-1", "legacy", 0.80),
    ]
    for idx, (label, src, q_val) in enumerate(rows):
        vec = base.copy()
        vec[1] = 0.01 * (idx + 1)
        vec = vec / np.linalg.norm(vec)
        ctx = build_memory_record(
            objective=f"task {label}",
            task_type="chat",
            source=src,
        ).to_context()
        store.store(
            embedding=vec,
            action="frontdoor:direct",
            action_type="routing",
            context=ctx,
            outcome="success",
            initial_q=q_val,
        )
    return store, base


class TestM27d1SourceFilterAndComposition:
    def test_flag_off_zero_filter_invariance(self, tmp_path):
        entries = [
            MemoryEntry(id="1", embedding=None, action="a", action_type="routing", context={"source": "seed"}),
            MemoryEntry(id="2", embedding=None, action="a", action_type="routing", context={"source": "external"}),
            MemoryEntry(id="3", embedding=None, action="a", action_type="routing", context={"source": "progress_log"}),
            MemoryEntry(id="4", embedding=None, action="a", action_type="routing", context={}),
        ]
        assert filter_memories_by_source(entries) == entries

        store, query_vec = _build_source_test_store(tmp_path)
        try:
            hits = store.retrieve_by_similarity(query_vec, k=10, action_type="routing")
            assert {h.context["source"] for h in hits} == {"seed", "external", "progress_log", "legacy"}

            embedder = MagicMock()
            embedder.embed_task_ir.return_value = query_vec
            cfg = RetrievalConfig(semantic_k=10, top_n=10, min_similarity=0.0, min_q_value=0.0)
            for ret in (
                TwoPhaseRetriever(store, embedder, config=cfg),
                GraphEnhancedRetriever(store, embedder, config=cfg),
            ):
                res = ret.retrieve_for_routing({"objective": "task", "task_type": "chat"})
                assert {r.memory.context["source"] for r in res} == {
                    "seed",
                    "external",
                    "progress_log",
                    "legacy",
                }
        finally:
            store.close()

    def test_flag_on_excludes_external_by_default_and_honors_allowlist(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ORCHESTRATOR_EPISODIC_SOURCE_FILTER", "1")
        assert context_matches_source_filter({"source": "external"}) is False
        assert context_matches_source_filter({"source": "seed"}) is True
        assert context_matches_source_filter({"source": "progress_log"}) is True

        store, query_vec = _build_source_test_store(tmp_path)
        try:
            hits = store.retrieve_by_similarity(query_vec, k=10, action_type="routing")
            assert {h.context["source"] for h in hits} == {"seed", "progress_log", "legacy"}

            embedder = MagicMock()
            embedder.embed_task_ir.return_value = query_vec
            cfg = RetrievalConfig(semantic_k=10, top_n=10, min_similarity=0.0, min_q_value=0.0)
            for ret in (
                TwoPhaseRetriever(store, embedder, config=cfg),
                GraphEnhancedRetriever(store, embedder, config=cfg),
            ):
                res = ret.retrieve_for_routing({"objective": "task", "task_type": "chat"})
                assert {r.memory.context["source"] for r in res} == {"seed", "progress_log", "legacy"}

            monkeypatch.setenv("ORCHESTRATOR_EPISODIC_ALLOWED_SOURCES", "seed,autopilot")
            hits_allowed = store.retrieve_by_similarity(query_vec, k=10, action_type="routing")
            assert {h.context["source"] for h in hits_allowed} == {"seed", "progress_log"}
        finally:
            store.close()

    def test_8_query_composition_summary_math_and_readonly_probe(self, tmp_path):
        # 8 queries: 3 return external rows (up to 8/10) as described in M-27d.1
        candidates_by_query = {}
        for idx, query in enumerate(FIXED_RECALL_QUERIES):
            if idx < 3:
                n_ext = 8 if idx == 0 else 4
                items = [{"context": {"source": "external"}} for _ in range(n_ext)]
                items += [{"context": {"source": "seed"}} for _ in range(12 - n_ext)]
            else:
                items = [{"context": {"source": "progress_log"}} for _ in range(6)]
                items += [{"context": {"source": "seed"}} for _ in range(6)]
            candidates_by_query[query] = items

        summary = probe_mod.summarize_8_query_composition(candidates_by_query, k=10)
        assert summary["query_count"] == 8
        u = summary["unfiltered"]["summary"]
        f = summary["filtered"]["summary"]
        assert u["total_hits"] == 80
        assert u["eval_or_external_hits"] == 16  # 8 + 4 + 4
        assert u["eval_or_external_share"] == pytest.approx(16 / 80)
        assert u["queries_with_eval_or_external"] == 3
        assert f["eval_or_external_hits"] == 0
        assert f["eval_or_external_share"] == 0.0
        assert f["queries_with_eval_or_external"] == 0
        assert summary["delta"]["eval_or_external_hits"] == -16

        # Build synthetic SQLite episodic.db and verify read-only census + probe
        db_path = tmp_path / "episodic.db"
        con = sqlite3.connect(db_path)
        con.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, action_type TEXT, context TEXT, q_value REAL)"
        )
        rows = [
            (
                "m1",
                "routing",
                json.dumps(
                    {
                        "record_version": 1,
                        "task_type": "code",
                        "objective": "route a code generation task",
                        "priority": "interactive",
                        "source": "progress_log",
                        "extra": {"request_source": "autopilot"},
                    }
                ),
                0.9,
            ),
            (
                "m2",
                "routing",
                json.dumps(
                    {
                        "record_version": 1,
                        "task_type": "math",
                        "objective": "answer a factual question quickly",
                        "priority": None,
                        "source": "external",
                    }
                ),
                0.7,
            ),
            (
                "m3",
                "routing",
                json.dumps(
                    {
                        "record_version": 1,
                        "task_type": None,
                        "objective": "extract fields from a csv file",
                        "priority": None,
                        "source": "seed",
                    }
                ),
                0.85,
            ),
        ]
        con.executemany("INSERT INTO memories VALUES (?, ?, ?, ?)", rows)
        con.commit()
        con.close()

        before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        report = probe_mod.run_probe(db_path, k=10)
        after_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
        assert before_sha == after_sha
        assert report["read_only"] is True
        assert report["retrieval_mode"] == "readonly_lexical_top_k"
        census = report["census"]
        assert census["total_rows"] == 3
        assert census["extra_request_source_counts"] == {"<absent>": 2, "autopilot": 1}
        assert census["labelled_request_source_rows"] == 1
        assert census["legacy_priority_bearing_rows"] == 1
        assert census["canonical_epd3_projection"]["priority_leakage"] == 0
