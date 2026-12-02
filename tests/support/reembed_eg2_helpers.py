"""Shared helpers for the reembed_stores_eg2 test suites.

scripts/migration/reembed_stores_eg2.py -- synthetic stores only, a fake EG2 endpoint on localhost.

Nothing here touches a live store: every store is built in ``tmp_path`` with the real store classes
(EpisodicStore, SkillBank, SQLiteSessionStore) and the "EG2 server" is a ``http.server`` thread on an
ephemeral 127.0.0.1 port returning deterministic 768-d vectors. FAISS is installed in the
orchestrator venv, so the FAISS tests run; they are gated by ``require_faiss`` (importorskip) for
environments without it, and the sqlite/npy session-store tests do not need it.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[2] / "scripts" / "migration" / "reembed_stores_eg2.py"
_spec = importlib.util.spec_from_file_location("reembed_stores_eg2_under_test", TOOL)
assert _spec and _spec.loader
tool = importlib.util.module_from_spec(_spec)
sys.modules["reembed_stores_eg2_under_test"] = tool
_spec.loader.exec_module(tool)

DOC = "title: none | text: "


@pytest.fixture
def require_faiss():
    return pytest.importorskip("faiss")


# ───────────────────────────────────────────────────────────────────────────── fake EG2 endpoint


class FakeEG2:
    """Deterministic EG2 stand-in. ``mode`` misbehaves once ``bad_from`` texts have been served."""

    def __init__(self) -> None:
        self.mode = "ok"
        self.bad_from = 0
        self.fail_next = 0  # next N embedding POSTs answer 503
        self.status_next = 0  # next embedding POST answers this status once
        self.models = ["embeddinggemma-2-BF16.gguf"]
        self.requests: list[list[str]] = []
        self.served = 0
        self.seen: dict[str, int] = {}
        self.lock = threading.Lock()
        self.url = ""

    @staticmethod
    def base_vec(text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).standard_normal(768).astype(np.float32)
        return v / np.linalg.norm(v)

    def respond(self, inputs: list[str]) -> tuple[int, dict]:
        with self.lock:
            self.requests.append(list(inputs))
            if self.status_next:
                code, self.status_next = self.status_next, 0
                return code, {"error": "scripted"}
            if self.fail_next > 0:
                self.fail_next -= 1
                return 503, {"error": "busy"}
            effective = self.mode if self.served >= self.bad_from else "ok"
            rows = []
            for i, text in enumerate(inputs):
                self.served += 1
                count = self.seen[text] = self.seen.get(text, 0) + 1
                drift = effective == "drift" and count > 1 and "probe" not in text
                v = self.base_vec(text + "#drift" if drift else text)
                if effective == "nan" and i == 0:
                    v = v.copy()
                    v[3] = np.nan
                elif effective == "wrongdim":
                    v = np.concatenate([v, v[:256]])
                elif effective == "zero":
                    v = np.zeros(768, dtype=np.float32)
                rows.append({"object": "embedding", "index": i, "embedding": v.tolist()})
            if effective == "short":
                rows = rows[:-1]
            return 200, {"object": "list", "data": rows}

    def texts(self) -> list[str]:
        return [t for batch in self.requests for t in batch]


def expected_vec(text: str) -> np.ndarray:
    raw = FakeEG2.base_vec(DOC + text)[None]
    return tool._arms().truncate_renormalise(raw, 256)[0]


@pytest.fixture
def eg2():
    fake = FakeEG2()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):  # silence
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

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ───────────────────────────────────────────────────────────────────────────── synthetic stores


def make_episodic(d: Path, n: int = 12, dim: int = 1024) -> dict[str, str]:
    from orchestration.repl_memory.episodic_store import EpisodicStore
    from orchestration.repl_memory.memory_record import build_memory_record

    store = EpisodicStore(db_path=d, embedding_dim=dim)
    rng = np.random.default_rng(7)
    texts = {}
    for i in range(n):
        objective = f"episodic task number {i}: solve thing {i}"
        task_type = "code" if i % 2 else "chat"
        ctx = build_memory_record(
            objective=objective, task_type=task_type, priority="normal", source="test"
        ).to_context()
        mid = store.store(
            rng.standard_normal(dim).astype(np.float32),
            "frontdoor:direct",
            "routing",
            ctx,
            outcome="success",
        )
        texts[mid] = f"type:{task_type} | objective:{objective}"
    store.close()
    return texts


def make_skills(d: Path, n: int = 5, dim: int = 1024) -> dict[str, str]:
    from orchestration.repl_memory.skill_bank import Skill, SkillBank

    bank = SkillBank(db_path=d / "skills.db", faiss_path=d, embedding_dim=dim)
    rng = np.random.default_rng(11)
    texts = {}
    for i in range(n):
        skill = Skill(
            id=f"route_{i:03d}",
            title=f"Skill title {i}",
            skill_type="routing",
            principle=f"principle {i}",
            when_to_apply=f"when situation {i}",
            task_types=["code", "chat"],
            teacher_model="test",
        )
        bank.store(skill, embedding=rng.standard_normal(dim).astype(np.float32))
        texts[skill.id] = f"skill:Skill title {i} | when:when situation {i} | task_types:code,chat"
    bank.close()
    return texts


def make_sessions(d: Path, embeddings: int = 0, dim: int = 1024) -> None:
    from src.session import Session, SQLiteSessionStore

    d.mkdir(parents=True, exist_ok=True)
    store = SQLiteSessionStore(
        db_path=d / "sessions.db", embeddings_path=d / "session_embeddings.npy", embedding_dim=dim
    )
    store.create_session(Session(id="sess-1", name="one"))
    rng = np.random.default_rng(3)
    for _ in range(embeddings):
        store.store_embedding("sess-1", rng.standard_normal(dim).astype(np.float32))
    store.close()


def tree_hash(root: Path) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                out[rel] = ("l", os.readlink(p))
            elif p.is_dir():
                out[rel] = ("d",)
            else:
                out[rel] = ("f", hashlib.sha256(p.read_bytes()).hexdigest())
    return out


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Built once with the real store classes; each test copies it."""
    root = tmp_path_factory.mktemp("template")
    info = {
        "ep_texts": make_episodic(root / "episodic"),
        "sk_texts": make_skills(root / "skills"),
    }
    make_sessions(root / "sessions")
    (root / "episodic" / "notes.txt").write_text("operator notes\n")
    (root / "episodic" / "backups").mkdir()
    (root / "episodic" / "backups" / "old.bak").write_bytes(b"\x00old backup\x00" * 100)
    info["root"] = root
    return info


class Layout:
    def __init__(self, root: Path, info: dict) -> None:
        self.live = root / "live"
        shutil.copytree(info["root"], self.live)
        self.ep, self.sk, self.se = (self.live / n for n in ("episodic", "skills", "sessions"))
        self.out = root / "out"
        self.ep_texts, self.sk_texts = info["ep_texts"], info["sk_texts"]

    @property
    def stores(self) -> list[str]:
        return [
            "--episodic-dir",
            str(self.ep),
            "--skill-dir",
            str(self.sk),
            "--session-dir",
            str(self.se),
        ]

    def snapshot(self) -> dict[str, tuple]:
        return tree_hash(self.live)


@pytest.fixture
def layout(tmp_path, template, require_faiss):
    return Layout(tmp_path, template)


def cli(capsys, *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    rc = tool.main(list(argv))
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def apply_args(lay: Layout, fake: FakeEG2, run_id: str = "t1", *extra: str) -> list[str]:
    return [
        "run", "--apply", *lay.stores, "--out-dir", str(lay.out), "--embed-url", fake.url,
        "--assume-stopped", "--run-id", run_id, "--retry-backoff", "0", "--batch-size", "4",
        *extra,
    ]  # fmt: skip
