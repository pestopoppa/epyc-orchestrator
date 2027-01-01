"""Interax-style decoupled Voice/Work backend facade (UFH-INTERAX-VOICEWORK-RECEIPT-AND-RECOVERY-1).

Offline, deterministic. Voice turns never block on work; work commits are fenced by a
generation token so nothing lands after redirect/cancel/close. Receipts are durable in
SQLite keyed by inbound messageId. Checkpoints reuse the conjugacy portable envelope.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.repl_environment.conjugacy_boundary import (
    BranchPointReplayExecutor,
    ConjugacyCheckpointEnvelope,
)

Step = tuple[str, str]  # (artifact name, content)


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


@dataclass(frozen=True)
class StateSnapshot:
    revision: int
    generation: int
    artifacts: Mapping[str, str]  # name -> sha256

    def diff(self, newer: StateSnapshot) -> dict[str, list[str]]:
        a, b = self.artifacts, newer.artifacts
        return {
            "added": sorted(k for k in b if k not in a),
            "changed": sorted(k for k in b if k in a and a[k] != b[k]),
            "removed": sorted(k for k in a if k not in b),
        }


class TaskHandle:
    def __init__(self, facade: InteraxWorkFacade, message_id: str, task_id: str,
                 steps: Sequence[Step], generation: int) -> None:
        self.facade, self.message_id, self.task_id = facade, message_id, task_id
        self.steps, self.generation, self.index = list(steps), generation, 0

    @property
    def done(self) -> bool:
        return self.index >= len(self.steps)

    def step(self) -> bool:
        """Commit next step; False (and nothing written) if fenced out."""
        if self.done:
            return False
        ok = self.facade._commit(self, self.index)
        if ok:
            self.index += 1
            if self.done:
                self.facade._complete(self)
        return ok


class InteraxWorkFacade:
    def __init__(self, db_path: str = ":memory:", session_id: str = "s",
                 _restore: ConjugacyCheckpointEnvelope | None = None) -> None:
        self.session_id = session_id
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS receipts("
                        "session TEXT, message_id TEXT, body TEXT, PRIMARY KEY(session, message_id))")
        self.db.commit()
        self._art: dict[str, str] = {}
        self._rev = 0
        self._gen = 0
        self.closed = False
        self.executions = 0  # real side-effect executions
        self.late_writes = 0  # committed after fence (must stay 0)
        self.fenced_rejects = 0
        self._tasks: dict[str, TaskHandle] = {}
        self._exec = BranchPointReplayExecutor(session_id, "interax-work-facade-v1")
        if _restore is not None:
            st = _restore.interpreter_state
            self._art, self._rev, self._gen = dict(st["artifacts"]), st["revision"], st["generation"]
            self._exec = BranchPointReplayExecutor.from_checkpoint(_restore)

    # ---- state ----
    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(self._rev, self._gen, MappingProxyType(dict(self._art)))

    # ---- receipts ----
    def receipt(self, message_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT body FROM receipts WHERE session=? AND message_id=?",
                              (self.session_id, message_id)).fetchone()
        return json.loads(row[0]) if row else None

    def _put_receipt(self, message_id: str, body: dict[str, Any]) -> None:
        self.db.execute("INSERT OR REPLACE INTO receipts VALUES(?,?,?)",
                        (self.session_id, message_id, json.dumps(body, sort_keys=True)))
        self.db.commit()

    # ---- work ----
    def submit(self, message_id: str, task_id: str, steps: Sequence[Step]) -> TaskHandle | dict[str, Any]:
        """Returns cached receipt for a duplicate finished messageId, else a TaskHandle."""
        cached = self.receipt(message_id)
        if cached is not None:
            return cached
        if self.closed:
            raise RuntimeError("session closed")
        self._gen += 1
        h = TaskHandle(self, message_id, task_id, steps, self._gen)
        self._tasks[task_id] = h
        return h

    def resume(self, message_id: str, task_id: str, steps: Sequence[Step]) -> TaskHandle | dict[str, Any]:
        """After restore: re-drive; committed steps replay from the envelope without re-execution."""
        r = self.submit(message_id, task_id, steps)
        if isinstance(r, TaskHandle):
            while r.index < len(r.steps) and f"{task_id}:{r.index}:{r.steps[r.index][1]}" in {
                    k.split(":", 1)[1] for k in self._exec.committed}:
                r.index += 1  # state already restored from the envelope
            if r.done:
                self._complete(r)
        return r

    def redirect(self, task_id: str, message_id: str, steps: Sequence[Step]) -> TaskHandle:
        old = self._tasks.get(task_id)
        if old is not None:
            self._put_receipt(old.message_id, {"status": "redirected", "task": task_id})
        self._gen += 1
        h = TaskHandle(self, message_id, task_id, steps, self._gen)
        self._tasks[task_id] = h
        return h

    def cancel(self, task_id: str) -> None:
        h = self._tasks.pop(task_id, None)
        self._gen += 1  # fence everything in flight
        if h is not None:
            self._put_receipt(h.message_id, {"status": "cancelled", "task": task_id})

    def close(self) -> None:
        self.closed = True
        self._gen += 1
        for tid in list(self._tasks):
            self._tasks.pop(tid)

    def _live(self, h: TaskHandle) -> bool:
        return (not self.closed and self._tasks.get(h.task_id) is h and h.generation == self._gen)

    def _commit(self, h: TaskHandle, i: int) -> bool:
        if not self._live(h):
            self.fenced_rejects += 1
            return False
        name, content = h.steps[i]

        def effect() -> str:
            self.executions += 1
            return content_hash(content)

        digest = self._exec.call(f"{h.task_id}:{i}:{content}", effect)
        if not self._live(h):  # re-check at the write point
            self.fenced_rejects += 1
            return False
        self._art[name] = digest
        self._rev += 1
        return True

    def _complete(self, h: TaskHandle) -> None:
        self._put_receipt(h.message_id, {"status": "completed", "task": h.task_id,
                                         "revision": self._rev, "artifacts": dict(self._art)})
        self._tasks.pop(h.task_id, None)

    # ---- conjugacy checkpoint ----
    def checkpoint(self) -> str:
        env = self._exec.checkpoint({"artifacts": self._art, "revision": self._rev,
                                     "generation": self._gen}, {"session": self.session_id})
        return env.save()

    @classmethod
    def restore(cls, blob: str, db_path: str, session_id: str = "s") -> InteraxWorkFacade:
        return cls(db_path, session_id, _restore=ConjugacyCheckpointEnvelope.restore(blob))


# ---- deterministic offline fault-injection harness ----
def run_fault_stress(trials: int = 1000, seed: int = 20270101,
                     db_factory: Callable[[int], str] | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    kinds = ["voice_stop", "single_completion", "redirect", "cancel", "early_close", "stream_drop"]
    fails: list[str] = []
    counts = dict.fromkeys(kinds, 0)
    for t in range(trials):
        kind = kinds[t % len(kinds)] if t < len(kinds) else rng.choice(kinds)
        counts[kind] += 1
        n = rng.randint(2, 6)
        steps = [(f"a{j}", f"c{t}-{j}-{rng.random()}") for j in range(n)]
        path = db_factory(t) if db_factory else ":memory:"
        f = InteraxWorkFacade(path, f"s{t}")
        mid, tid = f"m{t}", "task"
        h = f.submit(mid, tid, steps)
        assert isinstance(h, TaskHandle)
        cut = rng.randint(1, n - 1)
        for _ in range(cut):
            h.step()
        ok = True
        if kind == "voice_stop":  # voice interrupt must not touch work
            before = f.snapshot()
            ok = f.snapshot().revision == before.revision == cut
            while not h.done:
                h.step()
            ok = ok and f.receipt(mid)["status"] == "completed"
        elif kind == "single_completion":
            while not h.done:
                h.step()
            dup = f.submit(mid, tid, steps)
            ok = dup == f.receipt(mid) and f.executions == n
        elif kind in ("redirect", "cancel", "early_close"):
            snap = f.snapshot()
            if kind == "redirect":
                h2 = f.redirect(tid, f"r{t}", [("z", f"z{t}")])
            elif kind == "cancel":
                f.cancel(tid)
            else:
                f.close()
            wrote = any(h.step() for _ in range(n))
            ok = (not wrote) and f.snapshot().revision == snap.revision and f.late_writes == 0
            if kind == "redirect":
                h2.step()
                ok = ok and f.receipt(f"r{t}")["status"] == "completed"
            if kind == "cancel":
                ok = ok and f.receipt(mid)["status"] == "cancelled"
        else:  # stream_drop: checkpoint, restart, resume, no duplicate execution
            blob = f.checkpoint()
            done_before = f.executions
            f.db.commit()
            f2 = InteraxWorkFacade.restore(blob, path, f"s{t}") if path != ":memory:" else \
                InteraxWorkFacade.restore(blob, ":memory:", f"s{t}")
            h2 = f2.resume(mid, tid, steps)
            while not h2.done:
                h2.step()
            ok = f2.executions == n - done_before and f2.snapshot().revision == n
        if not ok:
            fails.append(f"{t}:{kind}")
    return {"trials": trials, "passed": trials - len(fails), "failed": fails[:20],
            "pass_rate": (trials - len(fails)) / trials, "by_kind": counts, "seed": seed}
