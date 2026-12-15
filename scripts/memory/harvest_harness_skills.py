"""Local-only harness-trajectory harvester feeding a staged SkillBank.

Reads Antigravity / Claude Code / Codex transcripts read-only, strips ceremony
spans, scrubs PII/secrets fail-closed, and distills skills through a LOCAL
loopback llama-server (or a mock). Cloud teachers are refused. The live
``sessions/skills.db`` is never touched; output goes to a staged ``--db-dir``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

from orchestration.repl_memory.distillation.pii_seed import SEED_PATTERNS, extract_pii_seed
from src.repl_environment.redaction import redact_credentials

_CEREMONY = re.compile(
    r"claude\.md|bus_protocol|operating_constraints|session_lifecycle|"
    r"\[belief:|handoff_box|serialized_push|pre-push serialization guard|"
    r"refresh_hub_view|\bvidya\b|\btaskset\b|epyc-root|"
    r"\btail\s+--pid\b|\bsleep\s+\d+|<environment_context|"
    r"<user_instructions|<permissions|# agents\.md",
    re.IGNORECASE,
)
_PRIVATE = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z ]+ )?PRIVATE KEY-----"
    r"|\b(?:sk-[A-Za-z0-9_-]+|hf_[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9_-]+|"
    r"AIza[A-Za-z0-9_-]+|(?:AKIA|ASIA)[A-Z0-9]{16})\b"
    r"|\bBearer\s+[^\s\"']+"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|/home/[^/\s\"']+",
    re.IGNORECASE,
)


def refuse_opencode(path: str | Path) -> Path:
    """Reject database paths, including symlinks to them, before opening."""
    path = Path(path).expanduser()
    probe, visited = path, set()
    while probe.is_symlink():
        if probe in visited or "opencode.db" in str(probe).lower():
            raise ValueError("OpenCode databases are not supported")
        visited.add(probe)
        target = probe.readlink()
        probe = target if target.is_absolute() else probe.parent / target
    if any("opencode.db" in str(p).lower() for p in (path, path.resolve(), probe)):
        raise ValueError("OpenCode databases are not supported")
    return path


def contains_ceremony(text: str) -> bool:
    return bool(_CEREMONY.search(text))


def privacy_safe(text: str) -> bool:
    """Check every configured detector after scrubbing; fail closed on errors."""
    try:
        return not (
            _PRIVATE.search(text)
            or extract_pii_seed(text)
            or redact_credentials(text).redacted_count
        )
    except Exception:
        return False


def scrub_text(text: str) -> str | None:
    """Redact known sensitive patterns, returning None on an unsafe post-check."""
    try:
        result = redact_credentials(text).text
        result = _PRIVATE.sub("<REDACTED_PRIVATE>", result)
        for patterns in SEED_PATTERNS.values():
            for pattern, _exceptions in patterns:
                result = pattern.sub("<REDACTED_PRIVATE>", result)
        return result if privacy_safe(result) else None
    except Exception:
        return None


def skill_allowed(skill: object) -> bool:
    """Reject unsafe candidate fields and any detected sensitive content."""
    try:
        values = [getattr(skill, field) for field in ("title", "principle", "when_to_apply")]
        if any(not isinstance(value, str) or contains_ceremony(value) for value in values):
            return False
        payload = str(skill.to_dict())
        return privacy_safe(payload)
    except Exception:
        return False


# ── Teachers (local-only) ────────────────────────────────────────────────────

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_EMBED_DIM = 256
_MAX_TURN_CHARS = 2000


def require_loopback(url: str) -> str:
    """Return ``url`` only if it is an http(s) loopback URL; else ValueError."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname
    except ValueError as exc:
        raise ValueError("invalid teacher URL") from exc
    if parsed.scheme not in ("http", "https") or host not in _LOOPBACK_HOSTS:
        raise ValueError("teacher URL must be loopback (127.0.0.1/localhost)")
    return url


def make_teacher(
    name: str, local_url: str = "http://127.0.0.1:8070", mock_responses=None, timeout: float = 120.0
):
    """Build a local or mock teacher. Cloud teachers (claude/codex) are refused."""
    from orchestration.repl_memory.distillation.teachers import LocalLlamaTeacher, MockTeacher

    if name == "local":
        return LocalLlamaTeacher(
            base_url=require_loopback(local_url), model_id="local-llama", timeout=timeout
        )
    if name == "mock":
        return MockTeacher(responses=mock_responses, model_id="mock-teacher")
    raise ValueError(f"teacher {name!r} refused: only 'local' or 'mock' are permitted")


# ── Readers (read-only) ──────────────────────────────────────────────────────


def _jsonl(path: Path) -> Iterator[dict]:
    path = refuse_opencode(path)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                yield obj


def _text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(t for t in (_text_of(v) for v in value) if t)
    if isinstance(value, dict):
        for key in ("text", "content", "output", "result"):
            if key in value:
                return _text_of(value[key])
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _call_summary(name: Any, args: Any) -> str:
    if not isinstance(args, str):
        args = json.dumps(args, sort_keys=True, default=str)
    return f"{name or 'tool'}: {args}"[:_MAX_TURN_CHARS]


def _turn(role: str, text: str) -> dict:
    return {"role": role, "text": text}


def parse_antigravity_transcript(path: str | Path) -> list[dict]:
    """Parse an Antigravity ``transcript.jsonl`` into normalized turns."""
    turns: list[dict] = []
    for obj in _jsonl(Path(path)):
        role = str(obj.get("role") or obj.get("type") or obj.get("source") or "").lower()
        calls = obj.get("tool_calls") or obj.get("toolCalls") or []
        if isinstance(obj.get("tool_call"), dict):
            calls = [obj["tool_call"]]
        text = _text_of(obj.get("content", obj.get("text", obj.get("message"))))
        if role in ("user", "human", "user_input"):
            turns.append(_turn("user", text))
        elif role in ("assistant", "model", "planner_response", "agent"):
            if text:
                turns.append(_turn("assistant", text))
        elif role in ("tool_result", "tool_response", "tool_output", "tool"):
            turns.append(_turn("tool_result", _text_of(obj.get("output", text))))
        elif role in ("tool_call", "tool_use"):
            turns.append(
                _turn(
                    "tool_call", _call_summary(obj.get("name"), obj.get("args", obj.get("input")))
                )
            )
        for call in calls if isinstance(calls, list) else []:
            if isinstance(call, dict):
                fn = call.get("function") if isinstance(call.get("function"), dict) else call
                turns.append(
                    _turn(
                        "tool_call",
                        _call_summary(
                            fn.get("name"), fn.get("args", fn.get("arguments", fn.get("input")))
                        ),
                    )
                )
    return turns


def parse_vault_jsonl(path: str | Path) -> list[dict]:
    """Parse Claude Code or Codex JSONL into normalized turns."""
    turns: list[dict] = []
    for obj in _jsonl(Path(path)):
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else None
        if payload is not None:  # Codex
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                if role in ("user", "assistant"):
                    turns.append(_turn(role, _text_of(payload.get("content"))))
            elif ptype in ("function_call", "custom_tool_call", "local_shell_call"):
                turns.append(
                    _turn(
                        "tool_call",
                        _call_summary(
                            payload.get("name"),
                            payload.get("arguments", payload.get("input", payload.get("action"))),
                        ),
                    )
                )
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                turns.append(_turn("tool_result", _text_of(payload.get("output"))))
            continue
        otype = obj.get("type")
        if otype == "tool_use":
            turns.append(_turn("tool_call", _call_summary(obj.get("name"), obj.get("input"))))
            continue
        if otype not in ("user", "assistant"):
            continue
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        content = msg.get("content", obj.get("content"))
        if isinstance(content, str):
            turns.append(_turn(otype, content))
            continue
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                turns.append(_turn(otype, _text_of(block.get("text"))))
            elif btype == "tool_use":
                turns.append(
                    _turn("tool_call", _call_summary(block.get("name"), block.get("input")))
                )
            elif btype == "tool_result":
                turns.append(_turn("tool_result", _text_of(block.get("content"))))
    return turns


def _is_legacy(path: Path) -> bool:
    return "08-02" in path.name or any("08-02" in part for part in path.parts[-4:])


def discover_sources(
    agy_root: str | Path | None, vault_root: str | Path | None, limit: int | None = None
) -> list[tuple[str, Path]]:
    """Return ``(harness, path)`` pairs; only globs, never opens files."""
    found: list[tuple[str, Path]] = []
    if agy_root:
        root = Path(agy_root).expanduser()
        for p in sorted(root.glob("brain/*/.system_generated/logs/transcript.jsonl")):
            found.append(("antigravity", p))
    if vault_root:
        root = Path(vault_root).expanduser()
        for project in ("epyc", "twyne"):
            for harness in ("claude", "codex"):
                for p in sorted((root / project / harness).glob("**/*.jsonl")):
                    if not _is_legacy(p.relative_to(root)):
                        found.append((harness, p))
    found = [(h, refuse_opencode(p)) for h, p in found if "opencode.db" not in str(p).lower()]
    return found[:limit] if limit else found


# ── Ceremony strip + privacy pipeline ────────────────────────────────────────


def _strip_ceremony(text: str) -> tuple[str, int]:
    """Drop ceremony lines from ``text``; return (kept_text, stripped_chars)."""
    if not contains_ceremony(text):
        return text, 0
    kept, stripped = [], 0
    for line in text.splitlines():
        if contains_ceremony(line):
            stripped += len(line)
        else:
            kept.append(line)
    return "\n".join(kept).strip(), stripped


def source_hash(path: str | Path) -> str:
    return hashlib.sha256(str(path).encode("utf-8", "replace")).hexdigest()[:16]


def harvest_file(
    path: str | Path,
    harness: str,
    *,
    min_tool_calls: int = 3,
    max_ceremony_ratio: float = 0.65,
    zero_ceremony_only: bool = False,
) -> tuple[dict | None, str]:
    """Harvest one transcript. Returns ``(record_or_None, status)``."""
    path = refuse_opencode(path)
    turns = (
        parse_antigravity_transcript(path) if harness == "antigravity" else parse_vault_jsonl(path)
    )
    raw_chars = sum(len(t["text"]) for t in turns)
    stripped_chars = 0
    kept: list[dict] = []
    for t in turns:
        text, stripped = _strip_ceremony(t["text"])
        stripped_chars += stripped
        if t["role"] == "tool_call" and stripped:
            continue  # ceremony tool call: not productive
        if text:
            kept.append(_turn(t["role"], text[:_MAX_TURN_CHARS]))
    ratio = stripped_chars / max(raw_chars, 1)
    limit = 0.0 if zero_ceremony_only else max_ceremony_ratio
    if ratio > limit:
        return None, "dropped_ceremony"
    tool_count = sum(1 for t in kept if t["role"] == "tool_call")
    if tool_count < min_tool_calls:
        return None, "dropped_low_tool"
    sanitized = []
    for t in kept:
        clean = scrub_text(t["text"])
        if clean is None:
            return None, "dropped_privacy"
        sanitized.append(_turn(t["role"], clean))
    results = [t["text"] for t in sanitized if t["role"] == "tool_result"]
    failed = bool(results) and re.search(r"traceback|error|failed|exception", results[-1], re.I)
    return {
        "source_id": source_hash(path),
        "harness": harness,
        "tool_count": tool_count,
        "ceremony_ratio": round(ratio, 4),
        "sanitized_turns": sanitized,
        "outcome": "failure" if failed else "success",
    }, "kept"


def harvest(sources: Iterable[tuple[str, Path]], **kw) -> tuple[list[dict], dict]:
    stats = {
        "files_scanned": 0,
        "kept": 0,
        "dropped_ceremony": 0,
        "dropped_low_tool": 0,
        "dropped_privacy": 0,
        "mean_ceremony_ratio": 0.0,
    }
    records, ratios = [], []
    for harness, path in sources:
        stats["files_scanned"] += 1
        try:
            rec, status = harvest_file(path, harness, **kw)
        except Exception:  # unreadable/refused file: fail closed on privacy
            rec, status = None, "dropped_privacy"
        if status != "kept":
            stats[status] += 1
            continue
        stats["kept"] += 1
        ratios.append(rec["ceremony_ratio"])
        records.append(rec)
    stats["mean_ceremony_ratio"] = round(sum(ratios) / len(ratios), 4) if ratios else 0.0
    return records, stats


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


# ── Distillation into a staged SkillBank ─────────────────────────────────────


class _HashEmbedder:
    """Deterministic bag-of-words 256-d embedder for the mock teacher path."""

    def embed_text(self, text: str, side: str | None = None):
        import numpy as np

        vec = np.zeros(_EMBED_DIM, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % _EMBED_DIM] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec


_MAX_SUMMARY_CHARS = 3000
_DONE_FILE = "distilled_sources.json"


def trajectory_skill_type(rec: dict) -> str:
    """Classify observed structure; teacher labels cannot override this decision."""
    turns = rec.get("sanitized_turns", [])
    error_seen = False
    for turn in turns:
        text = str(turn.get("text", ""))
        if turn.get("role") == "tool_result":
            if re.search(r"\b(error|failed|exception|traceback)\b", text, re.I):
                error_seen = True
            elif error_seen and re.search(r"\b(ok|passed|success|fixed|done)\b", text, re.I):
                return "failure_lesson"
    if rec.get("outcome") == "failure":
        return "failure_lesson"
    prose = "\n".join(t["text"] for t in turns if t.get("role") in ("user", "assistant"))
    if re.search(r"\b(plan|parallel|fanout|subtasks?|decompos\w*)\b", prose, re.I) and (
        len(re.findall(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s", prose)) >= 2
        or re.search(r"\b(parallel|fanout|subtasks?)\b", prose, re.I)
    ):
        return "decomposition"
    if sum(t.get("role") == "tool_call" for t in turns) >= 2:
        return "tool_use"
    return "routing"


def _multi_type_bank(bank_class, **kwargs):
    """Instantiate a SkillBank supporting multi-type procedural skills."""
    return bank_class(**kwargs)


def _to_pipeline_trajectory(rec: dict, max_chars: int = _MAX_SUMMARY_CHARS) -> dict | None:
    # Archive skills must never learn benchmark answers, even when a caller
    # bypasses harvest_file and supplies pre-harvested records directly.
    if "evaluator_provenance" in rec:
        return None
    if re.search(
        r"\b(?:autopilot|benchmark|humaneval|swe[-_ ]?bench|gsm8k|mmlu)\b",
        "\n".join(str(t.get("text", "")) for t in rec.get("sanitized_turns", [])),
        re.I,
    ):
        return None
    turns = []
    for t in rec.get("sanitized_turns", []):
        clean = scrub_text(str(t.get("text", "")))
        if clean is None:
            return None
        turns.append(f"{t.get('role')}: {clean}")
    objective = next((x[6:] for x in turns if x.startswith("user: ")), "")[:500]
    steps: list[str] = []
    budget = max_chars - len(objective)
    for line in turns[:40]:
        if budget <= 0:
            break
        line = line[: min(300, budget)]
        steps.append(line)
        budget -= len(line)
    return {
        "task_id": rec["source_id"],
        "task_type": "harness_" + str(rec.get("harness", "unknown")),
        "objective": objective,
        "routing_decision": rec.get("harness", "unknown"),
        "outcome": rec.get("outcome", "success"),
        "steps": steps,
        "procedural_type": trajectory_skill_type(rec),
    }


class _Locked:
    """Serialize every method call on a wrapped non-thread-safe object."""

    def __init__(self, obj: Any, lock: threading.Lock):
        self._obj, self._lock = obj, lock

    def __getattr__(self, name: str):
        attr = getattr(self._obj, name)
        if not callable(attr):
            return attr

        def call(*a, **kw):
            with self._lock:
                return attr(*a, **kw)

        return call


def _load_done(db_dir: Path) -> set[str]:
    try:
        data = json.loads((db_dir / _DONE_FILE).read_text())
        return {str(x) for x in data} if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def _save_done(db_dir: Path, done: set[str]) -> None:
    tmp = db_dir / (_DONE_FILE + ".tmp")
    tmp.write_text(json.dumps(sorted(done)))
    os.chmod(tmp, 0o600)
    os.replace(tmp, db_dir / _DONE_FILE)


_MOCK_RESPONSE = json.dumps(
    [
        {
            "title": "Verify changes with targeted tests",
            "skill_type": "routing",
            "principle": "Run the narrowest relevant test after each edit before widening scope.",
            "when_to_apply": "Whenever a code change is made during a multi-step task.",
            "task_types": ["*"],
            "source_outcome": "success",
        }
    ]
)


def _ensure_wildcard(skill: object) -> None:
    """Keep specific task_types but add '*' so SkillRetriever matches any task type."""
    tts = list(getattr(skill, "task_types", None) or [])
    if "*" not in tts:
        tts.append("*")
        skill.task_types = tts


def distill_trajectories(
    trajectories: list[dict],
    db_dir: str | Path,
    teacher_name: str = "mock",
    local_url: str = "http://127.0.0.1:8070",
    teacher: Any = None,
    *,
    batch_size: int = 5,
    max_trajectories: int | None = None,
    concurrency: int = 4,
    per_call_timeout: float = 120.0,
) -> dict:
    """Incrementally distill trajectories into a staged SkillBank under ``db_dir``.

    Each batch runs up to ``concurrency`` teacher calls in parallel (bank and
    embedder access serialized), then flushes the bank and the resume ledger.
    """
    from orchestration.repl_memory.distillation.pipeline import DistillationPipeline
    from orchestration.repl_memory.skill_bank import DEFAULT_SKILLBANK_PATH, SkillBank

    db_dir = Path(db_dir).expanduser()
    if db_dir.resolve() == Path(DEFAULT_SKILLBANK_PATH).resolve():
        raise ValueError("refusing to write into the live SkillBank directory")
    if teacher_name == "local" and teacher is None:
        require_loopback(local_url)
    _private_dir(db_dir)
    batch_size, concurrency = max(1, batch_size), max(1, concurrency)
    done = _load_done(db_dir)
    pending = [r for r in trajectories if str(r.get("source_id")) not in done]
    skipped = len(trajectories) - len(pending)
    if max_trajectories is not None:
        pending = pending[: max(0, max_trajectories)]

    shared_teacher = (
        teacher
        if teacher is not None
        else make_teacher(
            teacher_name,
            local_url,
            [f"```json\n{_MOCK_RESPONSE}\n```"] * (len(pending) + 3),
            timeout=per_call_timeout,
        )
    )
    probe = shared_teacher
    is_mock = getattr(probe, "model_id", "") == "mock-teacher"
    if is_mock:
        embedder = _HashEmbedder()
    else:
        from orchestration.repl_memory.embedder import EmbeddingConfig, TaskEmbedder

        embedder = TaskEmbedder(EmbeddingConfig(truncate_dim=_EMBED_DIM, use_fallback=False))
    lock = threading.Lock()
    counts = {"rejected": 0, "proposed": 0, "stored": 0, "batches": 0}

    def gate(skill) -> bool:
        ok = skill_allowed(skill)
        if not ok:
            with lock:
                counts["rejected"] += 1
            return False
        _ensure_wildcard(skill)
        return True

    bank = _multi_type_bank(
        SkillBank, db_path=db_dir / "skills.db", faiss_path=db_dir, embedding_dim=_EMBED_DIM
    )
    bank._conn.close()  # reopen shareable across worker threads (all access is locked)
    bank._conn = sqlite3.connect(str(bank.db_path), check_same_thread=False)
    bank._conn.row_factory = sqlite3.Row
    locked_bank = _Locked(bank, lock)
    locked_embedder = _Locked(embedder, lock)

    class ProceduralPipeline(DistillationPipeline):
        async def _distill_category(self, trajectories, skill_type, *args, **kwargs):
            kind = trajectories[0]["procedural_type"]
            original = self.teacher

            class ProceduralTeacher:
                model_id = original.model_id

                async def distill(self, prompt, **kw):
                    if kind != "routing":
                        prompt = (
                            f"Extract actionable {kind} skills from these sanitized trajectories. "
                            "Return JSON array: title, principle, when_to_apply, task_types "
                            "(include '*'), source_outcome and skill_type. Ground principles "
                            "in observed steps; omit secrets and ceremony.\n"
                            + json.dumps(trajectories)
                        )
                    return await original.distill(prompt, **kw)

            self.teacher = ProceduralTeacher()
            try:
                return await super()._distill_category(trajectories, skill_type, *args, **kwargs)
            finally:
                self.teacher = original

        def _raw_to_skill(self, raw, default_skill_type, source_trajectories, **kwargs):
            skill = super()._raw_to_skill(raw, default_skill_type, source_trajectories, **kwargs)
            skill.skill_type = source_trajectories[0]["procedural_type"]
            return skill

    async def _run_all() -> int:
        semaphore = asyncio.Semaphore(concurrency)

        async def work(rec: dict) -> tuple[str, Any]:
            if rec.get("ceremony_ratio", 0.0) > 0.15:
                return str(rec.get("source_id")), None
            traj = _to_pipeline_trajectory(rec)
            if traj is None:
                return str(rec.get("source_id")), None
            pipe = ProceduralPipeline(
                shared_teacher, locked_bank, embedder=locked_embedder, admission_prefilter=gate
            )
            try:
                async with semaphore:
                    return str(rec["source_id"]), await pipe.run([traj])
            except Exception:
                return str(rec["source_id"]), None

        try:
            for i in range(0, len(pending), batch_size):
                batch = pending[i : i + batch_size]
                for sid, report in await asyncio.gather(*(work(rec) for rec in batch)):
                    if report is None:
                        continue
                    counts["proposed"] += report.skills_proposed
                    counts["stored"] += report.skills_stored
                    if not report.errors:
                        done.add(sid)
                with lock:
                    store = bank._embedding_store
                    if store is not None:
                        store.save()
                    bank._conn.commit()
                _save_done(db_dir, done)
                counts["batches"] += 1
            return bank.count(include_deprecated=True)
        finally:
            close = getattr(shared_teacher, "close", None)
            if close:
                try:
                    await close()
                except Exception:
                    pass

    try:
        rows = asyncio.run(_run_all())
    finally:
        bank.close()
    os.chmod(db_dir, 0o700)
    return {
        "distilled": counts["proposed"],
        "accepted": counts["stored"],
        "rejected_ceremony_or_privacy": counts["rejected"],
        "db_rows": rows,
        "skipped_resumed": skipped,
        "batches": counts["batches"],
    }


# ── Inspect / promote ────────────────────────────────────────────────────────

_FILES = ("skills.db", "skill_embeddings.faiss", "skill_id_map.npy")


def inspect_db(db_dir: str | Path) -> dict:
    """Read-only anonymized summary: row count, type histogram, safe sample titles."""
    path = Path(db_dir).expanduser() / "skills.db"
    if not path.is_file():
        raise ValueError("skills.db not found")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT skill_type, title FROM skills").fetchall()
    finally:
        conn.close()
    by_type: dict[str, int] = {}
    for t, _ in rows:
        by_type[str(t)] = by_type.get(str(t), 0) + 1
    titles = []
    for _, title in rows:
        if isinstance(title, str) and not contains_ceremony(title) and privacy_safe(title):
            titles.append(title[:80])
        if len(titles) >= 5:
            break
    return {"db_rows": len(rows), "by_type": by_type, "sample_titles": titles}


def _verify_staged(src: Path) -> int:
    import numpy as np

    from orchestration.repl_memory import skill_bank as bank_module

    Skill = bank_module.Skill
    supported_types = set(bank_module.SKILL_TYPES)

    for name in _FILES:
        if not (src / name).is_file():
            raise ValueError(f"staged {name} missing")
    conn = sqlite3.connect(f"file:{src / 'skills.db'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM skills").fetchall()
        for row in rows:
            data = dict(row)
            if data.get("skill_type") not in supported_types:
                raise ValueError(
                    "multi-type staged banks require production SkillBank type support before promotion"
                )
            try:
                skill = Skill.from_dict(
                    {k: v for k, v in data.items() if k in Skill.__dataclass_fields__}
                )
            except Exception:
                skill = SimpleNamespace(**data, to_dict=lambda d=data: d)
            if not skill_allowed(skill):
                raise ValueError("staged DB contains a row failing skill_allowed")
    finally:
        conn.close()
    import faiss

    index = faiss.read_index(str(src / "skill_embeddings.faiss"))
    id_map = np.load(src / "skill_id_map.npy", allow_pickle=True)  # store writes object array
    if index.d != _EMBED_DIM:
        raise ValueError("staged FAISS dim != 256")
    if index.ntotal != len(id_map):
        raise ValueError("staged FAISS / id_map count mismatch")
    if index.ntotal > len(rows):
        raise ValueError("staged FAISS has more vectors than skills.db rows")
    return len(rows)


def promote(src_dir: str | Path, dst_dir: str | Path) -> dict:
    """Verify a staged bank then atomically swap it into ``dst_dir`` (server idle)."""
    src, dst = Path(src_dir).expanduser(), Path(dst_dir).expanduser()
    n = _verify_staged(src)
    dst.mkdir(parents=True, exist_ok=True)
    backup = None
    existing = [f for f in _FILES if (dst / f).is_file()]
    if existing:
        backup = dst / ("skillbank_backup_" + datetime.now().strftime("%Y%m%dT%H%M%S%f"))
        _private_dir(backup)
        for f in existing:
            shutil.copy2(dst / f, backup / f)
    tmps = []
    try:
        for f in _FILES:
            tmp = dst / (f + ".promote.tmp")
            shutil.copyfile(src / f, tmp)
            tmps.append((tmp, dst / f))
        for tmp, final in tmps:
            os.replace(tmp, final)
    finally:
        for tmp, _ in tmps:
            if tmp.exists():
                tmp.unlink()
    return {"promoted": n, "backup_dir": str(backup) if backup else None}


# ── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "harvest"):
        sp = sub.add_parser(name)
        sp.add_argument("--agy-root", default=None)
        sp.add_argument("--vault-root", default=None)
        sp.add_argument("--limit", type=int, default=None)
        sp.add_argument("--min-tool-calls", type=int, default=3)
        sp.add_argument("--max-ceremony-ratio", type=float, default=0.15)
        sp.add_argument("--zero-ceremony-only", action="store_true")
        if name == "harvest":
            sp.add_argument("--out-dir", required=True)
    dp = sub.add_parser("distill")
    dp.add_argument("--trajectories", required=True)
    dp.add_argument("--db-dir", required=True)
    dp.add_argument("--teacher", default="local")
    dp.add_argument("--local-url", default="http://127.0.0.1:8070")
    dp.add_argument("--batch-size", type=int, default=5)
    dp.add_argument("--max-trajectories", type=int, default=None)
    dp.add_argument("--concurrency", type=int, default=4)
    dp.add_argument("--timeout", "--per-call-timeout", dest="per_call_timeout", type=float, default=120.0)
    ip = sub.add_parser("inspect")
    ip.add_argument("--db-dir", required=True)
    pp = sub.add_parser("promote")
    pp.add_argument("--src-dir", required=True)
    pp.add_argument("--dst-dir", required=True)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "inspect":
            print(json.dumps(inspect_db(args.db_dir)))
            return 0
        if args.cmd == "promote":
            print(json.dumps(promote(args.src_dir, args.dst_dir)))
            return 0
        if args.cmd == "distill":
            if "sessions" in Path(args.db_dir).expanduser().resolve().parts:
                raise ValueError("refusing to distill into a live sessions/ directory")
            if args.teacher == "local":
                require_loopback(args.local_url)
            else:
                make_teacher(args.teacher, args.local_url)  # raises for cloud names
            recs = list(_jsonl(Path(args.trajectories)))
            print(
                json.dumps(
                    distill_trajectories(
                        recs,
                        args.db_dir,
                        args.teacher,
                        args.local_url,
                        batch_size=args.batch_size,
                        max_trajectories=args.max_trajectories,
                        concurrency=args.concurrency,
                        per_call_timeout=args.per_call_timeout,
                    )
                )
            )
            return 0
        sources = discover_sources(args.agy_root, args.vault_root, args.limit)
        records, stats = harvest(
            sources,
            min_tool_calls=args.min_tool_calls,
            max_ceremony_ratio=args.max_ceremony_ratio,
            zero_ceremony_only=args.zero_ceremony_only,
        )
        if args.cmd == "harvest":
            out = _private_dir(Path(args.out_dir).expanduser())
            with open(out / "trajectories.jsonl", "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
            (out / "stats.json").write_text(json.dumps(stats))
        print(json.dumps(stats))
        return 0
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
