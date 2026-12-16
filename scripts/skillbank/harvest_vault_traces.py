#!/usr/bin/env python3
"""Wave AK-2: read-only, ceremony-filtered, leak-checked vault trace harvester.

Reads Claude/Codex JSONL under the cloud-llm-vault (and optional Antigravity
summaries via a read-only SQLite handle), strips protocol ceremony, redacts
secrets/PII, rejects benchmark-leaking traces, and classifies high-signal
trajectories for SkillBank distillation. Never writes to the vault or any DB.
The receipt carries aggregate counters only (no raw text).
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "epyc.vault_ceremony_harvest.v1"
DEFAULT_VAULT = "/mnt/raid0/llm/cloud-llm-vault"
DEFAULT_AGY = "/home/node/.gemini/antigravity-cli/conversation_summaries.db"
DEFAULT_POOL = "/mnt/raid0/llm/epyc-inference-research/benchmarks/prompts/question_pool.jsonl"
DEFAULT_OUT = "/mnt/raid0/llm/tmp/vault_clean_trajectories/harvest_20261216.jsonl"
DEFAULT_RECEIPT = "/mnt/raid0/llm/tmp/n26_receipts/vault_ceremony_harvest_20261216.json"
TENANTS = ("host", "epyc", "twyne", "graphene")
HARNESSES = ("claude", "codex")
MAX_TURN_CHARS = 4000
CATEGORIES = ("debugging_recovery", "decomposition", "tool_orchestration", "architecture_tradeoff")

# ---------------------------------------------------------------- redaction
_REDACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), "[REDACTED_PEM]"),
    (re.compile(r"(?i)\b(authorization\s*:\s*)(?:bearer|basic|token)\s+[^\s\"']+"), r"\1[REDACTED_AUTH]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\b(pass(?:word|wd)?|secret|api[_-]?key|token)(\s*[=:]\s*)(?!\[REDACTED)[^\s\"',;]{3,}"),
     r"\1\2[REDACTED_SECRET]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<![\w.])\d{12,19}(?![\w])"), "[REDACTED_NUM]"),
]


def redact_secrets(text: str) -> str:
    return redact_count(text)[0]


def redact_count(text: str) -> tuple[str, int]:
    n = 0
    for pat, rep in _REDACTIONS:
        text, k = pat.subn(rep, text)
        n += k
    return text, n


# ---------------------------------------------------------------- ceremony
_DOC_RE = r"(?:CLAUDE\.md|OPERATING_CONSTRAINTS(?:\.md)?|SESSION_LIFECYCLE(?:\.md)?|BUS_PROTOCOL(?:\.md)?|AGENTS\.md|HANDOFF_PROTOCOL)"
_DOC_MENTION = re.compile(_DOC_RE)
_BLOCK_RE = re.compile(
    r"<(system-reminder|SYSTEM_MESSAGE|system_message|INSTRUCTIONS|environment_context|permissions instructions)>.*?</\1>",
    re.S)
_CHATTER_CMD = re.compile(r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:git\s+status(?:\s+-\S+)*|ls(?:\s+-\S+)*(?:\s+\S+)?|pwd)\s*$")
_ERR_RE = re.compile(r"(Traceback \(most recent|\bError\b|\bFAILED\b|exit code[: ]+[1-9]|AssertionError|Exception|panic:)", re.I)
_EDIT_TOOLS = re.compile(r"\[tool:(?:Edit|Write|MultiEdit|apply_patch|NotebookEdit)\]")
_ARCH_RE = re.compile(r"\b(trade-?offs?|alternatives?|versus|\bvs\.?\b|pros and cons|design decision|architecture)\b", re.I)
_PATH_RE = re.compile(r"[\w./-]+\.(?:py|rs|ts|tsx|js|go|md|yaml|yml|toml|json|sh|cpp|c|h)\b")


def _is_ceremony_turn(t: dict) -> bool:
    txt = t["text"]
    if not txt.strip():
        return True
    if t.get("tool") and _DOC_MENTION.search(txt):
        return True
    if t.get("cmd") is not None and _CHATTER_CMD.match(t["cmd"]):
        return True
    return False


def strip_ceremony(turns: list[dict]) -> tuple[list[dict], dict]:
    """Remove ceremony; turns are dicts with role/text and optional tool/cmd/call_id."""
    raw_chars = sum(len(t.get("text", "")) for t in turns)
    clean: list[dict] = []
    dropped_ids: set[str] = set()
    for t in turns:
        t = dict(t)
        t["text"] = _BLOCK_RE.sub("", t.get("text", "")).strip()
        if t.get("call_id") and t.get("is_result") and t["call_id"] in dropped_ids:
            continue
        # user turn quoting boilerplate doc dumps (long instruction preambles)
        if not t.get("tool") and not t.get("is_result") and _DOC_MENTION.search(t["text"]) \
                and t["text"].lstrip().startswith(("# AGENTS.md", "# CLAUDE.md", "Contents of")):
            t["text"] = ""
        if _is_ceremony_turn(t):
            if t.get("call_id") and t.get("tool"):
                dropped_ids.add(t["call_id"])
            continue
        if t.get("is_result") and _DOC_MENTION.search(t["text"][:300]) and t["text"].lstrip().startswith(("#", "Contents")):
            continue
        clean.append(t)
    clean_chars = sum(len(t["text"]) for t in clean)
    removed = raw_chars - clean_chars
    return clean, {
        "raw_chars": raw_chars, "clean_chars": clean_chars,
        "ceremony_chars_removed": removed,
        "ceremony_reduction_pct": round(100.0 * removed / raw_chars, 2) if raw_chars else 0.0,
        "turns_raw": len(turns), "turns_clean": len(clean),
    }


# ---------------------------------------------------------------- leakage
def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


class LeakageIndex:
    def __init__(self, fingerprints: set[str] | None = None):
        self.fps: set[str] = fingerprints or set()
        self.short = [f for f in self.fps if len(f) < 80]

    @classmethod
    def from_pool(cls, path: str | Path | None) -> "LeakageIndex":
        fps: set[str] = set()
        if path and Path(path).is_file():
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    p = o.get("prompt") or o.get("question") or o.get("text") if isinstance(o, dict) else None
                    if isinstance(p, str):
                        n = _norm(p)[:80]
                        if len(n) >= 20:
                            fps.add(n)
        return cls(fps)

    def leaks(self, turns: list[dict]) -> bool:
        if not self.fps:
            return False
        for t in turns:
            if t.get("tool") or t.get("is_result"):
                continue
            for para in re.split(r"\n+", t["text"]):
                n = _norm(para)
                if len(n) >= 20 and (n[:80] in self.fps or any(f in n for f in self.short)):
                    return True
        return False


# ---------------------------------------------------------------- classify
def classify(clean: list[dict], clean_chars: int) -> list[str]:
    subst = [t for t in clean if len(t["text"]) >= 40]
    if len(subst) < 2 or clean_chars < 400:
        return []
    cats = []
    texts = [t["text"] for t in clean]
    err_idx = [i for i, x in enumerate(texts) if _ERR_RE.search(x)]
    if err_idx and any(_EDIT_TOOLS.search(x) for x in texts[err_idx[0] + 1:]):
        cats.append("debugging_recovery")
    edited = {p for x in texts if _EDIT_TOOLS.search(x) for p in _PATH_RE.findall(x)}
    if len(edited) >= 3:
        cats.append("decomposition")
    if sum(1 for t in clean if t.get("tool")) >= 4:
        cats.append("tool_orchestration")
    if sum(1 for t in clean if not t.get("tool") and not t.get("is_result") and _ARCH_RE.search(t["text"])) >= 1 \
            and any(t["role"] == "assistant" and _ARCH_RE.search(t["text"]) for t in clean):
        cats.append("architecture_tradeoff")
    return cats


# ---------------------------------------------------------------- parsing
def _cap(s: str) -> str:
    return s if len(s) <= MAX_TURN_CHARS else s[:MAX_TURN_CHARS]


def _flat(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(_flat(x) for x in c)
    if isinstance(c, dict):
        for k in ("text", "content", "output"):
            if isinstance(c.get(k), (str, list)):
                return _flat(c[k])
    return ""


def _tool_turn(name: str, args: Any, call_id: str | None) -> dict:
    cmd = None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"raw": args}
    if isinstance(args, dict):
        v = args.get("command") or args.get("cmd")
        if isinstance(v, list):
            v = " ".join(map(str, v))
        cmd = v if isinstance(v, str) else None
        summary = cmd or args.get("file_path") or args.get("path") or json.dumps(args, default=str)[:600]
        if name in ("apply_patch", "Edit", "Write", "MultiEdit"):
            summary = f"{args.get('file_path', '')} {json.dumps(args, default=str)[:600]}"
    else:
        summary = str(args)[:600]
    return {"role": "assistant", "tool": True, "cmd": cmd, "call_id": call_id,
            "text": f"[tool:{name}] {summary}"}


def parse_claude(lines) -> list[dict]:
    turns: list[dict] = []
    for line in lines:
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if o.get("type") not in ("user", "assistant") or not isinstance(o.get("message"), dict):
            continue
        role, c = o["message"].get("role", o["type"]), o["message"].get("content")
        if isinstance(c, str):
            turns.append({"role": role, "text": c})
            continue
        for b in c or []:
            if not isinstance(b, dict):
                continue
            ty = b.get("type")
            if ty == "text":
                turns.append({"role": role, "text": b.get("text", "")})
            elif ty == "tool_use":
                turns.append(_tool_turn(b.get("name", "tool"), b.get("input"), b.get("id")))
            elif ty == "tool_result":
                turns.append({"role": "user", "is_result": True, "call_id": b.get("tool_use_id"),
                              "text": _flat(b.get("content"))})
    return turns


def parse_codex(lines) -> list[dict]:
    turns: list[dict] = []
    for line in lines:
        try:
            o = json.loads(line)
        except ValueError:
            continue
        p = o.get("payload")
        if o.get("type") != "response_item" or not isinstance(p, dict):
            continue
        ty = p.get("type")
        if ty == "message" and p.get("role") in ("user", "assistant"):
            turns.append({"role": p["role"], "text": _flat(p.get("content"))})
        elif ty in ("function_call", "custom_tool_call"):
            turns.append(_tool_turn(p.get("name", "tool"), p.get("arguments", p.get("input")), p.get("call_id")))
        elif ty in ("function_call_output", "custom_tool_call_output"):
            turns.append({"role": "user", "is_result": True, "call_id": p.get("call_id"),
                          "text": _flat(p.get("output"))})
    return turns


def iter_vault_files(root: Path, max_files: int | None) -> Iterator[tuple[str, Path]]:
    seen = 0
    bases = [root / t / h for t in TENANTS for h in HARNESSES] + [root / h for h in HARNESSES]
    iters = [(b.name, iter(sorted(b.rglob("*.jsonl")))) for b in bases if b.is_dir()]
    while iters:
        next_iters = []
        for h, it in iters:
            if max_files is not None and seen >= max_files:
                return
            nxt = next(it, None)
            if nxt is not None:
                seen += 1
                yield h, nxt
                next_iters.append((h, it))
        iters = next_iters


def iter_agy(path: str | None) -> Iterator[list[dict]]:
    if not path or not Path(path).is_file():
        return
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.execute("PRAGMA query_only=1")
        rows = con.execute("SELECT title, preview FROM conversation_summaries").fetchall()
        con.close()
    except sqlite3.Error:
        return
    for title, preview in rows:
        turns = []
        if title:
            turns.append({"role": "user", "text": _cap(str(title))})
        if preview:
            turns.append({"role": "assistant", "text": _cap(str(preview))})
        yield turns


# ---------------------------------------------------------------- main
def harvest(args) -> dict:
    leak = LeakageIndex.from_pool(args.leakage_pool)
    st = {"files_scanned": 0, "sessions_parsed": 0, "raw_chars": 0, "clean_chars": 0,
          "ceremony_chars_removed": 0, "turns_raw": 0, "turns_clean": 0,
          "leakage_rejections": 0, "secret_redactions": 0, "low_signal_dropped": 0,
          "agy_sessions": 0, "high_signal_kept": {c: 0 for c in CATEGORIES}}
    out = None
    if args.output_jsonl:
        Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
        out = open(args.output_jsonl, "w", encoding="utf-8")

    def process(harness: str, turns: list[dict]) -> bool:
        st["sessions_parsed"] += 1
        clean, s = strip_ceremony(turns)
        for k in ("raw_chars", "clean_chars", "ceremony_chars_removed", "turns_raw", "turns_clean"):
            st[k] += s[k]
        if leak.leaks(clean):
            st["leakage_rejections"] += 1
            return True
        cats = classify(clean, s["clean_chars"])
        if not cats:
            st["low_signal_dropped"] += 1
            return True
        safe = []
        for t in clean:
            txt, n = redact_count(_cap(t["text"]))
            st["secret_redactions"] += n
            safe.append({"role": t["role"], "text": txt})
        for c in cats:
            st["high_signal_kept"][c] += 1
        if out:
            out.write(json.dumps({"harness": harness, "categories": cats, "turns": safe}) + "\n")
        return True

    try:
        for h, f in iter_vault_files(Path(args.vault_root), args.max_files):
            if args.max_sessions is not None and st["sessions_parsed"] >= args.max_sessions:
                break
            st["files_scanned"] += 1
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    turns = parse_claude(fh) if h == "claude" else parse_codex(fh)
            except OSError:
                continue
            if turns:
                process(h, turns)
        for turns in iter_agy(args.agy_db):
            if args.max_sessions is not None and st["sessions_parsed"] >= args.max_sessions:
                break
            st["agy_sessions"] += 1
            process("antigravity", turns)
    finally:
        if out:
            out.close()
    raw = st["raw_chars"]
    st["ceremony_reduction_pct"] = round(100.0 * st["ceremony_chars_removed"] / raw, 2) if raw else 0.0
    return {"schema": SCHEMA, **st}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vault-root", default=DEFAULT_VAULT)
    ap.add_argument("--agy-db", default=DEFAULT_AGY)
    ap.add_argument("--leakage-pool", default=DEFAULT_POOL)
    ap.add_argument("--max-files", type=int)
    ap.add_argument("--max-sessions", type=int)
    ap.add_argument("--output-jsonl", default=DEFAULT_OUT)
    ap.add_argument("--output-receipt", default=DEFAULT_RECEIPT)
    a = ap.parse_args(argv)
    rec = harvest(a)
    if a.output_receipt:
        p = Path(a.output_receipt)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
