"""Read-only, local T4 archive curator. No teacher or serving endpoint access.

Only user requests become prompts; assistant answers and tool outputs never enter
an evaluation record. Opaque SQLite payloads fail closed rather than being guessed.
Exclusion files are required and malformed exclusions abort before writing output.
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Iterator

from scripts.memory import harvest_harness_skills as hh

_ID_KEYS = {
    "source_id",
    "task_id",
    "trajectory_id",
    "session_id",
    "sessionid",
    "conversation_id",
    "id",
    "question_id",
    "case_id",
    "source_trajectory_ids",
}
_PROMPT_KEYS = {"question", "prompt", "question_text", "input", "objective", "user_prompt"}
_BENCHMARK = re.compile(
    r"\b(?:T[123]|E23|autopilot|benchmark|humaneval|swe[-_ ]?bench|gsm8k|mmlu|eval suite)\b", re.I
)
_CONTEXT = re.compile(
    r"\b(?:continue|as above|previous (?:message|session)|attached|this screenshot|that issue|the plan above)\b",
    re.I,
)
_ENGINEERING = re.compile(
    r"\b(?:fix|debug|implement|design|refactor|investigate|optimi[sz]e|migrat\w*|architect\w*|build|add|create)\b",
    re.I,
)
_ARTIFACT = re.compile(
    r"\b[\w/.-]+\.(?:py|cpp|cc|h|rs|js|ts|tsx|sql|ya?ml|json|sh)\b|`[^`\n]{2,100}`"
)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def identifiers(value) -> set[str]:
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in _ID_KEYS:
                for item in child if isinstance(child, list) else [child]:
                    if isinstance(item, (str, int)):
                        found.add(str(item))
            found.update(identifiers(child))
    elif isinstance(value, list):
        for child in value:
            found.update(identifiers(child))
    return found


def prompt_texts(value) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in _PROMPT_KEYS and isinstance(child, str):
                yield child
            yield from prompt_texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from prompt_texts(child)


def expand_files(patterns: list[str]) -> list[Path]:
    result = set()
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if not matches:
            raise ValueError("exclusion input missing")
        for name in matches:
            path = hh.refuse_opencode(name)
            if not path.is_file():
                raise ValueError("exclusion input is not a file")
            result.add(path)
    return sorted(result)


def exclusions(manifests: list[str], journals: list[str]) -> tuple[set[str], set[str], list[str]]:
    skill_ids, journal_ids, prompts = set(), set(), []
    for patterns, target, is_journal in (
        (manifests, skill_ids, False),
        (journals, journal_ids, True),
    ):
        for path in expand_files(patterns):
            with path.open(encoding="utf-8") as stream:
                values = (
                    [json.loads(line) for line in stream if line.strip()]
                    if path.suffix == ".jsonl"
                    else [json.load(stream)]
                )
            for value in values:
                if not isinstance(value, (dict, list)):
                    raise ValueError("invalid exclusion input")
                target.update(identifiers(value))
                if isinstance(value, list):
                    target.update(str(x) for x in value if isinstance(x, (str, int)))
                if not is_journal:
                    prompts.extend(normalize(p) for p in harvested_prompts(value) if normalize(p))
                if is_journal:
                    prompts.extend(normalize(p) for p in prompt_texts(value) if normalize(p))
    return skill_ids, journal_ids, sorted(set(prompts))


def harvested_prompts(value) -> Iterator[str]:
    if isinstance(value, dict):
        if value.get("role") == "user" and isinstance(value.get("text"), str):
            yield value["text"]
        for child in value.values():
            yield from harvested_prompts(child)
    elif isinstance(value, list):
        for child in value:
            yield from harvested_prompts(child)


def overlaps(prompt: str, excluded: list[str]) -> bool:
    candidate = normalize(prompt)
    tokens = set(candidate.split())
    for other in excluded:
        if candidate in other or other in candidate:
            return True
        words = set(other.split())
        if len(tokens & words) / max(1, min(len(tokens), len(words))) >= 0.8:
            return True
        if (
            2 * min(len(candidate), len(other)) / max(1, len(candidate) + len(other)) >= 0.85
            and SequenceMatcher(None, candidate, other, autojunk=False).ratio() >= 0.85
        ):
            return True
    return False


def sqlite_turns(path: Path) -> tuple[list[dict], set[str]]:
    """Use mode=ro and query_only; support explicit JSON message archives only."""
    path = hh.refuse_opencode(path).resolve()
    if Path(str(path) + "-wal").exists() and Path(str(path) + "-wal").stat().st_size:
        raise ValueError("SQLite archive has an uncheckpointed WAL")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ids = set()
        if "trajectory_meta" in tables:
            for row in conn.execute("SELECT * FROM trajectory_meta"):
                ids.update(identifiers(dict(row)))
        if "messages" not in tables:
            raise ValueError("unsupported opaque SQLite archive")
        columns = {r[1] for r in conn.execute('PRAGMA table_info("messages")')}
        if not {"role", "content"} <= columns or not ({"idx", "id"} & columns):
            raise ValueError("unsupported SQLite message schema")
        order = "idx" if "idx" in columns else "id"
        turns = []
        for row in conn.execute(f'SELECT * FROM messages ORDER BY "{order}"'):
            data = dict(row)
            ids.update(identifiers(data))
            role, content = data["role"], data["content"]
            if role not in {"user", "assistant", "tool_call", "tool_result"} or not isinstance(
                content, str
            ):
                raise ValueError("unsupported SQLite message")
            turns.append({"role": role, "text": content})
        return turns, ids
    finally:
        conn.close()


def read_source(path: Path, harness: str) -> tuple[list[dict], set[str]]:
    if harness == "sqlite":
        return sqlite_turns(path)
    ids = {path.stem, hh.source_hash(path), hh.source_hash(path.resolve())}
    # Strict decoding: a partially corrupt source cannot silently lose exclusions.
    with hh.refuse_opencode(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                ids.update(identifiers(json.loads(line)))
    parser = hh.parse_antigravity_transcript if harness == "antigravity" else hh.parse_vault_jsonl
    return parser(path), ids


def candidate(
    turns: list[dict], source_id: str, *, min_turns=4, max_ceremony=0.15
) -> tuple[dict | None, str]:
    raw_chars = sum(len(t["text"]) for t in turns)
    stripped = 0
    clean = []
    for turn in turns:
        text, removed = hh._strip_ceremony(turn["text"])
        stripped += removed
        # Only user text can be exported. Bound unexported tool/assistant text
        # before the shared redactor (large base64 outputs can be megabytes).
        # Contamination detection still inspects the complete source turn.
        if _BENCHMARK.search(text):
            return None, "dropped_disjoint"
        if turn["role"] != "user":
            text = text[: hh._MAX_TURN_CHARS]
        sanitized = hh.scrub_text(text)
        # Eval tasks with redacted information may be unsolvable: drop, don't guess.
        if sanitized is None or (turn["role"] == "user" and sanitized != text):
            return None, "dropped_privacy"
        if text and not (turn["role"] == "tool_call" and removed):
            clean.append({"role": turn["role"], "text": sanitized})
    if stripped / max(1, raw_chars) > min(max_ceremony, 0.15):
        return None, "dropped_ceremony"
    if len(clean) < min_turns or sum(t["role"] == "tool_call" for t in clean) < 2:
        return None, "dropped_quality"
    # Select a self-contained request after harness setup, never answers or a
    # concatenation of follow-up messages that rely on missing context.
    if _BENCHMARK.search("\n".join(t["text"] for t in clean)):
        return None, "dropped_disjoint"
    prompt, artifacts = "", []
    for turn in clean:
        if turn["role"] != "user":
            continue
        text = turn["text"].strip()
        targets = sorted(set(_ARTIFACT.findall(text)))
        actions = re.findall(
            r"\b(?:test|verify|validate|implement|inspect|debug|design|fix|compare|measure|add|ensure)\w*\b",
            text,
            re.I,
        )
        if (
            180 <= len(text) <= 12000
            and not _CONTEXT.search(text)
            and _ENGINEERING.search(text)
            and targets
            and len(actions) >= 2
        ):
            prompt, artifacts = text, targets
            break
    if not prompt:
        return None, "dropped_quality"
    if hh.contains_ceremony(prompt):
        return None, "dropped_ceremony"
    domain = (
        "architecture"
        if re.search(r"architect|design|migrat", prompt, re.I)
        else (
            "debugging" if re.search(r"bug|debug|error|fail|fix", prompt, re.I) else "engineering"
        )
    )
    signals = [
        {
            "check": "artifact_review",
            "target": item,
            "criterion": "Requested behavior is implemented or analyzed with concrete evidence.",
        }
        for item in artifacts[:12]
    ]
    for clause in re.split(r"(?<=[.!?])\s+|\n+", prompt):
        if _ENGINEERING.search(clause) or re.search(
            r"\b(test|verify|validate|ensure)\w*\b", clause, re.I
        ):
            signals.append(
                {
                    "check": "requested_requirement",
                    "criterion": clause,
                    "evidence_required": "Concrete artifact, analysis, or reproducible verification result.",
                }
            )
    signals.append(
        {
            "check": "verification",
            "criterion": "Supply a reproducible check and observed result for each requested change; explain remaining limitations.",
        }
    )
    return {
        "task_id": "t4_" + hashlib.sha256(normalize(prompt).encode()).hexdigest()[:20],
        "source_id": source_id,
        "prompt": prompt,
        "expected_signals": signals,
        "anti_patterns": [
            "Claims of verification without evidence",
            "Omitting requested constraints or deliverables",
        ],
        "tool_requirements": ["repository_read", "targeted_verification"],
        "domain_tag": domain,
        "complexity_tier": "T4",
    }, "kept"


def curate(
    sources,
    output: Path,
    skill_ids: set[str],
    journal_ids: set[str],
    journal_prompts: list[str],
    *,
    limit=60,
    min_turns=4,
    max_ceremony=0.15,
) -> dict:
    output = output.expanduser().resolve()
    # Outputs are local scratch only; resolving first prevents symlink escapes.
    scratch = Path("/mnt/raid0/llm/tmp").resolve()
    if not output.is_relative_to(scratch):
        raise ValueError("output must be local scratch")
    source_list = list(sources)
    if (
        output in {p.resolve() for _, p in source_list}
        or (output.parent / "manifest.json").exists()
    ):
        raise ValueError("unsafe output destination")
    stats = Counter(
        total_scanned=0,
        kept=0,
        dropped_privacy=0,
        dropped_ceremony=0,
        dropped_disjoint=0,
        dropped_quality=0,
        dropped_unreadable=0,
    )
    domains, records, seen = Counter(), [], list(journal_prompts)
    for harness, path in source_list:
        if len(records) >= limit:
            break
        stats["total_scanned"] += 1
        try:
            hh.refuse_opencode(path)
            ids = {path.stem, hh.source_hash(path), hh.source_hash(path.resolve())}
            if ids & (skill_ids | journal_ids):
                stats["dropped_disjoint"] += 1
                continue
            turns, native_ids = read_source(path, harness)
            if (ids | native_ids) & (skill_ids | journal_ids):
                stats["dropped_disjoint"] += 1
                continue
            rec, status = candidate(
                turns, hh.source_hash(path), min_turns=min_turns, max_ceremony=max_ceremony
            )
            if rec is not None and overlaps(rec["prompt"], seen):
                rec, status = None, "dropped_disjoint"
        except Exception:
            rec, status = None, "dropped_unreadable"
        stats[status] += 1
        if rec is not None:
            seen.append(normalize(rec["prompt"]))
            records.append(rec)
            domains[rec["domain_tag"]] += 1
    hh._private_dir(output.parent)
    # Exclusive creation prevents accidentally replacing an archive or prior suite.
    with output.open("x", encoding="utf-8") as stream:
        os.chmod(output, 0o600)
        for rec in records:
            stream.write(json.dumps(rec) + "\n")
    manifest = {**stats, "domains": dict(domains), "llm_calls": 0}
    manifest_path = output.parent / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        os.chmod(manifest_path, 0o600)
        json.dump(manifest, stream, sort_keys=True)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault-root", default="/mnt/raid0/llm/cloud-llm-vault")
    parser.add_argument("--agy-root")
    parser.add_argument("--antigravity-db", action="append", default=[])
    parser.add_argument("--exclude-skillbank-manifest", nargs="+", required=True)
    parser.add_argument("--exclude-journals", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--min-turns", type=int, default=4)
    parser.add_argument("--max-ceremony", type=float, default=0.15)
    args = parser.parse_args(argv)
    try:
        if args.limit < 1 or args.min_turns < 4 or not 0 <= args.max_ceremony <= 0.15:
            raise ValueError("invalid selection thresholds")
        skill_ids, journal_ids, prompts = exclusions(
            args.exclude_skillbank_manifest, args.exclude_journals
        )
        sources = hh.discover_sources(args.agy_root, None)
        sources.extend(
            ("vault", p)
            for p in sorted(Path(args.vault_root).expanduser().rglob("*.jsonl"))
            if "opencode" not in str(p).lower()
        )
        sources = [("sqlite", p) for p in expand_files(args.antigravity_db)] + sources
        stats = curate(
            sources,
            args.output,
            skill_ids,
            journal_ids,
            prompts,
            limit=args.limit,
            min_turns=args.min_turns,
            max_ceremony=args.max_ceremony,
        )
        print(json.dumps(stats, sort_keys=True))
        return 0
    except Exception:
        # Exception strings can include archive text, credentials, or SQL payloads.
        print(json.dumps({"error_count": 1}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
