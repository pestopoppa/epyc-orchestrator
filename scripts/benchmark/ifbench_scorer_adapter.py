#!/usr/bin/env python3
"""CJ-6a: offline, judge-free IFBench strict/loose scorer adapter.

Delegates to the official allenai/IFBench (Apache-2.0) evaluator modules loaded
from the cache dir. No network, no LLM, no sampling. Corpus data (ODC-BY) is
never committed; it lives under /mnt/raid0/llm/cache/ifbench.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("/mnt/raid0/llm/cache/ifbench")
DEFAULT_CORPUS = DEFAULT_ROOT / "data" / "IFBench_test.jsonl"
EXPECTED_SHA256 = "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"
REQUIRED_KEYS = ("key", "prompt", "instruction_id_list", "kwargs")


class IFBenchError(RuntimeError):
    """Fail-closed error for corpus / evaluator problems."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_row(row: Any, idx: int = 0) -> None:
    if not isinstance(row, dict):
        raise IFBenchError(f"row {idx}: not an object")
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        raise IFBenchError(f"row {idx}: missing keys {missing}")
    ids, kw = row["instruction_id_list"], row["kwargs"]
    if not isinstance(row["prompt"], str) or not isinstance(ids, list) or not ids:
        raise IFBenchError(f"row {idx}: bad prompt/instruction_id_list")
    if not all(isinstance(i, str) for i in ids):
        raise IFBenchError(f"row {idx}: instruction ids must be strings")
    if not isinstance(kw, list) or len(kw) != len(ids) or not all(isinstance(k, dict) for k in kw):
        raise IFBenchError(f"row {idx}: kwargs must be list of dicts aligned with instruction_id_list")


def load_corpus(path: Path | str = DEFAULT_CORPUS, expected_sha256: str | None = EXPECTED_SHA256) -> list[dict]:
    """Load + verify corpus. Fails closed on hash mismatch or schema error."""
    path = Path(path)
    if not path.is_file():
        raise IFBenchError(f"corpus not found: {path}")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise IFBenchError(f"corpus SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise IFBenchError(f"row {i}: invalid JSON: {e}") from e
            validate_row(row, i)
            rows.append(row)
    if not rows:
        raise IFBenchError("corpus is empty")
    return rows


def corpus_stats(rows: list[dict]) -> dict:
    ids = [i for r in rows for i in r["instruction_id_list"]]
    return {"prompts": len(rows), "instances": len(ids), "distinct_ids": len(set(ids))}


def load_evaluator(root: Path | str = DEFAULT_ROOT):
    """Import the official evaluation_lib from the cache dir (clear error if absent)."""
    root = Path(root)
    if not (root / "evaluation_lib.py").is_file():
        raise IFBenchError(f"official IFBench evaluator not found under {root}; clone allenai/IFBench there")
    os.environ.setdefault("NLTK_DATA", str(root / "ifbench" / "data"))
    sys.path.insert(0, str(root))
    try:
        return importlib.import_module("evaluation_lib")
    except ImportError as e:
        raise IFBenchError(f"IFBench evaluator dependencies unavailable ({e}); install requirements.txt from {root}") from e
    finally:
        sys.path.remove(str(root))


def score(rows: list[dict], responses: dict[str, str], root: Path | str = DEFAULT_ROOT) -> dict:
    """Strict + loose scoring. `responses` maps prompt key -> response text."""
    lib = load_evaluator(root)
    prompt_to_response = {r["prompt"]: responses[str(r["key"])] for r in rows if str(r["key"]) in responses}
    dispositions = []
    agg = {m: {"p_ok": 0, "p_n": 0, "i_ok": 0, "i_n": 0} for m in ("strict", "loose")}
    for r in rows:
        inp = lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"],
                               prompt=r["prompt"], kwargs=copy.deepcopy(r["kwargs"]))
        entry: dict[str, Any] = {"key": str(r["key"]), "instruction_id_list": r["instruction_id_list"],
                                 "scored": str(r["key"]) in responses}
        for mode, fn in (("strict", lib.test_instruction_following_strict),
                         ("loose", lib.test_instruction_following_loose)):
            inp.kwargs = copy.deepcopy(r["kwargs"])
            out = fn(inp, prompt_to_response)
            entry[mode] = {"follow_all": bool(out.follow_all_instructions),
                           "follow_list": [bool(x) for x in out.follow_instruction_list]}
            a = agg[mode]
            a["p_n"] += 1
            a["p_ok"] += int(out.follow_all_instructions)
            a["i_n"] += len(out.follow_instruction_list)
            a["i_ok"] += sum(out.follow_instruction_list)
        dispositions.append(entry)
    summary = {m: {"prompt_accuracy": a["p_ok"] / a["p_n"] if a["p_n"] else 0.0,
                   "instruction_accuracy": a["i_ok"] / a["i_n"] if a["i_n"] else 0.0,
                   "prompts": a["p_n"], "instructions": a["i_n"]} for m, a in agg.items()}
    return {"summary": summary, "dispositions": dispositions}


def smoke_offline(corpus: Path | str = DEFAULT_CORPUS, root: Path | str = DEFAULT_ROOT) -> dict:
    """Deterministic synthetic responses vs the real corpus; no LLM/GPU."""
    rows = load_corpus(corpus)
    responses = {str(r["key"]): "" if int(r["key"]) % 2 else
                 f"Synthetic deterministic response for {r['key']}. " * 3 for r in rows}
    result = score(rows, responses, root)
    result["corpus"] = corpus_stats(rows)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--responses", help="JSONL with {key, response}")
    ap.add_argument("--smoke-offline", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        if args.smoke_offline:
            result = smoke_offline(args.corpus, args.root)
        elif args.responses:
            rows = load_corpus(args.corpus)
            with open(args.responses, encoding="utf-8") as f:
                resp = {str(j["key"]): j["response"] for j in map(json.loads, filter(str.strip, f))}
            result = score(rows, resp, args.root)
        else:
            ap.error("need --smoke-offline or --responses")
    except IFBenchError as e:
        print(f"IFBenchError: {e}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
