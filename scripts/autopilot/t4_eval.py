"""Tier 4 (t4.live_work.v1) loader, split, prompt renderer, oracle bridge."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

VALID_T4_SPLITS = ("all", "dev", "holdout")
DEFAULT_RESEARCH_ROOT = "/mnt/raid0/llm/epyc-inference-research"
RESEARCH_VIEW_ROOT = "/mnt/raid0/llm/views/epyc-inference-research-main"
_ORACLE_PATH = Path("scripts/benchmark/t4_live_work/oracles.py")
_RELEASE_MANIFEST = Path(__file__).resolve().parents[2] / "orchestration/t4_release_manifest.json"
_EVALUATE_TASK_FN: Any = None


def default_dataset_path() -> Path:
    return Path(
        os.environ.get(
            "ORCHESTRATOR_T4_DATASET",
            "/mnt/raid0/llm/data/eval/t4_live_work_v1/t4_v1.2.jsonl",
        )
    )


def assign_t4_split(tasks: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    groups: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        groups[str(t.get("archetype", ""))].append(str(t["task_id"]))
    out: dict[str, str] = {}
    for tids in groups.values():
        for idx, tid in enumerate(sorted(tids)):
            out[tid] = "holdout" if idx % 3 == 0 else "dev"
    return out


def render_t4_prompt(task: Mapping[str, Any]) -> str:
    """Render self-contained prompt + frozen context (exact match to t4_live_work/runner.py)."""
    prompt = str(task.get("prompt", ""))
    ctx = task.get("context")
    if not ctx:
        return prompt
    if isinstance(ctx, Mapping):
        parts = [prompt, "\n--- CONTEXT ---"]
        for k, v in ctx.items():
            if isinstance(v, str):
                if v not in prompt:
                    parts.append(f"\n[{k}]\n{v}")
            else:
                parts.append(f"\n[{k}]\n{json.dumps(v, indent=2, sort_keys=True)}")
        return "\n".join(parts) if len(parts) > 2 else prompt
    parts = [prompt]
    seen = {prompt}
    for entry in ctx:
        text = str(entry)
        if text in seen:
            continue
        seen.add(text)
        parts.append(f"\n--- CONTEXT ---\n{text}")
    return "".join(parts) if len(parts) > 1 else prompt


def load_t4_questions(
    dataset_path: Path | str | None = None,
    *,
    split: str = "all",
    n: int = 180,
    seed: int = 42,
    exclude_qids: set[str] | None = None,
    strict_manifest: bool = False,
) -> tuple[list[dict], dict]:
    if split not in VALID_T4_SPLITS:
        raise ValueError(f"invalid T4 split {split!r}; expected one of {VALID_T4_SPLITS}")
    path = Path(dataset_path) if dataset_path else default_dataset_path()
    if not path.is_file():
        raise FileNotFoundError(f"T4 dataset not found: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        releases = json.loads(_RELEASE_MANIFEST.read_text(encoding="utf-8"))["files"]
        if not isinstance(releases, dict):
            raise TypeError("files must be an object")
        names = {path.name, path.resolve().name} & releases.keys()
        for name in sorted(names):
            entry = releases[name]
            if entry["bytes"] != len(raw) or entry["sha256"] != digest:
                raise RuntimeError(f"T4 release manifest mismatch for {path} ({name})")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Could not verify T4 release manifest: {_RELEASE_MANIFEST}") from exc
    if strict_manifest and not names:
        raise RuntimeError(f"T4 dataset is absent from the release manifest: {path}")
    tasks = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    splits = assign_t4_split(tasks)
    excl = set(exclude_qids or ())
    filtered = [
        t
        for t in sorted(tasks, key=lambda t: str(t["task_id"]))
        if (split == "all" or splits[str(t["task_id"])] == split)
        and str(t["task_id"]) not in excl
    ]
    available = len(filtered)
    n = int(n)
    if n < available:
        rng = random.Random(seed)
        by_arch: dict[str, list[dict]] = defaultdict(list)
        for t in filtered:
            by_arch[str(t.get("archetype", ""))].append(t)
        archs = sorted(by_arch)
        shuffled = {a: rng.sample(by_arch[a], len(by_arch[a])) for a in archs}
        picked: list[dict] = []
        while len(picked) < n and any(shuffled.values()):
            for a in archs:
                if shuffled[a] and len(picked) < n:
                    picked.append(shuffled[a].pop())
        filtered = sorted(picked, key=lambda t: str(t["task_id"]))
    questions: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    for t in filtered:
        tid = str(t["task_id"])
        arch = str(t.get("archetype", ""))
        counts[arch] += 1
        questions.append(
            {
                "id": tid,
                "qid": tid,
                "suite": f"t4_{arch}",
                "prompt": render_t4_prompt(t),
                "expected": "",
                "scoring_method": "t4_oracle",
                "scoring_config": {
                    "t4_task": t,
                    "t4_split": splits[tid],
                    "t4_archetype": arch,
                },
                "tier": 4,
            }
        )
    meta = {
        "dataset_path": str(path),
        "dataset_sha256": digest,
        "split": split,
        "available_n": available,
        "actual_n": len(questions),
        "seed": seed,
        "archetype_counts": dict(sorted(counts.items())),
    }
    return questions, meta


def _research_root() -> str:
    override = os.environ.get("ORCHESTRATOR_T4_RESEARCH_ROOT")
    if override is not None:
        return override
    if (Path(RESEARCH_VIEW_ROOT) / _ORACLE_PATH).is_file():
        return RESEARCH_VIEW_ROOT
    return DEFAULT_RESEARCH_ROOT


def _get_evaluate_task():
    if _EVALUATE_TASK_FN is not None:
        return _EVALUATE_TASK_FN
    root = _research_root()
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        from scripts.benchmark.t4_live_work.oracles import evaluate_task
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"T4 oracle unavailable (root={root}): {exc}") from exc
    return evaluate_task


def score_t4_answer(task: Mapping[str, Any], answer: str) -> dict[str, Any]:
    r = _get_evaluate_task()(dict(task), answer)
    passed = bool(r["passed"])
    return {
        "passed": passed,
        "score": float(r.get("score", 1.0 if passed else 0.0)),
        "reason": str(r.get("reason", "")),
        "details": r.get("details") or {},
    }


def _bucket() -> dict[str, float]:
    return {"n": 0, "passed": 0, "score_sum": 0.0}


def _fin(b: Mapping[str, float]) -> dict[str, Any]:
    n = int(b["n"])
    return {
        "n": n,
        "passed": int(b["passed"]),
        "pass_rate": (b["passed"] / n) if n else 0.0,
        "mean_score": (b["score_sum"] / n) if n else 0.0,
    }


def summarize_t4_results(
    results: Sequence[Any], questions: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    meta: dict[str, Mapping[str, Any]] = {}
    for q in questions:
        cfg = q.get("scoring_config") or {}
        for key in (q.get("qid"), q.get("id")):
            if key:
                meta[str(key)] = cfg
    arch: dict[str, dict] = defaultdict(_bucket)
    spl: dict[str, dict] = {"dev": _bucket(), "holdout": _bucket()}
    for r in results:
        qid = str(getattr(r, "qid", "") or getattr(r, "question_id", ""))
        cfg = meta.get(qid) or meta.get(str(getattr(r, "question_id", ""))) or {}
        correct = bool(getattr(r, "correct", False))
        score = getattr(r, "t4_score", None)
        score = float(score) if score is not None else (1.0 if correct else 0.0)
        a = str(cfg.get("t4_archetype", "unknown"))
        s = str(cfg.get("t4_split", ""))
        buckets = [arch[a]] + ([spl[s]] if s in spl else [])
        for b in buckets:
            b["n"] += 1
            b["passed"] += 1 if correct else 0
            b["score_sum"] += score
    return {
        "per_archetype": {a: _fin(b) for a, b in sorted(arch.items())},
        "split_breakdown": {s: _fin(b) for s, b in spl.items()},
    }
