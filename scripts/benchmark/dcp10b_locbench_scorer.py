#!/usr/bin/env python3
"""DCP-10b: Secondary Python ranking cross-check scorer for Loc-Bench V1.

Implements the offline Loc-Bench V1 (``czlll/Loc-Bench_V1``) ranking cross-check
specification from ``handoffs/active/context-and-token-economy.md:111``:

1. Scores ``File Acc@5``, ``File Acc@10``, and ``Function Acc@10`` over
   ``src.context_discovery.discover_candidates`` rankings.
2. Enforces ``max_files >= 10`` fail-closed (rejects ``< 10``).
3. Strips ``.__init__`` suffixes cleanly on both predicted and ground-truth
   function/method identifiers without disturbing ``__init__.py`` paths.
4. Reports ``all`` and ``bug_only`` (post-Oct-2024 cutoff ``2024-10-31``) splits
   side-by-side.
5. Explicitly excludes MULocBench-flagged invalid instances and issue-#24
   instances, recording excluded IDs and counts in result metadata.
6. Generates our own deterministic repo-clustered frozen split hash while
   explicitly refusing ripwire's salted/re-partitioned slice names.
7. Includes a deterministic offline smoke runner over synthetic Python repo
   fixtures proving all controls.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.context_assembly import LineRange  # noqa: E402
from src.context_discovery import DiscoveredHit, discover_candidates  # noqa: E402

DEFAULT_DATASET = "czlll/Loc-Bench_V1"
POST_OCT_2024_CUTOFF = "2024-10-31"
MIN_MAX_FILES = 10
DEFAULT_SPLIT_NAME = "epyc_dcp10b_locbench_v1_frozen"
DEFAULT_SPLIT_SALT = "epyc-dcp10b-locbench-v1"

FORBIDDEN_SLICE_SUBSTRINGS: tuple[str, ...] = ("ripwire", "ctxpack")
FORBIDDEN_SLICE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "ctxpack-a7-v2",
        "ripwire-a7-v2",
        "r1",
        "r2",
        "r3",
        "r4",
        "a7",
        "held-out",
        "heldout_baseline_release",
    }
)

_BUG_CATEGORIES: frozenset[str] = frozenset({"bug", "bug_report", "bug report"})


def validate_max_files(max_files: int) -> int:
    """Fail closed when ``max_files`` is below 10 (cannot evaluate Acc@10)."""
    if isinstance(max_files, bool) or not isinstance(max_files, int):
        raise ValueError(f"max_files must be an int >= {MIN_MAX_FILES}, got {max_files!r}")
    if max_files < MIN_MAX_FILES:
        raise ValueError(
            f"max_files={max_files} violates Loc-Bench Acc@10 floor (must be >= {MIN_MAX_FILES})"
        )
    return max_files


def validate_split_name(name: str, *, kind: str = "split_name") -> str:
    """Refuse ripwire/ctxpack salted or re-partitioned slice names fail-closed."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} must be a non-empty string, got {name!r}")
    cleaned = name.strip()
    lowered = cleaned.lower()
    for token in FORBIDDEN_SLICE_SUBSTRINGS:
        if token in lowered:
            raise ValueError(
                f"refusing ripwire/ctxpack contaminated {kind}={name!r}; "
                "define an independent epyc frozen split instead"
            )
    if lowered in FORBIDDEN_SLICE_EXACT_NAMES:
        raise ValueError(
            f"refusing ripwire re-partitioned slice {kind}={name!r}; "
            "define an independent epyc frozen split instead"
        )
    return cleaned


def normalize_rel_path(path: str) -> str:
    """Normalize repo-relative POSIX path without mangling dot-directories."""
    cleaned = str(path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    while cleaned.startswith("/"):
        cleaned = cleaned[1:]
    return cleaned


def strip_init_suffix(identifier: str) -> str:
    """Strip trailing ``.__init__`` suffix cleanly from a function/method identifier."""
    raw = str(identifier or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        file_part, symbol_part = raw.split(":", 1)
        norm_file = normalize_rel_path(file_part)
        norm_symbol = symbol_part.strip().removesuffix(".__init__")
        return f"{norm_file}:{norm_symbol}" if norm_symbol else norm_file
    return raw.removesuffix(".__init__")


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _parse_created_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    try:
        return datetime.fromisoformat(raw).date()
    except ValueError:
        try:
            return date.fromisoformat(raw[:10])
        except ValueError:
            return None


def is_bug_only_post_cutoff(
    instance: Mapping[str, Any],
    *,
    cutoff_date: str = POST_OCT_2024_CUTOFF,
) -> bool:
    """Return True iff instance is a bug issue strictly after ``cutoff_date`` (2024-10-31)."""
    cutoff = date.fromisoformat(cutoff_date)
    raw_cat = (
        instance.get("category")
        or instance.get("problem_type")
        or instance.get("issue_type")
        or ""
    )
    cat_norm = str(raw_cat).strip().lower()
    if cat_norm not in _BUG_CATEGORIES:
        return False
    created = _parse_created_date(instance.get("created_at"))
    if created is None:
        return False
    return created > cutoff


def _ranges_overlap(a_start: int, a_end: int, ranges: Sequence[LineRange]) -> bool:
    for r in ranges:
        if a_start <= r.end and r.start <= a_end:
            return True
    return False


@dataclass(frozen=True)
class _FunctionSpan:
    qualname: str
    start_line: int
    end_line: int


def _extract_python_functions(source: str) -> list[_FunctionSpan]:
    """Extract Python top-level functions and class methods in source order."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    spans: list[_FunctionSpan] = []

    def _visit_body(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}.{node.name}" if prefix else node.name
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                end = getattr(node, "end_lineno", None) or node.lineno
                spans.append(_FunctionSpan(qualname=qual, start_line=start, end_line=end))
            elif isinstance(node, ast.ClassDef):
                cls_qual = f"{prefix}.{node.name}" if prefix else node.name
                _visit_body(node.body, cls_qual)

    _visit_body(tree.body, "")
    return spans


def extract_ranked_functions_from_hits(
    hits: Sequence[DiscoveredHit],
    file_reader_fn: Callable[[str], str] | None,
) -> list[str]:
    """Derive ranked ``path:qualname`` function predictions from ``discover_candidates`` hits."""
    if file_reader_fn is None:
        return []

    ranked_funcs: list[str] = []
    for hit in hits:
        norm_path = normalize_rel_path(hit.path)
        if not norm_path.endswith(".py"):
            continue
        try:
            source = file_reader_fn(hit.path)
        except Exception:  # noqa: BLE001 - treat unreadable file as zero extracted symbols
            continue
        if not isinstance(source, str) or not source:
            continue

        spans = _extract_python_functions(source)
        if not spans:
            continue

        if hit.line_ranges:
            matched = [
                span
                for span in spans
                if _ranges_overlap(span.start_line, span.end_line, hit.line_ranges)
            ]
            # Preserve rank order: direct hit-range matches first, then remaining file symbols.
            matched_names = {s.qualname for s in matched}
            ordered = matched + [s for s in spans if s.qualname not in matched_names]
        else:
            ordered = spans

        for span in ordered:
            ranked_funcs.append(strip_init_suffix(f"{norm_path}:{span.qualname}"))

    return _dedupe_preserve_order(ranked_funcs)


def rank_instance_with_discover_candidates(
    query: str,
    *,
    code_search_fn: Callable[[str, int], list[DiscoveredHit] | list[dict[str, Any]] | str],
    file_reader_fn: Callable[[str], str] | None = None,
    max_files: int = 10,
    limit: int = 20,
    exclude_by_policy: bool = True,
) -> dict[str, Any]:
    """Run ``discover_candidates`` with ``max_files >= 10`` and emit ranked files/entities."""
    validated_max = validate_max_files(max_files)
    effective_limit = max(int(limit), validated_max)
    hits = discover_candidates(
        query,
        code_search_fn=code_search_fn,
        limit=effective_limit,
        max_files=validated_max,
        exclude_by_policy=exclude_by_policy,
    )
    found_files = _dedupe_preserve_order(normalize_rel_path(hit.path) for hit in hits)
    found_entities = extract_ranked_functions_from_hits(hits, file_reader_fn)
    return {
        "found_files": found_files,
        "found_entities": found_entities,
        "max_files": validated_max,
        "hit_count": len(hits),
    }


def assign_repo_split(
    repo: str,
    *,
    salt: str = DEFAULT_SPLIT_SALT,
    held_out_ratio: float = 0.5,
) -> str:
    """Deterministically assign a repository to ``train`` or ``held_out``."""
    validated_salt = validate_split_name(salt, kind="split_salt")
    if not (0.0 <= held_out_ratio <= 1.0):
        raise ValueError(f"held_out_ratio must be in [0, 1], got {held_out_ratio!r}")
    repo_key = str(repo or "").strip().lower()
    if not repo_key:
        raise ValueError("repo must be a non-empty string for repo-clustered splitting")
    digest = hashlib.sha256(f"{validated_salt}\0{repo_key}".encode("utf-8")).digest()
    unit_val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "held_out" if unit_val < held_out_ratio else "train"


def compute_frozen_split_hash(
    instances: Sequence[Mapping[str, Any]],
    *,
    split_name: str = DEFAULT_SPLIT_NAME,
    split_salt: str = DEFAULT_SPLIT_SALT,
    held_out_ratio: float = 0.5,
) -> dict[str, Any]:
    """Compute our independent deterministic repo-clustered frozen split hash."""
    validated_name = validate_split_name(split_name, kind="split_name")
    validated_salt = validate_split_name(split_salt, kind="split_salt")

    assignments: list[dict[str, str]] = []
    counts = {"train": 0, "held_out": 0}
    for inst in sorted(instances, key=lambda row: str(row.get("instance_id") or "")):
        inst_id = str(inst.get("instance_id") or "").strip()
        repo = str(inst.get("repo") or "").strip()
        if not inst_id or not repo:
            raise ValueError(f"instance missing instance_id or repo: {inst!r}")
        bucket = assign_repo_split(repo, salt=validated_salt, held_out_ratio=held_out_ratio)
        counts[bucket] += 1
        assignments.append({"instance_id": inst_id, "repo": repo.lower(), "split": bucket})

    canonical_payload = json.dumps(
        {
            "split_name": validated_name,
            "split_salt": validated_salt,
            "held_out_ratio": round(held_out_ratio, 6),
            "assignments": assignments,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    split_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    return {
        "split_name": validated_name,
        "split_salt": validated_salt,
        "frozen_split_hash": split_hash,
        "counts": counts,
        "assignments": {row["instance_id"]: row["split"] for row in assignments},
    }


def _classify_exclusion(
    instance: Mapping[str, Any],
    *,
    mulocbench_excluded_ids: frozenset[str],
    issue24_excluded_ids: frozenset[str],
) -> str | None:
    inst_id = str(instance.get("instance_id") or "").strip()
    reason_text = str(instance.get("invalid_reason") or "").strip().lower()
    flags_raw = instance.get("flags") or ()
    flags = {str(f).strip().lower() for f in flags_raw} if isinstance(flags_raw, Iterable) and not isinstance(flags_raw, (str, bytes)) else set()

    if (
        inst_id in mulocbench_excluded_ids
        or bool(instance.get("mulocbench_invalid"))
        or "mulocbench" in reason_text
        or "mulocbench" in flags
        or "mulocbench_invalid" in flags
    ):
        return "mulocbench_invalid"

    if (
        inst_id in issue24_excluded_ids
        or bool(instance.get("issue_24_invalid"))
        or bool(instance.get("issue24_invalid"))
        or bool(instance.get("missing_gt_files"))
        or "issue_24" in reason_text
        or "issue-24" in reason_text
        or "issue24" in reason_text
        or "issue_24" in flags
        or "issue-24" in flags
    ):
        return "issue_24"

    gt_files_raw = instance.get("gt_files")
    if gt_files_raw is None:
        gt_files_raw = instance.get("expected_files")
    if isinstance(gt_files_raw, Sequence) and not isinstance(gt_files_raw, (str, bytes)):
        gt_files = [normalize_rel_path(p) for p in gt_files_raw if str(p).strip()]
    else:
        gt_files = []
    if not gt_files:
        return "issue_24"

    return None


def _acc_at_k(gt_items: Sequence[str], pred_items: Sequence[str], k: int) -> bool:
    gt_set = set(gt_items)
    if not gt_set:
        return False
    return gt_set.issubset(set(pred_items[:k]))


def _score_subset(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    split_name: str,
    split_salt: str,
) -> dict[str, Any]:
    total = len(scored_rows)
    if total == 0:
        split_info = {
            "split_name": validate_split_name(split_name, kind="split_name"),
            "split_salt": validate_split_name(split_salt, kind="split_salt"),
            "frozen_split_hash": hashlib.sha256(b"empty").hexdigest(),
            "counts": {"train": 0, "held_out": 0},
        }
        return {
            "instance_count": 0,
            "file_acc_at_5": 0.0,
            "file_acc_at_10": 0.0,
            "function_acc_at_10": 0.0,
            "file_hits_at_5": 0,
            "file_hits_at_10": 0,
            "function_hits_at_10": 0,
            "function_eligible_count": 0,
            "frozen_split_hash": split_info["frozen_split_hash"],
            "frozen_split_counts": split_info["counts"],
        }

    file_hits_5 = sum(1 for r in scored_rows if r["file_acc_5"])
    file_hits_10 = sum(1 for r in scored_rows if r["file_acc_10"])
    func_rows = [r for r in scored_rows if r["has_gt_functions"]]
    func_eligible = len(func_rows)
    func_hits_10 = sum(1 for r in func_rows if r["func_acc_10"])

    split_info = compute_frozen_split_hash(
        [r["instance"] for r in scored_rows],
        split_name=split_name,
        split_salt=split_salt,
    )

    return {
        "instance_count": total,
        "file_acc_at_5": round(file_hits_5 / total, 6),
        "file_acc_at_10": round(file_hits_10 / total, 6),
        "function_acc_at_10": round(func_hits_10 / func_eligible, 6) if func_eligible else 0.0,
        "file_hits_at_5": file_hits_5,
        "file_hits_at_10": file_hits_10,
        "function_hits_at_10": func_hits_10,
        "function_eligible_count": func_eligible,
        "frozen_split_hash": split_info["frozen_split_hash"],
        "frozen_split_counts": split_info["counts"],
    }


def evaluate_results(
    instances: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    *,
    dataset: str = DEFAULT_DATASET,
    max_files: int = 10,
    cutoff_date: str = POST_OCT_2024_CUTOFF,
    split_name: str = DEFAULT_SPLIT_NAME,
    split_salt: str = DEFAULT_SPLIT_SALT,
    mulocbench_excluded_ids: Iterable[str] = (),
    issue24_excluded_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Score Loc-Bench V1 predictions against ground-truth files and functions.

    Enforces ``max_files >= 10`` fail-closed, rejects ripwire/ctxpack slice names,
    strips ``.__init__`` suffixes cleanly, excludes MULocBench & issue-#24 invalid
    instances with explicit metadata accounting, and reports ``all`` and
    ``bug_only`` splits side-by-side.
    """
    validated_max = validate_max_files(max_files)
    validated_split = validate_split_name(split_name, kind="split_name")
    validated_salt = validate_split_name(split_salt, kind="split_salt")

    muloc_set = frozenset(str(x).strip() for x in mulocbench_excluded_ids if str(x).strip())
    issue24_set = frozenset(str(x).strip() for x in issue24_excluded_ids if str(x).strip())

    excluded_muloc: list[str] = []
    excluded_issue24: list[str] = []
    excluded_reasons: dict[str, str] = {}
    scored_rows: list[dict[str, Any]] = []

    for inst in instances:
        inst_id = str(inst.get("instance_id") or "").strip()
        if not inst_id:
            raise ValueError(f"instance missing instance_id: {inst!r}")

        excl_reason = _classify_exclusion(
            inst,
            mulocbench_excluded_ids=muloc_set,
            issue24_excluded_ids=issue24_set,
        )
        if excl_reason is not None:
            excluded_reasons[inst_id] = excl_reason
            if excl_reason == "mulocbench_invalid":
                excluded_muloc.append(inst_id)
            else:
                excluded_issue24.append(inst_id)
            continue

        pred = predictions_by_id.get(inst_id, {})
        pred_max = pred.get("max_files")
        if pred_max is not None:
            validate_max_files(pred_max)

        raw_pred_files = pred.get("found_files") or pred.get("pred_files") or ()
        raw_pred_funcs = (
            pred.get("found_entities")
            or pred.get("found_functions")
            or pred.get("pred_functions")
            or ()
        )
        pred_files = _dedupe_preserve_order(normalize_rel_path(p) for p in raw_pred_files)
        pred_funcs = _dedupe_preserve_order(strip_init_suffix(fn) for fn in raw_pred_funcs)

        raw_gt_files = inst.get("gt_files") or inst.get("expected_files") or ()
        raw_gt_funcs = (
            inst.get("edit_functions")
            or inst.get("gt_functions")
            or inst.get("expected_functions")
            or ()
        )
        gt_files = _dedupe_preserve_order(normalize_rel_path(p) for p in raw_gt_files)
        gt_funcs = _dedupe_preserve_order(strip_init_suffix(fn) for fn in raw_gt_funcs)

        scored_rows.append(
            {
                "instance": inst,
                "instance_id": inst_id,
                "is_bug_only": is_bug_only_post_cutoff(inst, cutoff_date=cutoff_date),
                "file_acc_5": _acc_at_k(gt_files, pred_files, 5),
                "file_acc_10": _acc_at_k(gt_files, pred_files, 10),
                "has_gt_functions": bool(gt_funcs),
                "func_acc_10": _acc_at_k(gt_funcs, pred_funcs, 10) if gt_funcs else False,
            }
        )

    all_summary = _score_subset(
        scored_rows,
        split_name=f"{validated_split}_all",
        split_salt=validated_salt,
    )
    bug_rows = [r for r in scored_rows if r["is_bug_only"]]
    bug_summary = _score_subset(
        bug_rows,
        split_name=f"{validated_split}_bug_only",
        split_salt=validated_salt,
    )

    all_excluded = sorted(excluded_reasons)
    return {
        "dataset": dataset,
        "max_files": validated_max,
        "cutoff_date": cutoff_date,
        "splits": {
            "all": all_summary,
            "bug_only": bug_summary,
        },
        "side_by_side": {
            "cutoff_date": cutoff_date,
            "all": all_summary,
            "bug_only": bug_summary,
        },
        "metadata": {
            "total_input_instances": len(instances),
            "scored_instance_count": len(scored_rows),
            "bug_only_instance_count": len(bug_rows),
            "init_suffix_stripped": True,
            "max_files_enforced": validated_max,
            "split_name": validated_split,
            "split_salt": validated_salt,
            "exclusions": {
                "total_excluded": len(all_excluded),
                "excluded_ids": all_excluded,
                "mulocbench_invalid": {
                    "count": len(excluded_muloc),
                    "ids": sorted(excluded_muloc),
                },
                "issue_24": {
                    "count": len(excluded_issue24),
                    "ids": sorted(excluded_issue24),
                },
                "per_instance_reasons": excluded_reasons,
            },
        },
    }


def _build_synthetic_fixtures() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, str]],
    dict[str, list[dict[str, Any]]],
]:
    """Construct deterministic in-memory Python repo fixtures for offline smoke checks."""
    files_by_repo: dict[str, dict[str, str]] = {
        "org/alpha": {
            "src/alpha/service.py": (
                "class AuthService:\n"
                "    def __init__(self, secret: str) -> None:\n"
                "        self.secret = secret\n\n"
                "    def verify_token(self, token: str) -> bool:\n"
                "        return bool(token) and token == self.secret\n"
            ),
            "src/alpha/routes.py": (
                "def handle_login(user: str) -> dict:\n"
                "    return {'user': user}\n"
            ),
            "src/alpha/cache.py": "def get_key(k: str) -> str:\n    return k\n",
            "src/alpha/config.py": "def load_cfg() -> dict:\n    return {}\n",
            "src/alpha/errors.py": "class AuthError(Exception):\n    pass\n",
            "src/alpha/metrics.py": "def record_hit(name: str) -> None:\n    pass\n",
            "src/alpha/rate_limit.py": (
                "def allow_request(user_id: str, limit: int = 10) -> bool:\n"
                "    return limit > 0\n"
            ),
            "src/alpha/__init__.py": "from .service import AuthService\n",
        },
        "org/delta": {
            "pkg/delta/parser.py": (
                "class QueryParser:\n"
                "    def __init__(self, strict: bool = True) -> None:\n"
                "        self.strict = strict\n\n"
                "    def parse(self, raw: str) -> list[str]:\n"
                "        return raw.split()\n"
            ),
            "pkg/delta/planner.py": (
                "def build_plan(tokens: list[str]) -> list[str]:\n"
                "    return list(tokens)\n"
            ),
            "pkg/delta/executor.py": (
                "def run_step(step: str) -> str:\n"
                "    return step\n"
            ),
        },
    }

    # Each instance has deterministic ranked search hits so discover_candidates
    # yields exact known rankings:
    # - alpha-bug-1: gold file at rank 1, gold function is AuthService.__init__ (stored without .__init__ in GT)
    # - alpha-bug-2: gold file at rank 7 (misses Acc@5, hits Acc@10; proves max_files>=10)
    # - delta-feat-1: pre-cutoff feature (2024-06-15) -> in `all`, NOT in `bug_only`, gold file rank 2
    # - delta-perf-1: post-cutoff performance (2024-11-12) -> in `all`, NOT in `bug_only`, misses top-10
    # - alpha-muloc-bad: MULocBench flagged invalid -> excluded
    # - delta-issue24-bad: issue-#24 missing GT -> excluded
    hits_by_instance: dict[str, list[dict[str, Any]]] = {
        "alpha-bug-1": [
            {"path": "src/alpha/service.py", "start_line": 2, "end_line": 3, "score": 0.99},
            {"path": "src/alpha/routes.py", "start_line": 1, "end_line": 2, "score": 0.80},
        ],
        "alpha-bug-2": [
            {"path": "src/alpha/routes.py", "start_line": 1, "end_line": 2, "score": 0.95},
            {"path": "src/alpha/cache.py", "start_line": 1, "end_line": 2, "score": 0.90},
            {"path": "src/alpha/config.py", "start_line": 1, "end_line": 2, "score": 0.85},
            {"path": "src/alpha/errors.py", "start_line": 1, "end_line": 2, "score": 0.80},
            {"path": "src/alpha/metrics.py", "start_line": 1, "end_line": 2, "score": 0.75},
            {"path": "src/alpha/service.py", "start_line": 5, "end_line": 6, "score": 0.70},
            {"path": "src/alpha/rate_limit.py", "start_line": 1, "end_line": 2, "score": 0.65},
            {"path": "src/alpha/__init__.py", "start_line": 1, "end_line": 1, "score": 0.60},
        ],
        "delta-feat-1": [
            {"path": "pkg/delta/planner.py", "start_line": 1, "end_line": 2, "score": 0.92},
            {"path": "pkg/delta/parser.py", "start_line": 2, "end_line": 6, "score": 0.88},
        ],
        "delta-perf-1": [
            {"path": "pkg/delta/planner.py", "start_line": 1, "end_line": 2, "score": 0.90},
        ],
        "alpha-muloc-bad": [
            {"path": "src/alpha/service.py", "start_line": 1, "end_line": 3, "score": 0.99},
        ],
        "delta-issue24-bad": [
            {"path": "pkg/delta/parser.py", "start_line": 1, "end_line": 3, "score": 0.99},
        ],
    }

    instances: list[dict[str, Any]] = [
        {
            "instance_id": "alpha-bug-1",
            "repo": "org/alpha",
            "category": "bug",
            "created_at": "2024-11-05T12:00:00Z",
            "query": "AuthService __init__ secret initialization",
            "gt_files": ["src/alpha/service.py"],
            # Ground truth omits .__init__ while AST discovery emits AuthService.__init__
            "edit_functions": ["src/alpha/service.py:AuthService"],
        },
        {
            "instance_id": "alpha-bug-2",
            "repo": "org/alpha",
            "category": "Bug Report",
            "created_at": "2024-11-20T09:30:00Z",
            "query": "allow_request rate limit off by one",
            "gt_files": ["src/alpha/rate_limit.py"],
            "edit_functions": ["src/alpha/rate_limit.py:allow_request"],
        },
        {
            "instance_id": "delta-feat-1",
            "repo": "org/delta",
            "category": "feature",
            "created_at": "2024-06-15T10:00:00Z",
            "query": "QueryParser strict parsing feature",
            "gt_files": ["pkg/delta/parser.py"],
            "edit_functions": ["pkg/delta/parser.py:QueryParser.__init__"],
        },
        {
            "instance_id": "delta-perf-1",
            "repo": "org/delta",
            "category": "performance",
            "created_at": "2024-11-12T15:00:00Z",
            "query": "executor run_step allocation",
            "gt_files": ["pkg/delta/executor.py"],
            "edit_functions": ["pkg/delta/executor.py:run_step"],
        },
        {
            "instance_id": "alpha-muloc-bad",
            "repo": "org/alpha",
            "category": "bug",
            "created_at": "2024-11-14T08:00:00Z",
            "query": "invalid PR mismatch",
            "gt_files": ["src/alpha/service.py"],
            "edit_functions": ["src/alpha/service.py:AuthService"],
            "mulocbench_invalid": True,
        },
        {
            "instance_id": "delta-issue24-bad",
            "repo": "org/delta",
            "category": "bug",
            "created_at": "2024-11-15T08:00:00Z",
            "query": "missing ground truth file",
            "gt_files": [],
            "edit_functions": [],
            "issue_24_invalid": True,
        },
    ]
    return instances, files_by_repo, hits_by_instance


def run_offline_smoke(*, max_files: int = 10) -> dict[str, Any]:
    """Run deterministic offline smoke checks proving every DCP-10b control."""
    validated_max = validate_max_files(max_files)
    instances, files_by_repo, hits_by_instance = _build_synthetic_fixtures()

    predictions: dict[str, dict[str, Any]] = {}
    for inst in instances:
        inst_id = inst["instance_id"]
        repo = inst["repo"]
        repo_files = files_by_repo[repo]
        raw_hits = hits_by_instance[inst_id]

        def _search(_query: str, limit: int, *, _hits: list[dict[str, Any]] = raw_hits) -> list[dict[str, Any]]:
            return _hits[:limit]

        def _read(path: str, *, _files: dict[str, str] = repo_files) -> str:
            return _files[normalize_rel_path(path)]

        predictions[inst_id] = rank_instance_with_discover_candidates(
            inst["query"],
            code_search_fn=_search,
            file_reader_fn=_read,
            max_files=validated_max,
            limit=max(20, validated_max),
        )

    report = evaluate_results(
        instances,
        predictions,
        max_files=validated_max,
    )

    # Verify fail-closed controls explicitly in the smoke output.
    max_files_rejected = False
    try:
        validate_max_files(8)
    except ValueError:
        max_files_rejected = True

    ripwire_slice_rejected = False
    try:
        validate_split_name("ripwire-a7-v2")
    except ValueError:
        ripwire_slice_rejected = True

    report["smoke_controls"] = {
        "max_files_lt_10_rejected": max_files_rejected,
        "ripwire_slice_rejected": ripwire_slice_rejected,
        "init_strip_example": strip_init_suffix("src/alpha/service.py:AuthService.__init__"),
        "init_py_preserved": strip_init_suffix("src/alpha/__init__.py"),
    }
    return report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        rows.append(parsed)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="run deterministic offline fixture smoke")
    parser.add_argument("--instances-jsonl", type=Path, default=None, help="Loc-Bench instances JSONL")
    parser.add_argument("--predictions-jsonl", type=Path, default=None, help="Predictions JSONL")
    parser.add_argument("--max-files", type=int, default=10, help="discover_candidates max_files (>= 10)")
    parser.add_argument("--split-name", default=DEFAULT_SPLIT_NAME, help="frozen split name")
    parser.add_argument("--split-salt", default=DEFAULT_SPLIT_SALT, help="frozen split salt")
    parser.add_argument("--cutoff-date", default=POST_OCT_2024_CUTOFF, help="bug_only cutoff YYYY-MM-DD")
    args = parser.parse_args(argv)

    if args.smoke or (args.instances_jsonl is None and args.predictions_jsonl is None):
        result = run_offline_smoke(max_files=args.max_files)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.instances_jsonl is None or args.predictions_jsonl is None:
        parser.error("both --instances-jsonl and --predictions-jsonl are required outside --smoke")

    instances = _load_jsonl(args.instances_jsonl)
    pred_rows = _load_jsonl(args.predictions_jsonl)
    preds_by_id = {str(r["instance_id"]): r for r in pred_rows if r.get("instance_id")}
    result = evaluate_results(
        instances,
        preds_by_id,
        max_files=args.max_files,
        cutoff_date=args.cutoff_date,
        split_name=args.split_name,
        split_salt=args.split_salt,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
