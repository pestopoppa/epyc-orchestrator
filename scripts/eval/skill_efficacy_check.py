#!/usr/bin/env python3
"""EV-10a paired skill-vs-no-skill efficacy check (SkillsBench methodology).

Offline evaluator over *paired* task outcomes: every task is run once WITH the
candidate artifact (skill / agent-file / prompt mutation) and once WITHOUT it.
The report contains:

* aggregate + per-suite paired pass-rate delta (with minus without),
* exact two-sided McNemar test on the discordant pairs (b = with-only wins,
  c = without-only wins),
* token overhead ratio  mean(with_tokens) / mean(without_tokens),
* an explicit negative-delta guard: a suite that regresses beyond the tolerance
  rejects the artifact even if the aggregate improves (SkillsBench 16/84 pattern),
* dev/test split discipline: when both splits are present, BOTH must improve.

Verdict is fail-closed: anything missing/insufficient yields ``REJECT``.

Input: JSONL (or JSON list) records with keys
``task_id``, ``with_pass``, ``without_pass`` and optional ``suite``, ``split``,
``with_tokens``, ``without_tokens``.

Exit codes: 0 ACCEPT, 1 REJECT, 2 input error.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any

SCHEMA_VERSION = "epyc.skill_efficacy_check.v1"
TASK_ID = "EV-10a"

ACCEPT = "ACCEPT"
REJECT = "REJECT"

DEFAULT_ALPHA = 0.05
DEFAULT_MIN_GAIN = 0.0
DEFAULT_MAX_SUITE_REGRESSION = 0.0
DEFAULT_MAX_TOKEN_OVERHEAD = 1.5
DEFAULT_MIN_PAIRS = 10
DEFAULT_SPLITS = ("dev", "test")


class InputError(ValueError):
    """Raised for malformed paired records."""


@dataclass(frozen=True)
class PairedRecord:
    task_id: str
    with_pass: bool
    without_pass: bool
    suite: str = "default"
    split: str | None = None
    with_tokens: float | None = None
    without_tokens: float | None = None


@dataclass
class ArmStats:
    n: int
    with_pass_rate: float
    without_pass_rate: float
    delta: float
    both_pass: int
    with_only: int  # McNemar b
    without_only: int  # McNemar c
    both_fail: int
    mcnemar_p: float
    token_overhead_ratio: float | None


@dataclass
class EfficacyReport:
    verdict: str
    reasons: list[str]
    aggregate: ArmStats
    per_suite: dict[str, ArmStats]
    per_split: dict[str, ArmStats]
    regressed_suites: list[str]
    config: dict[str, Any]
    schema_version: str = SCHEMA_VERSION
    task_id: str = TASK_ID
    notes: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.verdict == ACCEPT

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["accepted"] = self.accepted
        return d


# ---------------------------------------------------------------- statistics


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on discordant pairs)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def token_overhead_ratio(records: Sequence[PairedRecord]) -> float | None:
    """mean(with_tokens) / mean(without_tokens) over pairs with both counts."""
    pairs = [
        (r.with_tokens, r.without_tokens)
        for r in records
        if r.with_tokens is not None and r.without_tokens is not None
    ]
    if not pairs:
        return None
    w = sum(p[0] for p in pairs) / len(pairs)
    wo = sum(p[1] for p in pairs) / len(pairs)
    if wo <= 0:
        return math.inf if w > 0 else 1.0
    return w / wo


def arm_stats(records: Sequence[PairedRecord]) -> ArmStats:
    n = len(records)
    bp = sum(1 for r in records if r.with_pass and r.without_pass)
    b = sum(1 for r in records if r.with_pass and not r.without_pass)
    c = sum(1 for r in records if not r.with_pass and r.without_pass)
    bf = n - bp - b - c
    wr = (bp + b) / n if n else 0.0
    wor = (bp + c) / n if n else 0.0
    return ArmStats(
        n=n,
        with_pass_rate=wr,
        without_pass_rate=wor,
        delta=wr - wor,
        both_pass=bp,
        with_only=b,
        without_only=c,
        both_fail=bf,
        mcnemar_p=mcnemar_exact_p(b, c),
        token_overhead_ratio=token_overhead_ratio(records),
    )


# ---------------------------------------------------------------- parsing


def _as_bool(v: Any, key: str, idx: int) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    raise InputError(f"record {idx}: {key!r} must be bool/0/1, got {v!r}")


def _as_tokens(v: Any, key: str, idx: int) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise InputError(f"record {idx}: {key!r} must be a non-negative number, got {v!r}")
    return float(v)


def parse_records(rows: Iterable[Mapping[str, Any]]) -> list[PairedRecord]:
    out: list[PairedRecord] = []
    seen: set[tuple[str, str, str | None]] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise InputError(f"record {idx}: expected object, got {type(row).__name__}")
        for key in ("task_id", "with_pass", "without_pass"):
            if key not in row:
                raise InputError(f"record {idx}: missing {key!r}")
        task_id = str(row["task_id"])
        suite = str(row.get("suite") or "default")
        split = row.get("split")
        split = None if split is None else str(split)
        ident = (task_id, suite, split)
        if ident in seen:
            raise InputError(f"record {idx}: duplicate pair {ident}")
        seen.add(ident)
        out.append(
            PairedRecord(
                task_id=task_id,
                with_pass=_as_bool(row["with_pass"], "with_pass", idx),
                without_pass=_as_bool(row["without_pass"], "without_pass", idx),
                suite=suite,
                split=split,
                with_tokens=_as_tokens(row.get("with_tokens"), "with_tokens", idx),
                without_tokens=_as_tokens(row.get("without_tokens"), "without_tokens", idx),
            )
        )
    return out


def load_records(path: Path) -> list[PairedRecord]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputError(f"invalid JSON: {exc}") from exc
    else:
        rows = []
        for ln, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise InputError(f"line {ln}: invalid JSON: {exc}") from exc
    return parse_records(rows)


# ---------------------------------------------------------------- verdict


def _group(records: Sequence[PairedRecord], attr: str) -> dict[str, list[PairedRecord]]:
    groups: dict[str, list[PairedRecord]] = {}
    for r in records:
        key = getattr(r, attr)
        if key is None:
            continue
        groups.setdefault(key, []).append(r)
    return dict(sorted(groups.items()))


def evaluate(
    records: Sequence[PairedRecord],
    *,
    alpha: float = DEFAULT_ALPHA,
    min_gain: float = DEFAULT_MIN_GAIN,
    max_suite_regression: float = DEFAULT_MAX_SUITE_REGRESSION,
    max_token_overhead: float | None = DEFAULT_MAX_TOKEN_OVERHEAD,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    require_significance: bool = True,
    required_splits: Sequence[str] = DEFAULT_SPLITS,
    require_tokens: bool = False,
) -> EfficacyReport:
    """Compute the paired efficacy report and fail-closed accept/reject verdict."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if max_suite_regression < 0:
        raise ValueError("max_suite_regression must be >= 0")
    config = {
        "alpha": alpha,
        "min_gain": min_gain,
        "max_suite_regression": max_suite_regression,
        "max_token_overhead": max_token_overhead,
        "min_pairs": min_pairs,
        "require_significance": require_significance,
        "required_splits": list(required_splits),
        "require_tokens": require_tokens,
    }
    agg = arm_stats(records)
    per_suite = {k: arm_stats(v) for k, v in _group(records, "suite").items()}
    per_split = {k: arm_stats(v) for k, v in _group(records, "split").items()}
    reasons: list[str] = []
    notes: list[str] = []

    if agg.n < min_pairs:
        reasons.append(f"insufficient pairs: n={agg.n} < min_pairs={min_pairs}")
    if not agg.delta > min_gain:
        reasons.append(f"aggregate delta {agg.delta:+.4f} not > min_gain {min_gain:+.4f}")
    if require_significance and not agg.mcnemar_p <= alpha:
        reasons.append(f"McNemar p={agg.mcnemar_p:.4g} > alpha={alpha}")

    regressed = [s for s, st in per_suite.items() if st.delta < -max_suite_regression]
    for s in regressed:
        reasons.append(
            f"negative-delta guard: suite {s!r} delta {per_suite[s].delta:+.4f} "
            f"< -{max_suite_regression}"
        )

    ratio = agg.token_overhead_ratio
    if max_token_overhead is not None:
        if ratio is None:
            if require_tokens:
                reasons.append("token counts missing but require_tokens set")
            else:
                notes.append("token overhead not checked: no token counts")
        elif ratio > max_token_overhead:
            reasons.append(
                f"token overhead ratio {ratio:.3f} > max_token_overhead {max_token_overhead}"
            )

    present = [s for s in required_splits if s in per_split]
    if present:
        for s in required_splits:
            if s not in per_split:
                reasons.append(f"split discipline: required split {s!r} missing")
            elif not per_split[s].delta > 0:
                reasons.append(
                    f"split discipline: split {s!r} delta {per_split[s].delta:+.4f} not > 0"
                )
    elif required_splits:
        notes.append("split discipline not applied: no required splits present")

    return EfficacyReport(
        verdict=REJECT if reasons else ACCEPT,
        reasons=reasons,
        aggregate=agg,
        per_suite=per_suite,
        per_split=per_split,
        regressed_suites=regressed,
        config=config,
        notes=notes,
    )


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", type=Path, help="JSONL or JSON list of paired records")
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    p.add_argument("--max-suite-regression", type=float, default=DEFAULT_MAX_SUITE_REGRESSION)
    p.add_argument(
        "--max-token-overhead",
        type=float,
        default=DEFAULT_MAX_TOKEN_OVERHEAD,
        help="max with/without token ratio; <=0 disables",
    )
    p.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    p.add_argument("--no-significance", action="store_true", help="skip McNemar requirement")
    p.add_argument("--require-tokens", action="store_true")
    p.add_argument(
        "--splits",
        default=",".join(DEFAULT_SPLITS),
        help="comma-separated splits that must all improve when present ('' disables)",
    )
    p.add_argument("--output", type=Path, help="write JSON report here")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        records = load_records(args.input)
        report = evaluate(
            records,
            alpha=args.alpha,
            min_gain=args.min_gain,
            max_suite_regression=args.max_suite_regression,
            max_token_overhead=args.max_token_overhead if args.max_token_overhead > 0 else None,
            min_pairs=args.min_pairs,
            require_significance=not args.no_significance,
            required_splits=[s for s in args.splits.split(",") if s.strip()],
            require_tokens=args.require_tokens,
        )
    except (OSError, InputError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
