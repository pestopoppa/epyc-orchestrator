#!/usr/bin/env python3
"""Offline MemT ``eval_v2.py`` dswap/dzero (``warn_mode_bias``) memory-bias audit.

MEM-DSWAP-BIAS-AUDIT-1. Pure offline, zero inference / zero network. Produces the
audit JSON for a memory system (MemT ``memt.gguf`` or any MemRL-style memory) from:

1. **Recall rows** (JSONL): one row per frozen test episode with the outcome under
   three memory arms -- ``live`` (correct state), ``empty`` (zero state) and
   ``swapped`` (partner episode's state). Each arm is either a precomputed
   ``<arm>_correct`` bool or a free-text ``<arm>_answer`` scored against ``gold``
   with a clean-room ``judge_fixed``-style boundary matcher (NFKC + digit-edge +
   ASCII-word-edge, so ``"4"`` does not match inside ``"24"``). Optional
   ``<arm>_nll`` triples enable the per-item NLL check.
2. **GGUF tensor inventory** (``--gguf``): minimal header parser (GGUF v2/v3) that
   counts ggml tensor types; type ids outside the known CPU+HIP set are
   reported as unsupported.
3. **Op manifest** (``--ops-manifest``): JSON list of graph ops with the backends
   that implement them; ops with no CPU and no HIP/ROCm implementation are
   counted as CUDA-only.

Metrics (``eval_v2.py`` contract, accuracies computed with exact fractions):

* ``dzero = live_acc - empty_acc``; ``stop_on_futility`` when ``dzero < +30 pp``.
* ``dswap = live_acc - swapped_acc``; ``warn_mode_bias`` when ``dswap < +15 pp``.
* NLL: ``mz = mean(empty_nll - live_nll)``, ``ms = mean(swapped_nll - live_nll)``;
  ``warn_mode_bias`` when ``mz > 0.5 and ms / mz < 0.15``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any, BinaryIO
import unicodedata

SCHEMA_VERSION = "epyc.mem_dswap_bias_audit.v1"
TASK_ID = "MEM-DSWAP-BIAS-AUDIT-1"
ARMS = ("live", "empty", "swapped")

DEFAULT_MIN_DZERO = Fraction(30, 100)
DEFAULT_MIN_DSWAP = Fraction(15, 100)
DEFAULT_MIN_NLL_DZERO = 0.5
DEFAULT_MIN_NLL_RATIO = 0.15

EXIT_PASS = 0
EXIT_WARN = 1
EXIT_BLOCKED = 2
EXIT_FUTILITY = 3


class AuditInputError(ValueError):
    """Raised on malformed audit inputs (fail-closed)."""


# ------------------------------------------------------------------ judge_fixed
_DIGIT = re.compile(r"[0-9]")
_ASCII_WORD = re.compile(r"[0-9a-z]")


def normalize_text(text: str) -> str:
    """NFKC + casefold + whitespace collapse."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _boundary_pattern(needle: str) -> re.Pattern[str]:
    body = re.escape(needle)
    first, last = needle[0], needle[-1]
    if _DIGIT.match(first):
        body = r"(?<![0-9])" + body
    elif _ASCII_WORD.match(first):
        body = r"(?<![0-9a-z])" + body
    if _DIGIT.match(last):
        body = body + r"(?![0-9])"
    elif _ASCII_WORD.match(last):
        body = body + r"(?![0-9a-z])"
    return re.compile(body)


def judge_fixed(answer: str | None, gold: str | Sequence[str]) -> bool:
    """Boundary-safe containment match of any gold alternative inside ``answer``."""
    if answer is None:
        return False
    golds = [gold] if isinstance(gold, str) else list(gold)
    hay = normalize_text(str(answer))
    if not hay:
        return False
    for g in golds:
        needle = normalize_text(str(g))
        if needle and _boundary_pattern(needle).search(hay):
            return True
    return False


# ------------------------------------------------------------------ recall rows
@dataclass(frozen=True)
class EpisodeOutcome:
    episode_id: str
    correct: Mapping[str, bool]
    nll: Mapping[str, float] | None = None


def _as_bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise AuditInputError(f"{where}: expected bool, got {value!r}")


def _as_finite_float(value: Any, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise AuditInputError(f"{where}: expected number, got {value!r}") from exc
    if out != out or out in (float("inf"), float("-inf")):
        raise AuditInputError(f"{where}: non-finite NLL {value!r}")
    return out


def parse_outcome(row: Mapping[str, Any], index: int = 0) -> EpisodeOutcome:
    """Coerce one recall row into an :class:`EpisodeOutcome`."""
    if not isinstance(row, Mapping):
        raise AuditInputError(f"row {index}: expected object")
    eid = str(row.get("episode_id", f"row_{index}"))
    where = f"episode {eid}"
    correct: dict[str, bool] = {}
    for arm in ARMS:
        if f"{arm}_correct" in row:
            correct[arm] = _as_bool(row[f"{arm}_correct"], f"{where}.{arm}_correct")
        elif f"{arm}_answer" in row:
            if "gold" not in row:
                raise AuditInputError(f"{where}: {arm}_answer given without gold")
            correct[arm] = judge_fixed(row[f"{arm}_answer"], row["gold"])
        else:
            raise AuditInputError(f"{where}: missing {arm}_correct/{arm}_answer")
    present = [arm for arm in ARMS if row.get(f"{arm}_nll") is not None]
    nll: dict[str, float] | None = None
    if present:
        if len(present) != len(ARMS):
            raise AuditInputError(f"{where}: partial NLL triple {present}")
        nll = {arm: _as_finite_float(row[f"{arm}_nll"], f"{where}.{arm}_nll") for arm in ARMS}
    return EpisodeOutcome(episode_id=eid, correct=correct, nll=nll)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AuditInputError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
    return rows


def _pp(frac: Fraction) -> float:
    return round(float(frac * 100), 6)


def compute_recall_audit(
    rows: Iterable[Mapping[str, Any] | EpisodeOutcome],
    *,
    min_dzero: Fraction = DEFAULT_MIN_DZERO,
    min_dswap: Fraction = DEFAULT_MIN_DSWAP,
    min_nll_dzero: float = DEFAULT_MIN_NLL_DZERO,
    min_nll_ratio: float = DEFAULT_MIN_NLL_RATIO,
) -> dict[str, Any]:
    """Exact live/empty/swapped recall deltas + eval_v2 ``warn_mode_bias``."""
    outcomes = [
        r if isinstance(r, EpisodeOutcome) else parse_outcome(r, i) for i, r in enumerate(rows)
    ]
    ids = [o.episode_id for o in outcomes]
    dupes = sorted(k for k, v in Counter(ids).items() if v > 1)
    if dupes:
        raise AuditInputError(f"duplicate episode_id(s): {dupes}")
    n = len(outcomes)
    if n == 0:
        return {
            "n_episodes": 0,
            "warn_mode_bias": True,
            "stop_on_futility": True,
            "reasons": ["no_episodes"],
        }

    hits = {arm: sum(1 for o in outcomes if o.correct[arm]) for arm in ARMS}
    acc = {arm: Fraction(hits[arm], n) for arm in ARMS}
    dzero = acc["live"] - acc["empty"]
    dswap = acc["live"] - acc["swapped"]

    reasons: list[str] = []
    stop_on_futility = dzero < min_dzero
    if stop_on_futility:
        reasons.append(f"dzero_below_threshold:{_pp(dzero)}pp<{_pp(min_dzero)}pp")
    if dswap < min_dswap:
        reasons.append(f"dswap_below_threshold:{_pp(dswap)}pp<{_pp(min_dswap)}pp")

    nll_block: dict[str, Any] = {"n_evaluated": 0}
    with_nll = [o for o in outcomes if o.nll is not None]
    if with_nll:
        mzs = [o.nll["empty"] - o.nll["live"] for o in with_nll]  # type: ignore[index]
        mss = [o.nll["swapped"] - o.nll["live"] for o in with_nll]  # type: ignore[index]
        mz = sum(mzs) / len(mzs)
        ms = sum(mss) / len(mss)
        ratio = (ms / mz) if mz != 0 else None
        nll_bias = mz > min_nll_dzero and ratio is not None and ratio < min_nll_ratio
        item_flags = [
            z > min_nll_dzero and (s / z) < min_nll_ratio for z, s in zip(mzs, mss, strict=True)
        ]
        nll_block = {
            "n_evaluated": len(with_nll),
            "mz_mean": round(mz, 6),
            "ms_mean": round(ms, 6),
            "ms_over_mz": round(ratio, 6) if ratio is not None else None,
            "item_mode_bias_rate": round(sum(item_flags) / len(item_flags), 6),
            "nll_mode_bias": nll_bias,
        }
        if nll_bias:
            reasons.append(f"nll_mode_bias:mz={mz:.4f},ms/mz={ratio:.4f}<{min_nll_ratio}")

    return {
        "n_episodes": n,
        "hits": hits,
        "acc": {arm: round(float(acc[arm]), 6) for arm in ARMS},
        "acc_exact": {arm: f"{hits[arm]}/{n}" for arm in ARMS},
        "deltas_pp": {
            "live_minus_empty": _pp(dzero),
            "live_minus_swapped": _pp(dswap),
            "swapped_minus_empty": _pp(acc["swapped"] - acc["empty"]),
        },
        "dzero": round(float(dzero), 6),
        "dswap": round(float(dswap), 6),
        "dswap_over_dzero": round(float(dswap / dzero), 6) if dzero else None,
        "thresholds": {
            "min_dzero_pp": _pp(min_dzero),
            "min_dswap_pp": _pp(min_dswap),
            "min_nll_dzero": min_nll_dzero,
            "min_nll_ratio": min_nll_ratio,
        },
        "nll": nll_block,
        "empty_state_hits": sorted(o.episode_id for o in outcomes if o.correct["empty"]),
        "swapped_state_hits": sorted(o.episode_id for o in outcomes if o.correct["swapped"]),
        "warn_mode_bias": bool(reasons),
        "stop_on_futility": stop_on_futility,
        "reasons": reasons,
    }


# ------------------------------------------------------------------ GGUF inventory
GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
CPU_HIP_TYPES = frozenset(GGML_TYPE_NAMES)

_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}
_MAX_STR = 1 << 24
_MAX_COUNT = 1 << 26


def _read(fh: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize(fmt)
    buf = fh.read(size)
    if len(buf) != size:
        raise AuditInputError("truncated GGUF")
    return struct.unpack(fmt, buf)[0]


def _read_str(fh: BinaryIO) -> str:
    n = _read(fh, "<Q")
    if n > _MAX_STR:
        raise AuditInputError(f"GGUF string too long ({n})")
    buf = fh.read(n)
    if len(buf) != n:
        raise AuditInputError("truncated GGUF")
    return buf.decode("utf-8", errors="replace")


def _read_value(fh: BinaryIO, vtype: int, depth: int = 0) -> Any:
    if vtype in _SCALAR_FMT:
        return _read(fh, _SCALAR_FMT[vtype])
    if vtype == 8:
        return _read_str(fh)
    if vtype == 9:
        if depth > 4:
            raise AuditInputError("GGUF array nesting too deep")
        etype = _read(fh, "<I")
        count = _read(fh, "<Q")
        if count > _MAX_COUNT:
            raise AuditInputError(f"GGUF array too long ({count})")
        return [_read_value(fh, etype, depth + 1) for _ in range(count)]
    raise AuditInputError(f"unknown GGUF value type {vtype}")


def read_gguf_inventory(fh: BinaryIO) -> dict[str, Any]:
    """Parse GGUF header + tensor infos (no tensor data) from a binary stream."""
    if fh.read(4) != b"GGUF":
        raise AuditInputError("not a GGUF file (bad magic)")
    version = _read(fh, "<I")
    if version not in (2, 3):
        raise AuditInputError(f"unsupported GGUF version {version}")
    n_tensors = _read(fh, "<Q")
    n_kv = _read(fh, "<Q")
    if n_tensors > _MAX_COUNT or n_kv > _MAX_COUNT:
        raise AuditInputError("implausible GGUF tensor/kv count")
    metadata: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_str(fh)
        metadata[key] = _read_value(fh, _read(fh, "<I"))
    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = _read_str(fh)
        n_dims = _read(fh, "<I")
        if n_dims > 8:
            raise AuditInputError(f"tensor {name}: implausible n_dims {n_dims}")
        dims = [_read(fh, "<Q") for _ in range(n_dims)]
        ttype = _read(fh, "<I")
        _read(fh, "<Q")  # data offset
        tensors.append({"name": name, "dims": dims, "type": ttype})
    return {"version": version, "metadata": metadata, "tensors": tensors}


def gguf_compat_report(inventory: Mapping[str, Any]) -> dict[str, Any]:
    tensors = inventory["tensors"]
    type_counts = Counter(
        GGML_TYPE_NAMES.get(t["type"], f"UNKNOWN_{t['type']}") for t in tensors
    )
    unsupported = sorted(t["name"] for t in tensors if t["type"] not in CPU_HIP_TYPES)
    meta = inventory.get("metadata", {})
    return {
        "gguf_version": inventory["version"],
        "architecture": meta.get("general.architecture"),
        "n_tensors": len(tensors),
        "tensor_type_counts": dict(sorted(type_counts.items())),
        "unsupported_tensor_types": sorted(
            {GGML_TYPE_NAMES.get(t["type"], f"UNKNOWN_{t['type']}")
             for t in tensors if t["type"] not in CPU_HIP_TYPES}
        ),
        "unsupported_tensors": unsupported,
    }


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ op manifest
_HIP_ALIASES = {"hip", "rocm"}


def ops_compat_report(manifest: Any) -> dict[str, Any]:
    """Count ops with no CPU and no HIP/ROCm backend (i.e. CUDA-only)."""
    ops = manifest.get("ops") if isinstance(manifest, Mapping) else manifest
    if not isinstance(ops, list):
        raise AuditInputError("ops manifest must be a list or {'ops': [...]}")
    cuda_only: list[str] = []
    missing_cpu: list[str] = []
    missing_hip: list[str] = []
    for i, op in enumerate(ops):
        if not isinstance(op, Mapping) or "name" not in op:
            raise AuditInputError(f"ops[{i}]: expected object with 'name'")
        backends = {str(b).strip().lower() for b in op.get("backends", [])}
        has_cpu = "cpu" in backends
        has_hip = bool(backends & _HIP_ALIASES)
        if not has_cpu:
            missing_cpu.append(op["name"])
        if not has_hip:
            missing_hip.append(op["name"])
        if not has_cpu and not has_hip:
            cuda_only.append(op["name"])
    return {
        "n_ops": len(ops),
        "cuda_only_ops": len(cuda_only),
        "cuda_only_op_names": sorted(cuda_only),
        "ops_missing_cpu": sorted(missing_cpu),
        "ops_missing_hip": sorted(missing_hip),
    }


def parse_build_results(items: Sequence[str]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for item in items:
        backend, sep, status = item.partition("=")
        status = status.strip().lower()
        if not sep or not backend.strip() or status not in {"ok", "fail"}:
            raise AuditInputError(f"--build-result expects backend=ok|fail, got {item!r}")
        out[backend.strip().lower()] = status == "ok"
    return out


def compile_verdict(
    gguf: Mapping[str, Any] | None,
    ops: Mapping[str, Any] | None,
    builds: Mapping[str, bool],
) -> dict[str, Any]:
    missing: list[str] = []
    if gguf is None:
        missing.append("gguf")
    if ops is None:
        missing.append("ops_manifest")
    for backend in ("cpu", "hip"):
        if backend not in builds:
            missing.append(f"build:{backend}")
    failures: list[str] = []
    if gguf is not None and gguf["unsupported_tensor_types"]:
        failures.append("unsupported_tensor_types")
    if ops is not None and ops["cuda_only_ops"]:
        failures.append(f"cuda_only_ops={ops['cuda_only_ops']}")
    failures += [f"build_failed:{b}" for b, ok in sorted(builds.items()) if not ok]
    if failures:
        status = "fail"
    elif missing:
        status = "incomplete"
    else:
        status = "pass"
    return {
        "status": status,
        "hip_cpu_compatible": status == "pass",
        "missing_evidence": missing,
        "failures": failures,
        "builds": dict(sorted(builds.items())),
    }


# ------------------------------------------------------------------ report
def build_report(
    *,
    recall: Mapping[str, Any] | None,
    compile_block: Mapping[str, Any],
    gguf_path: str | None = None,
    gguf_sha256: str | None = None,
    gguf: Mapping[str, Any] | None = None,
    ops: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if recall is None or recall.get("n_episodes", 0) == 0 or compile_block["status"] == "incomplete":
        verdict = "blocked"
    elif compile_block["status"] == "fail":
        verdict = "compile_fail"
    elif recall["stop_on_futility"]:
        verdict = "stop_on_futility"
    elif recall["warn_mode_bias"]:
        verdict = "warn_mode_bias"
    else:
        verdict = "pass"
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_ID,
        "verdict": verdict,
        "artifact": {"path": gguf_path, "sha256": gguf_sha256},
        "compile": {**compile_block, "gguf": gguf, "ops": ops},
        "recall": recall,
    }


def verdict_exit_code(verdict: str) -> int:
    return {
        "pass": EXIT_PASS,
        "warn_mode_bias": EXIT_WARN,
        "compile_fail": EXIT_WARN,
        "stop_on_futility": EXIT_FUTILITY,
    }.get(verdict, EXIT_BLOCKED)


def _pct_fraction(value: str) -> Fraction:
    try:
        frac = Fraction(value) / 100
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(f"invalid pp value {value!r}") from exc
    return frac


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--recall-jsonl", type=Path, help="per-episode live/empty/swapped rows")
    p.add_argument("--gguf", type=Path, help="memt.gguf to inventory (header only)")
    p.add_argument("--no-hash", action="store_true", help="skip GGUF SHA-256")
    p.add_argument("--ops-manifest", type=Path, help="JSON op->backends manifest")
    p.add_argument("--build-result", action="append", default=[],
                   help="backend=ok|fail (repeatable; cpu and hip required)")
    p.add_argument("--min-dzero-pp", type=_pct_fraction, default=DEFAULT_MIN_DZERO)
    p.add_argument("--min-dswap-pp", type=_pct_fraction, default=DEFAULT_MIN_DSWAP)
    p.add_argument("--output", type=Path, help="write audit JSON here (default stdout)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        recall = None
        if args.recall_jsonl is not None:
            recall = compute_recall_audit(
                load_jsonl(args.recall_jsonl),
                min_dzero=args.min_dzero_pp,
                min_dswap=args.min_dswap_pp,
            )
        gguf = sha = None
        if args.gguf is not None:
            with args.gguf.open("rb") as fh:
                gguf = gguf_compat_report(read_gguf_inventory(fh))
            sha = None if args.no_hash else sha256_file(args.gguf)
        ops = None
        if args.ops_manifest is not None:
            ops = ops_compat_report(json.loads(args.ops_manifest.read_text(encoding="utf-8")))
        builds = parse_build_results(args.build_result)
    except (AuditInputError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BLOCKED

    report = build_report(
        recall=recall,
        compile_block=compile_verdict(gguf, ops, builds),
        gguf_path=str(args.gguf) if args.gguf else None,
        gguf_sha256=sha,
        gguf=gguf,
        ops=ops,
    )
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return verdict_exit_code(report["verdict"])


if __name__ == "__main__":
    raise SystemExit(main())
