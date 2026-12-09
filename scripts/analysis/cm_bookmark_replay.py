#!/usr/bin/env python3
"""Deterministic offline observation-retention replay; no model/server calls.

This evaluates exact historical span availability, not agent task success. Cache
accounting uses exact prefix comparison under a declared surrogate tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Direct script execution must resolve this checkout before installed packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import get_config
from src.context_compression import (
    BookmarkError,
    BookmarkStore,
    ContextCompressor,
)

ARMS = ("incumbent_lossy_spill", "bookmark_inplace_mutation", "bookmark_append_only_or_boundary")
DATE = "2026-12-09"


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def frozen_fixture() -> list[dict[str, Any]]:
    """Four fixed 32-observation episodes, with gold beyond spill head/peek/tail."""
    episodes = []
    for episode, kind in enumerate(("tool_output", "file_read", "trace", "summary")):
        turns = []
        for turn in range(32):
            gold = f"GOLD[{episode}:{turn}]=café-λ-{episode * 101 + turn:06d}"
            lines = [
                f"row {i:03d}: observation {episode}/{turn} unchanged filler" for i in range(96)
            ]
            lines[48] = gold
            payload = "\n".join(lines) + "\n"
            turns.append({"kind": kind, "payload": payload, "gold_span": gold})
        episodes.append({"id": f"frozen-{episode}", "turns": turns})
    return episodes


def discover_sources(roots: list[Path]) -> dict[str, Any]:
    """Inventory plausible saved trajectories without treating outcome reports as gold.

    This is a bounded audit, not a universal dataset importer. We never infer gold
    from tool text or silently relabel synthetic data as real trajectory evidence.
    """
    candidates = []
    for root in roots:
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.suffix not in (".json", ".jsonl", ".md") or not path.is_file():
                    continue
                if any(
                    word in path.name.lower()
                    for word in ("trajectory", "transcript", "session", "verbatim")
                ):
                    candidates.append(path)
    inspected = []
    for path in candidates:
        # Full transcripts first; aggregate promotion reports are not trajectories.
        if "promotion_trajectory" in path.name or path.stat().st_size > 8_000_000:
            continue
        raw = path.read_bytes()
        inspected.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "reason": "No validated complete multi-turn tool-output plus annotated gold-recall spans; not used",
            }
        )
    return {
        "roots": [str(root) for root in roots],
        "candidate_count": len(candidates),
        "inspected": inspected,
        "selection": "synthetic_frozen_fixture",
        "limitation": "Bounded filename/size audit; saved sanitized session has redacted tool outputs. No qualifying gold trajectory validated. No live evidence claimed.",
    }


def prompt_tokens(messages: list[dict[str, Any]]) -> list[bytes]:
    """Fixed four-byte UTF-8 chunks per framed message: explicit token surrogate.

    Frame/chunk each message independently so appending a message preserves every
    preceding token ID. This is not a production tokenizer or server measurement.
    """
    tokens = []
    for message in messages:
        raw = canonical(message)
        tokens.extend(raw[i : i + 4] for i in range(0, len(raw), 4))
        tokens.append(b"<message-end>")
    return tokens


def prefix_measure(previous: list[bytes], current: list[bytes]) -> dict[str, Any]:
    shared = 0
    for left, right in zip(previous, current):
        if left != right:
            break
        shared += 1
    return {
        "first_divergence_offset": shared,
        "shared_prefix_tokens": shared,
        "prompt_tokens": len(current),
        "reprefill_tokens": len(current) - shared,
        "prefix_cache_hit_rate": shared / len(current) if current else 0.0,
        "previous_prefix_retained": shared / len(previous) if previous else 0.0,
    }


def spill_preview(payload: str, turn: int) -> str:
    """Static REPL spill fallback adapter (15 head + 5 tail), not a live REPL.

    Disk payload remains recoverable through incumbent grep/peek. Replay permits
    one default-size peek (2000 characters), without an oracle gold offset.
    """
    lines = payload.splitlines()
    return (
        f"[Output: {len(payload)} chars, {len(lines)} lines → spill/turn_{turn}.txt]\n"
        + "\n".join(lines[:15])
        + f"\n...\n[lines {len(lines) - 4}–{len(lines)}]\n"
        + "\n".join(lines[-5:])
        + f'\nUse peek(2000, file_path="spill/turn_{turn}.txt") or grep("<pattern>") to inspect.'
    )


def replay_arm(
    episodes: list[dict[str, Any]],
    arm: str,
    prefill_tps: float,
    cached_tps: float,
    restore_ms: float,
) -> dict[str, Any]:
    total = shared = reprefill = correct = exact = attempts = calls = missing = stale = 0
    records = []
    for episode in episodes:
        store = BookmarkStore()
        messages = [{"role": "system", "content": "Recover historical observations exactly."}]
        previous: list[bytes] = []
        pointers = []
        golds = []
        for turn, observation in enumerate(episode["turns"]):
            payload = observation["payload"]
            pointer = store.create_bookmark(
                payload, kind=observation["kind"], summary_line=f"observation {turn}"
            )
            pointers.append(pointer)
            golds.append(observation)
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"tc{turn}", "function": {"name": "observe"}}],
                }
            )
            content = (
                spill_preview(payload, turn)
                if arm == ARMS[0]
                else pointer.placeholder()
                if arm == ARMS[2]
                else payload
            )
            messages.append({"role": "tool", "tool_call_id": f"tc{turn}", "content": content})
            # Age four observations before in-place replacement; never rewrite tail in arm 3.
            if arm == ARMS[1] and turn >= 4:
                messages[2 + 2 * (turn - 4)]["content"] = pointers[turn - 4].placeholder()
            request = (
                ContextCompressor().compress(messages).messages if arm == ARMS[0] else messages
            )
            current = prompt_tokens(request)
            measurement = prefix_measure(previous, current)
            records.append(
                {"episode": episode["id"], "turn": turn, "phase": "observation", **measurement}
            )
            total += len(current)
            shared += measurement["shared_prefix_tokens"]
            reprefill += measurement["reprefill_tokens"]
            previous = current
        # Query every old observation after the full horizon, under equal one-call budget.
        for turn, (pointer, observation) in enumerate(zip(pointers, golds)):
            attempts += 1
            calls += 1
            if arm == ARMS[0]:
                restored: bytes | BookmarkError = observation["payload"][:2000].encode()
                command = f"peek(2000, file_path=spill/turn_{turn}.txt)"
            else:
                restored = store.restore_bookmark(pointer.bookmark_id)
                command = f"restore_bookmark({pointer.bookmark_id})"
            if isinstance(restored, BookmarkError):
                missing += restored.code == "MISSING_POINTER"
                stale += restored.code == "STALE_DIGEST"
                result = restored.code
            else:
                correct += observation["gold_span"].encode() in restored
                exact += restored == observation["payload"].encode()
                result = restored.decode()
            # Include query, restoration request AND returned bytes in cache/token cost.
            messages.extend(
                [
                    {"role": "user", "content": f"Recall exact fact in observation {turn}"},
                    {"role": "assistant", "content": command},
                    {"role": "tool", "content": result},
                ]
            )
            request = (
                ContextCompressor().compress(messages).messages if arm == ARMS[0] else messages
            )
            current = prompt_tokens(request)
            measurement = prefix_measure(previous, current)
            records.append(
                {"episode": episode["id"], "turn": turn, "phase": "restore", **measurement}
            )
            total += len(current)
            shared += measurement["shared_prefix_tokens"]
            reprefill += measurement["reprefill_tokens"]
            previous = current
    return {
        "recovery_attempts": attempts,
        "restoration_calls": calls,
        "fact_span_recovery_accuracy": correct / attempts,
        "recovery_fidelity": exact / attempts,
        "missing_pointer_rate": missing / attempts,
        "stale_pointer_rate": stale / attempts,
        "prefix_cache_hit_rate": shared / total,
        "shared_prefix_tokens": shared,
        "reprefill_tokens": reprefill,
        "total_prompt_tokens": total,
        "estimated_wall_seconds": reprefill / prefill_tps
        + shared / cached_tps
        + calls * restore_ms / 1000,
        "turns": records,
    }


def build_receipt(
    discovery: dict[str, Any] | None = None,
    *,
    prefill_tps: float = 1000,
    cached_tps: float = 10000,
    restore_ms: float = 1,
) -> dict[str, Any]:
    if prefill_tps <= 0 or cached_tps <= 0 or restore_ms < 0:
        raise ValueError("Throughputs must be positive and restoration cost nonnegative")
    fixture = frozen_fixture()
    arms = {arm: replay_arm(fixture, arm, prefill_tps, cached_tps, restore_ms) for arm in ARMS}
    baseline = arms[ARMS[0]]
    metrics = (
        "recovery_fidelity",
        "fact_span_recovery_accuracy",
        "missing_pointer_rate",
        "stale_pointer_rate",
        "prefix_cache_hit_rate",
        "reprefill_tokens",
        "total_prompt_tokens",
        "estimated_wall_seconds",
    )
    deltas = {
        arm: {f"{metric}_delta": values[metric] - baseline[metric] for metric in metrics}
        for arm, values in arms.items()
    }
    for arm, values in arms.items():
        values["prefix_cache_hit_delta"] = deltas[arm]["prefix_cache_hit_rate_delta"]
    inplace_vs_incumbent_regresses = deltas[ARMS[1]]["prefix_cache_hit_rate_delta"] < 0
    inplace_vs_append_delta = (
        arms[ARMS[1]]["prefix_cache_hit_rate"] - arms[ARMS[2]]["prefix_cache_hit_rate"]
    )
    inplace_regresses = inplace_vs_append_delta < 0
    append = arms[ARMS[2]]
    # Predeclared offline gate: exact recovery, no pointer failures, no cache or wall regression.
    append_passes = (
        append["recovery_fidelity"] == 1
        and append["missing_pointer_rate"] == 0
        and append["stale_pointer_rate"] == 0
        and deltas[ARMS[2]]["prefix_cache_hit_rate_delta"] >= 0
        and deltas[ARMS[2]]["estimated_wall_seconds_delta"] <= 0
    )
    verdict = (
        "CONDITIONAL_APPEND_ONLY"
        if append_passes and inplace_regresses
        else "GO"
        if append_passes
        else "DROP"
    )
    # Explicit fail-closed fault probes, separate from normal fidelity denominators.
    faults = BookmarkStore()
    damaged = faults.create_bookmark(b"original")
    faults._payloads[damaged.bookmark_id] = b"modified"
    return {
        "task_id": "CM-BOOKMARK-RECOVERABLE-POINTER-1",
        "date": DATE,
        "source": "synthetic_frozen_fixture",
        "fixture_sha256": hashlib.sha256(canonical(fixture)).hexdigest(),
        "fixture": fixture,
        "discovery": discovery or {"selection": "synthetic_frozen_fixture"},
        "method": {
            "episodes": 4,
            "observations_per_episode": 32,
            "gold_recall_queries": 128,
            "tokenizer": "surrogate: four-byte UTF-8 chunks per canonical JSON message, plus end marker",
            "prefix_model": "exact longest shared token prefix of consecutive requests; cold start each episode; no eviction/block rounding",
            "hit_denominator": "sum(shared prefix tokens) / sum(current prompt tokens), including cold starts and restore results",
            "baseline": "Actual ContextCompressor defaults over REPL static spill fallback adapter; one default 2000-char peek per recall",
            "baseline_limit": "CM-COMPACT prompt experiment/worker summaries are not executed. Incumbent grep+offset peek can recover full spills with more calls or known offsets; not measured here.",
            "append_policy": "Externalize branch output before first main-context admission; append pointer once. No retroactive deletion of admitted raw tokens.",
            "cost": {
                "prefill_tokens_per_second": prefill_tps,
                "cached_tokens_per_second": cached_tps,
                "restore_call_ms": restore_ms,
                "formula": "reprefill/prefill_tps + shared/cached_tps + calls*restore_ms/1000",
            },
            "gate": "Exact recovery=1, missing/stale=0, prefix hit delta>=0 and estimated wall delta<=0; conditional append-only if in-place cache regression",
            "limitations": "Synthetic historical-byte availability only; no model accuracy, hardware wall time, server cache telemetry, held-out evidence, durable store, or production promotion.",
        },
        "fault_probes": {
            "attempts": 2,
            "missing_pointer_rate": 0.5,
            "stale_pointer_rate": 0.5,
            "missing": faults.restore_bookmark("absent").code,
            "stale": faults.restore_bookmark(damaged.bookmark_id).code,
        },
        "arms": arms,
        "paired_delta_vs_incumbent": deltas,
        "inplace_mid_context_cache_regression": inplace_regresses,
        "inplace_vs_append_prefix_cache_hit_delta": inplace_vs_append_delta,
        "inplace_vs_incumbent_cache_regression": inplace_vs_incumbent_regresses,
        "verdict": verdict,
        "production_defaults_changed": False,
        "promotion": "Default OFF remains required; real held-out trajectories and measured server costs required before production GO.",
    }


def write_receipt(receipt: dict[str, Any], out_json: Path, out_md: Path) -> None:
    for path in (out_json, out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    lines = [
        f"# Context bookmark replay — {receipt['date']}",
        "",
        f"Verdict: **{receipt['verdict']}**. Production defaults unchanged; default OFF.",
        "",
        f"Source: `{receipt['source']}`; fixture SHA-256: `{receipt['fixture_sha256']}`.",
        "",
        "| Arm | Exact bytes | Fact/span | Missing | Stale | Prefix hit | Hit delta | Reprefill | Prompt tokens | Estimated wall s | Wall delta s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, values in receipt["arms"].items():
        delta = receipt["paired_delta_vs_incumbent"][arm]
        lines.append(
            f"| {arm} | {values['recovery_fidelity']:.3f} | {values['fact_span_recovery_accuracy']:.3f} | {values['missing_pointer_rate']:.3f} | {values['stale_pointer_rate']:.3f} | {values['prefix_cache_hit_rate']:.4f} | {delta['prefix_cache_hit_rate_delta']:+.4f} | {values['reprefill_tokens']} | {values['total_prompt_tokens']} | {values['estimated_wall_seconds']:.3f} | {delta['estimated_wall_seconds_delta']:+.3f} |"
        )
    lines.extend(
        [
            "",
            f"In-place mid-context cache regression versus append-only: **{receipt['inplace_mid_context_cache_regression']}**; "
            f"hit delta {receipt['inplace_vs_append_prefix_cache_hit_delta']:+.4f}. "
            f"Regression versus incumbent: **{receipt['inplace_vs_incumbent_cache_regression']}**.",
            "",
        ]
    )
    lines.extend(f"- **{key}**: {value}" for key, value in receipt["method"].items())
    lines.extend(
        [
            "",
            "Fault probes (separate from normal recalls): " + json.dumps(receipt["fault_probes"]),
            "",
            "Discovery audit: " + json.dumps(receipt["discovery"], ensure_ascii=False),
            "",
            receipt["promotion"],
            "",
        ]
    )
    out_md.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--prefill-tps", type=float, default=1000)
    parser.add_argument("--cached-tps", type=float, default=10000)
    parser.add_argument("--restore-ms", type=float, default=1)
    args = parser.parse_args(argv)
    paths = get_config().paths
    discovery = discover_sources(
        [
            paths.project_root / "orchestration",
            paths.project_root / "logs",
            paths.llm_root / "epyc-inference-research" / "data",
        ]
    )
    receipt = build_receipt(
        discovery,
        prefill_tps=args.prefill_tps,
        cached_tps=args.cached_tps,
        restore_ms=args.restore_ms,
    )
    write_receipt(receipt, args.out_json, args.out_md)
    print(
        json.dumps(
            {
                "verdict": receipt["verdict"],
                "source": receipt["source"],
                "fixture_sha256": receipt["fixture_sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
