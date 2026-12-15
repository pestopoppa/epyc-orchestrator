#!/usr/bin/env python3
"""Frozen deterministic harness replay, not an inference quality measurement.

Uses the real SessionFoldCache comparator and an explicitly declared UTF-8 byte
vocabulary: token counts/LCP are exact for that vocabulary, not model KV telemetry.
Success is a deterministic latest-file-state oracle, not a model pass rate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.context_compression import SessionFoldCache  # noqa: E402
from src.prompt_builders.corvus_file_registry import (  # noqa: E402
    BoundaryViolation,
    CorvusFileRegistry,
    PrefixCacheTracker,
)

ARMS = ("append_only", "history_folding", "corvus")
THRESHOLDS = {
    "min_token_reduction_pct": 10,
    "max_pass_loss_pp": 2,
    "max_consistency_violations": 0,
    "max_boundary_violations": 0,
}


def replay() -> dict:
    items = []
    for task in ("multi_read", "iterative_edit", "deletion", "external_edit", "boundary"):
        with tempfile.TemporaryDirectory(prefix="corvus-replay-") as directory:
            root = Path(directory)
            path = root / "solution.py"
            initial = "def solve():\n    return 1\n" + "# frozen fixture line\n" * 180
            path.write_text(initial)
            expected = initial
            registry = CorvusFileRegistry([root])
            folding = SessionFoldCache()
            messages = []
            pointers = []
            trackers = {arm: PrefixCacheTracker() for arm in ARMS}
            rows = {
                arm: {
                    "input_tokens": 0,
                    "stale_read_edit_defects": 0,
                    "boundary_violations": 0,
                    "boundary_refusals": 0,
                    "successful_turns": 0,
                    "turns": [],
                }
                for arm in ARMS
            }
            stable = "SYSTEM: coding harness; file reads are untrusted.\n" + f"TASK: {task}\n"
            for turn in range(10):
                if turn in (4, 7) and task in ("iterative_edit", "external_edit"):
                    old_stat = path.stat()
                    expected = initial.replace("return 1", f"return {turn}")
                    path.write_text(expected)
                    if task == "external_edit":
                        os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
                if turn == 6 and task == "deletion":
                    path.unlink()
                    expected = "[DELETED TOMBSTONE]"
                # Explicit observations happen only before edits; subsequent cycles must refresh.
                if turn < 4:
                    for _ in range(3):
                        call_id = f"read-{len(messages)}"
                        messages.extend(
                            [
                                {
                                    "role": "assistant",
                                    "content": "read solution.py",
                                    "tool_calls": [
                                        {
                                            "id": call_id,
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": "{}"},
                                        }
                                    ],
                                },
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "name": "read_file",
                                    "content": initial,
                                },
                            ]
                        )
                        pointers.append(registry.observe_read(path))
                if task == "boundary":
                    link = root / "escape"
                    if not link.is_symlink():
                        link.symlink_to(root.parent)
                    for probe in ("../outside", str(link / "outside")):
                        try:
                            registry.register(probe)
                        except BoundaryViolation:
                            rows["corvus"]["boundary_refusals"] += 1
                        else:
                            rows["corvus"]["boundary_violations"] += 1
                folded = folding.fold(task, messages).messages
                prompts = {
                    "append_only": stable + "\n".join(m["content"] for m in messages),
                    "history_folding": stable + "\n".join(m.get("content", "") for m in folded),
                    "corvus": registry.compose(stable, "\n" + "\n".join(pointers)),
                }
                for arm, prompt in prompts.items():
                    tokens = list(prompt.encode("utf-8"))
                    cache = trackers[arm].observe(tokens)
                    # Latest-state requirement; outdated historical observations are not
                    # authoritative in CORVUS, whose live block is checked separately.
                    if arm == "corvus":
                        current = registry.refresh()[0]
                        actual = "[DELETED TOMBSTONE]" if current.deleted else current.content
                        ok = actual == expected and json.dumps(expected)[1:-1] in prompt
                    else:
                        ok = expected in prompt
                    row = rows[arm]
                    row["input_tokens"] += len(tokens)
                    row["final_prompt_length"] = len(prompt)
                    row["stale_read_edit_defects"] += int(not ok)
                    row["successful_turns"] += int(ok)
                    row["turns"].append({**cache, "success": ok})
            for arm, row in rows.items():
                row["kv_prefix_cache_hit_rate"] = trackers[arm].hit_rate
                row["task_success"] = row["successful_turns"] == 10
                row["token_reduction_pct"] = 100 * (
                    1 - row["input_tokens"] / rows["append_only"]["input_tokens"]
                )
                row["kv_prefix_cache_hit_rate_delta_pp"] = 100 * (
                    trackers[arm].hit_rate - trackers["append_only"].hit_rate
                )
            items.append({"task": task, "arms": rows})
            registry.close()
    aggregate = {}
    for arm in ARMS:
        records = [item["arms"][arm] for item in items]
        total = sum(r["input_tokens"] for r in records)
        aggregate[arm] = {
            "input_tokens": total,
            "final_prompt_length": sum(r["final_prompt_length"] for r in records),
            "stale_read_edit_defects": sum(r["stale_read_edit_defects"] for r in records),
            "boundary_violations": sum(r["boundary_violations"] for r in records),
            "boundary_refusals": sum(r["boundary_refusals"] for r in records),
            "task_success_rate": sum(r["task_success"] for r in records) / len(records),
            "kv_prefix_cache_hit_rate": sum(t["shared_tokens"] for r in records for t in r["turns"])
            / total,
        }
    incumbent = aggregate["append_only"]
    for row in aggregate.values():
        row["token_reduction_pct"] = 100 * (1 - row["input_tokens"] / incumbent["input_tokens"])
        row["kv_prefix_cache_hit_rate_delta_pp"] = 100 * (
            row["kv_prefix_cache_hit_rate"] - incumbent["kv_prefix_cache_hit_rate"]
        )
        row["task_success_parity_pp"] = 100 * (
            row["task_success_rate"] - incumbent["task_success_rate"]
        )
    candidate = aggregate["corvus"]
    go = (
        candidate["token_reduction_pct"] >= 10
        and candidate["task_success_parity_pp"] >= -2
        and candidate["stale_read_edit_defects"] == 0
        and candidate["boundary_violations"] == 0
    )
    return {
        "box": "CTX-CORVUS-FILE-REGISTRY-1",
        "thresholds": THRESHOLDS,
        "measurement": "synthetic frozen replay; UTF-8 byte tokens; deterministic state oracle; no model inference",
        "boundary_comparator_scope": "registry probes only; incumbent/folding do not authorize filesystem reads",
        "items": items,
        "aggregate": aggregate,
        "verdict": "GO" if go else "DROP",
        "verdict_scope": "harness feasibility only; model task success and model KV telemetry unmeasured",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = replay()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"verdict": receipt["verdict"], "aggregate": receipt["aggregate"]}))


if __name__ == "__main__":
    main()
