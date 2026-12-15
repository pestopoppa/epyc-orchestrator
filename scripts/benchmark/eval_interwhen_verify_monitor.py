"""Offline AA-repeat frozen replay; recovery uses scripted feedback continuations.

This measures fixture recovery, not model accuracy or live inference steering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.api.routes.chat_pipeline.verify_monitor import (  # noqa: E402
    CompositeVerifyMonitor,
    JsonSchemaVerifier,
    PythonSyntaxVerifier,
    ToolPolicyVerifier,
    VerifyMonitorRunner,
)

FROZEN = (
    ("python", "```python\nx =\n```", "```python\nx = 1\n```"),
    ("json_parse", "```json\n{\n```", '```json\n{"x":1}\n```'),
    ("json_schema", '```json\n{"x":"bad"}\n```', '```json\n{"x":1}\n```'),
    (
        "tool_policy",
        'CALL {"name":"exec","arguments":{}}\n',
        'CALL {"name":"read","arguments":{"path":"ok"}}\n',
    ),
    (
        "tool_shape",
        'TOOL {"name":"read","arguments":[]}\n',
        'TOOL {"name":"read","arguments":{"path":"ok"}}\n',
    ),
    ("clean_python", "```python\nx = 1\n```", None),
    ("clean_json", '```json\n{"x":1}\n```', None),
    ("clean_tool", 'CALL {"name":"read","arguments":{"path":"ok"}}\n', None),
)


def monitor():
    return CompositeVerifyMonitor(
        [
            PythonSyntaxVerifier(),
            JsonSchemaVerifier(("x",), {"x": int}),
            ToolPolicyVerifier(("read",), {"read": {"path": str}}),
        ]
    )


def replay(enabled):
    outcomes, latencies = [], []
    false_positives = 0
    for name, initial, correction in FROZEN:
        runner = VerifyMonitorRunner(monitor()) if enabled else None
        start = time.perf_counter()
        for offset in range(0, len(initial), 7):
            chunk = initial[offset : offset + 7]
            if runner is not None:
                runner.feed(chunk)
        latencies.append((time.perf_counter() - start) * 1000)
        final = correction if runner is not None and runner.feedback and correction else initial
        judge = monitor()
        steps = judge.step_extractor(final)
        outcomes.append(
            {
                "case": name,
                "passed": bool(steps) and all(judge.verify(step).passed for step in steps),
                "interventions": len(runner.feedback) if runner else 0,
            }
        )
        if correction is None and runner and runner.feedback:
            false_positives += 1
    return outcomes, latencies, false_positives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = {False: [], True: []}
    canonical = {}
    for _ in range(20):
        for enabled in (False, True):
            outcomes, latency, fp = replay(enabled)
            if enabled in canonical:
                assert canonical[enabled] == outcomes, "AA repeat changed outcomes"
            canonical[enabled] = outcomes
            samples[enabled].extend(latency)
            assert fp == 0
    overhead = [max(0, on - off) for on, off in zip(samples[True], samples[False])]
    defect_count = sum(correction is not None for _, _, correction in FROZEN)
    receipt = {
        "box": "HARNESS-INTERWHEN-VERIFY-MONITOR-1",
        "repeats": 20,
        "fixture_sha256": hashlib.sha256(json.dumps(FROZEN).encode()).hexdigest(),
        "scope": "scripted feedback continuation; no model recovery claim",
        "aa_repeat_identical": True,
        "false_positive_rate": 0.0,
        "pass_at_1": {
            "off": sum(row["passed"] for row in canonical[False]) / len(FROZEN),
            "on": sum(row["passed"] for row in canonical[True]) / len(FROZEN),
        },
        "defect_recovery_rate": sum(
            on["passed"] and not off["passed"] for off, on in zip(canonical[False], canonical[True])
        )
        / defect_count,
        "monitor_overhead_ms": {
            "p50": statistics.median(overhead),
            "p95": sorted(overhead)[int(0.95 * (len(overhead) - 1))],
        },
        "outcomes": {"off": canonical[False], "on": canonical[True]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "outcomes"}, indent=2))


if __name__ == "__main__":
    main()
