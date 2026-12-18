"""Validate the immutable Step 0 audit against its audited Git tree."""

import ast
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "docs/reports/routing-embed-dist-saturation-check-20261218.json"


def test_receipt_references_audited_git_tree():
    receipt = json.loads(RECEIPT.read_text())
    audited_sha = receipt["source_sha"]
    resolved = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{audited_sha}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    assert resolved == audited_sha
    assert receipt["step0_verdict"] == "STOP_NO_MULTISTEP_CONSUMER"
    assert receipt["multi_step_consumers"] == []
    assert receipt["planner_implemented"] is False
    assert receipt["t5_waypoint_planner_gate"] == "EVAL-FACTORIO-T5-VERIFIER-PILOT-1"
    assert receipt["inspected_symbols"]
    classifications = {
        "one_step_retrieval",
        "dedup_or_threshold",
        "multi_step_progress_or_cost",
        "diagnostic_only",
    }
    for entry in receipt["inspected_symbols"]:
        assert entry["source_sha"] == audited_sha
        assert entry["classification"] in classifications
        assert entry["consumer"]
        path = entry["file"]
        assert (ROOT / path).exists(), path
        source = subprocess.check_output(
            ["git", "show", f"{audited_sha}:{path}"], cwd=ROOT, text=True
        )
        tree = ast.parse(source, filename=path)
        assert any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == entry["symbol"]
            and node.lineno <= entry["line"] <= node.end_lineno
            for node in ast.walk(tree)
        ), entry
