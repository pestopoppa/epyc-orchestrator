import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.review.kstar_diversity import (
    check_mast_failure_modes,
    compare_panel_diversity,
    compute_kstar,
    condition_on_single_agent_baseline,
)


def test_kstar_spectrum_and_edges():
    collapsed = compute_kstar([[1, 2], [1, 2]])
    assert (collapsed.kstar, collapsed.entropy) == (1, 0)
    tetrahedron = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    assert compute_kstar(tetrahedron).kstar == pytest.approx(3.0)
    assert compute_kstar([[1, 2]]).kstar == 1
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            compute_kstar([[bad]])
    comparison = compare_panel_diversity(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        tetrahedron,
        qwen_only_error_catch=0.4,
        cross_family_error_catch=0.6,
        single_agent_baseline=0.5,
    )
    assert comparison["delta_kstar"] > 0
    assert comparison["delta_error_catch_pp"] == pytest.approx(20)


def test_baseline():
    low = condition_on_single_agent_baseline(0.5, 0.44)
    high = condition_on_single_agent_baseline(0.5, 0.45)
    assert not low["high_baseline_regime"] and high["high_baseline_regime"]
    assert high["repro_tag_valid"] == "v2.2.3+"
    assert "2512.08296" in high["scaling_note"]


def test_mast():
    trace = [
        {"content": "Implement code"},
        {"content": "Implement code"},
        {"content": "test failed; verification partial [ERROR: stalled]", "role": "tool", "max_turns_reached": True},
    ]
    flags = check_mast_failure_modes(trace, final_answer="Success, tests passed")
    assert all(flags["flags"].values())
    assert flags["mast_source"] == "intake-1110"
    clean = [{"content": "Implement code"}, {"content": "test passed; verified output"}]
    assert not any(check_mast_failure_modes(clean, final_answer="Tests passed")["flags"].values())
    assert check_mast_failure_modes([{"content": "<think>"}], final_answer="")["flags"]["FM-1.5"]


def test_cli(tmp_path):
    source = tmp_path / "panels.json"
    source.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "responses": [
                        {"role": "frontdoor", "response": "first"},
                        {"role": "coder_escalation", "response": "second"},
                        {"role": "architect_general", "response": "third"},
                    ],
                }
            ]
        )
    )
    output = tmp_path / "out.json"
    markdown = tmp_path / "out.md"
    script = Path(__file__).resolve().parents[1] / "scripts/analysis/kstar_diversity_report.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--panels-json",
            str(source),
            "--offline-hash-embed",
            "--out-json",
            str(output),
            "--out-md",
            str(markdown),
        ],
        check=True,
    )
    report = json.loads(output.read_text())
    assert len(report["panels"]) == 1
    assert report["panels"][0]["delta_kstar"] > 0
    assert "q1" in markdown.read_text()


def test_cli_task_completed_nested(tmp_path):
    src = tmp_path / "progress.jsonl"
    rows = [
        {
            "event_type": "task_completed",
            "task_id": f"t{i}",
            "outcome": "success" if role == "frontdoor" else "failure",
            "data": {
                "final_answer_role": role,
                "work": {"prompt": "same prompt", "answer": f"answer {role}"},
            },
        }
        for i, role in enumerate(("frontdoor", "coder_escalation", "architect_general"))
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out, md = tmp_path / "o.json", tmp_path / "o.md"
    script = Path(__file__).resolve().parents[1] / "scripts/analysis/kstar_diversity_report.py"
    subprocess.run(
        [sys.executable, str(script), "--progress-jsonl", str(src), "--offline-hash-embed",
         "--max-panels", "5", "--out-json", str(out), "--out-md", str(md)],
        check=True,
    )
    report = json.loads(out.read_text())
    assert len(report["panels"]) == 1
    summ = report["summary"]
    assert summ["n_panels"] == 1 and summ["single_agent_baseline"] == 1.0
    assert summ["cross_family_pass_rate"] == 1.0
    assert set(summ["mast_flag_rates"]) == {"FM-1.3", "FM-1.5", "FM-3.2", "FM-3.3"}
