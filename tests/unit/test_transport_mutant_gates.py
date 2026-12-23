"""Baseline-controlled HTTP/SSE transport mutant gates (model-free)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "benchmark"))
import verifier_soundness_gates as g  # noqa: E402


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return g.build_transport_workspace(tmp_path_factory.mktemp("transport_ws"))


@pytest.mark.parametrize("name", sorted(g.TRANSPORT_MUTANTS))
def test_each_mutant_killed_on_exact_assertion(ws, name):
    res = g.transport_mutant_gate(ws, name)
    assert res["verdict"] == "killed", res
    assert res["reason"] == "assertion_kill"


def test_wrong_expected_assertion_is_invalid_not_killed(ws):
    old, new, _ = g.TRANSPORT_MUTANTS["truncate_final_sse_frame"]
    res = g.mutant_non_vacuity_gate(
        ws, "transport_ref.py", g.TRANSPORT_REFERENCE_SOURCE.replace(old, new, 1),
        expected_assertion="reservation leaked",
    )
    assert res["verdict"] == "invalid" and res["reason"] == "wrong_assertion"


def test_import_error_mutant_is_infra_not_killed(ws):
    res = g.mutant_non_vacuity_gate(ws, "transport_ref.py", "def broken(:\n")
    assert res["verdict"] == "invalid"


def test_identical_source_survives_proving_green_baseline_controls(ws):
    # Healthy completion, typed 413 refusal and partial-read-timeout controls all pass
    # on the unmutated baseline, so a no-op "mutant" must survive.
    res = g.mutant_non_vacuity_gate(ws, "transport_ref.py", g.TRANSPORT_REFERENCE_SOURCE)
    assert res["verdict"] == "survived" and res["baseline"] == "pass"
