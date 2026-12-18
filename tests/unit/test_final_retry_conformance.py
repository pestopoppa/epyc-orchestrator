"""FINAL retry conformance (HARNESS-REPL-TOOL-AND-FINAL-RETRY-1): invalid FINAL then valid FINAL.

Deterministic, no inference. Proves on the real REPL cell path that a refused FINAL
(a) keeps sentinel objects in globals/artifacts, and (b) a later retry does not repeat a
counted side-effecting write. Nothing here depends on unverified inline claims from the intake source.
"""
from __future__ import annotations

import pytest

from src.features import features
from src.repl_environment.environment import REPLEnvironment
from src.repl_environment.write_dedupe import MESSAGE, guarded_call, ledger_for


@pytest.fixture
def repl(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_EDIT_ROOT", str(tmp_path))
    monkeypatch.setattr(features(), "empty_output_vacuity_guard", True, raising=False)
    return REPLEnvironment(context="ctx")


def _final_of(res):
    return getattr(res, "final_answer", None)


@pytest.mark.parametrize("bad", ['""', "'   '", "len"])
def test_invalid_final_then_valid_keeps_sentinels(repl, bad):
    repl.execute("sentinel_obj = {'k': [1, 2, 3]}\nartifacts['sent'] = sentinel_obj")
    ident = id(repl._globals["sentinel_obj"])
    bad_res = repl.execute(f"FINAL({bad})")
    assert _final_of(bad_res) is None and not getattr(bad_res, "is_final", False)
    assert repl._globals["sentinel_obj"] == {"k": [1, 2, 3]}
    assert id(repl._globals["sentinel_obj"]) == ident
    assert repl.artifacts["sent"] is repl._globals["sentinel_obj"]
    ok = repl.execute("FINAL(str(sentinel_obj['k']))")
    assert ok.is_final and ok.final_answer == "[1, 2, 3]"
    assert repl._globals["sentinel_obj"] is repl.artifacts["sent"]


def test_empty_final_refusal_is_flagged(repl):
    repl.execute('FINAL("")')
    assert repl.artifacts.get("_empty_final_refused") is True


def test_side_effecting_write_not_repeated_across_invalid_final(repl, tmp_path):
    first = repl.execute('r1 = file_write_safe("a.txt", "one\\n")')
    assert not first.error
    repl.execute('FINAL("")')  # invalid -> refused
    (tmp_path / "a.txt").write_text("MUTATED")  # detect any rewrite
    repl.execute('r2 = file_write_safe("a.txt", "one\\n")')  # model's retry repeats the write
    assert repl._globals["r2"] == MESSAGE.format(name="file_write_safe")
    assert (tmp_path / "a.txt").read_text() == "MUTATED"
    ok = repl.execute("FINAL('done')")
    assert ok.is_final and ok.final_answer == "done"


def test_guarded_call_counts_one_effect_over_retry(repl):
    calls = []

    def effect():
        calls.append(1)
        return "ok"

    assert guarded_call(repl, "t", "slot", "fp", effect) == "ok"
    assert guarded_call(repl, "t", "slot", "fp", effect).startswith("[DUPLICATE_WRITE_SKIPPED")
    assert len(calls) == 1
    assert ledger_for(repl).skipped >= 1


def test_failed_write_may_be_retried(repl):
    n = []

    def flaky():
        n.append(1)
        return "[ERROR: boom]" if len(n) == 1 else "ok"

    guarded_call(repl, "t", "s", "f", flaky)
    assert guarded_call(repl, "t", "s", "f", flaky) == "ok"
    assert len(n) == 2

