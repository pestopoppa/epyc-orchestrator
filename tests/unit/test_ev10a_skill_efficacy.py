"""Unit tests for EV-10a paired skill-vs-no-skill efficacy check."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest

ORCH_ROOT = Path(__file__).resolve().parents[2]
MOD_PATH = ORCH_ROOT / "scripts" / "eval" / "skill_efficacy_check.py"


def _load():
    spec = importlib.util.spec_from_file_location("skill_efficacy_check", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["skill_efficacy_check"] = mod
    spec.loader.exec_module(mod)
    return mod


sec = _load()


def _rows(n_both=0, n_with=0, n_without=0, n_fail=0, suite="s", split=None, wt=None, wot=None, prefix=""):
    rows = []
    patterns = [(True, True)] * n_both + [(True, False)] * n_with + [(False, True)] * n_without + [(False, False)] * n_fail
    for i, (w, wo) in enumerate(patterns):
        r = {"task_id": f"{prefix}{suite}-{split}-{i}", "with_pass": w, "without_pass": wo, "suite": suite}
        if split is not None:
            r["split"] = split
        if wt is not None:
            r["with_tokens"] = wt
        if wot is not None:
            r["without_tokens"] = wot
        rows.append(r)
    return rows


def _recs(*row_groups):
    return sec.parse_records([r for g in row_groups for r in g])


# ------------------------------------------------------------ McNemar


def test_mcnemar_no_discordant_is_one():
    assert sec.mcnemar_exact_p(0, 0) == 1.0


def test_mcnemar_symmetric():
    assert sec.mcnemar_exact_p(3, 9) == pytest.approx(sec.mcnemar_exact_p(9, 3))


def test_mcnemar_known_value():
    # b=10, c=0: 2 * 0.5**10
    assert sec.mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)


def test_mcnemar_balanced_capped_at_one():
    assert sec.mcnemar_exact_p(5, 5) == 1.0


def test_mcnemar_negative_raises():
    with pytest.raises(ValueError):
        sec.mcnemar_exact_p(-1, 2)


# ------------------------------------------------------------ arm stats


def test_arm_stats_counts_and_delta():
    st = sec.arm_stats(_recs(_rows(n_both=2, n_with=5, n_without=1, n_fail=2)))
    assert (st.n, st.both_pass, st.with_only, st.without_only, st.both_fail) == (10, 2, 5, 1, 2)
    assert st.with_pass_rate == pytest.approx(0.7)
    assert st.without_pass_rate == pytest.approx(0.3)
    assert st.delta == pytest.approx(0.4)


def test_arm_stats_empty():
    st = sec.arm_stats([])
    assert st.n == 0 and st.delta == 0.0 and st.mcnemar_p == 1.0 and st.token_overhead_ratio is None


def test_token_overhead_ratio():
    recs = _recs(_rows(n_both=4, wt=150, wot=100))
    assert sec.token_overhead_ratio(recs) == pytest.approx(1.5)


def test_token_overhead_ignores_partial_pairs():
    rows = _rows(n_both=2, wt=200, wot=100) + [{"task_id": "x", "with_pass": True, "without_pass": True, "with_tokens": 999}]
    assert sec.token_overhead_ratio(sec.parse_records(rows)) == pytest.approx(2.0)


def test_token_overhead_zero_baseline():
    assert math.isinf(sec.token_overhead_ratio(_recs(_rows(n_both=1, wt=5, wot=0))))
    assert sec.token_overhead_ratio(_recs(_rows(n_both=1, wt=0, wot=0))) == 1.0


# ------------------------------------------------------------ parsing


def test_parse_defaults_suite_and_accepts_int_bools():
    (r,) = sec.parse_records([{"task_id": 1, "with_pass": 1, "without_pass": 0}])
    assert r.suite == "default" and r.with_pass is True and r.without_pass is False and r.split is None


@pytest.mark.parametrize(
    "row",
    [
        {"with_pass": True, "without_pass": True},
        {"task_id": "a", "with_pass": "yes", "without_pass": True},
        {"task_id": "a", "with_pass": True, "without_pass": 2},
        {"task_id": "a", "with_pass": True, "without_pass": True, "with_tokens": -1},
        {"task_id": "a", "with_pass": True, "without_pass": True, "with_tokens": float("nan")},
        {"task_id": "a", "with_pass": True, "without_pass": True, "without_tokens": True},
        "not-a-dict",
    ],
)
def test_parse_rejects_malformed(row):
    with pytest.raises(sec.InputError):
        sec.parse_records([row])


def test_parse_rejects_duplicates():
    row = {"task_id": "a", "with_pass": True, "without_pass": True}
    with pytest.raises(sec.InputError, match="duplicate"):
        sec.parse_records([row, dict(row)])


def test_load_jsonl_and_json_list(tmp_path):
    rows = _rows(n_with=2)
    p1 = tmp_path / "a.jsonl"
    p1.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    p2 = tmp_path / "b.json"
    p2.write_text(json.dumps(rows))
    assert sec.load_records(p1) == sec.load_records(p2)
    assert len(sec.load_records(p1)) == 2


def test_load_bad_json(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"task_id": "a"\n')
    with pytest.raises(sec.InputError, match="line 1"):
        sec.load_records(p)


# ------------------------------------------------------------ verdict


def test_accept_clear_improvement():
    rep = sec.evaluate(_recs(_rows(n_both=5, n_with=12, n_fail=3)))
    assert rep.verdict == sec.ACCEPT and rep.accepted and rep.reasons == []


def test_reject_no_gain():
    rep = sec.evaluate(_recs(_rows(n_both=10, n_with=3, n_without=3)))
    assert not rep.accepted
    assert any("aggregate delta" in r for r in rep.reasons)


def test_reject_not_significant_but_accept_without_requirement():
    recs = _recs(_rows(n_both=10, n_with=3, n_without=1))
    assert any("McNemar" in r for r in sec.evaluate(recs).reasons)
    assert sec.evaluate(recs, require_significance=False).accepted


def test_reject_insufficient_pairs():
    rep = sec.evaluate(_recs(_rows(n_with=5)), require_significance=False)
    assert any("insufficient pairs" in r for r in rep.reasons)


def test_min_gain_threshold():
    recs = _recs(_rows(n_both=10, n_with=10))  # delta 0.5
    assert sec.evaluate(recs, min_gain=0.4).accepted
    assert not sec.evaluate(recs, min_gain=0.5).accepted


def test_negative_delta_guard_skillsbench_pattern():
    # Aggregate improves strongly, but suite "b" regresses -> must surface + reject.
    recs = _recs(_rows(n_with=20, suite="a"), _rows(n_both=3, n_without=2, suite="b"))
    rep = sec.evaluate(recs)
    assert rep.aggregate.delta > 0 and rep.aggregate.mcnemar_p < 0.05
    assert rep.regressed_suites == ["b"]
    assert not rep.accepted
    assert any("negative-delta guard" in r and "'b'" in r for r in rep.reasons)
    assert rep.per_suite["b"].delta == pytest.approx(-0.4)


def test_negative_delta_tolerance():
    recs = _recs(_rows(n_with=20, suite="a"), _rows(n_both=9, n_without=1, suite="b"))
    assert not sec.evaluate(recs).accepted
    assert sec.evaluate(recs, max_suite_regression=0.1).accepted


def test_token_overhead_guard():
    recs = _recs(_rows(n_with=15, wt=300, wot=100))
    rep = sec.evaluate(recs)
    assert rep.aggregate.token_overhead_ratio == pytest.approx(3.0)
    assert any("token overhead" in r for r in rep.reasons)
    assert sec.evaluate(recs, max_token_overhead=3.5).accepted
    assert sec.evaluate(recs, max_token_overhead=None).accepted


def test_missing_tokens_note_vs_required():
    recs = _recs(_rows(n_with=15))
    rep = sec.evaluate(recs)
    assert rep.accepted and any("token overhead not checked" in n for n in rep.notes)
    assert not sec.evaluate(recs, require_tokens=True).accepted


def test_split_discipline_both_must_improve():
    good_dev = _rows(n_with=15, split="dev")
    flat_test = _rows(n_both=10, split="test")
    rep = sec.evaluate(_recs(good_dev, flat_test))
    assert any("split 'test'" in r for r in rep.reasons)
    good_test = _rows(n_with=3, n_both=7, split="test")
    assert sec.evaluate(_recs(good_dev, good_test)).accepted


def test_split_discipline_missing_split():
    rep = sec.evaluate(_recs(_rows(n_with=15, split="dev")))
    assert any("required split 'test' missing" in r for r in rep.reasons)


def test_split_discipline_not_applied_without_splits():
    rep = sec.evaluate(_recs(_rows(n_with=15)))
    assert rep.accepted and any("split discipline not applied" in n for n in rep.notes)
    assert sec.evaluate(_recs(_rows(n_with=15, split="dev")), required_splits=()).accepted


def test_invalid_config():
    recs = _recs(_rows(n_with=15))
    with pytest.raises(ValueError):
        sec.evaluate(recs, alpha=0)
    with pytest.raises(ValueError):
        sec.evaluate(recs, max_suite_regression=-0.1)


def test_report_to_dict_serializable():
    rep = sec.evaluate(_recs(_rows(n_with=15, suite="x", wt=1, wot=1)))
    d = json.loads(json.dumps(rep.to_dict()))
    assert d["accepted"] is True and d["task_id"] == "EV-10a"
    assert d["schema_version"] == sec.SCHEMA_VERSION
    assert d["per_suite"]["x"]["with_only"] == 15


# ------------------------------------------------------------ CLI


def test_cli_accept_and_output(tmp_path, capsys):
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _rows(n_with=15)))
    out = tmp_path / "rep.json"
    assert sec.main([str(p), "--output", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "ACCEPT"
    assert json.loads(capsys.readouterr().out)["verdict"] == "ACCEPT"


def test_cli_reject_exit_one(tmp_path, capsys):
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _rows(n_both=15)))
    assert sec.main([str(p)]) == 1


def test_cli_flags(tmp_path, capsys):
    p = tmp_path / "in.jsonl"
    rows = _rows(n_with=3, n_both=2, split="dev", wt=500, wot=100)
    p.write_text("\n".join(json.dumps(r) for r in rows))
    args = [str(p), "--min-pairs", "1", "--no-significance", "--max-token-overhead", "0", "--splits", ""]
    assert sec.main(args) == 0


def test_cli_input_error(tmp_path, capsys):
    assert sec.main([str(tmp_path / "missing.jsonl")]) == 2
    p = tmp_path / "bad.jsonl"
    p.write_text('{"task_id": "a"}\n')
    assert sec.main([str(p)]) == 2
    assert "error" in capsys.readouterr().err
