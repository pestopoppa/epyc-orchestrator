"""Unit tests for EV-10b surrogate-verifier scorer (scripts/eval/surrogate_verifier_scorer.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "eval"
if str(_EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_EVAL_SCRIPTS))

import surrogate_verifier_scorer as sv  # noqa: E402


def xfam(generator: str, verifier: str) -> bool:
    return generator.split("-")[0] != verifier.split("-")[0]


GEN, VER = "qwen-27b", "gemma-26b"

JSON_INVS = [
    {"id": "json", "kind": "json_parseable"},
    {"id": "keys", "kind": "json_keys", "keys": ["result", "why"]},
]


def _score(output, invariants=JSON_INVS, **kw):
    kw.setdefault("generator_model", GEN)
    kw.setdefault("verifier_model", VER)
    kw.setdefault("check_cross_family", xfam)
    return sv.score_candidate(output, invariants, task_id="t", **kw)


# ---------------------------------------------------------------- blindness


def test_sanitize_task_strips_oracle_fields_recursively():
    task = {
        "prompt": "q",
        "gold_answer": "x",
        "Expected": "y",
        "oracle_verdict": True,
        "meta": {"reference": "z", "keep": 1, "nested": [{"answer": 3, "ok": 2}]},
    }
    out = sv.sanitize_task(task)
    assert out == {"prompt": "q", "meta": {"keep": 1, "nested": [{"ok": 2}]}}
    assert "gold_answer" in task  # input not mutated


@pytest.mark.parametrize(
    "spec,gold,leak",
    [
        ({"kind": "contains_all", "terms": ["Paris"]}, "Paris", True),
        ({"kind": "regex_match", "pattern": r"\bparis\b", "ignore_case": True}, "Paris", True),
        ({"kind": "contains_all", "terms": ["capital"]}, "Paris", False),
        ({"kind": "regex_match", "pattern": r"answer is 42"}, 42, True),
        ({"kind": "regex_match", "pattern": r"answer is 420"}, 42, False),
        ({"kind": "numeric_range", "min": 42, "max": 42}, "42", True),
        ({"kind": "numeric_range", "min": 0, "max": 100}, 42, False),
        ({"kind": "line_count_between", "min": 1, "max": 3}, 1, False),
        ({"kind": "json_keys", "keys": ["a"]}, {"x": "Berlin"}, False),
        ({"kind": "contains_none", "terms": ["berlin wall"]}, ["Berlin"], True),
        ({"kind": "nonempty"}, None, False),
        ({"id": "Paris-check", "kind": "nonempty", "description": "Paris"}, "Paris", False),
    ],
)
def test_invariant_leaks_gold(spec, gold, leak):
    assert sv.invariant_leaks_gold(spec, gold) is leak


def test_leaking_invariants_dropped_and_reported():
    invs = [
        {"id": "leak", "kind": "contains_all", "terms": ["Paris"]},
        {"id": "ok", "kind": "nonempty"},
    ]
    s = _score("Paris is the capital", invs, gold="Paris")
    assert s.leaked_invariant_ids == ["leak"]
    assert s.n_invariants == 1 and s.proxy_reward == 1.0


def test_gold_never_used_for_scoring():
    a = _score('{"result": 1, "why": "x"}', gold="totally-different")
    b = _score('{"result": 1, "why": "x"}', gold=None)
    assert a.proxy_reward == b.proxy_reward == 1.0


# ---------------------------------------------------------------- invariants


@pytest.mark.parametrize(
    "kind,spec,out,expected",
    [
        ("regex_match", {"pattern": r"\d+"}, "a 12", True),
        ("regex_match", {"pattern": "ABC", "ignore_case": True}, "abc", True),
        ("regex_absent", {"pattern": "TODO"}, "done", True),
        ("regex_absent", {"pattern": "TODO"}, "TODO x", False),
        ("contains_all", {"terms": ["a", "B"]}, "A b", True),
        ("contains_all", {"terms": ["a", "B"], "ignore_case": False}, "A b", False),
        ("contains_none", {"terms": ["sorry"]}, "Sorry!", False),
        ("length_between", {"min": 2, "max": 4}, "  abc ", True),
        ("length_between", {"max": 2}, "abc", False),
        ("line_count_between", {"min": 2}, "a\n\nb", True),
        ("json_parseable", {}, "```json\n{\"a\": 1}\n```", True),
        ("json_parseable", {}, "{bad", False),
        ("json_keys", {"keys": ["a"]}, "[1]", False),
        ("numeric_range", {"min": 0, "max": 10}, "steps 100 then 7", True),
        ("numeric_range", {"min": 1000}, "total 1,234.5", True),
        ("numeric_range", {"max": 0}, "no digits", False),
        ("numeric_present", {}, "x=-3.5e2", True),
        ("nonempty", {}, "   ", False),
    ],
)
def test_invariant_kinds(kind, spec, out, expected):
    o = sv.evaluate_invariant(out, {"kind": kind, **spec})
    assert o.passed is expected and o.error is None


@pytest.mark.parametrize(
    "spec,err_prefix",
    [
        ({"kind": "bogus"}, "unknown_kind"),
        ({"kind": "regex_match"}, "InvariantSpecError"),
        ({"kind": "regex_match", "pattern": "("}, "error"),
        ({"kind": "numeric_range"}, None),  # no number in output -> plain fail
        ({"kind": "nonempty", "weight": -1}, "invalid_weight"),
        ({"kind": "nonempty", "weight": "x"}, "invalid_weight"),
        ({"kind": "nonempty", "weight": float("nan")}, "invalid_weight"),
    ],
)
def test_malformed_invariants_fail_closed(spec, err_prefix):
    o = sv.evaluate_invariant("text", spec)
    assert o.passed is False
    if err_prefix:
        assert o.error and o.error.startswith(err_prefix)


def test_numeric_range_without_bounds_errors():
    o = sv.evaluate_invariant("5", {"kind": "numeric_range"})
    assert not o.passed and "InvariantSpecError" in o.error


# ---------------------------------------------------------------- scoring


def test_weighted_proxy_reward_and_threshold():
    invs = [
        {"id": "a", "kind": "nonempty", "weight": 3},
        {"id": "b", "kind": "regex_match", "pattern": "zzz", "weight": 1},
    ]
    s = _score("hello", invs, pass_threshold=0.75)
    assert s.proxy_reward == pytest.approx(0.75)
    assert s.surrogate_pass is True and s.authority == "surrogate" and s.final_correct is True
    s2 = _score("hello", invs)  # default threshold 1.0
    assert s2.surrogate_pass is False and s2.n_passed == 1


def test_invalid_threshold_raises():
    with pytest.raises(ValueError):
        _score("x", pass_threshold=1.5)


@pytest.mark.parametrize(
    "check,gen,ver,reason",
    [
        (None, GEN, VER, "no_cross_family_check_injected"),
        (xfam, "qwen-a", "qwen-b", "same_or_unknown_family"),
        (xfam, None, VER, "missing_model_identity"),
        (lambda g, v: 1 / 0, GEN, VER, "check_raised:ZeroDivisionError"),
    ],
)
def test_cross_family_fail_closed(check, gen, ver, reason):
    s = sv.score_candidate(
        '{"result":1,"why":2}', JSON_INVS, generator_model=gen, verifier_model=ver,
        check_cross_family=check,
    )
    assert s.status == sv.STATUS_CROSS_FAMILY_REJECTED
    assert s.cross_family_reason == reason
    assert s.proxy_reward is None and s.outcomes == [] and s.final_correct is None


def test_cross_family_rejected_still_uses_oracle():
    s = _score("x", check_cross_family=None, oracle_correct=True)
    assert s.status == sv.STATUS_CROSS_FAMILY_REJECTED
    assert s.final_correct is True and s.authority == "oracle"


def test_no_invariants_status():
    s = _score("x", [])
    assert s.status == sv.STATUS_NO_INVARIANTS and s.final_correct is None
    s2 = _score("x", [{"kind": "nonempty", "weight": 0}])
    assert s2.status == sv.STATUS_NO_INVARIANTS


def test_oracle_is_authoritative_and_conflict_recorded():
    s = _score('{"result": 1, "why": "x"}', oracle_correct=False)
    assert s.surrogate_pass is True
    assert s.final_correct is False and s.authority == "oracle" and s.oracle_conflict
    s2 = _score('{"result": 1, "why": "x"}', oracle_correct=True)
    assert not s2.oracle_conflict and s2.final_correct is True


def test_author_projection_is_opaque():
    invs = [{"id": "secret-inv", "kind": "regex_match", "pattern": "SECRETPATTERN"}]
    s = _score("nothing", invs, gold="hidden-gold", oracle_correct=False)
    view = sv.project_for_author(s)
    assert view == {"task_id": "t", "correct": False}
    blob = json.dumps(view)
    for needle in ("secret-inv", "SECRETPATTERN", "hidden-gold", "proxy"):
        assert needle not in blob


def test_dense_feedback_is_verifier_side():
    s = _score('{"result": 1}')
    fb = sv.dense_feedback(s)
    assert fb["proxy_reward"] == 0.5 and fb["invariants"] == {"json": True, "keys": False}


def test_to_dict_has_schema():
    d = _score("x").to_dict()
    assert d["schema_version"] == sv.SCHEMA_VERSION
    json.dumps(d)


# ---------------------------------------------------------------- calibration


def _mk(proxy, oracle, passed=None, status=sv.STATUS_SCORED):
    return sv.SurrogateScore(
        task_id="x", status=status, proxy_reward=proxy, oracle_correct=oracle,
        surrogate_pass=(proxy >= 1.0) if passed is None and proxy is not None else passed,
    )


def test_pearson_spearman_basics():
    assert sv.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert sv.pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert sv.pearson([1, 1, 1], [0, 1, 0]) is None
    assert sv.pearson([1], [1]) is None
    assert sv.spearman([1, 2, 2, 10], [1, 2, 2, 3]) == pytest.approx(1.0)
    assert sv._ranks([5, 1, 5]) == [2.5, 1.0, 2.5]


def test_calibration_calibrated():
    scores = [_mk(1.0, True) for _ in range(6)] + [_mk(0.0, False) for _ in range(6)]
    rep = sv.calibration_report(scores)
    assert rep.verdict == sv.VERDICT_CALIBRATED
    assert rep.point_biserial == pytest.approx(1.0)
    assert rep.precision == rep.recall == rep.agreement == 1.0


def test_calibration_low_precision_flags_miscalibrated():
    # Surrogate passes everything partially: correlated but passes wrong answers.
    scores = (
        [_mk(1.0, True) for _ in range(6)]
        + [_mk(1.0, False) for _ in range(3)]
        + [_mk(0.0, False) for _ in range(6)]
    )
    rep = sv.calibration_report(scores)
    assert rep.point_biserial > 0.5
    assert rep.precision == pytest.approx(6 / 9)
    assert rep.verdict == sv.VERDICT_MISCALIBRATED
    assert any(r.startswith("precision=") for r in rep.reasons)


def test_calibration_low_correlation():
    scores = [_mk(1.0, i % 2 == 0) for i in range(6)] + [_mk(0.0, i % 2 == 0) for i in range(6)]
    rep = sv.calibration_report(scores, min_precision=0.0)
    assert rep.verdict == sv.VERDICT_MISCALIBRATED
    assert any(r.startswith("point_biserial=") for r in rep.reasons)


def test_calibration_no_surrogate_passes_is_miscalibrated():
    scores = [_mk(0.5, True) for _ in range(6)] + [_mk(0.0, False) for _ in range(6)]
    rep = sv.calibration_report(scores)
    assert rep.precision is None
    assert rep.verdict == sv.VERDICT_MISCALIBRATED


def test_calibration_insufficient_and_skips():
    scores = [
        _mk(1.0, True),
        _mk(0.0, False),
        _mk(1.0, None),
        _mk(None, True),
        _mk(1.0, True, status=sv.STATUS_CROSS_FAMILY_REJECTED),
    ]
    rep = sv.calibration_report(scores)
    assert rep.n == 2 and rep.n_skipped == 3
    assert rep.verdict == sv.VERDICT_INSUFFICIENT
    const = sv.calibration_report([_mk(1.0, True) for _ in range(12)])
    assert const.verdict == sv.VERDICT_INSUFFICIENT
    assert sv.calibration_report([]).agreement is None
    assert const.to_dict()["schema_version"] == sv.CALIBRATION_SCHEMA_VERSION


# ---------------------------------------------------------------- batch / CLI


def _tasks(n=12):
    out = []
    for i in range(n):
        good = i % 2 == 0
        out.append({
            "task_id": f"t{i}",
            "output": '{"result": 7, "why": "w"}' if good else "dunno",
            "invariants": JSON_INVS + ([{"id": "leak", "kind": "contains_all", "terms": ["gold7x"]}]),
            "generator_model": "qwen3-27b",
            "verifier_model": "gemma-4" if i != 1 else "qwen3-35b",
            "gold": "gold7x",
            "oracle_correct": good,
        })
    return out


def test_score_batch():
    rep = sv.score_batch(_tasks(), check_cross_family=sv._distinct_prefix_check)
    assert rep["n_tasks"] == 12
    assert rep["status_counts"][sv.STATUS_CROSS_FAMILY_REJECTED] == 1
    assert rep["n_leaked_invariants"] == 11
    assert all(set(v) == {"task_id", "correct"} for v in rep["author_view"])
    assert rep["calibration"]["n"] == 11 and rep["calibration"]["verdict"] == "CALIBRATED"
    assert "gold7x" not in json.dumps(rep["author_view"] + rep["verifier_view"])


def test_distinct_prefix_check():
    assert sv._distinct_prefix_check("Qwen3-27B", "gemma-4")
    assert not sv._distinct_prefix_check("qwen3-27b", "/m/Qwen3.6-35B")
    assert not sv._distinct_prefix_check("", "gemma")


def test_cli_fixture_and_self_test(tmp_path, capsys):
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps({"tasks": _tasks()}))
    assert sv.main(["--fixture", str(fx), "--min-n", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["calibration"]["thresholds"]["min_n"] == 5.0
    assert sv.main(["--self-test"]) == 0
    assert "PASS" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        sv.main([])
