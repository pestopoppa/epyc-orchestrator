"""B2-14 / B2-18: shared role-arm body, unmeasured placeholder, identity helper, env_int."""

from __future__ import annotations

from types import SimpleNamespace

import eval_tower  # noqa: E402


def test_unmeasured_result_is_zero_and_flagged():
    r = eval_tower._unmeasured_result(2, "some_reason", details={"k": 1}, core_id="c")
    assert r.tier == 2
    assert r.quality_measured is False
    assert r.quality_unmeasured_reason == "some_reason"
    assert (r.quality, r.speed, r.cost, r.reliability) == (0, 0, 0, 0)
    assert r.details == {"k": 1}
    assert r.core_id == "c"
    # default details is a fresh empty dict
    assert eval_tower._unmeasured_result(3, "x").details == {}


def _row(correct: bool) -> SimpleNamespace:
    return SimpleNamespace(correct=correct)


def test_run_role_arm_calls_sidecar_status_once(monkeypatch):
    tower = object.__new__(eval_tower.EvalTower)
    rows = [_row(True), _row(False), _row(True)]

    monkeypatch.setattr(
        eval_tower.EvalTower,
        "_with_forced_role",
        staticmethod(lambda q, role: {**q, "role": role}),
    )
    monkeypatch.setattr(
        eval_tower.EvalTower, "_eval_batch", lambda self, qs, client, **kw: rows, raising=False
    )
    agg = SimpleNamespace(
        reliability=0.5,
        ece=0.1,
        auroc=0.7,
        details={"confidence_is_real": True, "confidence_source_counts": {"logprob": 3}},
    )
    monkeypatch.setattr(
        eval_tower.EvalTower, "_aggregate", lambda self, results, tier=2: agg, raising=False
    )
    monkeypatch.setattr(eval_tower, "_quality_denominator", lambda results: list(results))
    monkeypatch.setattr(eval_tower, "_quality_correct", lambda r: bool(r.correct))
    calls = {"n": 0}

    def _spy(results):
        calls["n"] += 1
        return {"ok": True}

    monkeypatch.setattr(eval_tower, "_question_sidecar_status", _spy)

    fields, results, scored, got_agg = tower._run_role_arm(
        "frontdoor", [{"id": "a"}, {"id": "b"}, {"id": "c"}], None, label="t"
    )
    assert calls["n"] == 1
    assert fields["role"] == "frontdoor"
    assert fields["n_scored"] == 3
    assert fields["correct"] == 2
    assert fields["accuracy"] == 2 / 3
    assert fields["reliability"] == 0.5
    assert fields["ece"] == 0.1 and fields["auroc"] == 0.7
    assert fields["confidence_source_counts"] == {"logprob": 3}
    assert fields["question_sidecar_persistence"] == {"ok": True}
    assert results is rows and got_agg is agg and len(scored) == 3


def test_identity_set_include_computed_false_has_no_hash():
    q = {"qid": "Q1", "id": "I1", "question_id": "QI1", "prompt": "hello", "suite": "s"}
    ids = eval_tower._question_identity_set(q, include_computed=False)
    assert ids == {"Q1", "I1", "QI1"}
    full = eval_tower._question_identity_set(q)
    assert ids < full  # computed prompt hash only added by default


def test_env_int_delegates_to_core(monkeypatch):
    import src.autopilot_core.env as core_env

    seen = {}

    def fake(name, default, **kw):
        seen["args"] = (name, default)
        return 42

    monkeypatch.setattr(core_env, "env_int", fake)
    assert eval_tower._env_int("X_B214", 7) == 42
    assert seen["args"] == ("X_B214", 7)
