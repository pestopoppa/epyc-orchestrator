"""Wave CN: Tier 4 (t4.live_work.v1) eval tower integration (offline)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import controller_io  # noqa: E402
import eval_tower  # noqa: E402
import t4_eval  # noqa: E402

ARCHS = [f"arch{i}" for i in range(6)]


@pytest.fixture
def dataset(tmp_path):
    p = tmp_path / "t4.jsonl"
    rows = [
        {"task_id": f"{a}-{i:02d}", "archetype": a, "prompt": f"p{i}", "context": ["c", "c"]}
        for a in ARCHS
        for i in range(30)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return p


def _tower():
    return eval_tower.EvalTower.__new__(eval_tower.EvalTower)


def test_split_and_load(dataset):
    qs, meta = t4_eval.load_t4_questions(dataset, split="all", n=180)
    assert len(qs) == 180
    assert sum(q["scoring_config"]["t4_split"] == "dev" for q in qs) == 120
    assert sum(q["scoring_config"]["t4_split"] == "holdout" for q in qs) == 60
    qs, meta = t4_eval.load_t4_questions(dataset, split="dev", n=36)
    assert meta["archetype_counts"] == {a: 6 for a in ARCHS}
    assert meta["available_n"] == 120
    assert all(q["tier"] == 4 and q["scoring_method"] == "t4_oracle" for q in qs)
    qs, _ = t4_eval.load_t4_questions(dataset, exclude_qids={"arch0-01"})
    assert "arch0-01" not in {q["qid"] for q in qs}
    with pytest.raises(ValueError):
        t4_eval.load_t4_questions(dataset, split="bogus")
    assert t4_eval.render_t4_prompt({"prompt": "x", "context": ["c", "c"]}) == "x\n--- CONTEXT ---\nc"
    dict_prompt = t4_eval.render_t4_prompt(
        {"prompt": "fix bug", "context": {"traceback": "ZeroDivisionError", "meta": {"line": 9}}}
    )
    assert "[traceback]\nZeroDivisionError" in dict_prompt
    assert '"line": 9' in dict_prompt


def test_real_sealed_t4_v1_dataset_smoke():
    p = t4_eval.default_dataset_path()
    if not p.is_file():
        pytest.skip(f"sealed T4 dataset not present at {p}")
    qs, meta = t4_eval.load_t4_questions(p, split="all", n=180)
    assert len(qs) == 179 and meta["actual_n"] == 179
    assert sum(q["scoring_config"]["t4_split"] == "dev" for q in qs) == 119
    assert sum(q["scoring_config"]["t4_split"] == "holdout" for q in qs) == 60
    ds_qs = [q for q in qs if q["scoring_config"]["t4_archetype"] == "dispatch_scoping"]
    assert ds_qs and all('"inference" or "non-inference"' in q["prompt"] for q in ds_qs)
    assert all(28 <= len(v) <= 30 for v in [[q for q in qs if q["scoring_config"]["t4_archetype"] == a] for a in meta["archetype_counts"]])
    # Verify dict context values are actually rendered (not just keys)
    with_ctx = [q for q in qs if q["scoring_config"]["t4_task"].get("context")]
    assert with_ctx and any("--- CONTEXT ---" in q["prompt"] and "[" in q["prompt"] for q in with_ctx)


def test_score_bridge(monkeypatch):
    monkeypatch.setattr(t4_eval, "_EVALUATE_TASK_FN", lambda t, a: {"passed": True})
    assert t4_eval.score_t4_answer({}, "a")["score"] == 1.0


def test_eval_t4_missing_dataset(tmp_path):
    r = _tower().eval_t4(dataset_path=tmp_path / "nope.jsonl")
    assert r.tier == 4 and r.quality_measured is False


def test_eval_t4_end_to_end(dataset, monkeypatch):
    t = _tower()
    t.timeout = 1

    def fake_batch(questions, client, **kw):
        return [
            SimpleNamespace(qid=q["qid"], question_id=q["qid"], correct=q["qid"].endswith("0"))
            for q in questions
        ]

    monkeypatch.setattr(t, "_eval_batch", fake_batch, raising=False)
    monkeypatch.setattr(
        t, "_aggregate", lambda results, tier: SimpleNamespace(tier=tier, details={}, quality_measured=True),
        raising=False,
    )
    r = t.eval_t4(n=36, split="dev", dataset_path=dataset)
    pol = r.details["t4_policy"]
    assert r.tier == 4 and pol["version"] == "t4-live-work-v1"
    assert pol["split_breakdown"]["dev"]["n"] == 36
    assert pol["split_breakdown"]["holdout"]["n"] == 0
    assert set(pol["per_archetype"]) == set(ARCHS)


def test_oracle_exception_is_scoring_failed(monkeypatch):
    def boom(t, a):
        raise RuntimeError("oracle exploded")

    monkeypatch.setattr(t4_eval, "_EVALUATE_TASK_FN", boom)
    monkeypatch.setattr(eval_tower, "_import_t4_eval", lambda: t4_eval)
    with pytest.raises(RuntimeError):
        t4_eval.score_t4_answer({}, "a")
    assert "t4_oracle" in eval_tower._EXPECTED_FREE_SCORERS


def test_evaluate_dispatch(monkeypatch):
    t = _tower()
    seen = {}
    monkeypatch.setattr(t, "eval_t4", lambda **kw: seen.update(kw) or "ok", raising=False)
    assert t.evaluate(tier=4, t4_split="dev", t4_n=36) == "ok"
    assert seen["split"] == "dev" and seen["n"] == 36


def test_controller_io_tier4():
    assert 4 in controller_io.DEEP_EVAL_TIERS
    assert controller_io.validate_single_variable({"type": "deep_eval", "tier": 4, "split": "dev", "n": 36}) is None


def test_action_deep_eval_forwards_t4_params(monkeypatch):
    import actions

    seen = {}
    fake_result = SimpleNamespace(
        tier=4, quality=2.0, reliability=1.0, quality_measured=True,
        eval_wall_s=1.0, details={},
    )
    ctx = SimpleNamespace(
        state={},
        journal=None,
        tower=SimpleNamespace(evaluate=lambda **kw: seen.update(kw) or fake_result),
    )
    monkeypatch.setenv("AUTOPILOT_FLUSH_KV_BEFORE_TRIAL", "0")
    res, species = actions._action_deep_eval({"type": "deep_eval", "tier": 4, "split": "dev", "n": 36}, ctx)
    assert species == "seeder" and res is fake_result
    assert seen == {"tier": 4, "t4_split": "dev", "t4_n": 36}
