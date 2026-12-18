from work_unit_audit import audit, classify, corpus_audit, summarize, trial


def row(i=1):
    return {
        "trial_id": i,
        "species": "numeric",
        "pareto_status": "frontier",
        "keep_revert_decision": "keep",
        "reliability": 1,
        "baseline_pin": {"eval_quality_era": "E23"},
        "infra_fingerprint": {"components": {"orchestrator": {"commit": "abc"}}},
        "run_manifest": {"task": {"surface": "test"}, "sources": {"x": "/autopilot-e23-runtime/x"}},
        "eval_details": {
            "core_rotation_index": 1,
            "n_questions_requested": 2,
            "n_questions_completed": 2,
            "eval_wall_s": 3,
            "details": {"errors": 0, "correct": 2},
            "question_results": [
                {"question_id": "a", "tokens_generated": 4},
                {"question_id": "b", "tokens_generated": 6},
            ],
        },
    }


def test_five_fields_and_window():
    t = trial(row())
    assert t["generated_token_work"] == {"value": 10, "source": "question_results.tokens_generated"}
    assert t["attempts"] == 1
    assert t["accepted_changes"] == {"frontier": 1, "promoted": 1}
    assert t["intervention_boundary"]["values"]["surface"] == "test"
    assert t["observed_execution"]["wall_s"] == 3
    assert summarize([t])["generated_token_work"] == 10


def test_missing_and_fallback():
    r = row()
    r["eval_details"]["question_results"][0].pop("tokens_generated")
    assert trial(r)["generated_token_work"]["value"] is None
    r["tokens_per_solved_task"] = 7
    assert trial(r)["generated_token_work"]["value"] == 14
    assert "estimate" in trial(r)["generated_token_work"]["source"]
    assert trial({})["accepted_changes"]["frontier"] is None
    assert classify(summarize([trial({})] * 5)) == "insufficient_data"


def test_classification_regimes():
    base = {
        "attempts": 5,
        "execution_observed": 5,
        "acceptance_observed": 5,
        "execution_failures": 0,
        "frontier": 1,
        "promoted": 0,
    }
    assert classify(base) == "healthy"
    assert classify({**base, "frontier": 0}) == "acceptance_floor"
    assert classify({**base, "execution_failures": 1}) == "execution_floor"
    assert classify({**base, "repeated_ideas": 5}) == "idea_floor"
    assert classify({**base, "frontier": 0, "execution_failures": 1}) == "mixed"
    assert classify({**base, "attempts": 4}) == "insufficient_data"


def test_boundary_and_corpus():
    a, b = row(), row(2)
    b["eval_details"]["core_rotation_index"] = 2
    b["eval_details"]["question_results"][0]["question_id"] = "c"
    result = audit([a, b])
    assert set(result["e23_rotation_batch_boundaries"][0]["changed"]) >= {"rotation", "batch"}
    assert corpus_audit()["difference"] == 1244
    assert corpus_audit()["discrepancy"]
