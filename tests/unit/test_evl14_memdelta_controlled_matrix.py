"""EVL14 memdelta controlled matrix validator tests."""
import copy
import json

import pytest

from scripts.autopilot import memdelta_controlled_matrix as m

JUDGE = {"judge_model": "j", "judge_prompt_sha256": "a" * 64, "judge_version": "1"}
EMB = {"embedder_id": "e5", "embedder_dim": 768, "chunking_config": {"size": 512}}


def _arm(aid, **kw):
    a = {
        "arm_id": aid, "kind": "baseline", "judge": dict(JUDGE),
        "counts": {"total_items": 100, "scored_items": 96, "abstention_count": 5,
                   "refusal_count": 1, "timeout_count": 1, "error_count": 3},
        "category_cis": {c: {"ci_low": -0.1, "ci_high": 0.1, "n": 20} for c in m.CATEGORIES},
        "factors": {"memory": aid},
        "context_scores": {"128k": [0.5 if aid == "no_memory" else 0.75] * 96},
    }
    a.update(kw)
    return a


def good():
    return {
        "schema": m.SCHEMA,
        "arms": [
            _arm("no_memory"), _arm("full_context"),
            _arm("verbatim_rag", **EMB, uses_retrieval=True,
                 factors={"retriever": "dense", "reranker": "none"}),
            _arm("swap", kind="single_component_swap", base_arm="verbatim_rag",
                 swapped_component="reranker", **EMB, uses_retrieval=True,
                 factors={"retriever": "dense", "reranker": "ce"}),
        ],
    }


def codes(r):
    return {v["code"] for v in m.validate_receipt(r)}


def arm(r, aid):
    return next(a for a in r["arms"] if a["arm_id"] == aid)


def test_valid():
    assert m.validate_receipt(good()) == []


@pytest.mark.parametrize("name", m.MANDATORY_ARMS)
def test_omitted_mandatory(name):
    r = good()
    r["arms"] = [a for a in r["arms"] if a["arm_id"] != name]
    assert f"missing_{name}_arm" in codes(r)


def test_unmatched_embedder():
    r = good()
    arm(r, "swap")["embedder_id"] = "other"
    assert "unmatched_embedder" in codes(r)


def test_declared_embedder_swap_ok():
    r = good()
    s = arm(r, "swap")
    s.update(embedder_id="other", swapped_component="embedder_swap",
             factors={"retriever": "dense", "reranker": "none", "embedder_swap": "x"})
    assert m.validate_receipt(r) == []


def test_missing_embedder_decl():
    r = good()
    del arm(r, "swap")["embedder_dim"]
    assert "missing_embedder_decl" in codes(r)


def test_missing_denominator():
    r = good()
    del arm(r, "no_memory")["counts"]["timeout_count"]
    assert "missing_denominator" in codes(r)


def test_denominator_mismatch():
    r = good()
    arm(r, "no_memory")["counts"]["scored_items"] = 90
    assert "denominator_mismatch" in codes(r)


def test_total_items_mismatch():
    r = good()
    c = arm(r, "full_context")["counts"]
    c["total_items"], c["scored_items"] = 101, 97
    assert "total_items_mismatch" in codes(r)


def test_cross_judge():
    r = good()
    arm(r, "full_context")["judge"]["judge_version"] = "2"
    assert "cross_judge_pooling" in codes(r)


def test_pooled_flag():
    r = good()
    r["pooled_across_judges"] = True
    assert "cross_judge_pooling" in codes(r)


def test_missing_judge_field():
    r = good()
    del arm(r, "no_memory")["judge"]["judge_model"]
    assert "missing_judge_field" in codes(r)


def test_missing_category_ci():
    r = good()
    del arm(r, "no_memory")["category_cis"]["abstention"]
    assert "missing_category_ci" in codes(r)


def test_macro_only_rejected():
    r = good()
    del arm(r, "no_memory")["category_cis"]
    assert "missing_category_cis" in codes(r)


def test_inverted_ci():
    r = good()
    arm(r, "no_memory")["category_cis"]["abstention"].update(ci_low=1, ci_high=0)
    assert "missing_category_ci" in codes(r)


def test_multi_factor_confound():
    r = good()
    arm(r, "swap")["factors"] = {"retriever": "sparse", "reranker": "ce"}
    assert "multi_factor_confound" in codes(r)


def test_zero_factor_swap():
    r = good()
    arm(r, "swap")["factors"] = {"retriever": "dense", "reranker": "none"}
    assert "multi_factor_confound" in codes(r)


def test_missing_swapped_component():
    r = good()
    del arm(r, "swap")["swapped_component"]
    assert "missing_swapped_component" in codes(r)


def test_bad_schema_and_nonobject():
    r = good()
    r["schema"] = "x"
    assert "bad_schema" in codes(r)
    assert "not_object" in codes([])


def test_cli(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(good()))
    assert m.main(["--input", str(p), "--json"]) == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["valid"] is True and ok_out["violations"] == []

    bad = copy.deepcopy(good())
    bad["arms"].pop(0)
    p.write_text(json.dumps(bad))
    assert m.main(["--input", str(p), "--json"]) == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["valid"] is False and bad_out["violations"]

    assert m.main(["--input", str(tmp_path / "nope.json")]) == 1
