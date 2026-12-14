import pytest

from scripts.autopilot import controller_io as cio


def _wrap(tag, body):
    return f"text\n```{tag}\n{body}\n```\n"


CANON = '{"falsifier": "no gain after 3 replays", "rubric_scores": {"info_gain": 4}}'


@pytest.mark.parametrize(
    "tag",
    ["json:autopilot_rationale", "json autopilot_rationale", "JSON:autopilot_rationale", "autopilot_rationale"],
)
def test_fence_tag_variants(tag):
    r = cio.extract_rationale(_wrap(tag, CANON))
    assert r["falsifier"] == "no gain after 3 replays"
    assert r["rubric_scores"] == {"info_gain": 4}


def test_nested_rationale_object():
    body = '{"rationale": {"hypothesis": "h", "falsifier": "f1", "rubric_scores": {"a": 1}}}'
    r = cio.extract_rationale(_wrap("json:autopilot_rationale", body))
    assert r["falsifier"] == "f1" and r["rubric_scores"] == {"a": 1}


def test_alias_and_list_falsifier():
    r = cio.extract_rationale(_wrap("json:autopilot_rationale", '{"falsification": ["a", "b"]}'))
    assert r["falsifier"] == "a; b"


def test_unclosed_fence_still_parses():
    r = cio.extract_rationale('```json:autopilot_rationale\n{"falsifier": "x"}')
    assert r["falsifier"] == "x"


def test_missing_and_malformed_default_empty():
    assert cio.extract_rationale("nothing")["falsifier"] == ""
    assert cio.extract_rationale(_wrap("json:autopilot_rationale", "{bad"))["falsifier"] == ""
    assert cio.extract_rationale(_wrap("json:autopilot_rationale", "[1]"))["falsifier"] == ""


def test_claim_ids_preserved():
    r = cio.extract_rationale(_wrap("json:autopilot_rationale", '{"falsifier":"x","vidya_claim_ids":["c1"]}'))
    assert r["vidya_claim_ids"] == ["c1"]


def test_repair_path_variant_fence():
    r = cio.extract_rationale_with_repair(
        _wrap("json autopilot_rationale", '{"falsifier": "zzz long enough falsifier", "rubric_scores": {}}'),
        complete=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no repair expected")),
    )
    assert r.value["falsifier"] == "zzz long enough falsifier"


def test_extract_rationale_prose_falsifier_fallback():
    raw = (
        '```json\n{"type": "numeric_trial", "surface": "memrl_retrieval"}\n```\n'
        "- **Falsifier:** Revert if T1 quality drops > 0.05 across two replay trials.\n"
    )
    out = cio.extract_rationale(raw)
    assert out["falsifier"] == "Revert if T1 quality drops > 0.05 across two replay trials."
    assert out["rubric_scores"] == {}


def test_extract_rationale_with_repair_prose_falsifier_fallback():
    raw = (
        "Proposal rationale.\n"
        "Falsification criterion: Reject if aggregate speed drops below 70 t/s.\n"
    )
    res = cio.extract_rationale_with_repair(raw, complete=lambda _p: "")
    assert res.value["falsifier"] == "Reject if aggregate speed drops below 70 t/s."
    assert res.status == "parsed"
