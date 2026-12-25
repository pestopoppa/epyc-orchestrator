"""CJ-6a IFBench corpus loader / scorer adapter tests (offline, zero-inference)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "benchmark"))
import ifbench_scorer_adapter as ad  # noqa: E402

ROW = {"key": "1", "prompt": "p", "instruction_id_list": ["a:b"], "kwargs": [{}]}


def _write(tmp_path, rows):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_loader_and_sha_match(tmp_path):
    p = _write(tmp_path, [ROW])
    rows = ad.load_corpus(p, expected_sha256=ad.sha256_file(p))
    assert rows == [ROW]
    assert ad.corpus_stats(rows) == {"prompts": 1, "instances": 1, "distinct_ids": 1}


def test_sha_mismatch_fails_closed(tmp_path):
    p = _write(tmp_path, [ROW])
    with pytest.raises(ad.IFBenchError, match="mismatch"):
        ad.load_corpus(p)  # default expected hash is the real corpus


@pytest.mark.parametrize("bad", [
    {"key": "1", "prompt": "p", "instruction_id_list": ["a"]},
    {**ROW, "kwargs": []},
    {**ROW, "instruction_id_list": []},
    {**ROW, "prompt": 3},
])
def test_schema_validation(tmp_path, bad):
    p = _write(tmp_path, [bad])
    with pytest.raises(ad.IFBenchError):
        ad.load_corpus(p, expected_sha256=None)


def test_missing_corpus_and_evaluator(tmp_path):
    with pytest.raises(ad.IFBenchError):
        ad.load_corpus(tmp_path / "nope.jsonl")
    with pytest.raises(ad.IFBenchError, match="evaluator not found"):
        ad.load_evaluator(tmp_path)


def test_score_format_with_stub_evaluator(tmp_path, monkeypatch):
    class Out:
        def __init__(self, ok):
            self.follow_all_instructions = ok
            self.follow_instruction_list = [ok]

    class Lib:
        InputExample = staticmethod(lambda **k: type("I", (), k)())
        test_instruction_following_strict = staticmethod(lambda inp, m: Out(bool(m.get(inp.prompt))))
        test_instruction_following_loose = staticmethod(lambda inp, m: Out(True))

    monkeypatch.setattr(ad, "load_evaluator", lambda root=None: Lib)
    res = ad.score([ROW], {"1": "hi"})
    assert res["summary"]["strict"]["prompt_accuracy"] == 1.0
    assert res["summary"]["loose"]["instruction_accuracy"] == 1.0
    d = res["dispositions"][0]
    assert d["key"] == "1" and d["scored"] and d["strict"]["follow_list"] == [True]
    assert ad.score([ROW], {})["summary"]["strict"]["prompt_accuracy"] == 0.0


def _real_ready():
    if not ad.DEFAULT_CORPUS.is_file():
        return "IFBench cache absent"
    try:
        ad.load_evaluator()
    except ad.IFBenchError as e:
        return str(e)
    return None


def test_real_corpus_stats():
    if not ad.DEFAULT_CORPUS.is_file():
        pytest.skip("IFBench cache absent")
    rows = ad.load_corpus()
    assert ad.corpus_stats(rows) == {"prompts": 300, "instances": 344, "distinct_ids": 58}


def test_real_smoke_all_58_ids():
    reason = _real_ready()
    if reason:
        pytest.skip(reason)
    res = ad.smoke_offline()
    assert res["corpus"]["distinct_ids"] == 58
    seen = {i for d in res["dispositions"] for i in d["instruction_id_list"]}
    assert len(seen) == 58
    for m in ("strict", "loose"):
        assert 0.0 <= res["summary"][m]["prompt_accuracy"] <= 1.0
    assert res["summary"]["loose"]["instruction_accuracy"] >= res["summary"]["strict"]["instruction_accuracy"]
