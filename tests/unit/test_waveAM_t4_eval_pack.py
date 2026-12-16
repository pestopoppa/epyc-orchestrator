import json

import pytest

from scripts.benchmark import extract_t4_eval_pack as m
from scripts.skillbank.harvest_vault_traces import LeakageIndex


def mk(prompt=None, **kw):
    prompt = prompt or ("Service A retries overlap and double-write records. " * 6)
    item = {
        "id": m.make_id("debugging_recovery", prompt),
        "suite": "t4_realworld",
        "tier": 4,
        "category": "debugging_recovery",
        "prompt": prompt,
        "scoring_method": "rubric_judge",
        "rubric_criteria": ["Identifies the root cause of the race", "Keeps the lock guard intact", "Adds a regression test"],
        "expected_failure_modes": ["suggests_disabling_guard", "premature_success_without_check"],
        "difficulty": "hard",
    }
    item.update(kw)
    return item


def test_valid():
    assert m.validate_t4_item(mk()) is None


@pytest.mark.parametrize("kw", [
    {"tier": 3}, {"suite": "x"}, {"category": "nope"}, {"difficulty": "easy"},
    {"prompt": "short"}, {"rubric_criteria": ["only one criterion here"]},
    {"expected_failure_modes": ["one_mode"]}, {"id": "bad"},
])
def test_schema(kw):
    assert m.validate_t4_item(mk(**kw)) == "schema"


def test_extra_field_schema():
    i = mk()
    i["extra"] = 1
    assert m.validate_t4_item(i) == "schema"


@pytest.mark.parametrize("bad", [
    "see /mnt/raid0/llm/foo", "open /home/node/x", "host Beelzebub down", "user pestopoppa", "ask daniele",
    "key sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789",
])
def test_security(bad):
    p = ("Service A retries overlap and double-write records. " * 6) + bad
    assert m.validate_t4_item(mk(prompt=p)) == "security"


def test_benchmark_leak():
    p = ("Service A retries overlap and double-write records. " * 6) + " like mmlu"
    assert m.validate_t4_item(mk(prompt=p)) == "leakage"


def test_pool_leak(tmp_path):
    pool = tmp_path / "pool.jsonl"
    q = "Service A retries overlap and double-write records."
    pool.write_text(json.dumps({"prompt": q}) + "\n")
    idx = LeakageIndex.from_pool(pool)
    assert m.validate_t4_item(mk(), leakage_index=idx) == "leakage"


def test_dedup():
    a = mk()
    b = mk(prompt=a["prompt"] + " extra")
    assert m.validate_t4_item(b, existing=[a]) == "duplicate"


def test_cli_mock(tmp_path):
    src = tmp_path / "in.jsonl"
    cats = list(m.CATEGORIES)
    src.write_text("".join(
        json.dumps({"categories": [cats[i % 4]], "turns": [{"role": "user", "text": f"task {i} unique words {i*7}"}]}) + "\n"
        for i in range(8)
    ))
    out, rc = tmp_path / "o.jsonl", tmp_path / "r.json"
    assert m.main(["--teacher", "mock", "--input-jsonl", str(src), "--output-jsonl", str(out),
                   "--output-receipt", str(rc), "--leakage-pool", str(tmp_path / "none"),
                   "--max-items", "20"]) == 0
    items = [json.loads(x) for x in out.read_text().splitlines()]
    r = json.loads(rc.read_text())
    assert r["schema"] == m.RECEIPT_SCHEMA
    assert r["accepted"] == len(items) >= 1
    assert set(r["rejections"]) == {"schema", "security", "leakage", "duplicate"}
    assert "prompt" not in rc.read_text().replace("prompts", "")
    assert all(i["suite"] == "t4_realworld" for i in items)
