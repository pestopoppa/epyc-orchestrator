"""P17.BT-5c: pairwise comparisons persist both candidate texts, digests and metadata."""

from __future__ import annotations

import json
import math

import pytest

from src.autopilot_core.pair_content_logger import (
    MAX_METADATA_BYTES,
    REDACTION_TOKEN,
    SCHEMA_VERSION,
    PairComparison,
    PairContentLogger,
    PairContentSchemaError,
    build_row,
    read_rows,
    redact_secrets,
    sha256_text,
    truncate_utf8,
    validate_row,
)


def _cmp(**over):
    base = dict(
        trial_id="t-1",
        winner_candidate_id="cand-A",
        loser_candidate_id="cand-B",
        winner_text="The answer is 42.",
        loser_text="I think it is 41.",
        scorer_id="rubric-v3",
        era_id="era-11",
    )
    base.update(over)
    return PairComparison(**base)


def test_logged_row_contains_both_texts_ids_and_digests(tmp_path):
    path = tmp_path / "pairs.jsonl"
    logger = PairContentLogger(path)
    row = logger.log(_cmp(metadata={"judge": "j1", "margin": 0.25}))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    on_disk = json.loads(lines[0])
    assert on_disk == row
    assert on_disk["schema_version"] == SCHEMA_VERSION
    assert on_disk["winner_candidate_id"] == "cand-A"
    assert on_disk["loser_candidate_id"] == "cand-B"
    assert on_disk["winner_text"] == "The answer is 42."
    assert on_disk["loser_text"] == "I think it is 41."
    assert on_disk["winner_sha256"] == sha256_text("The answer is 42.")
    assert on_disk["loser_sha256"] == sha256_text("I think it is 41.")
    assert on_disk["scorer_id"] == "rubric-v3"
    assert on_disk["era_id"] == "era-11"
    assert on_disk["metadata"] == {"judge": "j1", "margin": 0.25}
    assert on_disk["winner_truncated"] is False and on_disk["redactions"] == 0


def test_append_only_and_read_rows_roundtrip(tmp_path):
    path = tmp_path / "sub" / "pairs.jsonl"
    logger = PairContentLogger(path)
    logger.log(_cmp(trial_id="t-1"))
    logger.log_pair(
        trial_id="t-2",
        winner_candidate_id="x",
        loser_candidate_id="y",
        winner_text="wx",
        loser_text="ly",
        scorer_id="s",
        era_id="e",
        prompt_text="Q?",
        logged_at="2026-12-03T00:00:00+00:00",
    )
    rows = list(read_rows(path))
    assert [r["trial_id"] for r in rows] == ["t-1", "t-2"]
    assert rows[1]["prompt_text"] == "Q?"
    assert rows[1]["prompt_sha256"] == sha256_text("Q?")
    assert rows[1]["logged_at"] == "2026-12-03T00:00:00+00:00"


def test_unicode_content_preserved(tmp_path):
    path = tmp_path / "p.jsonl"
    PairContentLogger(path).log(_cmp(winner_text="héllo 世界 🎉", loser_text="naïve\nmulti\nline"))
    (row,) = read_rows(path)
    assert row["winner_text"] == "héllo 世界 🎉"
    assert row["loser_text"] == "naïve\nmulti\nline"


def test_row_sha256_deterministic_excluding_timestamp():
    a = build_row(_cmp(), logged_at="2026-01-01T00:00:00+00:00")
    b = build_row(_cmp(), logged_at="2027-01-01T00:00:00+00:00")
    assert a["row_sha256"] == b["row_sha256"]
    c = build_row(_cmp(loser_text="different"))
    assert c["row_sha256"] != a["row_sha256"]


@pytest.mark.parametrize(
    "over",
    [
        {"trial_id": ""},
        {"trial_id": "   "},
        {"winner_candidate_id": None},
        {"loser_candidate_id": 7},
        {"scorer_id": "a\nb"},
        {"era_id": "x" * 300},
        {"loser_candidate_id": "cand-A"},
        {"winner_text": None},
        {"loser_text": b"bytes"},
        {"prompt_text": 3},
        {"metadata": ["not", "mapping"]},
        {"metadata": {"x": math.nan}},
        {"metadata": {"x": object()}},
        {"metadata": {1: "non-str key"}},
        {"metadata": {"big": "z" * (MAX_METADATA_BYTES + 1)}},
    ],
)
def test_invalid_inputs_rejected_and_nothing_written(tmp_path, over):
    path = tmp_path / "p.jsonl"
    with pytest.raises(PairContentSchemaError):
        PairContentLogger(path).log(_cmp(**over))
    assert not path.exists()


def test_bad_max_text_bytes_rejected(tmp_path):
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            PairContentLogger(tmp_path / "p.jsonl", max_text_bytes=bad)
        with pytest.raises(ValueError):
            build_row(_cmp(), max_text_bytes=bad)


def test_empty_texts_allowed():
    row = build_row(_cmp(winner_text="", loser_text=""))
    assert row["winner_text"] == "" and row["winner_sha256"] == sha256_text("")


def test_truncation_bounds_and_original_digest_preserved():
    long_text = "é" * 10_000  # 20_000 bytes
    row = build_row(_cmp(winner_text=long_text), max_text_bytes=1000)
    assert row["winner_truncated"] is True
    assert len(row["winner_text"].encode("utf-8")) <= 1000
    assert row["winner_text"].endswith("[...TRUNCATED...]")
    assert row["winner_sha256"] == sha256_text(long_text)
    assert row["winner_stored_sha256"] == sha256_text(row["winner_text"])
    assert row["winner_original_bytes"] == 20_000
    assert row["loser_truncated"] is False


def test_truncate_utf8_edge_cases():
    assert truncate_utf8("abc", 3) == ("abc", False)
    out, cut = truncate_utf8("🎉🎉🎉", 5)  # smaller than marker: hard cut on char boundary
    assert cut is True and out == "🎉"
    out, cut = truncate_utf8("x" * 100, 50)
    assert cut and len(out.encode()) <= 50


@pytest.mark.parametrize(
    "secret",
    [
        "sk" + "-abcdefghijklmnopqrstuvwxyz123456",
        "ghp_" + "A" * 36,
        "AK" + "IAABCDEFGHIJKLMNOP",
        "xo" + "xb-1234567890-abcdef",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "api_key=supersecretvalue",
        'password: "hunter2hunter2"',
        "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIB...\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_redaction_removes_secrets(secret):
    text = f"prefix {secret} suffix"
    row = build_row(_cmp(winner_text=text, prompt_text=f"q {secret}"))
    assert REDACTION_TOKEN in row["winner_text"]
    assert secret not in row["winner_text"]
    assert secret not in row["prompt_text"]
    assert "prefix" in row["winner_text"] and "suffix" in row["winner_text"]
    assert row["redactions"] >= 2
    assert row["winner_sha256"] == sha256_text(text)  # digest of original kept for identity
    validate_row(row)


def test_redaction_can_be_disabled():
    text = "token=abcdefgh"
    row = build_row(_cmp(winner_text=text), redact=False)
    assert row["winner_text"] == text and row["redactions"] == 0


def test_redact_secrets_noop_on_clean_text():
    assert redact_secrets("plain answer, no secrets here") == ("plain answer, no secrets here", 0)


def _valid_row():
    return build_row(_cmp(prompt_text="Q"), logged_at="2026-12-03T00:00:00+00:00")


def test_validate_row_accepts_built_row():
    validate_row(_valid_row())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("winner_text"),
        lambda r: r.pop("loser_sha256"),
        lambda r: r.update(extra_field=1),
        lambda r: r.update(schema_version="v0"),
        lambda r: r.update(winner_text="tampered"),
        lambda r: r.update(loser_sha256="0" * 64),
        lambda r: r.update(winner_sha256="NOTHEX"),
        lambda r: r.update(redactions=True),
        lambda r: r.update(winner_truncated="no"),
        lambda r: r.update(loser_candidate_id=r["winner_candidate_id"]),
        lambda r: r.update(prompt_sha256=None),
        lambda r: r.update(metadata={"injected": 1}),
        lambda r: r.update(trial_id=""),
    ],
)
def test_validate_row_rejects_corruption(mutate):
    row = _valid_row()
    mutate(row)
    with pytest.raises(PairContentSchemaError):
        validate_row(row)


def test_validate_row_rejects_non_mapping():
    with pytest.raises(PairContentSchemaError):
        validate_row(["not", "a", "row"])  # type: ignore[arg-type]


def test_read_rows_strict_and_lenient(tmp_path):
    path = tmp_path / "p.jsonl"
    PairContentLogger(path).log(_cmp(trial_id="good-1"))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("{not json\n\n")
        bad = _valid_row()
        bad["winner_text"] = "tampered"
        fh.write(json.dumps(bad) + "\n")
    PairContentLogger(path).log(_cmp(trial_id="good-2"))
    with pytest.raises(PairContentSchemaError, match="line 2"):
        list(read_rows(path))
    assert [r["trial_id"] for r in read_rows(path, strict=False)] == ["good-1", "good-2"]


def test_file_is_owner_only(tmp_path):
    path = tmp_path / "p.jsonl"
    PairContentLogger(path).log(_cmp())
    assert (path.stat().st_mode & 0o077) == 0
