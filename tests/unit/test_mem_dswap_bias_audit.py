"""Unit tests for scripts/eval/mem_dswap_bias_audit.py (MEM-DSWAP-BIAS-AUDIT-1)."""
from __future__ import annotations

from fractions import Fraction
import io
import json
from pathlib import Path
import struct
import sys

import pytest

_EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "eval"
if str(_EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_EVAL_SCRIPTS))

import mem_dswap_bias_audit as mda  # noqa: E402


# ------------------------------------------------------------------ helpers
def _rows(live: int, empty: int, swapped: int, n: int = 10) -> list[dict]:
    return [
        {
            "episode_id": f"ep{i}",
            "live_correct": i < live,
            "empty_correct": i < empty,
            "swapped_correct": i < swapped,
        }
        for i in range(n)
    ]


def _gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _make_gguf(tensors: list[tuple[str, list[int], int]], *, version: int = 3) -> bytes:
    kv = [
        _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("memt"),
        _gguf_str("memt.slots") + struct.pack("<I", 4) + struct.pack("<I", 16),
        _gguf_str("memt.layers")
        + struct.pack("<I", 9)
        + struct.pack("<I", 5)
        + struct.pack("<Q", 2)
        + struct.pack("<ii", 3, 7),
    ]
    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv)) + b"".join(kv)
    for name, dims, ttype in tensors:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ttype, 0)
    return out


# ------------------------------------------------------------------ judge_fixed
@pytest.mark.parametrize(
    ("answer", "gold", "expected"),
    [
        ("24ヶ月です", "4ヶ月", False),
        ("4ヶ月です", "4ヶ月", True),
        ("about 4 months", "4", True),
        ("about 24 months", "4", False),
        ("about 4.5 months", "4", True),  # '.' is a non-digit edge
        ("The cat sat", "cat", True),
        ("concatenate", "cat", False),
        ("CAT!", "cat", True),
        ("ｃａｔ", "cat", True),  # NFKC fullwidth
        ("Tokyo", ["Kyoto", "tokyo"], True),
        ("", "x", False),
        (None, "x", False),
        ("anything", "", False),
        ("東京都", "東京", True),  # non-ASCII: plain containment
    ],
)
def test_judge_fixed_boundaries(answer, gold, expected):
    assert mda.judge_fixed(answer, gold) is expected


# ------------------------------------------------------------------ recall audit
def test_genuine_memory_passes_with_exact_deltas():
    r = mda.compute_recall_audit(_rows(live=9, empty=1, swapped=2))
    assert r["acc_exact"] == {"live": "9/10", "empty": "1/10", "swapped": "2/10"}
    assert r["deltas_pp"] == {
        "live_minus_empty": 80.0,
        "live_minus_swapped": 70.0,
        "swapped_minus_empty": 10.0,
    }
    assert r["warn_mode_bias"] is False and r["stop_on_futility"] is False
    assert r["reasons"] == []
    assert r["empty_state_hits"] == ["ep0"]


def test_memt_readme_like_empty_state_triggers_futility():
    # empty = 80% (README), live 100% -> dzero = +20 pp < +30 pp.
    r = mda.compute_recall_audit(_rows(live=10, empty=8, swapped=3))
    assert r["stop_on_futility"] is True and r["warn_mode_bias"] is True
    assert r["deltas_pp"]["live_minus_empty"] == 20.0
    assert any(x.startswith("dzero_below_threshold") for x in r["reasons"])


def test_futility_boundary_is_exact_not_float():
    # 0.7 - 0.4 is 0.29999999999999993 in float; exact arithmetic gives exactly 30 pp.
    r = mda.compute_recall_audit(_rows(live=7, empty=4, swapped=0))
    assert r["deltas_pp"]["live_minus_empty"] == 30.0
    assert r["stop_on_futility"] is False
    assert (0.7 - 0.4) < 0.30  # the float trap this guards against


def test_dzero_just_below_threshold_stops():
    r = mda.compute_recall_audit(_rows(live=59, empty=30, swapped=0, n=100))
    assert r["deltas_pp"]["live_minus_empty"] == 29.0
    assert r["stop_on_futility"] is True


def test_swapped_mode_bias_warns_without_futility():
    # Big dzero but any non-empty state elicits the answer -> mode/template bias.
    r = mda.compute_recall_audit(_rows(live=9, empty=0, swapped=8))
    assert r["stop_on_futility"] is False
    assert r["warn_mode_bias"] is True
    assert r["reasons"] == ["dswap_below_threshold:10.0pp<15.0pp"]
    assert r["dswap_over_dzero"] == pytest.approx(1 / 9, abs=1e-6)


def test_custom_thresholds():
    r = mda.compute_recall_audit(
        _rows(live=9, empty=1, swapped=2), min_dzero=Fraction(90, 100), min_dswap=Fraction(0)
    )
    assert r["stop_on_futility"] is True
    assert r["thresholds"]["min_dzero_pp"] == 90.0


def test_empty_input_is_futile():
    r = mda.compute_recall_audit([])
    assert r["n_episodes"] == 0 and r["stop_on_futility"] and r["reasons"] == ["no_episodes"]


def test_answers_scored_with_judge_fixed():
    rows = [
        {"episode_id": "a", "gold": "4ヶ月", "live_answer": "4ヶ月",
         "empty_answer": "24ヶ月", "swapped_answer": "14ヶ月"},
        {"episode_id": "b", "gold": ["Alice"], "live_answer": "alice did",
         "empty_answer": "I don't know", "swapped_correct": False},
    ]
    r = mda.compute_recall_audit(rows)
    assert r["hits"] == {"live": 2, "empty": 0, "swapped": 0}


def test_nll_eval_v2_mode_bias_flag():
    # mz = 1.0, ms = 0.05 -> ms/mz = 0.05 < 0.15 and mz > 0.5 -> nll_mode_bias.
    rows = _rows(live=9, empty=0, swapped=0)
    for row in rows:
        row.update(live_nll=1.0, empty_nll=2.0, swapped_nll=1.05)
    r = mda.compute_recall_audit(rows)
    assert r["nll"]["n_evaluated"] == 10
    assert r["nll"]["mz_mean"] == pytest.approx(1.0)
    assert r["nll"]["ms_over_mz"] == pytest.approx(0.05)
    assert r["nll"]["nll_mode_bias"] is True
    assert r["nll"]["item_mode_bias_rate"] == 1.0
    assert r["warn_mode_bias"] is True and r["stop_on_futility"] is False


def test_nll_specific_memory_not_flagged():
    rows = _rows(live=9, empty=0, swapped=0)
    for row in rows:
        row.update(live_nll=1.0, empty_nll=2.0, swapped_nll=1.9)
    r = mda.compute_recall_audit(rows)
    assert r["nll"]["nll_mode_bias"] is False
    assert r["warn_mode_bias"] is False


def test_nll_small_mz_not_flagged_and_zero_mz_safe():
    rows = _rows(live=9, empty=0, swapped=0)
    for row in rows:
        row.update(live_nll=1.0, empty_nll=1.0, swapped_nll=1.0)
    r = mda.compute_recall_audit(rows)
    assert r["nll"]["ms_over_mz"] is None
    assert r["nll"]["nll_mode_bias"] is False


@pytest.mark.parametrize(
    ("row", "msg"),
    [
        ({"episode_id": "x", "live_correct": True, "empty_correct": False}, "missing swapped"),
        ({"episode_id": "x", "live_answer": "a", "empty_correct": 0, "swapped_correct": 0},
         "without gold"),
        ({"episode_id": "x", "live_correct": "yes", "empty_correct": 0, "swapped_correct": 0},
         "expected bool"),
        ({"episode_id": "x", "live_correct": 1, "empty_correct": 0, "swapped_correct": 0,
          "live_nll": 1.0}, "partial NLL"),
        ({"episode_id": "x", "live_correct": 1, "empty_correct": 0, "swapped_correct": 0,
          "live_nll": 1.0, "empty_nll": float("nan"), "swapped_nll": 1.0}, "non-finite"),
    ],
)
def test_malformed_rows_fail_closed(row, msg):
    with pytest.raises(mda.AuditInputError, match=msg):
        mda.compute_recall_audit([row])


def test_duplicate_episode_ids_rejected():
    rows = _rows(1, 0, 0, n=2)
    rows[1]["episode_id"] = "ep0"
    with pytest.raises(mda.AuditInputError, match="duplicate"):
        mda.compute_recall_audit(rows)


# ------------------------------------------------------------------ GGUF
def test_gguf_inventory_and_supported_types():
    blob = _make_gguf([("tok_embd.weight", [4096, 32], 8), ("memt.g_proj.weight", [16, 16], 0)])
    inv = mda.read_gguf_inventory(io.BytesIO(blob))
    assert inv["metadata"]["general.architecture"] == "memt"
    assert inv["metadata"]["memt.layers"] == [3, 7]
    rep = mda.gguf_compat_report(inv)
    assert rep["tensor_type_counts"] == {"F32": 1, "Q8_0": 1}
    assert rep["unsupported_tensor_types"] == []
    assert rep["architecture"] == "memt"


def test_gguf_unknown_type_flagged():
    blob = _make_gguf([("w_nf4", [64], 99), ("ok", [8], 1)])
    rep = mda.gguf_compat_report(mda.read_gguf_inventory(io.BytesIO(blob)))
    assert rep["unsupported_tensor_types"] == ["UNKNOWN_99"]
    assert rep["unsupported_tensors"] == ["w_nf4"]


@pytest.mark.parametrize(
    ("blob", "msg"),
    [
        (b"GGML" + b"\0" * 20, "bad magic"),
        (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "unsupported GGUF version"),
        (_make_gguf([("t", [4], 0)])[:-6], "truncated"),
        (b"GGUF" + struct.pack("<IQQ", 3, 1 << 40, 0), "implausible"),
    ],
)
def test_gguf_malformed(blob, msg):
    with pytest.raises(mda.AuditInputError, match=msg):
        mda.read_gguf_inventory(io.BytesIO(blob))


# ------------------------------------------------------------------ ops / builds
def test_ops_manifest_counts_cuda_only():
    rep = mda.ops_compat_report(
        {"ops": [
            {"name": "MUL_MAT", "backends": ["cpu", "cuda", "hip"]},
            {"name": "MEMT_READ_MIX", "backends": ["CUDA"]},
            {"name": "MEMT_COMMIT", "backends": ["cuda", "ROCm"]},
            {"name": "SOFT_MAX", "backends": ["cpu"]},
        ]}
    )
    assert rep["cuda_only_ops"] == 1
    assert rep["cuda_only_op_names"] == ["MEMT_READ_MIX"]
    assert rep["ops_missing_cpu"] == ["MEMT_COMMIT", "MEMT_READ_MIX"]
    assert rep["ops_missing_hip"] == ["MEMT_READ_MIX", "SOFT_MAX"]


@pytest.mark.parametrize("bad", [{"ops": "x"}, [{"backends": []}], [1]])
def test_ops_manifest_malformed(bad):
    with pytest.raises(mda.AuditInputError):
        mda.ops_compat_report(bad)


def test_parse_build_results():
    assert mda.parse_build_results(["CPU=ok", "hip=FAIL"]) == {"cpu": True, "hip": False}
    for bad in ["cpu", "cpu=maybe", "=ok"]:
        with pytest.raises(mda.AuditInputError):
            mda.parse_build_results([bad])


def test_compile_verdict_states():
    good_g = {"unsupported_tensor_types": []}
    good_o = {"cuda_only_ops": 0}
    builds = {"cpu": True, "hip": True}
    assert mda.compile_verdict(good_g, good_o, builds)["status"] == "pass"
    inc = mda.compile_verdict(None, good_o, {"cpu": True})
    assert inc["status"] == "incomplete"
    assert inc["missing_evidence"] == ["gguf", "build:hip"]
    bad = mda.compile_verdict(good_g, {"cuda_only_ops": 2}, {"cpu": True, "hip": False})
    assert bad["status"] == "fail" and bad["hip_cpu_compatible"] is False
    assert bad["failures"] == ["cuda_only_ops=2", "build_failed:hip"]


# ------------------------------------------------------------------ report / verdict
@pytest.mark.parametrize(
    ("recall_rows", "compile_status", "verdict", "code"),
    [
        (_rows(9, 1, 2), "pass", "pass", 0),
        (_rows(9, 0, 8), "pass", "warn_mode_bias", 1),
        (_rows(10, 8, 3), "pass", "stop_on_futility", 3),
        (_rows(9, 1, 2), "fail", "compile_fail", 1),
        (_rows(9, 1, 2), "incomplete", "blocked", 2),
        ([], "pass", "blocked", 2),
        (None, "pass", "blocked", 2),
    ],
)
def test_report_verdicts(recall_rows, compile_status, verdict, code):
    recall = None if recall_rows is None else mda.compute_recall_audit(recall_rows)
    rep = mda.build_report(recall=recall, compile_block={"status": compile_status})
    assert rep["verdict"] == verdict
    assert rep["schema_version"] == mda.SCHEMA_VERSION and rep["task_id"] == mda.TASK_ID
    assert mda.verdict_exit_code(verdict) == code


# ------------------------------------------------------------------ CLI
def _write_inputs(tmp_path: Path, rows: list[dict], ops: list[dict]) -> list[str]:
    recall = tmp_path / "recall.jsonl"
    recall.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    gguf = tmp_path / "memt.gguf"
    gguf.write_bytes(_make_gguf([("w", [8], 8)]))
    manifest = tmp_path / "ops.json"
    manifest.write_text(json.dumps({"ops": ops}), encoding="utf-8")
    return ["--recall-jsonl", str(recall), "--gguf", str(gguf), "--ops-manifest", str(manifest),
            "--build-result", "cpu=ok", "--build-result", "hip=ok"]


def test_cli_end_to_end_pass(tmp_path):
    out = tmp_path / "audit.json"
    args = _write_inputs(tmp_path, _rows(9, 1, 2), [{"name": "MUL_MAT", "backends": ["cpu", "hip"]}])
    assert mda.main([*args, "--output", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["verdict"] == "pass"
    assert rep["compile"]["ops"]["cuda_only_ops"] == 0
    assert rep["compile"]["hip_cpu_compatible"] is True
    assert len(rep["artifact"]["sha256"]) == 64
    assert rep["recall"]["deltas_pp"]["live_minus_empty"] == 80.0


def test_cli_futility_exit_code_and_stdout(tmp_path, capsys):
    args = _write_inputs(tmp_path, _rows(10, 8, 3), [{"name": "X", "backends": ["cpu"]}])
    assert mda.main([*args, "--no-hash"]) == mda.EXIT_FUTILITY
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "stop_on_futility"
    assert rep["artifact"]["sha256"] is None


def test_cli_custom_threshold_pp(tmp_path, capsys):
    args = _write_inputs(tmp_path, _rows(10, 8, 3), [{"name": "X", "backends": ["cpu"]}])
    assert mda.main([*args, "--no-hash", "--min-dzero-pp", "20", "--min-dswap-pp", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass"


def test_cli_missing_gguf_is_blocked(tmp_path, capsys):
    recall = tmp_path / "r.jsonl"
    recall.write_text(json.dumps(_rows(9, 1, 2)[0]) + "\n", encoding="utf-8")
    assert mda.main(["--recall-jsonl", str(recall)]) == mda.EXIT_BLOCKED
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "blocked"
    assert "gguf" in rep["compile"]["missing_evidence"]


def test_cli_bad_jsonl_errors(tmp_path, capsys):
    recall = tmp_path / "r.jsonl"
    recall.write_text("{not json\n", encoding="utf-8")
    assert mda.main(["--recall-jsonl", str(recall)]) == mda.EXIT_BLOCKED
    assert "invalid JSON" in capsys.readouterr().err


def test_cli_nonexistent_file_errors(tmp_path, capsys):
    assert mda.main(["--gguf", str(tmp_path / "nope.gguf")]) == mda.EXIT_BLOCKED
    assert "error:" in capsys.readouterr().err
