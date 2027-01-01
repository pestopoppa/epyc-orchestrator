from src.api.routes import dashboard_autopilot as dash

LONG = "orcarouter_Qwen3.8-27B-Uncensored-Q8_0 + DFlash2-Q8_0 (1/3 strat. measured)"


def _refs():
    return [
        {"id": "q38fn", "label": LONG, "qph": 93.0, "stratified_subset": True},
        {"id": "qwen4", "label": "Qwen4-35B", "qph": 163.0},
        {"id": "ds41f", "label": "DS41F-1214", "qph": 5.0},
        {"id": "lfm25", "label": "LFM2.5-1.2B", "qph": 400.0},
    ]


def test_short_labels_keep_full_label():
    refs = _refs()
    dash.assign_solo_xaxis_rows(refs)
    by = {r["id"]: r for r in refs}
    assert by["q38fn"]["shortLabel"] == "27B*"
    assert by["q38fn"]["xLabel"] == "27B* 93.0 q/h"
    assert by["q38fn"]["label"] == LONG
    assert by["qwen4"]["shortLabel"] == "Qwen4"
    assert by["ds41f"]["shortLabel"] == "DS41F"
    assert by["lfm25"]["shortLabel"] == "LFM2.5"
    assert dash.solo_xaxis_short_label({"id": "x", "label": "a_Foo-7B (x)"}) == "Foo-7B"


def test_close_labels_stagger_and_never_overlap():
    refs = [
        {"id": "q38fn", "label": LONG, "qph": 93.0},
        {"id": "qwen4", "label": "Qwen4-35B", "qph": 100.0},
    ]
    assert dash.assign_solo_xaxis_rows(refs) == 2
    assert {r["xRow"] for r in refs} == {0, 1}
    assert all(r["xRowCount"] == 2 for r in refs)


def test_distant_labels_share_row():
    refs = [
        {"id": "ds41f", "label": "d", "qph": 10.0},
        {"id": "lfm25", "label": "l", "qph": 400.0},
    ]
    assert dash.assign_solo_xaxis_rows(refs) == 1


def test_lanes_no_overlap_dense():
    refs = [{"id": f"m{i}", "label": f"m{i}", "qph": 90.0 + i} for i in range(5)]
    n = dash.assign_solo_xaxis_rows(refs, plot_width=640.0)
    assert n == 5
    assert sorted(r["xRow"] for r in refs) == list(range(5))
