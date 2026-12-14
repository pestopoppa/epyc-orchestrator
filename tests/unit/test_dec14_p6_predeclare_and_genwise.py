import json
import pytest

from scripts.autopilot import experiment_journal as ej
from scripts.autopilot import proposer_genwise_eval as gw


def _row(tid, q, **kw):
    r = dict(trial_id=tid, timestamp="t", species="s", action_type="a", tier=0, quality=q,
             speed=0.0, cost=0.0, reliability=0.0, pareto_status="dominated")
    r.update(kw)
    return r


def test_legacy_row_backcompat():
    e = ej.JournalEntry.from_row(_row(1, 0.5))
    assert e.expected_signal is None and e.expected_delta is None
    e2 = ej.JournalEntry.from_row(_row(2, 0.6, expected_signal="quality", expected_delta=0.1))
    assert (e2.expected_signal, e2.expected_delta) == ("quality", 0.1)


def test_validate():
    assert ej.validate_predeclared_effect(" Quality ", 1) == ("quality", 1.0)
    for bad in (("bogus", 0.1), ("quality", None), ("quality", float("nan")), ("quality", True)):
        with pytest.raises(ValueError):
            ej.validate_predeclared_effect(*bad)


def test_calibration_summary():
    rows = [_row(1, 0.5), _row(2, 0.6, parent_id=1, expected_signal="quality", expected_delta=0.2),
            _row(3, 0.5, parent_id=2, expected_signal="quality", expected_delta=0.1),
            _row(4, 0.4, parent_id=3, expected_signal="speed", expected_delta=0.1)]
    s = ej.compute_predeclared_calibration_summary([ej.JournalEntry.from_row(r) for r in rows])
    assert s["n_entries"] == 4 and s["n_declared"] == 3 and s["coverage_pct"] == 75.0
    q = s["per_signal"]["quality"]
    assert q["n_scored"] == 2 and q["sign_accuracy"] == 0.5
    assert q["mae"] == pytest.approx(0.15) and q["bias"] == pytest.approx(-0.15)
    assert s["per_signal"]["speed"]["sign_accuracy"] == 0.0
    empty = ej.compute_predeclared_calibration_summary([])
    assert empty["coverage_pct"] == 0.0 and empty["sign_accuracy"] is None


def _era_rows(means):
    out = []
    for i, m in enumerate(means):
        for d in (-0.001, 0.0, 0.001):
            out.append(_row(len(out), m + d, proposer_era=f"E{i}"))
    return out


def test_series_and_noise_pass():
    rep = gw.evaluate(_era_rows([0.5, 0.6, 0.55, 0.7]), reference=0.5, max_consecutive=2)
    assert [s["era"] for s in rep["series"]] == ["E0", "E1", "E2", "E3"]
    assert rep["n_generations"] == 4 and rep["stop_triggered"] is False
    assert rep["series"][2]["regressed"] and rep["series"][3]["consecutive_regressions"] == 0
    assert rep["series"][0]["noise_band"]["half_width"] >= 0
    assert rep["series"][0]["within_noise_of_reference"] is True


def test_stop_triggered_and_noise_absorbs():
    rep = gw.evaluate(_era_rows([0.8, 0.7, 0.6, 0.5]), reference=0.5, max_consecutive=2)
    assert rep["stop_triggered"] and rep["consecutive_regressions"] == 3
    noisy = [_row(i, q, proposer_era=f"E{i // 4}") for i, q in
             enumerate([0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.2, 0.8])]
    assert gw.evaluate(noisy, reference=0.5)["stop_triggered"] is False


def test_cli(tmp_path, capsys):
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _era_rows([0.8, 0.7, 0.6])) + "\nnot json\n")
    assert gw.main(["--journal", str(p), "--reference", "0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["stop_triggered"] is True
