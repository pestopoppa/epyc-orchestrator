import json

from scripts.analysis import serving_calls_ratio_check as m


def _setup(tmp_path, n_rec=3, n_log=3, health=None):
    r = tmp_path / "r.jsonl"
    r.write_text("\n".join(json.dumps({"method": "infer", "pid": 1}) for _ in range(n_rec))
                 + "\n" + json.dumps({"method": "other", "pid": 1}) + "\nnot json\n")
    lg = tmp_path / "l.log"
    lg.write_text("\n".join("llama POST /completion start" for _ in range(n_log)) + "\nnoise\n")
    h = tmp_path / "h.json"
    h.write_text(json.dumps(health or [{"pid": 1, "write_failed": 0, "build_failed": 0}]))
    return ["--records", str(r), "--log", str(lg), "--health", str(h)]


def test_pass(tmp_path):
    assert m.main(_setup(tmp_path)) == 0


def test_ratio_mismatch_fails(tmp_path):
    assert m.main(_setup(tmp_path, n_rec=1, n_log=3)) == 1


def test_write_failed_fails_closed(tmp_path):
    assert m.main(_setup(tmp_path, health=[{"pid": 1, "write_failed": 2, "build_failed": 0}])) == 1


def test_missing_health_key_fails(tmp_path):
    assert m.main(_setup(tmp_path, health=[{"pid": 1}])) == 1


def test_zero_not_pass(tmp_path):
    assert m.main(_setup(tmp_path, n_rec=0, n_log=0)) == 1
