import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "scripts/benchmark/m12k_frontdoor_memory_ab.py"
_spec = importlib.util.spec_from_file_location("m12k_ab", _P)
m = importlib.util.module_from_spec(_spec)
sys.modules["m12k_ab"] = m
_spec.loader.exec_module(m)

ITEMS = [{"id": f"q{i}", "prompt": f"p{i}", "answer": "yes"} for i in range(10)]


def test_unserved_non200_and_inband():
    for s in (429, 500, 502, 503, 504):
        assert m.is_unserved(s, "ok")
    assert m.is_unserved(200, "[ERROR: role down]")
    assert not m.is_unserved(200, "yes")


def test_abba_order():
    o = m.abba_order(5)
    assert o[0] == ("on", "off") and o[1] == ("off", "on")
    assert o[2] == ("off", "on") and o[3] == ("on", "off") and o[4] == ("on", "off")


def test_mcnemar():
    assert m.mcnemar_exact(0, 0) == 1.0
    assert abs(m.mcnemar_exact(0, 5) - 0.0625) < 1e-12
    assert m.mcnemar_exact(3, 3) == 1.0


def test_preflight():
    assert m.preflight({r: True for r in m.REQUIRED_ROLES}) == []
    st = {r: True for r in m.REQUIRED_ROLES}
    st["architect_critic"] = False
    assert m.preflight(st) == ["architect_critic"]
    assert "coder_escalation" in m.preflight({"frontdoor": True})


def test_voided_in_both_arms_and_not_scored_wrong():
    def sender(p):
        if p["prompt"] == "p0" and not p["episodic_lookups"]:
            return {"status": 502, "text": ""}
        return {"status": 200, "text": "yes"}

    r = m.run_ab(ITEMS, sender)
    assert r["n_voided"] == 1 and r["n_scored"] == 9
    p0 = r["pairs"][0]
    assert p0["voided"] and p0["on"]["correct"] is None and p0["off"]["correct"] is None
    assert r["arms"]["on"]["accuracy"] == 1.0 and r["arms"]["off"]["accuracy"] == 1.0
    assert r["verdict"] == "OK"  # exactly 10% is not >10%


def test_futility_over_10pct():
    def sender(p):
        if p["prompt"] in ("p0", "p1"):
            return {"status": 200, "text": "[ERROR unserved"}
        return {"status": 200, "text": "yes"}

    r = m.run_ab(ITEMS, sender)
    assert r["verdict"] == m.FUTILITY_REASON and r["mcnemar_p"] is None


def test_matched_prompts_flags():
    seen = []
    m.run_ab(ITEMS[:2], lambda p: seen.append(p) or {"status": 200, "text": "yes"}, seed=7)
    assert [s["episodic_lookups"] for s in seen[:2]] == [True, False]
    assert [s["episodic_lookups"] for s in seen[2:]] == [False, True]
    assert all(s["seed"] == 7 for s in seen)


def _db(path, n):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, x)")
    for _ in range(n):
        con.execute("INSERT INTO memories(x) VALUES (1)")
    con.commit()
    con.close()


def test_custody_drift_fails_closed(tmp_path):
    db = str(tmp_path / "e.db")
    _db(db, 3)
    b = m.episodic_snapshot(db)
    assert b["rows"] == 3
    assert m.custody_ok(b, m.episodic_snapshot(db))
    _db(db, 1)
    a = m.episodic_snapshot(db)
    assert a["rows"] == 4 and not m.custody_ok(b, a)


def test_dry_run_receipt(capsys):
    assert m.main(["--dry-run"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["mode"] == "dry-run" and d["verdict"] == "OK" and d["mcnemar_p"] == 1.0
    assert m.r6(0.12345678) == 0.123457


def test_parse_health_roles_slash_grouped() -> None:
    payload = {
        "backend_probes": {
            "frontdoor": {"ok": True},
            "architect_critic/architect_general": {"ok": True},
            "coder_escalation": {"ok": False},
        }
    }
    parsed = m.parse_health_roles(payload)
    assert parsed == {
        "frontdoor": True,
        "architect_critic": True,
        "architect_general": True,
        "coder_escalation": False,
    }
    assert m.preflight(parsed) == ["coder_escalation"]


def test_live_checkpoint_resumes_with_same_arm_order(tmp_path, monkeypatch, capsys):
    import urllib.request

    import pytest

    items = tmp_path / "items.json"
    items.write_text(json.dumps(ITEMS))
    checkpoint = tmp_path / "checkpoint.json"
    monkeypatch.setattr(m, "fetch_roles", lambda _: dict.fromkeys(m.REQUIRED_ROLES, True))
    seen = []
    interrupt_at = None

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            return b'{"answer": "yes"}'

    def urlopen(request, *, timeout):
        assert request.full_url == "http://localhost:8000/chat"
        assert request.get_header("X-suppress-memory-write") == "1"
        body = json.loads(request.data)
        assert body["real_mode"] is True
        if len(seen) == interrupt_at:
            raise KeyboardInterrupt
        seen.append((body["prompt"], body["episodic_lookups"]))
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    args = [
        "--prompts",
        str(items),
        "--checkpoint",
        str(checkpoint),
        "--episodic-db",
        str(tmp_path / "episodic.db"),
    ]
    assert m.main([*args, "--max-items", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["n_pairs"] == 3
    assert len(seen) == 6
    interrupt_at = 7
    with pytest.raises(KeyboardInterrupt):
        m.main([*args, "--resume", "--max-items", "5"])
    assert len(seen) == 7
    assert len(json.loads(checkpoint.read_text())["pairs"]) == 3
    partial_arm = seen.pop()
    interrupt_at = None
    assert m.main([*args, "--resume", "--max-items", "5"]) == 0
    assert seen[6] == partial_arm
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["n_pairs"] == receipt["n_scored"] == 5
    assert seen == [
        (item["prompt"], arm == "on")
        for item, order in zip(ITEMS[:5], m.abba_order(5), strict=True)
        for arm in order
    ]
    with pytest.raises(SystemExit, match="2"):
        m.main([*args, "--resume", "--seed", "8"])
    assert len(seen) == 10
