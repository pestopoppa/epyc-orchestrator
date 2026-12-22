"""HARNESS-NOCA-CONTAIN-AND-TXN-1: deterministic fault-injection tests (all flags default OFF)."""
import os
import subprocess
import sys

import pytest

from src import edit_transaction as et
from src.harness_loop import attempt_ledger as al
from src.repl_environment import tool_broker as tb
from src.repl_environment.child_lane import leaked_non_stdio_fds
from src.security import tool_output_envelope as toe


class FakeJournal:
    def __init__(self):
        self.rows = []

    def append_ledger_event(self, e):
        self.rows.append(dict(e))

    def ledger_events(self, t):
        return [r for r in self.rows if r["type"] == t]


def test_evidence_gate_default_off_and_on():
    assert et.check_completion_evidence([], {}) == (True, [])
    obs = {"o1": "pytest ok"}
    good = [{"id": "r1", "obs_id": "o1", "sha256": et.observation_hash("pytest ok")}]
    assert et.check_completion_evidence(good, obs, enabled=True) == (True, [])
    bad = [{"id": "r1", "obs_id": "o1", "sha256": "0" * 64}, {"id": "r2", "obs_id": "zz", "sha256": "x"}]
    ok, probs = et.check_completion_evidence(bad, obs, enabled=True)
    assert not ok and len(probs) == 2
    assert not et.check_completion_evidence([], obs, enabled=True)[0]


def test_intent_crash_reconcile_not_replay():
    j = FakeJournal()
    off = al.IntentLedger(j, enabled=False)
    off.record_intent("c0", "t", "d")
    assert j.rows == []
    led = al.IntentLedger(j, enabled=True)
    led.record_intent("c1", "write", "d1")
    led.record_intent("c2", "write", "d2")
    led.record_done("c1")
    # crash here: c2 intent without done
    assert led.uncertain_call_ids() == ["c2"]
    calls = []
    assert led.reconcile(lambda cid: calls.append(cid) or False) == {"c2": "uncertain"}
    assert led.reconcile(lambda cid: True) == {"c2": "applied"}
    assert led.uncertain_call_ids() == []


def test_preexec_arg_digest_binding(monkeypatch):
    args = {"method": "POST", "url": "https://ok.example/x", "b": 1, "a": 2}
    d = toe.args_digest("http", {"a": 2, "b": 1, "url": args["url"], "method": "POST"})
    assert d == toe.args_digest("http", args)  # canonical
    kw = dict(enabled=True, approved_post_targets=["https://ok.example/"])
    assert toe.preexec_gate_bound("http", args, approved_digest=d, **kw).allowed is True
    tampered = {**args, "url": "https://ok.example/y"}
    dec = toe.preexec_gate_bound("http", tampered, approved_digest=d, **kw)
    assert not dec.allowed and "args_digest_mismatch" in dec.categories
    # binding flag OFF => plain gate behaviour (no mismatch refusal)
    monkeypatch.delenv("ORCHESTRATOR_PREEXEC_ARG_BINDING", raising=False)
    off = toe.preexec_gate_bound("http", tampered, approved_digest=d,
                                 approved_post_targets=["https://ok.example/"])
    assert off == toe.preexec_gate("http", tampered, approved_post_targets=["https://ok.example/"])


def test_placeholders_scoped_and_revoked():
    t = tb.PlaceholderTable(enabled=True)
    ph, gen = t.register("api", "S3CRET", ["api.a.com"])
    assert ph == "{{cred:api}}"
    assert t.resolve("api", "api.a.com", gen) == "S3CRET"
    with pytest.raises(tb.PlaceholderScopeError):
        t.resolve("api", "evil.com", gen)
    t.revoke()
    with pytest.raises(tb.PlaceholderScopeError):
        t.resolve("api", "api.a.com", gen)
    off = tb.PlaceholderTable(enabled=False)
    _, g = off.register("k", "v", [])
    assert off.resolve("k", "anything", g) == "v"


def test_child_closes_non_stdio_fds():
    r, w = os.pipe()
    os.set_inheritable(r, True)  # worst case: inheritable, close_fds must still drop it
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True)
    try:
        import time
        time.sleep(0.2)
        assert leaked_non_stdio_fds(p.pid) == []
    finally:
        p.kill()
        p.wait()
        os.close(r)
        os.close(w)


def test_budget_persistence_upgrade_and_refill():
    b = al.SpentBudget(1.0)
    b.spend(0.6)
    r = al.SpentBudget.restore(b.snapshot())
    assert r.spent == 0.6
    with pytest.raises(al.AlphaBudgetExhausted):
        r.spend(0.5)  # restart cannot reset spend
    v1 = {"version": 1, "cap": 1.0, "spent": 0.9}
    up = al.SpentBudget.restore(v1)
    assert up.snapshot()["version"] == al.SNAPSHOT_VERSION and up.spent == 0.9
    for bad in ({"version": 0}, {"version": al.SNAPSHOT_VERSION + 1}):
        with pytest.raises(ValueError):
            al.upgrade_snapshot(bad)
    with pytest.raises(al.AlphaBudgetExhausted):
        up.refill(0.5, parent_id="", parent_remaining=9)
    with pytest.raises(al.AlphaBudgetExhausted):
        up.refill(0.5, parent_id="p", parent_remaining=0.1)
    assert up.refill(0.5, parent_id="p", parent_remaining=1.0) == 0.5
    up.spend(0.5)


def _txn(tmp_path, monkeypatch, flag, reqs, obs=None):
    (tmp_path / "a.py").write_text("x=1\n")
    if flag:
        monkeypatch.setenv("ORCHESTRATOR_EDIT_EVIDENCE_GATE", "1")
    else:
        monkeypatch.delenv("ORCHESTRATOR_EDIT_EVIDENCE_GATE", raising=False)
    calls = []
    res, _ = et.run_edit_transaction(
        lambda p: calls.append(p) or "", "t", tmp_path, ["a.py"],
        evidence_requirements=reqs, evidence_observations=obs,
    )
    return res, calls


def test_txn_evidence_gate_default_off(tmp_path, monkeypatch):
    res, calls = _txn(tmp_path, monkeypatch, False, [])
    assert "EvidenceGateError" not in res.error and calls


def test_txn_evidence_gate_on_fails_closed(tmp_path, monkeypatch):
    res, calls = _txn(tmp_path, monkeypatch, True, [{"id": "r", "obs_id": "o", "sha256": "0" * 64}], {"o": "ok"})
    assert not res.ok and "mismatch" in res.error and not calls
    res, calls = _txn(tmp_path, monkeypatch, True, [{"id": "r", "obs_id": "zz", "sha256": "x"}], {})
    assert not res.ok and "not recorded" in res.error and not calls


def test_txn_evidence_gate_on_valid_passes(tmp_path, monkeypatch):
    req = [{"id": "r", "obs_id": "o", "sha256": et.observation_hash("ok")}]
    res, calls = _txn(tmp_path, monkeypatch, True, req, {"o": "ok"})
    assert "EvidenceGateError" not in res.error and calls


def test_policy_delta_reachability():
    old = {"network_hosts": ["a.com"], "filesystem_roots": ["/work"], "deny": ["x"]}
    narrow = {"network_hosts": [], "filesystem_roots": ["/work"], "deny": ["x", "y"]}
    assert toe.review_policy_delta_reachability(old, narrow) == {"requires_review": False, "findings": []}
    wide = {"network_hosts": ["a.com", "*.evil.com"], "filesystem_roots": ["/work", "/etc"], "deny": []}
    r = toe.review_policy_delta_reachability(old, wide)
    assert r["requires_review"] and len(r["findings"]) == 3
