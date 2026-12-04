import pytest

from src.runtime.harness_cost_ledger import (
    HarnessCostLedger,
    PairedTaskResult,
    ToolOutputCapper,
    classify_pair,
    run_toolcap_ab,
    wilson_ci,
)


def _text(n):
    return " ".join(f"t{i}" for i in range(n))


def test_default_off_identity():
    c = ToolOutputCapper()
    assert c.enabled is False and c.max_tokens == 2000
    t = _text(5000)
    r = c.cap(t)
    assert r.text == t and r.dropped_tokens == 0 and not r.truncated


def test_under_cap_untouched_when_enabled():
    t = _text(2000)
    assert ToolOutputCapper(enabled=True).cap(t).text == t


def test_head_tail_cap_exact_accounting():
    r = ToolOutputCapper(enabled=True).cap(_text(5000))
    assert r.original_tokens == 5000 and r.kept_tokens == 2000 and r.dropped_tokens == 3000
    head, marker, tail = r.text.split("\n")
    assert head.split() == [f"t{i}" for i in range(1000)]
    assert tail.split() == [f"t{i}" for i in range(4000, 5000)]
    assert "3000 tokens truncated" in marker
    assert ToolOutputCapper(enabled=True).cap(_text(5000)).text == r.text  # deterministic


def test_capper_validation():
    with pytest.raises(ValueError):
        ToolOutputCapper(max_tokens=1)
    with pytest.raises(ValueError):
        ToolOutputCapper(head_fraction=1.0)


def test_ledger_categories():
    led = HarnessCostLedger("t")
    led.add("prompt_tokens", 100)
    led.add("reasoning_tokens", 50)
    led.add("completion_tokens", 20)
    led.record_tool_output("grep", _text(30))
    led.record_tool_output("grep", _text(3000), ToolOutputCapper(enabled=True))
    led.record_tool_output("cat", _text(10))
    assert led.tool_output_tokens == 30 + 2000 + 10
    assert led.tool_calls == {"grep": 2, "cat": 1} and led.total_tool_calls == 3
    assert len(led.truncation_events) == 1 and led.dropped_tokens == 1000
    assert led.total_tokens == 170 + 2040
    with pytest.raises(KeyError):
        led.add("bogus", 1)
    with pytest.raises(ValueError):
        led.add("prompt_tokens", -1)


def test_wilson_ci():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 1.0)


def _pair(i, u_ok, c_ok, u_tool=5000, capped=True):
    u = HarnessCostLedger(f"t{i}", prompt_tokens=1000)
    u.record_tool_output("x", _text(u_tool))
    k = HarnessCostLedger(f"t{i}", prompt_tokens=1000)
    k.record_tool_output("x", _text(u_tool), ToolOutputCapper(enabled=capped))
    return PairedTaskResult(f"t{i}", u_ok, c_ok, u, k)


def test_classification():
    assert classify_pair(_pair(0, True, True)) == "pass"
    assert classify_pair(_pair(0, True, False)) == "truncation_caused"
    assert classify_pair(_pair(0, False, False)) == "independent_failure"
    assert classify_pair(_pair(0, True, False, u_tool=100)) == "independent_failure"


def test_ab_adopt():
    rep = run_toolcap_ab([_pair(i, True, True) for i in range(100)])
    assert rep.verdict == "ADOPT" and not rep.futility_triggered
    assert rep.futility_checked_at == 50
    assert rep.savings_pct["tool_output_tokens"] == pytest.approx(60.0)
    assert rep.savings_pct["total_tokens"] == pytest.approx(50.0)
    assert rep.savings_pct["prompt_tokens"] == 0.0
    assert rep.capped_ci[0] > 0.95


def test_ab_futility_on_truncation_failures_in_first_half():
    res = [_pair(0, True, False)] + [_pair(i, True, True) for i in range(1, 100)]
    rep = run_toolcap_ab(res)
    assert rep.verdict == "STOP_ON_FUTILITY" and rep.classification["truncation_caused"] == 1


def test_ab_futility_on_no_savings():
    rep = run_toolcap_ab([_pair(i, True, True, capped=False) for i in range(20)])
    assert rep.verdict == "STOP_ON_FUTILITY"


def test_ab_close_when_late_truncation_failure():
    res = [_pair(i, True, True) for i in range(99)] + [_pair(99, True, False)]
    rep = run_toolcap_ab(res)
    assert not rep.futility_triggered and rep.verdict == "CLOSE"


def test_ab_close_on_success_drop_ci():
    res = [_pair(i, True, True) for i in range(20)] + [_pair(i, True, False, u_tool=100) for i in range(20, 40)]
    rep = run_toolcap_ab(res)
    assert rep.classification["independent_failure"] == 20 and rep.verdict == "CLOSE"


def test_ab_empty_raises():
    with pytest.raises(ValueError):
        run_toolcap_ab([])
