"""ORCH-JAZ-TYPED-INVOKE-AND-BUDGET-1 unit tests."""

from __future__ import annotations

import pytest

from src.features import Features, reset_features, set_features
from src.repl_environment import egress
from src.repl_environment.egress import (
    SUBAGENT_OUTPUT_PREVIEW_SPEC,
    bind_history_variables,
    bind_output_variable,
    bound_egress_channel,
    render_variable_preview,
)
from src.typed_decisions import repl_bridge as rb
from src.typed_decisions.repl_bridge import (
    MAX_RECURSION_DEPTH_CEILING,
    BudgetExhausted,
    ConfigOverride,
    RecursionLimit,
    RecursionLimitExceeded,
    TokenWallClockBudgetPool,
    build_repl_bindings,
    check_response,
    classify_turn,
    install_repl_bindings,
    make_escalate_helper,
    scoped_escalate,
    should_escalate,
)


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(rb.JAZ_TYPED_INVOKE_ENV, raising=False)
    reset_features()
    yield
    reset_features()


def _fits(text: str, chars: int, nbytes: int) -> bool:
    return len(text) <= chars and len(text.encode("utf-8")) <= nbytes


# --------------------------------------------------------------------------- egress


class TestVariableEgress:
    def test_flag_off_is_byte_identical_and_no_binding(self):
        set_features(Features(repl_explicit_egress_bounds=False))
        ns: dict = {}
        value = "x" * 50_000
        out = bind_output_variable(ns, "sub", value)
        assert out.rendered == value
        assert out.bound is False and out.truncated is False
        assert ns == {}

    def test_flag_off_history_legacy_join(self):
        set_features(Features(repl_explicit_egress_bounds=False))
        ns: dict = {}
        entries = ["a", {"content": "b"}, {"output": "c"}, None]
        assert bind_history_variables(ns, entries) == "a\nb\nc\n"
        assert ns == {}

    def test_flag_on_binds_full_value_and_truncates_preview(self):
        set_features(Features(repl_explicit_egress_bounds=True))
        ns: dict = {}
        value = "y" * 50_000
        out = bind_output_variable(ns, "sub", value)
        assert ns["sub"] is value
        assert out.bound and out.truncated
        assert out.total_chars == 50_000
        spec = SUBAGENT_OUTPUT_PREVIEW_SPEC
        assert _fits(out.rendered, spec.max_chars, spec.max_bytes)
        assert out.rendered.startswith("[bound `sub`: 50000 chars, sha256=")
        assert "more chars held in REPL variable" in out.rendered

    def test_short_value_not_truncated(self):
        out = render_variable_preview("v", "hello")
        assert not out.truncated
        assert out.rendered.endswith("\nhello")

    def test_explicit_enabled_overrides_flag(self):
        set_features(Features(repl_explicit_egress_bounds=False))
        ns: dict = {}
        bind_output_variable(ns, "r", "data", enabled=True)
        assert ns == {"r": "data"}

    @pytest.mark.parametrize("cap", [0, 5, 40, 80, 200])
    def test_tight_caps_respected_with_multibyte(self, cap):
        value = "é😀" * 5_000
        out = render_variable_preview("v", value, max_chars=cap, max_bytes=cap)
        assert _fits(out.rendered, cap, cap)
        out.rendered.encode("utf-8")  # still valid UTF-8 / no split surrogate

    def test_deterministic(self):
        a = render_variable_preview("v", "z" * 9999)
        b = render_variable_preview("v", "z" * 9999)
        assert a == b

    @pytest.mark.parametrize("bad", ["1x", "a-b", "class", "__builtins__", ""])
    def test_invalid_names_rejected(self, bad):
        with pytest.raises(ValueError):
            bind_output_variable({}, bad, "v", enabled=True)

    def test_non_string_value_kept_raw_in_namespace(self):
        ns: dict = {}
        obj = {"k": list(range(10_000))}
        out = bind_output_variable(ns, "obj", obj, enabled=True)
        assert ns["obj"] is obj
        assert out.truncated

    def test_history_binding_on(self):
        ns: dict = {}
        entries = ["first", {"content": "w" * 10_000}]
        rendered = bind_history_variables(ns, entries, enabled=True, max_total_chars=3000)
        assert ns["history_0"] == "first"
        assert ns["history_1"] == "w" * 10_000
        assert ns["history"] == ["first", "w" * 10_000]
        assert len(rendered) <= 3000
        assert "[bound `history_0`" in rendered

    def test_existing_channel_bounds_unchanged(self):
        text = "q" * 20_000
        bounded, truncated = bound_egress_channel("stdout", text)
        assert truncated and len(bounded) <= 8192
        assert "subagent_output_preview" not in egress.KERNEL_EGRESS_CHANNELS


# --------------------------------------------------------------------------- budget


class TestBudgetPool:
    def test_token_exhaustion_fail_closed_and_latching(self):
        pool = TokenWallClockBudgetPool(100, 60, clock=FakeClock())
        pool.charge(60)
        pool.check()
        with pytest.raises(BudgetExhausted, match="token"):
            pool.charge(50)
        with pytest.raises(BudgetExhausted):
            pool.check()
        assert pool.remaining_tokens == 0
        assert pool.exhausted_reason

    def test_exact_token_use_blocks_next_call(self):
        pool = TokenWallClockBudgetPool(10, 60, clock=FakeClock())
        pool.charge(10)
        with pytest.raises(BudgetExhausted):
            pool.check()

    def test_wall_clock_exhaustion(self):
        clock = FakeClock()
        pool = TokenWallClockBudgetPool(1000, 5.0, clock=clock)
        clock.t += 4.9
        pool.check()
        assert pool.remaining_seconds == pytest.approx(0.1)
        clock.t += 0.1
        with pytest.raises(BudgetExhausted, match="wall-clock"):
            pool.check()
        clock.t -= 10  # latched even if clock goes backwards
        with pytest.raises(BudgetExhausted):
            pool.check()

    @pytest.mark.parametrize(
        "tokens,secs",
        [(0, 1), (-1, 1), (1.5, 1), (True, 1), (10, 0), (10, float("inf")), (10, float("nan"))],
    )
    def test_invalid_construction(self, tokens, secs):
        with pytest.raises(ValueError):
            TokenWallClockBudgetPool(tokens, secs)

    @pytest.mark.parametrize("bad", [-1, 1.0, None, True])
    def test_invalid_charge(self, bad):
        pool = TokenWallClockBudgetPool(10, 1, clock=FakeClock())
        with pytest.raises(ValueError):
            pool.charge(bad)

    def test_snapshot(self):
        pool = TokenWallClockBudgetPool(10, 1, clock=FakeClock())
        pool.charge(3)
        snap = pool.snapshot()
        assert snap["used_tokens"] == 3 and snap["remaining_tokens"] == 7
        assert snap["exhausted_reason"] is None


class TestRecursionLimit:
    def test_depth_enforced_and_released(self):
        lim = RecursionLimit(2)
        with lim.enter() as d1:
            assert d1 == 1
            with lim.enter() as d2:
                assert d2 == 2
                with pytest.raises(RecursionLimitExceeded):
                    with lim.enter():
                        pass
        assert lim.depth == 0

    def test_zero_forbids(self):
        with pytest.raises(RecursionLimitExceeded):
            with RecursionLimit(0).enter():
                pass

    def test_released_on_exception(self):
        lim = RecursionLimit(1)
        with pytest.raises(KeyError):
            with lim.enter():
                raise KeyError
        assert lim.depth == 0

    @pytest.mark.parametrize("bad", [-1, MAX_RECURSION_DEPTH_CEILING + 1, None, 1.0, True])
    def test_invalid_or_unbounded_rejected(self, bad):
        with pytest.raises(ValueError):
            RecursionLimit(bad)


# --------------------------------------------------------------------------- escalation


class TestScopedEscalation:
    def test_config_override_does_not_mutate_base(self):
        base = {"role": "frontdoor", "temperature": 0.2}
        cfg = ConfigOverride(role="coder", model="m1", extra={"top_p": 0.9}).apply(base)
        assert cfg == {"role": "coder", "temperature": 0.2, "model": "m1", "top_p": 0.9}
        assert base == {"role": "frontdoor", "temperature": 0.2}

    def test_config_override_requires_role(self):
        with pytest.raises(ValueError):
            ConfigOverride(role=" ")

    def test_escalate_charges_tokens_and_clamps_max_tokens(self):
        seen = []

        def invoke(prompt, config):
            seen.append(dict(config))
            return ("answer", 30)

        pool = TokenWallClockBudgetPool(100, 60, clock=FakeClock())
        res = scoped_escalate(
            invoke, "q", override=ConfigOverride(role="architect", max_tokens=500),
            budget=pool, recursion=RecursionLimit(1),
        )
        assert res.text == "answer" and res.tokens == 30 and res.depth == 1
        assert res.role == "architect"
        assert seen[0]["role"] == "architect" and seen[0]["max_tokens"] == 100
        assert pool.used_tokens == 30

    def test_estimated_tokens_when_not_reported(self):
        pool = TokenWallClockBudgetPool(1000, 60, clock=FakeClock())
        res = scoped_escalate(
            lambda p, c: {"text": "abcdefgh"}, "abcd",
            override=ConfigOverride(role="r"), budget=pool, recursion=RecursionLimit(1),
        )
        assert res.tokens == 1 + 2
        assert pool.used_tokens == 3

    def test_exhausted_budget_blocks_before_invoke(self):
        calls = []
        pool = TokenWallClockBudgetPool(10, 60, clock=FakeClock())
        pool.charge(10)
        with pytest.raises(BudgetExhausted):
            scoped_escalate(
                lambda p, c: calls.append(p), "q", override=ConfigOverride(role="r"),
                budget=pool, recursion=RecursionLimit(1),
            )
        assert calls == []

    def test_wall_clock_overrun_during_call_fails_closed(self):
        clock = FakeClock()
        pool = TokenWallClockBudgetPool(1000, 1.0, clock=clock)

        def slow(prompt, config):
            clock.t += 2.0
            return ("late", 1)

        with pytest.raises(BudgetExhausted, match="wall-clock"):
            scoped_escalate(
                slow, "q", override=ConfigOverride(role="r"),
                budget=pool, recursion=RecursionLimit(1),
            )

    def test_invalid_token_report_rejected(self):
        pool = TokenWallClockBudgetPool(10, 60, clock=FakeClock())
        with pytest.raises(ValueError):
            scoped_escalate(
                lambda p, c: ("x", -5), "q", override=ConfigOverride(role="r"),
                budget=pool, recursion=RecursionLimit(1),
            )

    def test_nested_self_recursion_is_bounded(self):
        pool = TokenWallClockBudgetPool(10_000, 60, clock=FakeClock())
        lim = RecursionLimit(3)
        depths = []
        holder: dict = {}

        def invoke(prompt, config):
            depths.append(lim.depth)
            holder["escalate"](prompt, role="worker")  # unbounded self-recursion attempt
            return ("never", 1)

        holder["escalate"] = make_escalate_helper(invoke, budget=pool, recursion=lim)
        with pytest.raises(RecursionLimitExceeded):
            holder["escalate"]("go", role="worker")
        assert depths == [1, 2, 3]
        assert lim.depth == 0

    def test_helper_shares_pool_across_calls(self):
        pool = TokenWallClockBudgetPool(50, 60, clock=FakeClock())
        esc = make_escalate_helper(
            lambda p, c: ("ok", 20), budget=pool, recursion=RecursionLimit(1),
            base_config={"temperature": 0},
        )
        esc("a", role="r")
        esc("b", role="r")
        with pytest.raises(BudgetExhausted):
            esc("c", role="r")
        with pytest.raises(BudgetExhausted):
            esc("d", role="r")


# --------------------------------------------------------------------------- typed gate


class TestTypedGate:
    def test_classify_turn_zero_hops(self):
        out = classify_turn("What is the capital of France?")
        assert out["llm_hops"] == 0
        assert out["risk"] in {"low", "medium", "high"}
        assert out["intent"] in {"read", "edit", "execute", "external"}
        assert out["proposed_decision"] in {"permissive", "restrictive"}

    def test_check_response_flags_empty_and_error(self):
        assert check_response("q", "")["satisfied"] is False
        assert check_response("q", "fine", error="boom")["satisfied"] is False
        good = check_response("capital of France", "The capital of France is Paris.")
        assert good["satisfied"] is True and good["llm_hops"] == 0

    def test_should_escalate_on_unsatisfied(self):
        out = should_escalate("capital of France?", "")
        assert out["escalate"] is True and out["reason"] == "unsatisfied"
        assert out["llm_hops"] == 0

    def test_should_not_escalate_when_satisfied(self):
        out = should_escalate(
            "capital of France", "The capital of France is Paris.", min_confidence=0.5
        )
        assert out["escalate"] is False and out["reason"] == "satisfied"

    def test_low_confidence_escalates(self):
        out = should_escalate(
            "capital of France", "The capital of France is Paris.", min_confidence=0.99
        )
        assert out["escalate"] is True and out["reason"] == "low_confidence"

    def test_high_risk_blocked_fail_closed(self, monkeypatch):
        monkeypatch.setattr(
            rb, "classify_turn", lambda prompt: {"risk": "high", "intent": "execute"}
        )
        out = should_escalate("rm -rf /", "")
        assert out["escalate"] is False and out["reason"] == "blocked_high_risk"
        out = should_escalate("rm -rf /", "", allow_high_risk=True)
        assert out["escalate"] is True

    def test_no_llm_primitives_touched(self, monkeypatch):
        import src.typed_decisions.runner as runner

        def boom(*a, **k):
            raise AssertionError("LLM hop attempted")

        monkeypatch.setattr(runner, "run_typed_decisions", boom)
        should_escalate("hello there", "general kenobi")
        classify_turn("hello")
        check_response("hello", "hi")


# --------------------------------------------------------------------------- wiring


class TestReplWiring:
    def test_default_off_no_bindings(self):
        ns = {"x": 1}
        assert build_repl_bindings() == {}
        assert install_repl_bindings(ns, lambda p, c: "x") == []
        assert ns == {"x": 1}

    def test_env_opt_in(self, monkeypatch):
        monkeypatch.setenv(rb.JAZ_TYPED_INVOKE_ENV, "1")
        assert set(build_repl_bindings()) == {"classify_turn", "check_response", "should_escalate"}

    def test_explicit_false_beats_env(self, monkeypatch):
        monkeypatch.setenv(rb.JAZ_TYPED_INVOKE_ENV, "1")
        assert build_repl_bindings(enabled=False) == {}

    def test_escalate_requires_explicit_limits(self):
        with pytest.raises(ValueError):
            build_repl_bindings(lambda p, c: "x", enabled=True)
        with pytest.raises(ValueError):
            build_repl_bindings(
                lambda p, c: "x", enabled=True,
                budget=TokenWallClockBudgetPool(10, 1, clock=FakeClock()),
            )

    def test_install_and_use_in_namespace(self):
        ns: dict = {}
        pool = TokenWallClockBudgetPool(100, 60, clock=FakeClock())
        names = install_repl_bindings(
            ns, lambda p, c: (f"{c['role']}:{p}", 5),
            budget=pool, recursion=RecursionLimit(1), enabled=True,
        )
        assert names == ["check_response", "classify_turn", "escalate", "should_escalate"]
        code = (
            "gate = should_escalate('capital of France', '')\n"
            "res = escalate('capital of France', role='architect') if gate['escalate'] else None\n"
        )
        exec(code, ns)  # noqa: S102 - test-controlled snippet
        assert ns["res"].text == "architect:capital of France"
        assert pool.used_tokens == 5
