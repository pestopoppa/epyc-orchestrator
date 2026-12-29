import math
import struct

import pytest

from src.routing import arc_shadow_contract as A
from src.routing.arc_shadow_contract import (
    ArcCapabilityEstimate,
    DEFAULT_LOCAL_PRICE_CARDS,
    EncodeContractError,
    FourLegUsage,
    MetadataSignal,
    ModelEffortIdentity,
    NormalizedRefusalCode,
    ReplayTask,
    RetainedEncoderSessionManager,
    RolePriceCard,
    RoutingControls,
    RoutingProvenance,
    SessionAction,
    UnsupportedMetadataError,
    emit_arc_utility_shadow_receipt,
    normalize_backend_refusal,
    normalize_encode_binary_rows,
    normalize_encode_offsets,
    run_paired_arc_vs_mobius_replay,
    verify_price_only_invariance,
)
from src.routing.decoupled_utility import CapabilityEstimate


def test_four_leg_usage_and_cost():
    u = FourLegUsage(1_000_000, 2_000_000, 0, 500_000)
    assert u.total_tokens == 3_500_000
    card = RolePriceCard(1.0, 0.5, 2.0, 4.0)
    assert u.monetary_cost_usd(card) == pytest.approx(1 + 1 + 0 + 2)
    with pytest.raises(ValueError):
        FourLegUsage(-1)
    assert "frontdoor" in DEFAULT_LOCAL_PRICE_CARDS


def test_provenance_fallback():
    a, b = ModelEffortIdentity("a"), ModelEffortIdentity("b")
    assert RoutingProvenance(a, a, b).fallback_applied
    assert not RoutingProvenance(a, a, a).fallback_applied


def test_metadata_strict():
    assert MetadataSignal("topic.domain", 0.5).status == "served"
    with pytest.raises(UnsupportedMetadataError):
        MetadataSignal("foo", 1.0)
    with pytest.raises(UnsupportedMetadataError):
        MetadataSignal("policy_preset", 1.0)
    with pytest.raises(UnsupportedMetadataError):
        MetadataSignal("topic.domain", 1.0, "bogus")


def test_refusal_mapping():
    n = normalize_backend_refusal
    assert n("unknown_session") == n("session_unknown") == NormalizedRefusalCode.SESSION_UNKNOWN
    assert n(None, 409) == NormalizedRefusalCode.HISTORY_DIVERGED
    assert n("history_diverged") == NormalizedRefusalCode.HISTORY_DIVERGED
    assert n("prefix_image_refused") == NormalizedRefusalCode.UNSUPPORTED_MODALITY
    assert n("nonfinite") == NormalizedRefusalCode.NONFINITE_OUTPUT
    assert n("invalid_shape") == NormalizedRefusalCode.INVALID_SHAPE
    assert n("zzz", 500) == NormalizedRefusalCode.BACKEND_ERROR


def test_offsets_and_binary_rows():
    norm = normalize_encode_offsets([5, 1, 5, 3])
    assert norm.sorted_offsets == (1, 3, 5)
    assert norm.inverse_indices == (2, 0, 2, 1)
    with pytest.raises(ValueError):
        normalize_encode_offsets([-1])
    raw = struct.pack("<6f", 1, 1, 3, 3, 5, 5)
    n3 = normalize_encode_offsets([5, 1, 3])
    rows = normalize_encode_binary_rows(raw, x_rows=3, x_dim=2, normalization=n3)
    assert [r[0] for r in rows] == [5, 1, 3]
    assert len(normalize_encode_binary_rows(raw, x_rows=3, x_dim=2)) == 3
    with pytest.raises(EncodeContractError) as e:
        normalize_encode_binary_rows(raw[:-1], x_rows=3, x_dim=2)
    assert e.value.code == NormalizedRefusalCode.INVALID_SHAPE
    bad = struct.pack("<2f", 1.0, math.nan)
    with pytest.raises(EncodeContractError) as e:
        normalize_encode_binary_rows(bad, x_rows=1, x_dim=2)
    assert e.value.code == NormalizedRefusalCode.NONFINITE_OUTPUT


def test_session_state_machine():
    t = [0.0]
    m = RetainedEncoderSessionManager(max_sessions=2, ttl_s=10, clock=lambda: t[0])
    s = m.step("a", [1, 2])
    assert (s.action, s.session_revision, s.tokens_to_encode) == (SessionAction.REBUILD, 1, (1, 2))
    s = m.step("a", [1, 2])
    assert (s.action, s.session_revision, s.tokens_to_encode, s.retained_prefix_tokens) == (
        SessionAction.REUSE, 1, (), 2)
    s = m.step("a", [1, 2, 3])
    assert (s.action, s.session_revision, s.tokens_to_encode, s.retained_prefix_tokens) == (
        SessionAction.APPEND, 2, (3,), 2)
    s = m.step("a", [1, 9, 3])
    assert s.action == SessionAction.REBUILD and s.appended_tokens == 3
    s = m.step("a", [1, 9], )
    assert s.action == SessionAction.REBUILD
    s = m.step("a", [1, 9], backend_refusal=NormalizedRefusalCode.SESSION_UNKNOWN)
    assert s.action == SessionAction.REBUILD and s.retained_prefix_tokens == 0
    m.step("b", [1])
    s = m.step("c", [1])
    assert "a" in s.evicted_sessions
    t[0] = 100
    s = m.step("b", [1])
    assert s.action == SessionAction.REBUILD
    assert m.release("b") is True and m.release("b") is False


def test_token_bound_eviction():
    m = RetainedEncoderSessionManager(max_retained_tokens=5)
    m.step("a", [1, 2, 3])
    s = m.step("b", [1, 2, 3])
    assert s.evicted_sessions == ("a",)


CAP = {"frontdoor": CapabilityEstimate(0.6, 100), "coder_escalation": CapabilityEstimate(0.9, 100)}


def test_shadow_default_off(monkeypatch):
    monkeypatch.setattr(A, "decoupled_cost_utility_enabled", lambda: False)
    called = []
    monkeypatch.setattr(A, "rank_roles_by_utility", lambda *a, **k: called.append(1))
    r = emit_arc_utility_shadow_receipt(phase="p", decision_id="d", requested_role="frontdoor",
                                        selected_role="frontdoor", executing_role="frontdoor",
                                        prompt_tokens=10, capabilities=CAP)
    assert r is None and not called


def test_shadow_enabled_receipt_and_metadata():
    u = FourLegUsage(10, output_tokens=5)
    caps = {"frontdoor": ArcCapabilityEstimate(CAP["frontdoor"], u), "coder_escalation": CAP["coder_escalation"]}
    r = emit_arc_utility_shadow_receipt(
        phase="predispatch", decision_id="d", requested_role="frontdoor", selected_role="frontdoor",
        executing_role="coder_escalation", prompt_tokens=100, capabilities=caps, enabled=True,
        metadata_signals=[MetadataSignal("topic.domain", 0.7)])
    assert r.mutated_live_route is False and r.shadow_top_role in CAP
    assert r.provenance.fallback_applied and len(r.shadow_scores) == 2
    d = r.to_dict()
    assert d["phase"] == "predispatch" and d["mutated_live_route"] is False
    r2 = emit_arc_utility_shadow_receipt(
        phase="p", decision_id="d", requested_role="frontdoor", selected_role="frontdoor",
        executing_role="frontdoor", prompt_tokens=1, capabilities=caps, enabled=True,
        routing_controls=RoutingControls(eligible_roles=("frontdoor",)))
    assert [s["role"] for s in r2.shadow_scores] == ["frontdoor"] and r2.four_leg_usage == u
    with pytest.raises(UnsupportedMetadataError):
        emit_arc_utility_shadow_receipt(
            phase="p", decision_id="d", requested_role="f", selected_role="f", executing_role="f",
            prompt_tokens=1, capabilities=CAP, enabled=True, metadata_signals=["policy_preset"])


def test_hooks_no_mutation_default_off(monkeypatch):
    from src.typed_decisions import transition_gates as tg
    monkeypatch.setattr("src.routing.decoupled_utility.decoupled_cost_utility_enabled", lambda: False)
    monkeypatch.setattr(A, "emit_arc_utility_shadow_receipt",
                        lambda **k: pytest.fail("must not be called"))
    res = tg._run_gate(edge="e", mode="m", questions=(), state={"a": 1}, esc_label="x", safe_label="y",
                       threshold=0.5, timeout_s=0.1, client=None)
    assert res.should_escalate is False


def _task(tid, dom="d", **kw):
    mk = lambda p, o=10: ArcCapabilityEstimate(CapabilityEstimate(p, 50), FourLegUsage(100, 0, 0, o))  # noqa: E731
    return ReplayTask(tid, dom, 200, ("frontdoor", "coder_escalation"),
                      {"frontdoor": mk(0.5), "coder_escalation": mk(0.8)},
                      {"frontdoor": mk(0.9), "coder_escalation": mk(0.4)},
                      {"frontdoor": True, "coder_escalation": False}, **kw)


def test_paired_replay_denominators():
    tasks = [_task("1"), _task("2", "e", abstained_predictors=frozenset({"arc_1_0"})),
             _task("3", failed_predictors=frozenset({"mobius_1_flash"}))]
    r = run_paired_arc_vs_mobius_replay(tasks)
    assert set(r["views"]) == {"monetary_only", "static_latency_prior", "live_prefix_load"}
    arc = r["views"]["static_latency_prior"]["arc_1_0"]
    mob = r["views"]["static_latency_prior"]["mobius_1_flash"]
    assert arc["total_tasks"] == 3 and arc["abstained_count"] == 1 and arc["completed_count"] == 2
    assert mob["failed_count"] == 1 and mob["completed_count"] == 2
    assert mob["accuracy_all_denominator"] == pytest.approx(2 / 3)
    assert set(arc["per_domain_accuracy"]) == {"d", "e"}


def test_price_only_invariance():
    tasks = [_task("1"), _task("2")]
    cheap = {"frontdoor": RolePriceCard(0.1, 0, 0, 0.1), "coder_escalation": RolePriceCard(0.1, 0, 0, 0.1)}
    dear = {"frontdoor": RolePriceCard(0.1, 0, 0, 0.1), "coder_escalation": RolePriceCard(1e6, 0, 0, 1e6)}
    v = verify_price_only_invariance(tasks, price_cards_a=cheap, price_cards_b=dear)
    assert v["invariant_non_monetary"] is True and v["monetary_changed"] is True
