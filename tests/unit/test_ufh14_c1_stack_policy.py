"""UFH14-C1 stack policy: matrix, Delete-Lens, 422 guard, flag OFF/ON."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from src.scheduling import ufh14_c1_stack_policy as pol


@pytest.fixture
def flag(monkeypatch):
    def _set(v):
        monkeypatch.setattr(pol, "enabled", lambda: v)

    return _set


@pytest.mark.parametrize("role", list(pol.ROLES))
@pytest.mark.parametrize("dim", pol.DIMENSIONS)
def test_matrix_all_roles_dims(role, dim):
    assert pol.lookup(role, dim)
    assert pol.policy_matrix()[role][dim] == pol.lookup(role, dim)


def test_matrix_shape_and_ports():
    assert len(pol.ROLES) == 5 and len(pol.DIMENSIONS) == 6 and len(pol.DELETE_LENS) == 5
    assert pol.ROLES["worker_fast"] == 8084


def test_lookup_fail_closed():
    with pytest.raises(pol.PolicyViolation):
        pol.lookup("nope", "routing")
    with pytest.raises(pol.PolicyViolation):
        pol.lookup("frontdoor", "nope")


@pytest.mark.parametrize("item", list(pol.DELETE_LENS))
@pytest.mark.parametrize("scope", sorted(pol.GENERIC_SCOPES))
def test_delete_lens_rejects_generic(item, scope):
    with pytest.raises(pol.PolicyViolation):
        pol.check_delete_lens(item, "frontdoor", scope)


def test_delete_lens_role_rules():
    pol.check_delete_lens("ds41f_cache_disable", "architect_general")
    for r in ("frontdoor", "coder_escalation", "worker_fast", "embedder"):
        with pytest.raises(pol.PolicyViolation):
            pol.check_delete_lens("ds41f_cache_disable", r)
    for r in ("worker_fast", "embedder"):
        with pytest.raises(pol.PolicyViolation):
            pol.check_delete_lens("repl_answer_force", r)
    pol.check_delete_lens("no_cache_idle_slots", "coder_escalation")
    with pytest.raises(pol.PolicyViolation):
        pol.check_delete_lens("no_cache_idle_slots", "frontdoor")
    for r in pol.ROLES:
        with pytest.raises(pol.PolicyViolation):
            pol.check_delete_lens("b1_d1_d5_compaction_overrides", r)
        pol.check_delete_lens("per_role_request_timeouts", r)
    with pytest.raises(pol.PolicyViolation):
        pol.check_delete_lens("bogus", "frontdoor")
    with pytest.raises(pol.PolicyViolation):
        pol.check_delete_lens("repl_answer_force", "ghost")


def test_passthrough_422_guard():
    pol.check_passthrough("frontdoor", ["http://a:8070"])
    pol.check_passthrough("frontdoor", ["http://a:8070", "http://a:8070"])
    with pytest.raises(pol.PolicyViolation):
        pol.check_passthrough("frontdoor", ["http://a:8070", "http://b:8070"])
    with pytest.raises(pol.PolicyViolation):
        pol.check_passthrough("ghost", ["x"])


def test_flag_default_off():
    from src.features import Features

    assert Features().ufh14_c1_stack_policy is False


def test_hook_off_is_noop(flag):
    flag(False)
    pol.guard_request_urls({"frontdoor": "http://a:1,http://b:2"})


def test_hook_on_raises(flag):
    flag(True)
    pol.guard_request_urls({"frontdoor": "http://a:1"})
    pol.guard_request_urls(None)
    with pytest.raises(pol.PolicyViolation):
        pol.guard_request_urls({"frontdoor": "http://a:1,http://b:2"})


def test_routing_hook_422(flag):
    from src.api.routes.chat_pipeline.routing import _enforce_ufh14_c1_passthrough as h

    class R:
        server_urls = {"frontdoor": "http://a:1,http://b:2"}

    flag(False)
    h(R())
    flag(True)
    with pytest.raises(HTTPException) as e:
        h(R())
    assert e.value.status_code == 422
