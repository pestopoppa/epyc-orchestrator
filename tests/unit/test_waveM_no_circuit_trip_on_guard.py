"""Wave M: guard rejections of valid drafts must not trip the transport breaker."""

from __future__ import annotations

import importlib
from typing import Any

import pytest

pc = importlib.import_module("planner_coordinator")
providers = importlib.import_module("planner_providers")
lbb = importlib.import_module("loop_beliefs_bridge")

R = providers.PlannerProviderResult


def _unreachable(messages: Any, schema: Any) -> str:
    raise ConnectionError("no planner in tests")


class _Fake:
    supports_resume = False

    def __init__(self, name: str, responses: list[Any]) -> None:
        self.name, self.responses = name, list(responses)

    def invoke(self, prompt: str, *, role: str, **_kw: Any) -> Any:
        r = self.responses.pop(0)
        r.provider, r.role = self.name, role
        return r


_ev = {"status": "omitted", "reasons": ["inapplicable_target"], "claim_ids": [],
       "contested_claim_ids": [], "withdrawn_claim_ids": [], "section": "", "section_sha256": ""}
READY = lbb.validate_ready({
    "schema": "epyc.vidya.loop_beliefs.v1", "consumer": "autopilot.planner",
    "as_of": "2026-10-21T12:00:00+00:00", "status": "ready", "reason": None,
    "known_good_path": "", "targets": [],
    "ledger_state": {"schema": "epyc.vidya.ledger_state.v1", "ledger_path": "/tmp/l.jsonl",
                     "frame_count": 7, "head_seq": 6, "head_hash": "sha256:" + "ab" * 32,
                     "verified_at": "2026-10-21T12:00:00Z", "fresh": True,
                     "freshness": {"sync_action": "ingested", "was_fresh": False}},
    "ledger_state_digest": "sha256:" + "cd" * 32, "evidence": _ev})


@pytest.fixture(autouse=True)
def _safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pc, "_append_planner_archive", lambda _r: None)
    monkeypatch.setenv("AUTOPILOT_PLANNER_SPEND_BREAKER", "0")
    monkeypatch.setattr(pc, "action_repair_completer", lambda: _unreachable)


def _run(resp: R, state: dict[str, Any], n: int = 3, allowed: Any = None) -> None:
    for _ in range(n):
        prov = _Fake("codex", [resp])
        pc.plan_with_providers(
            "p",
            provider_factory=lambda _name, p=prov: p,
            settings=pc.PlannerSettings(primary="codex", mode="single", circuit_failures=2),
            planner_state=state,
            session_id=None,
            allowed_action_types=allowed,
            belief_context=READY,
        )


def _valid_reply() -> R:
    return R(
        provider="codex", role="draft", ok=True,
        text='```json:autopilot_actions\n[{"type":"numeric_trial","surface":"memrl_retrieval",'
        '"params":{"memrl_retrieval.semantic_k":15}}]\n```',
    )


def test_guard_rejection_does_not_trip_breaker() -> None:
    state: dict[str, Any] = {}
    _run(_valid_reply(), state, allowed=["propose_prompt_mutation"])  # type disallowed
    st = state.get("codex", {})
    assert st.get("failures", 0) == 0
    assert not pc._circuit_is_open(state, "codex")


def test_transport_error_trips_breaker() -> None:
    state: dict[str, Any] = {}
    _run(R(provider="codex", role="draft", ok=False, text="", error="timeout"), state)
    assert pc._circuit_is_open(state, "codex")


def test_unparseable_output_trips_breaker() -> None:
    state: dict[str, Any] = {}
    _run(R(provider="codex", role="draft", ok=True, text="no json here"), state)
    assert pc._circuit_is_open(state, "codex")
