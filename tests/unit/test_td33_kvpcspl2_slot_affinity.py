"""Live slot routing tests with injected transports and no network traffic."""

import threading
from types import SimpleNamespace

import pytest

from src.routing import (
    DEFAULT_LIVE_SLOT_PORTS,
    DEFAULT_LIVE_SLOT_URLS,
    DEFAULT_SLOT_CACHE_TTL_S,
    MAX_SLOT_PROBE_TIMEOUT_S,
    LiveSlotPrefixTelemetry,
    PrefixSlotRegistry,
    ServerSlotKey,
    SessionStickinessState,
    evaluate_session_stickiness,
    prefix_digest,
    rank_candidate_roles_by_slot_affinity,
    score_live_slot_affinity,
    select_warmest_slot,
)

FRONT = DEFAULT_LIVE_SLOT_URLS["frontdoor"]
CODER = DEFAULT_LIVE_SLOT_URLS["coder_escalation"]
ARCH = DEFAULT_LIVE_SLOT_URLS["architect_general"]
DIGEST = prefix_digest("shared prefix")


def test_default_flag_off():
    calls = []
    telemetry = LiveSlotPrefixTelemetry(http_get=lambda *args: calls.append(args))
    assert telemetry.get_slots(FRONT, force_refresh=True) == ()
    roles = ["frontdoor", "architect_critic"]
    ranked = rank_candidate_roles_by_slot_affinity(
        roles,
        base_scores={"architect_critic": 0.5},
        prefix_hash=DIGEST,
        prompt_tokens=500,
        telemetry=telemetry,
    )
    assert [(role, score) for role, score, _, _ in ranked] == [(roles[0], 0), (roles[1], 0.5)]
    assert all(estimate.net_affinity_adjustment == 0 for _, _, estimate, _ in ranked)
    assert all(match.source == "flag_off" for _, _, _, match in ranked)
    assert not calls


def test_normalized_ttl_force_refresh_and_physical_probes():
    now = [4.0]
    calls = []

    def get(url, timeout):
        calls.append((url, timeout))
        return [
            {"id": 2, "prompt": "shared prefix", "next_token": [{"n_decoded": 42}], "n_ctx": 8192}
        ]

    telemetry = LiveSlotPrefixTelemetry(http_get=get, clock=lambda: now[0], timeout_s=100)
    assert telemetry.timeout_s == MAX_SLOT_PROBE_TIMEOUT_S
    assert LiveSlotPrefixTelemetry(timeout_s=-1).timeout_s == 0.001
    slots = telemetry.get_slots(FRONT.upper() + "/", enabled=True)
    assert slots[0].prefix_hash == DIGEST
    assert slots[0].warm_tokens == 42
    assert slots[0].n_ctx == 8192
    assert slots[0].observed_monotonic == 4.0
    assert telemetry.get_slots(FRONT, enabled=True) is slots
    assert calls == [(FRONT + "/slots", 0.025)]
    assert telemetry.get_slots(FRONT, enabled=True, force_refresh=True) == slots
    now[0] += DEFAULT_SLOT_CACHE_TTL_S
    assert telemetry.get_slots(FRONT, enabled=True)[0].observed_monotonic == now[0]
    assert set(telemetry.probe_known_servers(enabled=True)) == {FRONT, CODER, ARCH}
    assert [url for url, _ in calls] == [FRONT + "/slots"] * 3 + [CODER + "/slots", ARCH + "/slots"]
    assert DEFAULT_LIVE_SLOT_PORTS == (8070, 8083, 8074)


@pytest.mark.parametrize(
    ("response", "failure"),
    [
        (TimeoutError(), "timeout"),
        (OSError(), "transport"),
        (SimpleNamespace(status_code=503), "http_status"),
        (SimpleNamespace(status_code=200, json=lambda: int("invalid")), "malformed"),
        ({"slots": []}, "malformed"),
        ([{"id": "bad"}], "malformed"),
    ],
)
def test_expired_data_fails_open(response, failure):
    now = [0.0]

    def get(*_):
        if not now[0]:
            return [{"id": 1, "prefix_hash": DIGEST, "n_past": 80}]
        if isinstance(response, Exception):
            raise response
        return response

    telemetry = LiveSlotPrefixTelemetry(http_get=get, clock=lambda: now[0])
    assert telemetry.get_slots(FRONT, enabled=True)
    now[0] = 3.0
    assert telemetry.get_slots(FRONT, enabled=True) == ()
    assert telemetry.fail_open_stats == {failure: 1}


def test_stalled_probe_is_bounded_and_coalesced():
    release = threading.Event()
    calls = []

    def get(*args):
        calls.append(args)
        release.wait(1)
        return [{"id": 1}]

    telemetry = LiveSlotPrefixTelemetry(http_get=get, max_servers=1)
    try:
        assert telemetry.get_slots(FRONT, enabled=True) == ()
        assert telemetry.get_slots(FRONT, enabled=True, force_refresh=True) == ()
        assert telemetry.get_slots(CODER, enabled=True) == ()
        assert len(calls) == 1
        assert telemetry.fail_open_stats == {"timeout": 1, "capacity": 1}
    finally:
        release.set()


@pytest.fixture
def live():
    payloads = {
        FRONT: [{"id": 2, "prompt_hash": "different", "n_cache_tokens": 4000}],
        CODER: [
            {"id": 1, "is_processing": True, "cache_prompt_hash": DIGEST, "n_past": 4000},
            {"id": 3, "kv_checkpoints": [{"prompt_hash": DIGEST, "n_tokens": 3200}]},
            {"id": 4, "prefix_hash": DIGEST, "n_prompt_tokens": 1400},
        ],
        ARCH: [{"id": 5, "prefix_hash": DIGEST, "n_decoded": 1000}],
    }
    calls = []

    def get(url, _timeout):
        calls.append(url)
        return payloads[url.removesuffix("/slots")]

    return LiveSlotPrefixTelemetry(http_get=get), payloads, calls


def test_idle_checkpoint_then_busy_then_registry(live):
    telemetry, payloads, _ = live
    registry = PrefixSlotRegistry()
    registry.record(
        session_id="session",
        server_key=ServerSlotKey(CODER, 6),
        prefix_hash=DIGEST,
        prefix_tokens=8000,
    )
    kwargs = dict(
        prefix_hash=DIGEST,
        telemetry=telemetry,
        registry=registry,
        session_id="session",
        enabled=True,
    )
    match = select_warmest_slot(CODER, prompt_tokens=3000, **kwargs)
    assert (match.slot_id, match.matched_prefix_tokens) == (3, 3000)
    assert match.kvpcspl2_checkpoint_hit and not match.is_processing
    assert match.source == "live_slots_checkpoint"

    del payloads[CODER][1:]
    telemetry.get_slots(CODER, enabled=True, force_refresh=True)
    assert select_warmest_slot(CODER, **kwargs).is_processing
    payloads[CODER].clear()
    telemetry.get_slots(CODER, enabled=True, force_refresh=True)
    assert select_warmest_slot(CODER, **kwargs).source == "registry"
    assert select_warmest_slot(CODER, **kwargs).slot_id == 6
    kwargs["session_id"] = "other"
    assert select_warmest_slot(CODER, **kwargs).source == "cold"


def test_specialist_review_ranking_reuses_physical_probe(live):
    telemetry, _, calls = live
    ranked = rank_candidate_roles_by_slot_affinity(
        ["frontdoor", "architect_general", "architect_critic", "coder_escalation"],
        telemetry=telemetry,
        prefix_text="shared prefix",
        prompt_tokens=4000,
        enabled=True,
    )
    assert [result[0] for result in ranked] == [
        "architect_critic",
        "coder_escalation",
        "architect_general",
        "frontdoor",
    ]
    assert [result[3].slot_id for result in ranked] == [3, 3, 5, 0]
    assert calls == [FRONT + "/slots", ARCH + "/slots", CODER + "/slots"]
    estimate, _ = score_live_slot_affinity(
        "architect_critic",
        prefix_hash=DIGEST,
        prompt_tokens=4000,
        telemetry=telemetry,
        cold_reprefill_penalty_weight=0.1,
        reference_tokens=4000,
        enabled=True,
    )
    assert estimate.cold_reprefill_tokens == 800
    assert estimate.cold_reprefill_penalty == pytest.approx(0.02)


def test_multiturn_switch_uses_checkpoint_slot(live):
    telemetry, _, calls = live
    state = SessionStickinessState(session_id="session")
    common = dict(
        enabled=True,
        server_urls=DEFAULT_LIVE_SLOT_URLS,
        slot_telemetry=telemetry,
        prefix_hash=DIGEST,
        prompt_tokens=4000,
        cold_reprefill_penalty_weight=0.2,
        reference_tokens=4000,
        quality_gap=0.21,
    )
    assert evaluate_session_stickiness(state, "frontdoor", **common).reason == "initial_turn"
    held = evaluate_session_stickiness(
        state, "coder_escalation", matched_prefix_tokens_on_candidate=0, **common
    )
    assert held.kept_sticky
    assert calls == [FRONT + "/slots"]
    switched = evaluate_session_stickiness(state, "coder_escalation", **common)
    assert switched.switched
    assert switched.cold_reprefill_tokens == 800
    assert switched.cold_reprefill_penalty == pytest.approx(0.04)
    assert (state.server_url, state.slot_id) == (CODER, 3)
    followup = evaluate_session_stickiness(state, "coder_escalation", **common)
    assert followup.kept_sticky and followup.same_physical_slot
    assert calls == [FRONT + "/slots", CODER + "/slots"]


def test_checkpoint_depth_belongs_to_matched_hash():
    telemetry = LiveSlotPrefixTelemetry(
        http_get=lambda *_: [
            {
                "id": 8,
                "checkpoint_hashes": ["hash-only"],
                "checkpoints": [
                    {"hash": DIGEST, "tokens": 100},
                    {"hash": "longer", "tokens": 8000},
                ],
            }
        ]
    )
    snapshot = telemetry.get_slots(ARCH, enabled=True)[0]
    assert snapshot.checkpoint_tokens == 8000
    assert snapshot.checkpoint_hashes == (DIGEST, "longer", "hash-only")
    match = select_warmest_slot(ARCH, prefix_hash=DIGEST, telemetry=telemetry, enabled=True)
    assert match.matched_prefix_tokens == 100
    match = select_warmest_slot(ARCH, prefix_hash="hash-only", telemetry=telemetry, enabled=True)
    assert match.kvpcspl2_checkpoint_hit
    assert match.matched_prefix_tokens == 0
