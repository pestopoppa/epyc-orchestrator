"""CPU-only replay of SkyCUA and SpeedCUA orchestration contracts."""

import math
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict
from json import dumps, loads
from threading import Event

import pytest

from src.cua import (
    AsymmetricSupervisor,
    CompletionClaim,
    CompletionVerifier,
    GateReason,
    LocalPolicy,
    ReviewKind,
    RolloutVisionCache,
    SupervisorReview,
    SupervisorState,
    VisionFeatures,
    VisionMode,
    gate_scores,
)


def test_gate_scores_use_margin_and_normalize_each_head():
    probabilities = (0.7, 0.2, 0.1)
    scores = gate_scores(tuple(map(math.log, probabilities)) + (-math.inf,))
    assert scores.top2_margin == pytest.approx(0.5)
    assert scores.normalized_op_entropy == pytest.approx(
        -sum(p * math.log(p) for p in probabilities) / math.log(3)
    )
    assert scores.uncertainty == scores.normalized_op_entropy
    scores = gate_scores([0.0, 0.0, -100.0])
    assert scores.uncertainty == pytest.approx(1.0)
    assert scores.normalized_op_entropy < scores.uncertainty
    scores = gate_scores([0.0, -math.inf], [[0.0], [100.0, 100.0, -math.inf]])
    assert scores.top2_margin == 1
    assert scores.normalized_op_entropy == 0
    assert scores.normalized_spatial_entropy == scores.uncertainty == 1


def test_gate_threshold_is_strict_and_invalid_outputs_escalate():
    policy = LocalPolicy()
    assert policy.entropy_threshold == 0.8
    logits = [2.0, 1.0]
    policy = LocalPolicy(entropy_threshold=gate_scores(logits).uncertainty)
    assert not policy.assess("exact", logits).escalate
    assert policy.assess("uncertain", [0.0, 0.0]).reasons == (GateReason.UNCERTAINTY,)
    for invalid in ([], [math.nan], [math.inf, 0], [-math.inf]):
        assert policy.assess(str(invalid), invalid).reasons == (GateReason.INVALID_OUTPUT,)
    assert policy.assess("invalid spatial", logits, [[]]).reasons == (GateReason.INVALID_OUTPUT,)


def test_stall_detection_independent_of_confidence_and_resets():
    policy = LocalPolicy(repeated_observation_window=3, no_progress_window=2)
    for _ in range(2):
        assert not policy.assess("same", [0.0]).escalate
    assert policy.assess("same", [0.0]).reasons == (GateReason.STALL,)
    assert not policy.assess("changed", [0.0], made_progress=False).escalate
    assert policy.assess("changed again", [0.0], made_progress=False).reasons == (GateReason.STALL,)
    assert not policy.assess("progress", [0.0], made_progress=True).escalate
    assert not policy.assess("new stall", [0.0], made_progress=False).escalate
    assert not policy.assess("unknown", [0.0]).escalate
    assert not policy.assess("reset streak", [0.0], made_progress=False).escalate
    policy.reset()
    assert not policy.assess("reset streak", [0.0], made_progress=False).escalate


@pytest.fixture
def supervisor():
    with ThreadPoolExecutor(max_workers=1) as executor:
        yield AsymmetricSupervisor(executor, CompletionVerifier({"artifact": lambda state: state}))


def test_background_review_is_nonblocking_single_flight_and_merged_once(supervisor):
    started = Event()
    release = Event()

    def review(observation):
        assert observation == "request screen"
        started.set()
        assert release.wait(5)
        return SupervisorReview(ReviewKind.PLAN, "Open the saved report.")

    try:
        assert supervisor.request_review("request screen", review)
        assert started.wait(5)
        boundary = supervisor.decision_boundary("later screen")
        assert boundary.state == SupervisorState.FAST
        assert boundary.review is None
        assert not supervisor.request_review("duplicate", review)
    finally:
        release.set()

    # An explicit completion claim waits for the outstanding review and merges it once.
    boundary = supervisor.decision_boundary(False, completion_claim=CompletionClaim(0))
    assert boundary.state == SupervisorState.FAST
    assert boundary.review == SupervisorReview(ReviewKind.PLAN, "Open the saved report.")
    assert SupervisorReview(**loads(dumps(asdict(boundary.review)))) == boundary.review
    assert supervisor.decision_boundary("next screen").review is None
    with pytest.raises(ValueError, match="512"):
        SupervisorReview(ReviewKind.PLAN, "x" * 513)


class _ReplayExecutor:
    """Capture a controllable future to replay exact boundary order."""

    def submit(self, review, observation):
        self.pending = Future()
        self.run = lambda: self.pending.set_result(review(observation))
        return self.pending


def _merge_review(supervisor, executor, kind):
    assert supervisor.request_review("review screen", lambda _: SupervisorReview(kind))
    executor.run()
    assert not supervisor.request_review("duplicate", lambda _: SupervisorReview(kind))
    return supervisor.decision_boundary("boundary screen")


def test_six_consecutive_interventions_trigger_eight_step_takeover_and_handback():
    executor = _ReplayExecutor()
    supervisor = AsymmetricSupervisor(executor, CompletionVerifier({}))
    for _ in range(5):
        assert (
            _merge_review(supervisor, executor, ReviewKind.INTERVENE).state == SupervisorState.FAST
        )
    assert _merge_review(supervisor, executor, ReviewKind.WATCH).state == SupervisorState.FAST
    for _ in range(5):
        assert (
            _merge_review(supervisor, executor, ReviewKind.INTERVENE).state == SupervisorState.FAST
        )
    assert (
        _merge_review(supervisor, executor, ReviewKind.INTERVENE).state == SupervisorState.TAKEOVER
    )
    assert not supervisor.request_review("paused", lambda _: SupervisorReview(ReviewKind.WATCH))
    actions = [f"supervisor step {step}" for step in range(8)]
    for action in actions[:-1]:
        supervisor.takeover_step(lambda: action)
        assert supervisor.decision_boundary("in takeover").state == SupervisorState.TAKEOVER
    supervisor.takeover_step(lambda: actions[-1])
    with pytest.raises(RuntimeError, match="inactive"):
        supervisor.takeover_step(lambda: pytest.fail("ninth action ran"))
    handback = supervisor.decision_boundary("fresh screen")
    assert handback.state == SupervisorState.FAST
    assert handback.handback.observation == "fresh screen"
    assert handback.handback.actions == tuple(actions)
    assert supervisor.decision_boundary("next fast step").handback is None
    assert _merge_review(supervisor, executor, ReviewKind.INTERVENE).state == SupervisorState.FAST


def test_takeover_can_end_early():
    executor = _ReplayExecutor()
    supervisor = AsymmetricSupervisor(executor, CompletionVerifier({}))
    for _ in range(6):
        _merge_review(supervisor, executor, ReviewKind.INTERVENE)
    supervisor.takeover_step(lambda: "first action")
    supervisor.finish_takeover()
    assert supervisor.decision_boundary("after action").handback.actions == ("first action",)


def test_failed_takeover_step_hands_back_with_completed_actions():
    executor = _ReplayExecutor()
    supervisor = AsymmetricSupervisor(executor, CompletionVerifier({}))
    for _ in range(6):
        _merge_review(supervisor, executor, ReviewKind.INTERVENE)
    supervisor.takeover_step(lambda: "completed action")

    def fail():
        raise RuntimeError("action failed")

    with pytest.raises(RuntimeError, match="action failed"):
        supervisor.takeover_step(fail)
    with pytest.raises(RuntimeError, match="inactive"):
        supervisor.takeover_step(lambda: pytest.fail("takeover continued after failure"))
    result = supervisor.decision_boundary("post-failure observation")
    assert result.handback.observation == "post-failure observation"
    assert result.handback.actions == ("completed action",)


def test_failed_review_releases_slot_and_breaks_intervention_streak():
    executor = _ReplayExecutor()
    supervisor = AsymmetricSupervisor(executor, CompletionVerifier({}))
    for _ in range(5):
        _merge_review(supervisor, executor, ReviewKind.INTERVENE)
    assert supervisor.request_review("request", lambda _: SupervisorReview(ReviewKind.WATCH))
    executor.pending.set_exception(RuntimeError("review failed"))
    with pytest.raises(RuntimeError, match="review failed"):
        supervisor.decision_boundary("boundary")
    assert _merge_review(supervisor, executor, ReviewKind.INTERVENE).state == SupervisorState.FAST


def test_exit_code_requires_independent_postconditions():
    claim = CompletionClaim(exit_code=0)
    result = CompletionVerifier({}).verify(claim, {"exit_code": 0})
    assert not result.accepted
    assert result.failed_checks == ("no_postconditions",)
    verifier = CompletionVerifier(
        {"artifact": lambda screen: screen["artifact"], "saved": lambda screen: screen.get("saved")}
    )
    result = verifier.verify(claim, {"exit_code": 0})
    assert not result.accepted
    assert result.failed_checks == ("artifact", "saved")
    assert verifier.verify(claim, {"artifact": True, "saved": True}).accepted


def test_watch_completion_blocks_for_fresh_observation_verification():
    executor = _ReplayExecutor()
    started = Event()
    release = Event()

    def check(observation):
        assert observation == "fresh"
        started.set()
        assert release.wait(5)
        return True

    supervisor = AsymmetricSupervisor(executor, CompletionVerifier({"saved": check}))
    assert supervisor.request_review("stale", lambda _: SupervisorReview(ReviewKind.COMPLETE))
    executor.run()
    with ThreadPoolExecutor(max_workers=1) as caller:
        boundary = caller.submit(supervisor.decision_boundary, "fresh")
        try:
            assert started.wait(5)
            with pytest.raises(FutureTimeout):
                boundary.result(timeout=0)
        finally:
            release.set()
        result = boundary.result(timeout=5)
    assert result.verification.accepted
    assert result.state == SupervisorState.COMPLETE
    assert not supervisor.request_review("done", lambda _: SupervisorReview(ReviewKind.WATCH))


def test_cache_lru_is_shared_across_modes_and_separates_encoder_versions():
    cache = RolloutVisionCache(encoder_frozen=True, max_entries=2, max_bytes=100)
    calls = []

    def encode(pixels):
        calls.append(pixels)
        return VisionFeatures(pixels, b"pre")

    first = cache.get_or_encode(b"a", "v1", encode, mode=VisionMode.FAST)
    cache.get_or_encode(b"b", "v1", encode, mode=VisionMode.FAST)
    assert cache.get_or_encode(b"a", "v1", encode, mode=VisionMode.NATIVE) is first
    second = cache.get_or_encode(b"a", "v2", encode, mode=VisionMode.DUAL)
    assert second is not first
    assert cache.get_or_encode(b"a", "v1", encode, mode=VisionMode.DUAL) is first
    assert calls == [b"a", b"b", b"a"]
    assert cache.evictions == 1
    assert cache.evicted_bytes == 4
    assert len(cache) == 2
    assert cache.current_bytes == 8
    cache.get_or_encode(b"b", "v1", encode, mode=VisionMode.FAST)
    assert calls[-1] == b"b"
    assert cache.evictions == 2


def test_cache_byte_limit_evicts_multiple_items_and_skips_oversize():
    cache = RolloutVisionCache(encoder_frozen=True, max_entries=10, max_bytes=7)

    def lookup(pixels):
        return cache.get_or_encode(pixels, "v1", VisionFeatures, mode=VisionMode.FAST)

    lookup(b"abc")
    lookup(b"def")
    largest = lookup(b"12345678")
    assert lookup(b"12345678") is not largest
    assert cache.evictions == 0
    lookup(b"12345")
    assert cache.evictions == 2
    assert cache.evicted_bytes == 6
    assert len(cache) == 1
    assert cache.current_bytes == 5


@pytest.mark.parametrize("limits", [{"max_entries": 0}, {"max_bytes": 0}])
def test_cache_can_be_disabled(limits):
    cache = RolloutVisionCache(encoder_frozen=True, **limits)
    for _ in range(2):
        cache.get_or_encode(b"a", "v1", VisionFeatures, mode=VisionMode.FAST)
    assert len(cache) == 0
    assert cache.timing(VisionMode.FAST).misses == 2
    assert cache.evictions == 0


def test_cache_requires_frozen_encoder():
    with pytest.raises(ValueError, match="frozen"):
        RolloutVisionCache(encoder_frozen=False)


def test_failed_encoding_is_timed_and_can_be_retried():
    clock = iter((0, 5, 6, 8)).__next__
    cache = RolloutVisionCache(encoder_frozen=True, clock=clock)

    def fail(_pixels):
        raise ValueError("encoding failed")

    with pytest.raises(ValueError, match="encoding failed"):
        cache.get_or_encode(b"a", "v1", fail, mode=VisionMode.DUAL)
    assert len(cache) == 0
    cache.get_or_encode(b"a", "v1", VisionFeatures, mode=VisionMode.DUAL)
    assert cache.timing(VisionMode.DUAL).misses == 2
    assert cache.timing(VisionMode.DUAL).miss_seconds == 7


def test_cache_timing_accounts_for_all_three_modes():
    clock = iter((0, 8, 10, 12, 20, 32, 40, 43, 50, 54)).__next__
    cache = RolloutVisionCache(encoder_frozen=True, clock=clock)
    assert cache.speedup(VisionMode.FAST) is None
    for pixels, mode in [
        (b"a", VisionMode.FAST),
        (b"a", VisionMode.FAST),
        (b"b", VisionMode.NATIVE),
        (b"a", VisionMode.DUAL),
        (b"b", VisionMode.DUAL),
    ]:
        cache.get_or_encode(pixels, "v1", VisionFeatures, mode=mode)
    fast = cache.timing(VisionMode.FAST)
    assert (fast.hits, fast.misses, fast.hit_seconds, fast.miss_seconds) == (1, 1, 2, 8)
    assert (fast.mean_hit_seconds, fast.mean_miss_seconds, fast.cache_speedup) == (2, 8, 4)
    native = cache.timing(VisionMode.NATIVE)
    assert (native.hits, native.misses, native.mean_miss_seconds) == (0, 1, 12)
    assert native.cache_speedup is None
    dual = cache.timing(VisionMode.DUAL)
    assert (dual.hits, dual.misses, dual.mean_hit_seconds) == (2, 0, 3.5)
    assert cache.speedup(VisionMode.FAST) == pytest.approx(12 / 5)
    assert cache.speedup(VisionMode.DUAL) == pytest.approx(12 / 3.5)
