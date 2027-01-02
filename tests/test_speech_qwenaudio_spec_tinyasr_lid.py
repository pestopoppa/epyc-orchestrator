"""Deterministic CPU tests: duplex voice contract + TinyASR extensions."""

import pytest

from src.voice.interax_voice_contract import BACKGROUND, FOREGROUND, DuplexVoiceContract
from src.voice.tinyasr_adapter import (
    HotwordGraphCache,
    OnsetLeadInBuffer,
    TinyASRHotwordConfig,
    paragraph_segments,
    parse_word_timestamps,
    resolve_language_id,
    segment_words,
)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clk():
    return Clock()


@pytest.fixture
def duplex(clk):
    d = DuplexVoiceContract(idle_timeout_s=10, clock=clk, fg_max_active=1, bg_max_active=2)
    d.register_tool(FOREGROUND, "speak")
    d.register_tool(BACKGROUND, "search")
    return d


def test_registries_independent(duplex):
    duplex.start_task(FOREGROUND, "f1", "speak")
    with pytest.raises(RuntimeError):
        duplex.start_task(FOREGROUND, "f2", "speak")
    # saturated foreground does not block background
    duplex.start_task(BACKGROUND, "b1", "search")
    duplex.start_task(BACKGROUND, "b2", "search")
    with pytest.raises(RuntimeError):
        duplex.start_task(BACKGROUND, "b3", "search")
    duplex.finish_task("f1")
    duplex.start_task(FOREGROUND, "f2", "speak")
    with pytest.raises(KeyError):
        duplex.start_task(BACKGROUND, "b4", "speak")  # fg tool not in bg registry
    with pytest.raises(ValueError):
        duplex.start_task(FOREGROUND, "f2", "speak")


def test_cancel_idempotent(duplex):
    duplex.start_task(BACKGROUND, "b1", "search")
    r1 = duplex.cancel_task("b1")
    r2 = duplex.cancel_task("b1")
    assert r1["status"] == "cancelled" and r2["status"] == "already_cancelled"
    assert r1["revision"] == r2["revision"] == 1
    assert duplex.cancel_task("nope")["status"] == "unknown"
    duplex.start_task(BACKGROUND, "b2", "search")
    duplex.finish_task("b2")
    assert duplex.cancel_task("b2")["status"] == "already_done"


def test_mutate_monotonic_and_stale(duplex):
    duplex.start_task(BACKGROUND, "b1", "search", q="a")
    assert duplex.mutate_task("b1", {"q": "b"})["revision"] == 1
    assert duplex.mutate_task("b1", {"q": "c"}, expected_revision=1)["revision"] == 2
    stale = duplex.mutate_task("b1", {"q": "d"}, expected_revision=1)
    assert stale["status"] == "stale_revision" and stale["revision"] == 2
    assert duplex.handle_control({"mutate_task_id": "b1", "patch": {"q": "z"}})["revision"] == 3
    assert duplex.handle_control({"cancel_task_id": "b1"})["status"] == "cancelled"
    assert duplex.mutate_task("b1", {})["status"] == "rejected_cancelled"
    assert duplex.mutate_task("x", {})["status"] == "unknown"
    with pytest.raises(ValueError):
        duplex.handle_control({})


def test_idle_standby_release_and_resume(duplex, clk):
    duplex.save_state(last_lang="en")
    clk.t += 9
    assert duplex.tick() is False
    clk.t += 2
    assert duplex.tick() is True and not duplex.slot_held
    assert duplex.tick() is False  # no double release
    assert duplex.telemetry()["slot_releases"] == 1
    r = duplex.resume()
    assert r["reacquired_slot"] and r["state"] == {"last_lang": "en"} and duplex.slot_held


def test_no_release_while_busy(duplex, clk):
    duplex.start_task(BACKGROUND, "b1", "search")
    clk.t += 1000
    assert duplex.tick() is False
    duplex.finish_task("b1")
    clk.t += 11
    assert duplex.tick() is True


def test_ttfa_and_drift_telemetry(duplex, clk):
    assert duplex.first_audio() is None
    duplex.turn_started()
    clk.t += 0.25
    assert duplex.first_audio() == pytest.approx(250.0)
    duplex.turn_started()
    clk.t += 0.75
    duplex.first_audio()
    row = duplex.record_speaker_drift(0.9, 0.6)
    assert row["identity_drift"] == pytest.approx(0.1)
    assert row["style_drift"] == pytest.approx(0.4)
    duplex.record_speaker_drift(0.8, 0.8)
    with pytest.raises(ValueError):
        duplex.record_speaker_drift(1.5, 0.5)
    t = duplex.telemetry()
    assert t["ttfa_count"] == 2 and t["ttfa_mean_ms"] == pytest.approx(500.0)
    assert t["ttfa_p95_ms"] == pytest.approx(750.0)
    assert t["identity_drift_mean"] == pytest.approx(0.15)
    assert t["style_drift_mean"] == pytest.approx(0.3)


def test_route_wiring():
    from src.api.routes import voice

    assert isinstance(voice._DUPLEX, DuplexVoiceContract)
    assert "voice_duplex_control" in voice.__all__


def test_onset_lead_in():
    buf = OnsetLeadInBuffer(lead_in_ms=1)  # 16 samples = 32 bytes
    for i in range(5):
        buf.push(bytes([i]) * 20, is_speech=False)
    assert buf.lead_in == b""
    buf.push(b"\xff\xff", is_speech=True)
    assert len(buf.lead_in) == 32 and buf.lead_in.endswith(bytes([4]) * 20)
    buf.push(b"\x01\x01", is_speech=False)  # after onset stays in speech
    out = buf.take()
    assert len(out) == 32 + 4 and out.endswith(b"\xff\xff\x01\x01")
    assert not buf.onset_seen


def test_word_and_segment_timestamps_and_paragraphs():
    words = parse_word_timestamps(
        '[{"text":"hello","start":0.0,"end":0.4},{"text":"world","start":0.5,"end":0.9},'
        '{"text":"next","start_ms":2000,"end_ms":2300},{"text":"far","start":5.0,"end":5.2},'
        '{"text":"untimed"},{"text":"bad","start":2,"end":1}]'
    )
    assert [w.text for w in words] == ["hello", "world", "next", "far"]
    assert words[2].start_s == pytest.approx(2.0)
    segs = segment_words(words)
    assert [s.text for s in segs] == ["hello world", "next", "far"]
    assert (segs[0].start_s, segs[0].end_s) == (0.0, 0.9)
    assert paragraph_segments(segs, gap_s=1.5) == ("hello world next", "far")
    assert paragraph_segments(()) == ()


def test_lid_and_fallback():
    ok = resolve_language_id("it", 0.93, fallback_language="en")
    assert (ok.language, ok.confidence, ok.fallback) == ("it", 0.93, False)
    low = resolve_language_id("it", 0.2, fallback_language="en")
    assert low.language == "en" and low.fallback and low.fallback_reason == "low_confidence"
    none = resolve_language_id(None, None, fallback_language="en")
    assert none.fallback and none.confidence == 0.0 and none.fallback_reason == "lid_unavailable"
    assert resolve_language_id("fr", float("nan"), fallback_language="en").fallback


def test_hotword_lru_cache_8():
    cache = HotwordGraphCache()
    assert cache.max_entries == 8
    builds = []

    def build(cfg):
        builds.append(cfg.phrases)
        return object()

    cfgs = [TinyASRHotwordConfig((f"word{i}",)) for i in range(9)]
    for c in cfgs[:8]:
        cache.get_or_build(c, build)
    assert cache.stats()["misses"] == 8 and len(cache) == 8
    g = cache.get_or_build(cfgs[0], build)  # hit, refreshes 0
    assert cache.get_or_build(TinyASRHotwordConfig(("WORD0",)), build) is g  # case-insens
    cache.get_or_build(cfgs[8], build)  # evicts LRU = word1
    s = cache.stats()
    assert (s["hits"], s["misses"], s["evictions"], s["size"]) == (2, 9, 1, 8)
    cache.get_or_build(cfgs[0], build)
    assert cache.hits == 3
    cache.get_or_build(cfgs[1], build)  # was evicted -> miss
    assert cache.misses == 10 and len(builds) == 10
    with pytest.raises(ValueError):
        HotwordGraphCache(0)
