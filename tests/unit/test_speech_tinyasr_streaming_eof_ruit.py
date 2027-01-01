import socket

import pytest

from src.voice import (
    TinyASRBackpressureError,
    TinyASREouCache,
    TinyASRHotwordConfig,
    TinyASRStreamAdmission,
    TinyASRStreamingClient,
    TinyASRStreamingConfig,
    ndjson_decode,
    ruit_int4_qat_arm,
    ws_decode_frame,
    ws_encode_frame,
)
from scripts.benchmark.tinyasr_vs_whisper_offline_compare import compare_streaming_eof_ruit


@pytest.fixture(autouse=True)
def no_sockets(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("socket.connect blocked")

    monkeypatch.setattr(socket.socket, "connect", boom)


@pytest.mark.parametrize("size", [0, 5, 125, 126, 70000])
@pytest.mark.parametrize("key", [None, b"\x01\x02\x03\x04"])
def test_ws_roundtrip(size, key):
    payload = bytes(i % 251 for i in range(size))
    frame = ws_encode_frame(payload, opcode=0x2, mask_key=key)
    assert ws_decode_frame(frame) == (True, 0x2, payload, len(frame))


def test_ws_rejects_malformed():
    with pytest.raises(ValueError):
        ws_decode_frame(b"\x82")
    with pytest.raises(ValueError):
        ws_decode_frame(b"\xc2\x00")
    with pytest.raises(ValueError):
        ws_encode_frame(b"x" * 126, opcode=0x9)


def test_ndjson_stream_client():
    sent = []
    client = TinyASRStreamingClient(sent.append, use_websocket=True)
    client.start(TinyASRHotwordConfig(("TinyASR",)), language="en")
    client.audio(b"\x01\x02")
    client.end()
    msgs = [m for f in sent for m in ndjson_decode(ws_decode_frame(f)[2])]
    assert [m["type"] for m in msgs] == ["start", "audio", "eof"]
    assert msgs[0]["path"] == "/v1/audio/stream" and msgs[1]["pcm16le_hex"] == "0102"


@pytest.mark.parametrize("n", [0, 1, 2000, 10000])
def test_max_hotwords_bounds(n):
    cfg = TinyASRStreamingConfig(max_hotwords=10000)
    assert len(cfg.validate_phrases([f"w{i}" for i in range(n)])) == n


def test_max_hotwords_fail_closed():
    with pytest.raises(ValueError):
        TinyASRStreamingConfig(max_hotwords=10001)
    with pytest.raises(ValueError):
        TinyASRStreamingConfig(max_hotwords=-1)
    with pytest.raises(ValueError):
        TinyASRStreamingConfig().validate_phrases(["a"] * 2001)
    client = TinyASRStreamingClient(lambda _b: None, config=TinyASRStreamingConfig(max_hotwords=1))
    with pytest.raises(ValueError):
        client.start(("a", "b"), language="en")


def test_backpressure_503():
    gate = TinyASRStreamAdmission()
    assert [gate.admit(s) for s in "abc"] == ["active", "queued", "queued"]
    with pytest.raises(TinyASRBackpressureError) as err:
        gate.admit("d")
    assert err.value.status == 503
    assert gate.release("a") == "b"
    assert gate.admit("d") == "queued"


def test_eou_cache_hit_miss_and_parity():
    ticks = iter(range(0, 1000, 1))
    calls = []

    def encode(data):
        calls.append(data)
        return data[::-1]

    audio = b"hello-audio"
    cold = TinyASREouCache(encode, bytes.decode).finalize(audio, clock=lambda: next(ticks) * 0.01)
    cache = TinyASREouCache(encode, bytes.decode)
    cache.probe(audio, accepted=False)
    n = len(calls)
    warm = cache.finalize(audio, clock=lambda: next(ticks) * 0.01)
    assert len(calls) == n and cache.encode_calls == 1
    assert warm["cache_hit"] and warm["redundant_encode_skipped"] and not cold["cache_hit"]
    assert warm["transcript"] == cold["transcript"]
    assert cache.finalize(b"other")["cache_hit"] is False


def test_ruit_arm_and_receipt_schema():
    arm = ruit_int4_qat_arm("a" * 64)
    assert (arm.language_pack, arm.quantization, arm.qat, arm.pinned) == ("ru-it", "int4", True, True)
    assert arm.live_endpoints == () and not ruit_int4_qat_arm().pinned
    with pytest.raises(ValueError):
        ruit_int4_qat_arm("zz")
    r = compare_streaming_eof_ruit()
    assert r["offline"] and r["live_calls"] == 0
    assert r["eou_cache"]["transcript_parity"] and r["eou_cache"]["warm"]["cache_hit"]
    assert r["eou_cache"]["latency_delta_ms"] > 0
    assert r["streaming"]["admission"] == ["active", "queued", "queued", 503]
    assert r["ruit_arm"]["arm_id"] == "tinyasr-ru-it-int4-qat"
