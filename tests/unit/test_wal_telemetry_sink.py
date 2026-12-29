import sqlite3
import threading
import time

from src.telemetry.wal_sink import WalTelemetrySink


def _count(p, where=""):
    c = sqlite3.connect(p)
    try:
        return c.execute(f"SELECT COUNT(*) FROM events {where}").fetchone()[0]
    finally:
        c.close()


def test_flag_off_noop(tmp_path, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_WAL_TELEMETRY", raising=False)
    before = threading.active_count()
    s = WalTelemetrySink(tmp_path / "t.db")
    s.emit("a", {"x": 1})
    assert s.flush() and not (tmp_path / "t.db").exists()
    assert threading.active_count() == before
    assert s.stats()["enabled"] is False
    s.close()


def test_env_flag_enables(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_FEATURE_WAL_TELEMETRY", "true")
    s = WalTelemetrySink(tmp_path / "t.db")
    s.emit("a", {})
    assert s.flush()
    s.close()
    assert _count(tmp_path / "t.db") == 1


def test_order_concurrent_wal(tmp_path):
    p = tmp_path / "t.db"
    s = WalTelemetrySink(p, enabled=True)
    for i in range(100):
        s.emit("seq", {"i": i}, ts=float(i))
    ts = [threading.Thread(target=lambda t=t: [s.emit("c", {"t": t, "i": i}) for i in range(250)]) for t in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert s.flush(5)
    c = sqlite3.connect(p)
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    rows = [r[0] for r in c.execute("SELECT ts FROM events WHERE kind='seq' ORDER BY id")]
    assert rows == [float(i) for i in range(100)]
    assert c.execute("SELECT COUNT(*) FROM events WHERE kind='c'").fetchone()[0] == 1000
    c.close()
    assert s.stats()["written"] == 1100
    s.close()


def test_overflow_drops_oldest(tmp_path):
    p = tmp_path / "t.db"
    s = WalTelemetrySink(p, max_queue=10, batch_size=500, enabled=True)
    gate = threading.Event()
    orig = s._connect
    s._connect = lambda: (gate.wait(5), orig())[1]  # stall writer's first connect
    s.emit("k", {"i": -1})  # writer pops this and blocks
    time.sleep(0.2)
    for i in range(25):
        s.emit("k", {"i": i})
    assert s.stats()["dropped"] == 15 and s.stats()["queued"] == 10
    gate.set()
    assert s.flush(5)
    c = sqlite3.connect(p)
    kept = [__import__("json").loads(r[0])["i"] for r in c.execute("SELECT payload FROM events ORDER BY id")]
    c.close()
    assert kept == [-1, *range(15, 25)]
    s.close()


def test_reopen_prune_checkpoint(tmp_path):
    p = tmp_path / "t.db"
    s = WalTelemetrySink(p, enabled=True)
    s.emit("old", {}, ts=time.time() - 10 * 86400)
    s.emit("new", {})
    assert s.flush()
    s.close()
    s2 = WalTelemetrySink(p, enabled=True)  # reopen, data survives
    assert _count(p) == 2
    s2.emit("more", {})
    assert s2.flush()
    assert s2.prune_older_than(5) == 1
    assert _count(p) == 2
    wal = tmp_path / "t.db-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    s2.close()


def test_emit_latency_p99(tmp_path):
    s = WalTelemetrySink(tmp_path / "t.db", enabled=True)
    lat = []
    for i in range(5000):
        t0 = time.perf_counter()
        s.emit("bench", {"i": i})
        lat.append(time.perf_counter() - t0)
    lat.sort()
    p99 = lat[int(0.99 * len(lat)) - 1] * 1e6
    print(f"p99 emit latency: {p99:.1f} us")
    assert p99 < 100
    assert s.flush(10)
    s.close()
