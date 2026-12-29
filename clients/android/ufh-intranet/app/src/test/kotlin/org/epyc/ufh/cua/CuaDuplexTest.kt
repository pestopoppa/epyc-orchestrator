package org.epyc.ufh.cua

import org.junit.Assert.*
import org.junit.Test

class CuaDuplexTest {
    private val pkg = "org.example.notes"
    private fun nodes(t: String = "Open") = listOf(
        CuaNode("0", "android.widget.Button", text = t, bounds = listOf(0, 0, 100, 100), clickable = true),
        CuaNode("1", "android.widget.EditText", bounds = listOf(0, 100, 100, 200), editable = true),
    )
    private fun snap(n: List<CuaNode> = nodes(), p: String = pkg, secure: Boolean = false) =
        CuaSnapshot(ScreenGeneration.of(p, 1, n, 1), n, secure)

    private class Fake : ActionDispatcher {
        var count = 0; var released = 0
        var onDispatch: (() -> Unit)? = null
        override fun dispatch(action: GuardedAction): Boolean { count++; onDispatch?.invoke(); return true }
        override fun releaseActiveTouch(): Boolean { released++; return true }
    }

    private class Env(var live: CuaSnapshot?, now: () -> Long = { 1000 }, steps: Int = 25) {
        val fake = Fake(); val stop = EmergencyStopController(); val conf = StagedConfirmationClient({ 1000 })
        val ex = GuardedActionExecutor({ live }, fake, stop, conf, setOf("org.example.notes"))
        val c = CuaDuplexController(ex, stop, conf, fake, clockMs = now, maxSteps = steps)
    }

    private val tap = GuardedAction(GuardedKind.TAP, "Open", nodeId = "0", x = 5, y = 5)
    private fun started(e: Env, mode: String = "barge_in") { e.c.optInEnabled = true; assertTrue(e.c.start("http://192.168.1.5:8000", mode).started) }

    @Test fun defaultOffRefusesAndHostGuard() {
        val e = Env(snap())
        assertFalse(e.c.optInEnabled)
        assertEquals("opt_in_required", e.c.start("http://localhost:8000").reason)
        e.c.optInEnabled = true
        assertFalse(e.c.start("https://example.com").started)
        assertFalse(e.c.start("http://8.8.8.8").started)
        assertFalse(e.c.start("http://172.32.0.1").started)
        assertFalse(e.c.start("http://100.128.0.1").started)
        for (u in listOf("http://localhost:1", "http://127.0.0.1", "http://[::1]:1", "http://10.1.2.3", "http://192.168.0.9:80/x",
            "http://172.16.0.1", "http://100.64.1.1", "http://box.tail.ts.net", "http://nas.local")) assertTrue(u, e.c.start(u).started)
    }

    @Test fun deltaSkipsUnchangedAndMinimal() {
        val enc = AxTreeDeltaEncoder()
        val a = enc.encode(snap()); assertTrue(a.changed)
        assertFalse(enc.encode(snap()).changed)
        val b = enc.encode(snap(nodes("Save") + CuaNode("2", "android.widget.TextView", text = "x")))
        assertTrue(b.changed); assertEquals(listOf("0"), b.changedNodeIds); assertEquals(listOf("2"), b.addedNodeIds)
        assertEquals(a.snapshot!!.generation.treeSha256, b.prevTreeSha256)
        val blocked = enc.encode(snap(p = "com.android.settings"))
        assertTrue(blocked.blocked && !blocked.changed && blocked.snapshot == null)
        assertTrue(enc.encode(snap(secure = true)).blocked)
    }

    @Test fun bargeInZeroPostCancelTaps() {
        val e = Env(snap()); started(e)
        val rid = e.c.activeReqId
        e.conf.stage(ConfirmationProposal("p1", "n1", "sig", 9999, "s", snap().generation))
        e.fake.onDispatch = { e.c.onSpokenInterruption("Wait, stop!") }
        val r = e.c.onSnapshotUpdate(snap(), listOf(tap, tap, tap))
        assertEquals(1, e.fake.count)
        assertEquals("req_cancelled", r.reason)
        assertTrue(rid in e.c.cancelledReqIds)
        assertTrue(e.fake.released > 0 && e.c.queuedActions.isEmpty() && !e.c.activeTouchInFlight)
        try { e.conf.approve("p1", "button", snap().generation); fail() } catch (x: ConfirmationRejectedException) {}
        val late = e.c.onSnapshotUpdate(snap(nodes("Z")), listOf(tap), rid)
        assertEquals(0, late.dispatched); assertEquals(1, e.fake.count)
    }

    @Test fun liveSteeringAndTurnQueue() {
        val e = Env(snap()); started(e, "live_steering")
        val old = e.c.activeReqId
        assertEquals("live_steering_applied", e.c.onSpokenInterruption("go back", "live_steering")?.eventType)
        assertNotEquals(old, e.c.activeReqId); assertEquals("go back", e.c.steeringDirective)
        assertEquals(0, e.c.onSnapshotUpdate(snap(), listOf(tap), old).dispatched)
        assertEquals(1, e.c.onSnapshotUpdate(snap(), listOf(tap)).dispatched)
        val before = e.c.activeReqId
        assertEquals("turn_queued", e.c.onSpokenInterruption("then home", "turn_queue")?.eventType)
        assertEquals(before, e.c.activeReqId); assertTrue(e.c.cancelledReqIds.none { it == before })
        assertEquals(listOf("then home"), e.c.queuedUtterances.toList())
    }

    @Test fun reactiveMonitorEvents() {
        var t = 0L
        val m = ReactiveAxGuardMonitor({ t }, stuckThreshold = 3, maxSteps = 5, idleTimeoutMs = 1000, wallTimeoutMs = 5000)
        val t0 = System.nanoTime()
        assertTrue(m.tick(snap(), 0).isEmpty())
        val dlg = nodes() + CuaNode("9", "android.app.AlertDialog")
        assertEquals("dialog_appeared", m.tick(snap(dlg), 0).single().eventType)
        for (i in 1..3) m.tick(snap(), 0)
        assertTrue(m.tick(snap(), 0).any { it.eventType == "screen_unchanged" })
        assertTrue(m.tick(snap(nodes("a")), 5).any { it.eventType == "step_ceiling_hit" })
        t = 1500; assertTrue(m.tick(snap(nodes("a")), 0).any { it.eventType == "idle_timeout_hit" })
        t = 6000; assertTrue(m.tick(snap(nodes("b")), 0).any { it.eventType == "wall_timeout_hit" })
        assertTrue((System.nanoTime() - t0) / 1_000_000 / 8 < 20)
    }
}
