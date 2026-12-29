package org.epyc.ufh.cua

import org.junit.Assert.*
import org.junit.Test

class CuaExecTest {
    private val pkg = "org.example.notes"
    private fun nodes(extra: String = "Open") = listOf(
        CuaNode("0", "android.widget.Button", text = extra, bounds = listOf(0, 0, 100, 100), clickable = true),
        CuaNode("1", "android.widget.EditText", bounds = listOf(0, 100, 100, 200), editable = true),
    )
    private fun snap(p: String = pkg, win: Int = 1, n: List<CuaNode> = nodes(), secure: Boolean = false) =
        CuaSnapshot(ScreenGeneration.of(p, win, n, 1), n, secure)

    private class Fake : ActionDispatcher {
        var count = 0
        var onDispatch: (() -> Unit)? = null
        override fun dispatch(action: GuardedAction): Boolean { count++; onDispatch?.invoke(); return true }
    }

    private class Env(var live: CuaSnapshot?, allow: Set<String>, now: Long = 1000) {
        val fake = Fake()
        val stop = EmergencyStopController()
        val conf = StagedConfirmationClient({ now })
        val ex = GuardedActionExecutor({ live }, fake, stop, conf, allow)
    }

    private val tap = GuardedAction(GuardedKind.TAP, "Open", nodeId = "0", x = 5, y = 5)

    private fun receipt(e: Env, label: String, channel: String = "button", nonce: String = "n1", id: String = "p1"): ConfirmationReceipt {
        e.conf.stage(ConfirmationProposal(id, nonce, "sig", 5000, label, e.live!!.generation))
        return e.conf.approve(id, channel, e.live!!.generation)
    }

    @Test fun safeActionsSucceed() {
        val s = snap(); val e = Env(s, setOf(pkg))
        val acts = listOf(tap, GuardedAction(GuardedKind.SWIPE, x = 1, y = 1, x2 = 5, y2 = 5),
            GuardedAction(GuardedKind.BACK), GuardedAction(GuardedKind.HOME), GuardedAction(GuardedKind.RECENTS))
        assertEquals(5, e.ex.executeSequence(acts, s.generation))
        assertEquals(5, e.fake.count)
    }

    @Test fun staleGenerationAbortsOnEachDriftField() {
        val planned = snap().generation
        for (live in listOf(snap(win = 2), snap(n = nodes("Other")), snap(p = "org.example.other"))) {
            val e = Env(live, setOf(pkg, "org.example.other"))
            val err = runCatching { e.ex.execute(tap, planned) }.exceptionOrNull()
            assertTrue(err is StaleScreenGenerationError)
            assertEquals(0, e.fake.count)
        }
    }

    @Test fun emergencyStopPreemptsMidSequence() {
        val s = snap(); val e = Env(s, setOf(pkg))
        e.fake.onDispatch = { if (e.fake.count == 2) e.stop.halt() }
        val err = runCatching { e.ex.executeSequence(List(6) { tap }, s.generation) }.exceptionOrNull()
        assertTrue(err is EmergencyStopAbortedError)
        assertEquals(2, e.fake.count)
        var cancelled = false
        e.stop.registerPending { cancelled = true }
        e.stop.halt(); assertTrue(cancelled)
        e.stop.resume(); assertFalse(e.stop.isHalted())
    }

    @Test fun haltedBeforeStartDispatchesNothing() {
        val s = snap(); val e = Env(s, setOf(pkg)); e.stop.halt()
        assertTrue(runCatching { e.ex.execute(tap, s.generation) }.exceptionOrNull() is EmergencyStopAbortedError)
        assertEquals(0, e.fake.count)
    }

    @Test fun nonAllowlistedAndDenylistedRefuse() {
        for ((live, allow) in listOf(
            snap() to emptySet<String>(),
            snap("com.x8bit.bitwarden") to setOf("com.x8bit.bitwarden"),
            snap(secure = true) to setOf(pkg),
        )) {
            val e = Env(live, allow)
            assertTrue(runCatching { e.ex.execute(tap, live.generation) }.exceptionOrNull() is AllowlistBlockedError)
            assertEquals(0, e.fake.count)
        }
    }

    @Test fun mutatingActionsNeedSingleUseConfirmation() {
        for (label in listOf("Send", "Delete", "Call", "Pay", "Submit", "Install")) {
            val n = nodes(label); val s = snap(n = n); val e = Env(s, setOf(pkg))
            val a = GuardedAction(GuardedKind.TAP, label, nodeId = "0")
            assertTrue(runCatching { e.ex.execute(a, s.generation) }.exceptionOrNull() is ConfirmationRequiredError)
            assertEquals(0, e.fake.count)
            val r = receipt(e, label, if (label == "Pay") "voice" else "button")
            assertEquals(1, e.ex.execute(a, s.generation, r))
            assertTrue(runCatching { e.ex.execute(a, s.generation, r) }.exceptionOrNull() is ConfirmationRequiredError)
            assertEquals(1, e.fake.count)
        }
    }

    @Test fun setTextNeedsConfirmationAndReplayRejected() {
        val s = snap(); val e = Env(s, setOf(pkg))
        val a = GuardedAction(GuardedKind.SET_TEXT, nodeId = "1", text = "hi")
        assertTrue(runCatching { e.ex.execute(a, s.generation) }.exceptionOrNull() is ConfirmationRequiredError)
        val r = receipt(e, "type hi", "voice")
        assertEquals(1, e.ex.execute(a, s.generation, r))
        // re-approving the same nonce is rejected locally
        e.conf.stage(ConfirmationProposal("p2", "n1", "sig", 5000, "x", s.generation))
        assertEquals("replayed", runCatching { e.conf.approve("p2", "button", s.generation) }
            .exceptionOrNull().let { (it as ConfirmationRejectedException).reason })
    }

    @Test fun confirmationRejectsExpiredAndDrifted() {
        val s = snap(); val e = Env(s, setOf(pkg), now = 9000)
        e.conf.stage(ConfirmationProposal("p", "n", "sig", 5000, "x", s.generation))
        assertEquals("expired", (runCatching { e.conf.approve("p", "button", s.generation) }.exceptionOrNull() as ConfirmationRejectedException).reason)
        val e2 = Env(s, setOf(pkg))
        e2.conf.stage(ConfirmationProposal("p", "n", "sig", 5000, "x", s.generation))
        assertEquals("generation_drift", (runCatching { e2.conf.approve("p", "button", snap(win = 9).generation) }.exceptionOrNull() as ConfirmationRejectedException).reason)
    }

    private val noLabels = listOf(CuaNode("0", "android.view.View", bounds = listOf(0, 0, 10, 10), clickable = true))
    private val src = ScreenshotSource { me -> OptionalScreenshotFallback.scaledDims(1080, 2400, me) }

    @Test fun screenshotFallbackGates() {
        val on = OptionalScreenshotFallback(true, 30)
        assertEquals("opt_in_disabled", OptionalScreenshotFallback(false, 30).capture(snap(n = noLabels), src).reason)
        assertEquals("flag_secure", on.capture(snap(n = noLabels, secure = true), src).reason)
        assertFalse(on.capture(snap("com.paypal.android", n = noLabels), src).captured)
        assertEquals("ax_labels_present", on.capture(snap(), src).reason)
        val ok = on.capture(snap(n = noLabels), src)
        assertTrue(ok.captured)
        assertTrue(maxOf(ok.width, ok.height) <= 720)
    }
}
