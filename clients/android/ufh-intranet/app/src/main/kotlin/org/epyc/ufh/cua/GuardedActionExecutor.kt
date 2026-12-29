package org.epyc.ufh.cua

open class CuaExecError(msg: String) : RuntimeException(msg)
class StaleScreenGenerationError(val expected: ScreenGeneration, val actual: ScreenGeneration?, val reason: String) :
    CuaExecError("stale_screen_generation: $reason")
class EmergencyStopAbortedError : CuaExecError("emergency_stop")
class AllowlistBlockedError(val reason: String) : CuaExecError("allowlist_blocked: $reason")
class ConfirmationRequiredError(val reason: String) : CuaExecError("confirmation_required: $reason")

enum class GuardedKind { TAP, LONG_PRESS, SWIPE, BACK, HOME, RECENTS, OPEN_APP, SET_TEXT }

data class GuardedAction(
    val kind: GuardedKind, val label: String = "", val nodeId: String? = null,
    val x: Int = 0, val y: Int = 0, val x2: Int = 0, val y2: Int = 0,
    val text: String = "", val packageName: String = "",
)

interface ActionDispatcher {
    fun dispatch(action: GuardedAction): Boolean
    /** Cancel in-flight gesture state; true if a touch was active. */
    fun releaseActiveTouch(): Boolean = false
}

class GuardedActionExecutor(
    private val live: () -> CuaSnapshot?,
    private val dispatcher: ActionDispatcher,
    private val stop: EmergencyStopController,
    private val confirmations: StagedConfirmationClient,
    /** User-managed. Default empty = fail-closed. */
    @Volatile var allowlistedPackages: Set<String> = emptySet(),
) {
    /** Executes one action; returns dispatched count (0/1). Throws CuaExecError subclasses on refusal. */
    fun execute(action: GuardedAction, planned: ScreenGeneration, receipt: ConfirmationReceipt? = null): Int {
        verify(action, planned, receipt)
        if (stop.isHalted()) throw EmergencyStopAbortedError()
        return if (dispatcher.dispatch(action)) 1 else 0
    }

    /** Re-verifies before EVERY action; a halt mid-sequence stops all remaining actions. */
    fun executeSequence(actions: List<GuardedAction>, planned: ScreenGeneration, receipt: ConfirmationReceipt? = null): Int {
        var n = 0
        for (a in actions) n += execute(a, planned, receipt)
        return n
    }

    private fun verify(action: GuardedAction, planned: ScreenGeneration, receipt: ConfirmationReceipt?) {
        if (stop.isHalted()) throw EmergencyStopAbortedError()
        val snap = live() ?: throw AllowlistBlockedError("no_live_snapshot")
        val d = SensitiveSurfaceFilter.evaluate(snap)
        if (!d.allowed) throw AllowlistBlockedError(d.reason)
        val pkg = snap.generation.packageName
        if (pkg !in allowlistedPackages) throw AllowlistBlockedError("package_not_allowlisted")
        val g = snap.generation
        if (StagedConfirmationClient.drifted(planned, g)) {
            val why = when {
                planned.packageName != g.packageName -> "package_drift"
                planned.windowId != g.windowId -> "window_drift"
                else -> "tree_drift"
            }
            throw StaleScreenGenerationError(planned, g, why)
        }
        if (needsConfirmation(action, snap)) {
            if (receipt == null) throw ConfirmationRequiredError("missing_receipt")
            if (StagedConfirmationClient.drifted(receipt.plannedGeneration, g)) throw ConfirmationRequiredError("receipt_generation_mismatch")
            if (stop.isHalted()) throw EmergencyStopAbortedError()
            if (!confirmations.consume(receipt)) throw ConfirmationRequiredError("receipt_replayed")
        }
    }

    companion object {
        private val SIDE_EFFECT = Regex(
            "\\b(send|delete|call|pay|submit|install|remove|purchase|transfer|uninstall|erase|reset)",
            RegexOption.IGNORE_CASE,
        )

        fun needsConfirmation(a: GuardedAction, snap: CuaSnapshot?): Boolean {
            if (a.kind == GuardedKind.SET_TEXT) return true
            if (a.kind != GuardedKind.TAP && a.kind != GuardedKind.LONG_PRESS) return false
            val node = snap?.nodes?.firstOrNull { it.nodeId == a.nodeId }
            val label = "${a.label} ${node?.text.orEmpty()} ${node?.contentDescription.orEmpty()}"
            return SIDE_EFFECT.containsMatchIn(label)
        }
    }
}
