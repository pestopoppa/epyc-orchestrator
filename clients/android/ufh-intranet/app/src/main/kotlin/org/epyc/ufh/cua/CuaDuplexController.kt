package org.epyc.ufh.cua

data class DuplexStartResult(val started: Boolean, val reason: String = "ok")
data class DuplexTickResult(val dispatched: Int, val events: List<CuaEvent>, val delta: AxTreeDelta?, val reason: String = "ok")

/** Phase 3: strictly opt-in continuous duplex loop. Default OFF; LAN/Tailscale endpoints only. */
class CuaDuplexController(
    private val executor: GuardedActionExecutor,
    private val stop: EmergencyStopController,
    private val confirmationClient: StagedConfirmationClient,
    private val dispatcher: ActionDispatcher,
    private val encoder: AxTreeDeltaEncoder = AxTreeDeltaEncoder(),
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    idleTimeoutMs: Long = DEFAULT_IDLE_MS,
    maxSteps: Int = DEFAULT_STEPS,
    stuckThreshold: Int = 3,
    private val onEvent: (CuaEvent) -> Unit = {},
) {
    @Volatile var optInEnabled: Boolean = false
    val idleTimeoutMs: Long = idleTimeoutMs.coerceIn(1, MAX_IDLE_MS)
    val maxSteps: Int = maxSteps.coerceIn(1, MAX_STEPS)
    val monitor = ReactiveAxGuardMonitor(clockMs, stuckThreshold, this.maxSteps, this.idleTimeoutMs, MAX_IDLE_MS)

    val cancelledReqIds = HashSet<String>()
    val queuedActions = ArrayDeque<GuardedAction>()
    val queuedUtterances = ArrayDeque<String>()
    @Volatile var activeReqId: String? = null
    @Volatile var activeTouchInFlight: Boolean = false
    @Volatile var steeringDirective: String? = null
    @Volatile var mode: String = "barge_in"
    @Volatile private var active = false
    private var stepCount = 0
    private var reqCounter = 0
    private var evSeq = 1_000L

    fun isActive() = active

    @Synchronized fun start(endpointUrl: String, mode: String = "barge_in"): DuplexStartResult {
        if (!optInEnabled) return DuplexStartResult(false, "opt_in_required")
        if (!isLanOrTailscaleHost(endpointUrl)) return DuplexStartResult(false, "endpoint_not_lan")
        if (mode !in MODES) return DuplexStartResult(false, "bad_mode")
        this.mode = mode; stepCount = 0; cancelledReqIds.clear(); queuedActions.clear(); queuedUtterances.clear()
        encoder.reset(); monitor.reset()
        activeReqId = "req-${++reqCounter}"; active = true
        return DuplexStartResult(true)
    }

    @Synchronized fun stopSession() { active = false; flush(); activeReqId = null }

    @Synchronized private fun flush() { queuedActions.clear(); activeTouchInFlight = false; dispatcher.releaseActiveTouch() }

    private fun emit(type: String, detail: String, reqId: String?): CuaEvent =
        CuaEvent(type, ++evSeq, clockMs(), detail, reqId).also(onEvent)

    @Synchronized fun onSpokenInterruption(transcript: String, mode: String = "barge_in", reqId: String? = activeReqId): CuaEvent? {
        if (!active || !optInEnabled) return null
        return when (mode) {
            "live_steering" -> {
                reqId?.let { cancelledReqIds.add(it) }
                flush(); confirmationClient.invalidateAll()
                steeringDirective = transcript
                activeReqId = "req-${++reqCounter}"
                emit("live_steering_applied", transcript, activeReqId)
            }
            "turn_queue" -> { queuedUtterances.addLast(transcript); emit("turn_queued", transcript, reqId) }
            "barge_in" -> {
                reqId?.let { cancelledReqIds.add(it) }
                flush(); confirmationClient.invalidateAll()
                emit("barge_in_cancelled", transcript, reqId)
            }
            else -> null
        }
    }

    /** Submit a late-arriving plan; silently dropped when its req_id is sticky-cancelled. */
    fun onSnapshotUpdate(snapshot: CuaSnapshot, plannedBatch: List<GuardedAction>, reqId: String? = activeReqId): DuplexTickResult {
        val delta: AxTreeDelta
        val events: List<CuaEvent>
        synchronized(this) {
            if (!optInEnabled || !active) return DuplexTickResult(0, emptyList(), null, "opt_in_required")
            if (reqId != null && reqId in cancelledReqIds) return DuplexTickResult(0, emptyList(), null, "req_cancelled")
            delta = encoder.encode(snapshot)
            if (delta.blocked) return DuplexTickResult(0, emptyList(), delta, "blocked_surface")
            events = monitor.tick(snapshot, stepCount, reqId).onEach(onEvent)
            if (events.isNotEmpty()) {
                if (events.any { it.eventType.endsWith("_hit") }) active = false
                return DuplexTickResult(0, events, delta, events.first().eventType)
            }
            if (stop.isHalted()) return DuplexTickResult(0, events, delta, "emergency_stop")
            queuedActions.addAll(plannedBatch)
        }
        var n = 0
        while (true) {
            val a: GuardedAction
            synchronized(this) {
                if (reqId != null && reqId in cancelledReqIds) { queuedActions.clear(); return DuplexTickResult(n, events, delta, "req_cancelled") }
                if (!active || stepCount >= maxSteps) { queuedActions.clear(); return DuplexTickResult(n, events, delta, "ceiling") }
                a = queuedActions.removeFirstOrNull() ?: return DuplexTickResult(n, events, delta)
                activeTouchInFlight = true
            }
            try {
                n += executor.execute(a, snapshot.generation)
                synchronized(this) { stepCount++; monitor.markActivity() }
            } catch (e: CuaExecError) {
                synchronized(this) { queuedActions.clear() }
                return DuplexTickResult(n, events, delta, e.message ?: "exec_error")
            } finally {
                activeTouchInFlight = false
            }
        }
    }

    companion object {
        const val DEFAULT_IDLE_MS = 120_000L
        const val MAX_IDLE_MS = 600_000L
        const val DEFAULT_STEPS = 25
        const val MAX_STEPS = 100
        val MODES = setOf("barge_in", "live_steering", "turn_queue")
        /** Set by the voice UI when the user opts in; consulted by VAD speech-start hook. */
        @Volatile var current: CuaDuplexController? = null

        fun isLanOrTailscaleHost(url: String): Boolean {
            val rest = url.substringAfter("://", url)
            val auth = rest.substringBefore('/').substringBefore('?').substringAfter('@')
            val host = (if (auth.startsWith("[")) auth.substringAfter('[').substringBefore(']')
                        else auth.substringBefore(':')).lowercase().trimEnd('.')
            if (host.isEmpty()) return false
            if (host == "localhost" || host == "::1" || host == "127.0.0.1") return true
            if (host.endsWith(".ts.net") || host.endsWith(".local")) return true
            val p = host.split('.')
            if (p.size != 4) return false
            val o = p.map { it.toIntOrNull() ?: return false }
            if (o.any { it !in 0..255 }) return false
            return o[0] == 127 || o[0] == 10 || (o[0] == 192 && o[1] == 168) ||
                (o[0] == 172 && o[1] in 16..31) || (o[0] == 100 && o[1] in 64..127)
        }
    }
}
