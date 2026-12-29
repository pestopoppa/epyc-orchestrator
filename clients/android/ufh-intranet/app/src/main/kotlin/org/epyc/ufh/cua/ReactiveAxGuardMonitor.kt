package org.epyc.ufh.cua

import org.json.JSONObject

data class CuaEvent(
    val eventType: String, val seq: Long, val timestampMs: Long,
    val detail: String = "", val reqId: String? = null,
) {
    fun toJson(): JSONObject = JSONObject().put("event_type", eventType).put("seq", seq)
        .put("timestamp_ms", timestampMs).put("detail", detail).put("req_id", reqId ?: JSONObject.NULL)
}

/** O(nodes) per-tick guard; no I/O, no allocation beyond the event list. */
class ReactiveAxGuardMonitor(
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    val stuckThreshold: Int = 3,
    val maxSteps: Int = 25,
    val idleTimeoutMs: Long = 120_000,
    val wallTimeoutMs: Long = 600_000,
) {
    private var seq = 0L
    private var startMs = clockMs()
    private var lastActivityMs = startMs
    private var lastSha: String? = null
    private var unchangedCount = 0
    private var dialogPresent = false

    @Synchronized fun reset() {
        seq = 0; startMs = clockMs(); lastActivityMs = startMs; lastSha = null; unchangedCount = 0; dialogPresent = false
    }

    @Synchronized fun markActivity() { lastActivityMs = clockMs() }

    @Synchronized fun tick(snapshot: CuaSnapshot, stepCount: Int, reqId: String? = null): List<CuaEvent> {
        val now = clockMs()
        val out = ArrayList<CuaEvent>(2)
        fun ev(t: String, d: String) = out.add(CuaEvent(t, ++seq, now, d, reqId))
        val sha = snapshot.generation.treeSha256
        if (sha == lastSha) unchangedCount++ else { unchangedCount = 0; lastActivityMs = now }
        lastSha = sha
        val dialog = snapshot.nodes.firstOrNull { isDialog(it) }
        if (dialog != null && !dialogPresent) ev("dialog_appeared", dialog.className.ifBlank { dialog.resourceId })
        dialogPresent = dialog != null
        if (unchangedCount >= stuckThreshold) ev("screen_unchanged", "n=$unchangedCount")
        if (stepCount >= maxSteps) ev("step_ceiling_hit", "steps=$stepCount")
        if (now - lastActivityMs >= idleTimeoutMs) ev("idle_timeout_hit", "idle_ms=${now - lastActivityMs}")
        if (now - startMs >= wallTimeoutMs) ev("wall_timeout_hit", "wall_ms=${now - startMs}")
        return out
    }

    private fun isDialog(n: CuaNode): Boolean {
        val c = n.className.lowercase(); val r = n.resourceId.lowercase()
        return "dialog" in c || "alert" in c || "dialog" in r || "alertTitle".lowercase() in r || "permission_" in r
    }
}
