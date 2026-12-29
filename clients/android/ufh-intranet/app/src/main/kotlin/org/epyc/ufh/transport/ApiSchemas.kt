package org.epyc.ufh.transport

import org.json.JSONArray
import org.json.JSONObject

object Effort { val ALL = listOf("ultra_fast", "fast", "balanced", "quality") }
object Lang { const val EN = "en"; const val IT = "it" }

object Paths {
    const val CHAT_STREAM = "/chat/stream"
    const val DOCUMENT_UPLOAD = "/v1/documents/process/upload"
    const val VOICE_TURN = "/v1/voice/turn"
    const val UFH_VOICE_CONVERSE = "/v1/ufh/voice/converse"
    const val UFH_VOICE_EVENTS = "/v1/ufh/voice/events"
    const val UFH_VOICE_JOBS = "/v1/ufh/voice/jobs"
    const val UFH_FEEDBACK = "/v1/ufh/feedback"
    const val UFH_CANCEL = "/v1/ufh/cancel"
    const val CUA_ANDROID_PLAN = "/v1/cua/android/plan"
    const val CUA_ANDROID_CONFIRM = "/v1/cua/android/confirm"
    const val CUA_ANDROID_SCREENSHOT_FALLBACK = "/v1/cua/android/screenshot-fallback"
    const val CUA_ANDROID_DUPLEX_SESSION = "/v1/cua/android/duplex/session"
    const val CUA_ANDROID_DUPLEX_DELTA = "/v1/cua/android/duplex/delta"
    const val CUA_ANDROID_DUPLEX_INTERRUPT = "/v1/cua/android/duplex/interrupt"
    const val CUA_ANDROID_DUPLEX_EVENTS = "/v1/cua/android/duplex/events"
    const val CUA_ANDROID_DUPLEX_CLOSE = "/v1/cua/android/duplex/close"
    const val UFH_APK_LATEST = "/v1/ufh/apk/latest"
    const val UFH_APK_DOWNLOAD = "/v1/ufh/apk/download"
    const val STT_TRANSCRIPTIONS = "/v1/audio/transcriptions"
    const val TTS_SPEECH = "/v1/audio/speech"
}

object SttModels {
    const val OPTION_A = "nemotron_3_5_q8:1120"
}

/** SSE event types from chat and UFH voice streams (type field) and /v1/voice/turn (event: name). */
object SseEvents {
    const val TURN_START = "turn_start"; const val TOKEN = "token"; const val TURN_END = "turn_end"
    const val PREAMBLE = "preamble"
    const val ESCALATION_STARTED = "escalation_started"
    const val BACKGROUND_READY = "background_ready"
    const val BACKGROUND_FAILED = "background_failed"
    const val BACKGROUND_CANCELLED = "background_cancelled"
    const val FINAL = "final"
    const val ERROR = "error"; const val DONE = "done"
    const val VOICE_ANSWER_DELTA = "answer.delta"; const val VOICE_DONE = "done"
}

data class VoiceConverseEvent(
    val stream: StreamEvent,
    val jobId: String? = null,
    val targetRole: String? = null,
)

data class BackgroundVoiceEvent(
    val type: String,
    val jobId: String,
    val role: String,
    val spokenSummary: String = "",
    val fullAnswer: String = "",
    val error: String = "",
)

/** Multipart field names. Images ride /chat as image_base64; files use documents upload. */
object MultipartFields {
    const val FILE = "file"
    const val OUTPUT_FORMAT = "output_format"
    const val MAX_PAGES = "max_pages"
    const val EXTRACT_FIGURES = "extract_figures"
    const val DESCRIBE_FIGURES = "describe_figures"
    const val IMAGE_BASE64 = "image_base64"
}

object Feedback {
    const val ACCEPT = "accept"; const val REJECT = "reject"; const val REVISE = "revise"
    const val REGENERATE = "regenerate"; const val EFFORT_CHANGE = "effort_change"
    val ALL = listOf(ACCEPT, REJECT, REVISE, REGENERATE, EFFORT_CHANGE)
}

data class ChatTurn(
    val prompt: String,
    val routingEffort: String = "balanced",
    val terseness: Double = 0.0,
    val verbosity: String? = null,
    val language: String = Lang.EN,
    val sessionId: String? = null,
    val cancelToken: String? = null,
    val imageBase64: String? = null,
) {
    init {
        require(routingEffort in Effort.ALL) { "bad effort" }
        require(terseness in 0.0..2.0) { "terseness out of range" }
        require(language == Lang.EN || language == Lang.IT) { "bad language" }
    }

    fun toJson(): String = JSONObject().apply {
        put("prompt", prompt) // raw text: never pre-normalized on-device (G4.6)
        put("real_mode", true)
        put("mock_mode", false)
        put("routing_effort", routingEffort)
        put("x_terseness_scale", terseness)
        verbosity?.let { put("x_verbosity", it) }
        put("language", language)
        sessionId?.let { put("session_id", it) }
        cancelToken?.let { put("cancel_token", it) }
        imageBase64?.let { put(MultipartFields.IMAGE_BASE64, it) }
    }.toString()
}

data class VoiceTurn(
    val userRequest: String,
    val language: String = Lang.EN,
    val sessionId: String? = null,
    val cancelToken: String? = null,
) {
    fun toJson(): String = JSONObject().apply {
        put("user_request", userRequest)
        put("response_goal", "spoken")
        put("language", language)
        sessionId?.let { put("session_id", it) }
        cancelToken?.let { put("cancel_token", it) }
        put("must_preserve", JSONArray())
    }.toString()
}

/** POST /v1/ufh/feedback (Pillar 5). actor is always "human" from the device. */
data class FeedbackPayload(
    val sessionId: String, val turnId: String, val signal: String, val revisedText: String? = null,
) {
    init { require(signal in Feedback.ALL) { "bad signal" } }
    fun toJson(): String = JSONObject().put("session_id", sessionId).put("turn_id", turnId)
        .put("signal", signal).put("actor", "human")
        .apply { revisedText?.let { put("revised_text", it) } }.toString()
}

/** POST /v1/ufh/cancel (server-side barge-in). */
data class CancelPayload(val cancelToken: String, val sessionId: String? = null) {
    fun toJson(): String = JSONObject().put("cancel_token", cancelToken)
        .apply { sessionId?.let { put("session_id", it) } }.toString()
}

/** POST /v1/cua/android/plan (Phase 1: dry-run only; snapshot already passed SensitiveSurfaceFilter). */
data class AndroidCuaPlanRequest(
    val intent: String,
    val snapshot: org.epyc.ufh.cua.CuaSnapshot,
    val sessionId: String? = null,
    val dryRun: Boolean = true,
    val allowlistedPackages: List<String> = emptyList(),
    val executionMode: String = "dry_run",
) {
    fun toJson(): String = JSONObject().put("intent", intent).put("snapshot", snapshot.toJson())
        .put("dry_run", dryRun).put("allowlisted_packages", org.json.JSONArray(allowlistedPackages))
        .put("execution_mode", executionMode).apply { sessionId?.let { put("session_id", it) } }.toString()
}

data class AndroidCuaPlanResponse(
    val action: String, val targetNodeId: String?, val bounds: List<Int>?, val label: String,
    val confidence: Double, val refused: Boolean = false, val reason: String = "",
    val status: String = "", val rilToken: String? = null, val fastPath: Boolean = false,
    val allowlistChecked: Boolean = false, val requiresConfirmation: Boolean = false,
    val confirmationProposalId: String? = null, val confirmationNonce: String? = null,
    val confirmationSignature: String? = null, val confirmationExpiresAt: Long = 0L,
    val confirmationSummary: String = "",
) {
    companion object {
        fun parse(json: String): AndroidCuaPlanResponse {
            val j = JSONObject(json)
            val tbObj = j.optJSONObject("target_bounds")
            val bArr = j.optJSONArray("bounds") ?: tbObj?.optJSONArray("bbox")
            val b = bArr?.let { a -> List(a.length()) { a.getInt(it) } }
                ?: tbObj?.let { listOf(it.optInt("left"), it.optInt("top"), it.optInt("right"), it.optInt("bottom")) }
            val actionObj = j.optJSONObject("action")
            val actionStr = actionObj?.optString("kind") ?: j.optString("action")
            val statusStr = j.optString("status")
            val nodeId = j.optString("matched_node_id").ifEmpty { j.optString("target_node_id") }.ifEmpty { null }
            val refusedFlag = j.optBoolean("refused", false) || statusStr == "blocked"
            val reasonStr = j.optString("blocked_reason").ifEmpty { j.optString("reason") }
            val ril = j.optString("ril_token").ifEmpty { null }
            return AndroidCuaPlanResponse(
                action = actionStr, targetNodeId = nodeId,
                bounds = b, label = j.optString("label").ifEmpty { ril ?: actionStr },
                confidence = j.optDouble("confidence", if (statusStr == "planned") 1.0 else 0.0),
                refused = refusedFlag, reason = reasonStr,
                status = statusStr, rilToken = ril, fastPath = j.optBoolean("fast_path", false),
                allowlistChecked = j.optBoolean("allowlist_checked", false),
                requiresConfirmation = j.optBoolean("requires_confirmation", false),
                confirmationProposalId = j.optString("confirmation_proposal_id").ifEmpty { null },
                confirmationNonce = j.optString("confirmation_nonce").ifEmpty { null },
                confirmationSignature = j.optString("confirmation_signature").ifEmpty { null },
                confirmationExpiresAt = j.optDouble("confirmation_expires_at", 0.0).toLong(),
                confirmationSummary = j.optString("confirmation_summary"),
            )
        }
    }
}

/** POST /v1/cua/android/confirm (single-use HMAC proposal approval; approvalChannel = "button" | "voice"). */
data class AndroidCuaConfirmRequest(
    val proposalId: String,
    val nonce: String,
    val signature: String,
    val approvalChannel: String,
    val approved: Boolean = true,
    val currentGeneration: org.epyc.ufh.cua.ScreenGeneration? = null,
    val emergencyStopped: Boolean = false,
) {
    init { require(approvalChannel == "button" || approvalChannel == "voice") }
    fun toJson(): String = JSONObject().put("proposal_id", proposalId).put("nonce", nonce)
        .put("signature", signature).put("approval_channel", approvalChannel)
        .put("approved", approved).put("emergency_stopped", emergencyStopped)
        .apply { currentGeneration?.let { put("current_generation", it.toJson()) } }.toString()
}

data class AndroidCuaConfirmResponse(val approved: Boolean, val reason: String = "") {
    companion object {
        fun parse(json: String): AndroidCuaConfirmResponse = JSONObject(json).let {
            AndroidCuaConfirmResponse(it.optBoolean("approved", false), it.optString("reason"))
        }
    }
}

/** POST /v1/cua/android/screenshot-fallback (opt-in, Android 11+, only for zero-AX-label safe screens). */
data class AndroidCuaScreenshotFallbackRequest(val snapshot: org.epyc.ufh.cua.CuaSnapshot, val width: Int, val height: Int, val optIn: Boolean) {
    fun toJson(): String = JSONObject().put("snapshot", snapshot.toJson())
        .put("screen_generation", snapshot.generation.toJson())
        .put("width", width).put("height", height).put("opt_in_enabled", optIn).toString()
}

data class AndroidCuaScreenshotFallbackResponse(val accepted: Boolean, val reason: String = "") {
    companion object {
        fun parse(json: String): AndroidCuaScreenshotFallbackResponse = JSONObject(json).let {
            AndroidCuaScreenshotFallbackResponse(it.optBoolean("accepted", false), it.optString("reason"))
        }
    }
}

/** Phase 3 duplex (opt-in; default OFF). */
data class AndroidCuaDuplexSessionRequest(
    val optInEnabled: Boolean = false, val mode: String = "barge_in",
    val maxSteps: Int = 25, val idleTimeoutS: Int = 120,
) {
    fun toJson(): String = JSONObject().put("opt_in_enabled", optInEnabled).put("mode", mode)
        .put("max_steps", maxSteps).put("idle_timeout_s", idleTimeoutS).toString()
}

data class AndroidCuaDuplexDeltaRequest(val sessionId: String, val reqId: String, val delta: org.epyc.ufh.cua.AxTreeDelta) {
    fun toJson(): String = JSONObject().put("session_id", sessionId).put("req_id", reqId)
        .put("prev_tree_sha256", delta.prevTreeSha256 ?: JSONObject.NULL)
        .put("snapshot", delta.snapshot?.toJson() ?: JSONObject.NULL)
        .put("added_node_ids", JSONArray(delta.addedNodeIds)).put("removed_node_ids", JSONArray(delta.removedNodeIds))
        .put("changed_node_ids", JSONArray(delta.changedNodeIds)).toString()
}

data class AndroidCuaDuplexInterruptRequest(val sessionId: String, val reqId: String?, val transcript: String, val mode: String = "barge_in") {
    fun toJson(): String = JSONObject().put("session_id", sessionId).put("req_id", reqId ?: JSONObject.NULL)
        .put("transcript", transcript).put("mode", mode).toString()
}

typealias CuaEvent = org.epyc.ufh.cua.CuaEvent
