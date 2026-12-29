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
) {
    init { require(dryRun) { "Phase 1 is dry-run only" } }
    fun toJson(): String = JSONObject().put("intent", intent).put("snapshot", snapshot.toJson())
        .put("dry_run", dryRun).apply { sessionId?.let { put("session_id", it) } }.toString()
}

data class AndroidCuaPlanResponse(
    val action: String, val targetNodeId: String?, val bounds: List<Int>?, val label: String,
    val confidence: Double, val refused: Boolean = false, val reason: String = "",
    val status: String = "", val rilToken: String? = null, val fastPath: Boolean = false,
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
            )
        }
    }
}
