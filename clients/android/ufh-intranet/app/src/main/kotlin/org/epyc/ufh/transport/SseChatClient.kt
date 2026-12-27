package org.epyc.ufh.transport

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit

data class StreamEvent(
    val type: String,
    val content: String = "",
    val role: String = "unknown",
    val elapsedMs: Long? = null,
)

/** Role/escalation badge: unknown or blank => "unknown". */
fun parseRole(raw: String?): String = raw?.trim()?.takeIf { it.isNotEmpty() } ?: "unknown"

class SseChatClient(
    private val cfg: () -> EndpointConfig,
    private val token: () -> String?,
    private val http: OkHttpClient = OkHttpClient.Builder().followRedirects(false).readTimeout(0, TimeUnit.SECONDS).build(),
) {
    /** Delivers events on the HTTP worker until done, error, or coroutine cancellation. */
    suspend fun stream(turn: ChatTurn, onEvent: (StreamEvent) -> Unit) {
        val req = Request.Builder().url(cfg().apiBase + Paths.CHAT_STREAM)
            .header("Accept", "text/event-stream")
            .header("X-Routing-Effort", turn.routingEffort)
            .header("X-Terseness-Scale", turn.terseness.toString())
            .header("Accept-Language", turn.language)
            .apply { token()?.let { header("Authorization", "Bearer $it") } }
            .post(turn.toJson().toRequestBody("application/json".toMediaType())).build()
        http.newCall(req).consume { resp ->
            if (!resp.isSuccessful) throw java.io.IOException("HTTP ${resp.code}")
            val src = resp.body!!.source()
            while (!src.exhausted()) {
                val line = src.readUtf8Line() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.removePrefix("data:").trim()
                if (data == "[DONE]") { onEvent(StreamEvent(SseEvents.DONE)); break }
                val j = runCatching { JSONObject(data) }.getOrNull() ?: continue
                val type = j.optString("type")
                val content = when (type) {
                    SseEvents.TOKEN -> j.optString("content")
                    SseEvents.FINAL -> j.optString("answer")
                    else -> j.optString("content").ifBlank { j.optString("message") }
                }
                onEvent(StreamEvent(
                    type,
                    content,
                    parseRole(j.optString("role")),
                    j.optLong("elapsed_ms", -1).takeIf { it >= 0 },
                ))
            }
        }
    }
}
