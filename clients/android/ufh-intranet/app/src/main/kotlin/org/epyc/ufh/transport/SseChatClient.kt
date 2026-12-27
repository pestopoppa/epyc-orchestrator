package org.epyc.ufh.transport

import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okio.BufferedSource
import org.json.JSONObject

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
            if (!resp.isSuccessful) throw IOException("HTTP ${resp.code}")
            val src = resp.body!!.source()
            while (!src.exhausted()) {
                val line = src.readUtf8Line() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.removePrefix("data:").trim()
                if (data == "[DONE]") { onEvent(StreamEvent(SseEvents.DONE)); break }
                val j = runCatching { JSONObject(data) }.getOrNull() ?: continue
                onEvent(parseStreamEvent(j))
            }
        }
    }

    /** A handoff is terminal for the foreground call. The job reports on the session stream. */
    suspend fun converseStream(turn: ChatTurn, onEvent: (VoiceConverseEvent) -> Unit) {
        require(!turn.sessionId.isNullOrBlank() && !turn.cancelToken.isNullOrBlank())
        val request = request(cfg().apiBase + Paths.UFH_VOICE_CONVERSE)
            .header("Accept", "text/event-stream")
            .post(turn.copy(verbosity = null, imageBase64 = null).toJson()
                .toRequestBody("application/json".toMediaType()))
            .build()
        val context = currentCoroutineContext()
        val fallback = http.newCall(request).consume { response ->
            if (response.code == 404) return@consume true
            if (!response.isSuccessful) throw IOException("HTTP ${response.code}")
            response.body!!.source().readSse { data ->
                context.ensureActive()
                if (data == "[DONE]") {
                    onEvent(VoiceConverseEvent(StreamEvent(SseEvents.DONE)))
                    return@readSse false
                }
                val json = parseJson(data) ?: return@readSse true
                val stream = parseStreamEvent(json)
                val jobId = json.optString("job_id").takeIf { it.isNotBlank() }
                val isHandoff = stream.type == SseEvents.ESCALATION_STARTED
                if (isHandoff && (jobId == null || json.optString("session_id") != turn.sessionId)) {
                    throw IOException("Invalid voice escalation handoff")
                }
                onEvent(VoiceConverseEvent(stream, jobId, json.optString("target_role").takeIf { it.isNotBlank() }))
                !isHandoff && stream.type != SseEvents.ERROR
            }
            false
        }
        if (fallback) stream(turn) { onEvent(VoiceConverseEvent(it)) }
    }

    /** Invoke callbacks on the caller's dispatcher and keep the socket bound to this scope. */
    suspend fun observeVoiceEvents(sessionId: String, onEvent: (BackgroundVoiceEvent) -> Unit): Unit =
        coroutineScope {
            val events = Channel<BackgroundVoiceEvent>(Channel.UNLIMITED)
            launch {
                var backoffMs = 1000L
                val context = currentCoroutineContext()
                try {
                    while (true) {
                        context.ensureActive()
                        val connectedAt = System.nanoTime()
                        try {
                            val base = (cfg().apiBase + Paths.UFH_VOICE_EVENTS).toHttpUrlOrNull()
                                ?: throw IOException("Invalid voice events URL")
                            val url = base.newBuilder().addPathSegment(sessionId).build()
                            val request = request(url.toString()).header("Accept", "text/event-stream").build()
                            http.newCall(request).consume { response ->
                                if (!response.isSuccessful) throw IOException("HTTP ${response.code}")
                                val source = response.body?.source() ?: throw IOException("Empty body")
                                source.readSse { data ->
                                    context.ensureActive()
                                    if (data == "[DONE]") return@readSse false
                                    parseJson(data)?.let { parseBackgroundEvent(it, sessionId) }?.let {
                                        events.trySend(it)
                                    }
                                    true
                                }
                            }
                        } catch (e: kotlinx.coroutines.CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            context.ensureActive()
                        }
                        if (System.nanoTime() - connectedAt >= TimeUnit.SECONDS.toNanos(8)) backoffMs = 1000L
                        delay(backoffMs)
                        backoffMs = (backoffMs * 2).coerceAtMost(8000L)
                    }
                } finally {
                    events.close()
                }
            }
            for (event in events) onEvent(event)
        }

    suspend fun cancelVoiceJob(jobId: String) {
        val url = (cfg().apiBase + Paths.UFH_VOICE_JOBS).toHttpUrl()
            .newBuilder().addPathSegment(jobId).addPathSegment("cancel").build()
        val request = request(url.toString()).post(ByteArray(0).toRequestBody()).build()
        val call = http.newCall(request)
        call.timeout().timeout(10, TimeUnit.SECONDS)
        call.consume { if (!it.isSuccessful) throw IOException("HTTP ${it.code}") }
    }

    private fun request(url: String) = Request.Builder().url(url)
        .apply { token()?.let { header("Authorization", "Bearer $it") } }

    private fun parseBackgroundEvent(json: JSONObject, sessionId: String): BackgroundVoiceEvent? {
        val type = json.optString("type")
        if (type != SseEvents.BACKGROUND_READY && type != SseEvents.BACKGROUND_FAILED &&
            type != SseEvents.BACKGROUND_CANCELLED
        ) return null
        if (json.has("session_id") && json.optString("session_id") != sessionId) return null
        val jobId = json.optString("job_id").takeIf { it.isNotBlank() } ?: return null
        return BackgroundVoiceEvent(
            type, jobId, parseRole(json.optString("role")), json.optString("spoken_summary"),
            json.optString("full_answer"), json.optString("error"),
        )
    }

    private fun parseJson(data: String): JSONObject? = runCatching { JSONObject(data) }.getOrNull()

    private fun parseStreamEvent(j: JSONObject): StreamEvent {
        val type = j.optString("type")
        val content = when (type) {
            SseEvents.TOKEN -> j.optString("content")
            SseEvents.FINAL -> j.optString("answer")
            else -> j.optString("content").ifBlank { j.optString("message") }
        }
        return StreamEvent(
            type,
            content,
            parseRole(j.optString("role")),
            j.optLong("elapsed_ms", -1).takeIf { it >= 0 },
        )
    }

    private fun BufferedSource.readSse(onData: (String) -> Boolean) {
        val data = mutableListOf<String>()
        while (true) {
            val line = readUtf8Line()
            if (line.isNullOrEmpty() && data.isNotEmpty()) {
                if (!onData(data.joinToString("\n"))) return
                data.clear()
            }
            if (line == null) return
            if (line.startsWith("data:")) data += line.removePrefix("data:").removePrefix(" ")
        }
    }
}
