package org.epyc.ufh.repo

import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.epyc.ufh.audio.PushToTalkRecorder
import org.epyc.ufh.audio.StreamingAudioPlayer
import org.epyc.ufh.transport.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.epyc.ufh.transport.ChatTurn
import org.epyc.ufh.transport.SseChatClient
import org.epyc.ufh.transport.SseEvents

data class ChatState(
    val text: String = "",
    val role: String = "unknown",
    val streaming: Boolean = false,
    val error: String? = null,
    val sessionId: String = java.util.UUID.randomUUID().toString(),
    val turnId: String = "t0",
    val recording: Boolean = false,
)

/** Offline-safe holder: bounded exponential backoff (1s,2s,4s,8s cap); never throws to UI. */
class ChatRepository(
    private val client: SseChatClient,
    private val voice: VoiceStreamClient,
    private val uploader: AttachmentUploader,
    private val recorder: PushToTalkRecorder,
    private val player: StreamingAudioPlayer,
    private val cfg: () -> EndpointConfig,
    private val token: () -> String?,
    private val http: OkHttpClient = OkHttpClient(),
) {
    @Volatile private var pendingImage: String? = null
    @Volatile private var language: String = Lang.EN
    private val _state = MutableStateFlow(ChatState())
    val state: StateFlow<ChatState> = _state

    suspend fun send(turnIn: ChatTurn) {
        val turn0 = turnIn
        language = turn0.language
        val sid = _state.value.sessionId
        voice.sessionId = sid
        _state.value = ChatState(streaming = true, sessionId = sid, turnId = "t" + System.nanoTime())
        val turn = turn0.copy(sessionId = sid, cancelToken = voice.cancelToken, imageBase64 = turn0.imageBase64 ?: pendingImage)
        pendingImage = null
        var attempt = 0
        while (true) {
            try {
                client.stream(turn) { e ->
                    when (e.type) {
                        SseEvents.TOKEN -> _state.value = _state.value.copy(text = _state.value.text + e.content)
                        SseEvents.TURN_START -> _state.value = _state.value.copy(role = e.role)
                        SseEvents.ERROR -> _state.value = _state.value.copy(error = e.content)
                    }
                }
                _state.value = _state.value.copy(streaming = false); return
            } catch (t: Throwable) {
                if (attempt >= MAX_RETRIES) {
                    _state.value = _state.value.copy(streaming = false,
                        error = "Server unreachable (${t.message ?: "offline"}). Check LAN/Tailscale and host settings.")
                    return
                }
                delay(backoffMs(attempt++))
            }
        }
    }

    /** Barge-in: stop AudioTrack immediately, cancel SSE, notify server /v1/ufh/cancel. Call on IO. */
    fun cancel() {
        client.cancel()
        voice.bargeIn { player.stopAndFlush() }
        _state.value = _state.value.copy(streaming = false, recording = false)
    }

    /** Attach callback: images ride /chat as image_base64, PDFs go to documents upload. */
    fun attach(name: String, mime: String, bytes: ByteArray) {
        try {
            AttachmentRules.validate(mime, bytes.size.toLong())
            if (mime.startsWith("image/")) pendingImage = android.util.Base64.encodeToString(bytes, android.util.Base64.NO_WRAP)
            else uploader.upload(name, mime, bytes)
        } catch (t: Throwable) { _state.value = _state.value.copy(error = "Attach failed: ${t.message}") }
    }

    fun pttPress() { recorder.start(); _state.value = _state.value.copy(recording = true) }

    /** Release: recorder -> VoiceStreamClient STT -> chat turn is the caller's send(); returns transcript. */
    fun pttRelease(): String {
        _state.value = _state.value.copy(recording = false)
        return try { voice.transcribe(recorder.stop()) }
        catch (t: Throwable) { _state.value = _state.value.copy(error = "STT failed: ${t.message}"); "" }
    }

    /** Speak the answer via TTS PCM stream into the AudioTrack. */
    fun speakAnswer() {
        val t = _state.value.text; if (t.isBlank()) return
        runCatching { voice.speak(t, language) { b, n -> player.write(b, n) } }
    }

    /** accept / reject / revise -> POST /v1/ufh/feedback. Call on IO. */
    fun feedback(signal: String, revisedText: String? = null) {
        val s = _state.value
        runCatching {
            val req = Request.Builder().url(cfg().apiBase + Paths.UFH_FEEDBACK)
                .apply { token()?.let { header("Authorization", "Bearer $it") } }
                .post(FeedbackPayload(s.sessionId, s.turnId, signal, revisedText).toJson()
                    .toRequestBody("application/json".toMediaType())).build()
            http.newCall(req).execute().use { if (!it.isSuccessful) throw java.io.IOException("HTTP ${it.code}") }
        }.onFailure { _state.value = _state.value.copy(error = "Feedback failed: ${it.message}") }
    }

    companion object {
        const val MAX_RETRIES = 4
        const val BACKOFF_CAP_MS = 8000L
        fun backoffMs(attempt: Int): Long = minOf(1000L shl attempt, BACKOFF_CAP_MS)
    }
}
