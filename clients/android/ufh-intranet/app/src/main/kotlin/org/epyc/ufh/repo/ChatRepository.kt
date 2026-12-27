package org.epyc.ufh.repo

import kotlinx.coroutines.CancellationException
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
import java.io.IOException
import java.net.ConnectException
import java.net.UnknownHostException
import java.util.concurrent.TimeUnit

data class ChatState(
    val text: String = "",
    val role: String = "unknown",
    val streaming: Boolean = false,
    val error: String? = null,
    val sessionId: String = java.util.UUID.randomUUID().toString(),
    val turnId: String = "t0",
    val recording: Boolean = false,
    val status: String? = null,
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
        if (turnIn.prompt.isBlank()) return
        val previous = _state.value
        if (previous.streaming || previous.recording) return
        val sid = previous.sessionId
        val sending = ChatState(streaming = true, sessionId = sid,
            turnId = "t" + System.nanoTime(), status = "Sending...")
        if (!_state.compareAndSet(previous, sending)) return
        language = turnIn.language
        voice.sessionId = sid
        val turn = turnIn.copy(sessionId = sid, cancelToken = voice.cancelToken,
            imageBase64 = turnIn.imageBase64 ?: pendingImage)
        pendingImage = null
        var attempt = 0
        fun isSending() = _state.value.let { it.streaming && it.turnId == sending.turnId }
        try {
            while (isSending()) {
                try {
                    client.stream(turn) { event ->
                        if (isSending()) {
                            when (event.type) {
                                SseEvents.TOKEN -> _state.value = _state.value.copy(text = _state.value.text + event.content)
                                SseEvents.TURN_START -> _state.value = _state.value.copy(role = event.role)
                                SseEvents.ERROR -> _state.value = _state.value.copy(error = event.content)
                            }
                        }
                    }
                    return
                } catch (t: Throwable) {
                    if (t is CancellationException) throw t
                    if (!isSending()) return
                    val message = t.message ?: t.javaClass.simpleName
                    if (t is IllegalArgumentException || t is UnknownHostException || t is ConnectException ||
                        t !is IOException || attempt >= MAX_RETRIES
                    ) {
                        _state.value = _state.value.copy(
                            error = "Server unreachable ($message). Check LAN/Tailscale and host settings.")
                        return
                    }
                    _state.value = _state.value.copy(status = "Retrying ${attempt + 1}/$MAX_RETRIES: $message")
                    delay(backoffMs(attempt++))
                    if (isSending()) _state.value = _state.value.copy(text = "", error = null)
                }
            }
        } finally {
            if (isSending()) _state.value = _state.value.copy(streaming = false, status = null)
        }
    }

    fun testConnection(endpoint: EndpointConfig): String {
        val request = Request.Builder().url(endpoint.apiBase + "/v1/ufh/drawer/status")
            .apply { token()?.let { header("Authorization", "Bearer $it") } }.get().build()
        return http.newCall(request).apply { timeout().timeout(5, TimeUnit.SECONDS) }.execute().use {
            if (it.code == 200) "Connected (200)" else "HTTP ${it.code} ${it.message}".trim()
        }
    }

    /** Barge-in: stop AudioTrack immediately, cancel SSE, notify server /v1/ufh/cancel. Call on IO. */
    fun cancel() {
        _state.value = _state.value.copy(streaming = false, status = null)
        client.cancel()
        voice.bargeIn { player.stopAndFlush() }
    }

    /** Attach callback: images ride /chat as image_base64, PDFs go to documents upload. */
    fun attach(name: String, mime: String, bytes: ByteArray) {
        try {
            AttachmentRules.validate(mime, bytes.size.toLong())
            if (mime.startsWith("image/")) pendingImage = android.util.Base64.encodeToString(bytes, android.util.Base64.NO_WRAP)
            else uploader.upload(name, mime, bytes)
        } catch (t: Throwable) { _state.value = _state.value.copy(error = "Attach failed: ${t.message}") }
    }

    fun pttPress(): Boolean {
        val previous = _state.value
        if (previous.streaming || previous.recording || previous.status != null) return false
        if (!_state.compareAndSet(previous, previous.copy(recording = true, status = "Recording...", error = null))) {
            return false
        }
        return runCatching { recorder.start() }.onFailure {
            _state.value = _state.value.copy(recording = false, status = null, error = "Recording failed: ${it.message}")
        }.isSuccess
    }

    /** Release the microphone and transcribe a completed hold. */
    fun pttRelease(language: String, transcribe: Boolean): String {
        _state.value = _state.value.copy(recording = false, status = if (transcribe) "Transcribing..." else null)
        return try {
            val wav = recorder.stop()
            if (!transcribe) return ""
            if (wav.size <= 44) {
                _state.value = _state.value.copy(error = "Recording too short — hold button while speaking")
                return ""
            }
            voice.transcribe(wav, language)
        } catch (t: Throwable) {
            _state.value = _state.value.copy(error = "STT failed: ${t.message}")
            ""
        } finally {
            _state.value = _state.value.copy(status = null)
        }
    }

    /** Speak the answer via TTS PCM stream into the AudioTrack. */
    fun speakAnswer() {
        val answer = _state.value
        if (answer.text.isBlank() || answer.error != null || answer.streaming) return
        _state.value = answer.copy(status = "Speaking...")
        try {
            voice.speak(answer.text, language) { bytes, count -> player.write(bytes, count) }
        } catch (t: Throwable) {
            if (_state.value.status == "Speaking...") {
                _state.value = _state.value.copy(error = "Speech failed: ${t.message}")
            }
        } finally {
            if (_state.value.status == "Speaking...") _state.value = _state.value.copy(status = null)
        }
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
