package org.epyc.ufh.repo

import android.content.SharedPreferences
import android.util.Base64
import java.io.IOException
import java.net.ConnectException
import java.net.UnknownHostException
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.epyc.ufh.audio.StreamingAudioPlayer
import org.epyc.ufh.transport.*

data class ChatMessage(
    val id: String = UUID.randomUUID().toString(),
    val text: String = "",
    val user: Boolean = false,
    val attachment: String? = null,
    val language: String = Lang.EN,
    val role: String = "unknown",
    val latencyMs: Long? = null,
    val feedback: String? = null,
)

data class BackgroundJob(val jobId: String, val role: String)

data class ReadyBackgroundUpdate(
    val jobId: String,
    val role: String,
    val spokenSummary: String,
    val fullAnswer: String,
)

data class ChatSession(
    val id: String = UUID.randomUUID().toString(),
    val messages: List<ChatMessage> = emptyList(),
    val activeBackgroundJobs: List<BackgroundJob> = emptyList(),
    val readyBackgroundQueue: List<ReadyBackgroundUpdate> = emptyList(),
    val finishedBackgroundJobIds: Set<String> = emptySet(),
    val backgroundError: String? = null,
) {
    val title: String get() = messages.firstOrNull()?.let {
        it.text.lineSequence().first().trim().take(48).ifBlank { it.attachment.orEmpty() }
    }.orEmpty().ifBlank { "New chat" }
}

data class ChatState(
    val sessions: List<ChatSession> = listOf(ChatSession()),
    val activeId: String = sessions.first().id,
    val streamingId: String? = null,
    val error: String? = null,
) {
    val active: ChatSession get() = sessions.first { it.id == activeId }

    fun editSession(id: String, edit: (ChatSession) -> ChatSession) =
        copy(sessions = sessions.map { if (it.id == id) edit(it) else it })
}

data class ChatAttachment(val name: String, val mime: String, val bytes: ByteArray)

/** UI operations start on Main. Stream events update the transcript atomically from the HTTP worker. */
class ChatRepository(
    private val client: SseChatClient,
    private val voice: VoiceStreamClient,
    private val uploader: AttachmentUploader,
    private val cfg: () -> EndpointConfig,
    private val token: () -> String?,
    preferences: SharedPreferences,
    private val http: OkHttpClient = OkHttpClient.Builder().followRedirects(false).build(),
) {
    private val history = ChatHistory(preferences)
    private val _state = MutableStateFlow(history.load())
    val state = _state.asStateFlow()
    private val foregroundCancel = AtomicReference<CancelPayload?>(null)
    private var player: StreamingAudioPlayer? = null

    fun newSession() {
        val session = ChatSession()
        _state.update { it.copy(sessions = listOf(session) + it.sessions, activeId = session.id, error = null) }
        history.save(_state.value)
    }

    fun selectSession(id: String) {
        _state.update { it.copy(activeId = id, error = null) }
        history.save(_state.value)
    }

    fun deleteSession(id: String) {
        _state.update { state ->
            val remaining = state.sessions.filterNot { it.id == id }.ifEmpty { listOf(ChatSession()) }
            state.copy(
                sessions = remaining,
                activeId = if (state.activeId == id) remaining.first().id else state.activeId,
                error = null,
            )
        }
        history.save(_state.value)
    }

    fun reportError(message: String?) {
        _state.update { it.copy(error = message) }
    }

    suspend fun send(
        turnIn: ChatTurn,
        attachment: ChatAttachment? = null,
        sentences: SendChannel<String>? = null,
        voiceSessionId: String? = null,
    ): ChatMessage? {
        val previous = _state.value
        if (previous.streamingId != null || (turnIn.prompt.isBlank() && attachment == null)) return null
        val sid = voiceSessionId ?: previous.activeId
        if (previous.sessions.none { it.id == sid }) return null
        val user = ChatMessage(text = turnIn.prompt, user = true, attachment = attachment?.name)
        val reply = ChatMessage(language = turnIn.language)
        _state.update { it.editSession(sid) { session ->
            session.copy(messages = session.messages + user + reply)
        }.copy(streamingId = reply.id, error = null) }
        val cancel = CancelPayload(UUID.randomUUID().toString(), sid)
        foregroundCancel.set(cancel)
        val context = currentCoroutineContext()

        fun editReply(edit: (ChatMessage) -> ChatMessage) {
            _state.update { state ->
                if (state.streamingId != reply.id) state else state.editSession(sid) { session ->
                    session.copy(messages = session.messages.map { if (it.id == reply.id) edit(it) else it })
                }
            }
        }

        val sentenceBuffer = sentences?.let { StringBuilder() }
        fun flushSentence() {
            if (sentenceBuffer == null) return
            val sentence = sentenceBuffer.toString().trim()
            sentenceBuffer.clear()
            if (sentence.isNotEmpty()) sentences.trySend(sentence)
        }

        var hasAnswer = false
        fun appendAnswer(content: String) {
            editReply { it.copy(text = it.text + content) }
            if (content.isNotBlank()) hasAnswer = true
            if (sentenceBuffer == null) return
            for (char in content) {
                sentenceBuffer.append(char)
                if (char == '.' || char == '!' || char == '?' || char == '\n' ||
                    (sentenceBuffer.length >= 100 && char.isWhitespace())
                ) flushSentence()
            }
        }

        var voiceOutputStarted = false
        var handedOff = false
        fun handleEvent(event: StreamEvent) {
            context.ensureActive()
            when (event.type) {
                SseEvents.TOKEN -> appendAnswer(event.content)
                SseEvents.FINAL -> if (!hasAnswer) appendAnswer(event.content)
                SseEvents.PREAMBLE -> {
                    editReply { it.copy(role = "frontdoor") }
                    appendAnswer(event.content)
                    flushSentence()
                }
                SseEvents.TURN_START, SseEvents.TURN_END -> editReply {
                    it.copy(
                        role = event.role.takeUnless { role -> role == "unknown" } ?: it.role,
                        latencyMs = event.elapsedMs ?: it.latencyMs,
                    )
                }
                SseEvents.ERROR -> _state.update {
                    if (it.streamingId == reply.id) it.copy(error = event.content.ifBlank { "Chat failed" }) else it
                }
            }
        }

        try {
            val image = attachment?.let { attach(it) }
            val turn = turnIn.copy(
                prompt = turnIn.prompt.ifBlank {
                    if (image != null) "Describe the attached image." else "Review the uploaded document: ${attachment?.name}"
                },
                sessionId = sid, cancelToken = cancel.cancelToken, imageBase64 = image,
            )
            var attempt = 0
            while (true) {
                try {
                    if (voiceSessionId == null) {
                        client.stream(turn, ::handleEvent)
                    } else {
                        client.converseStream(turn) { event ->
                            context.ensureActive()
                            voiceOutputStarted = true
                            if (event.stream.type == SseEvents.ESCALATION_STARTED && event.jobId != null) {
                                handedOff = true
                                foregroundCancel.compareAndSet(cancel, null)
                                registerBackgroundJob(sid, BackgroundJob(event.jobId, event.stream.role))
                            }
                            handleEvent(event.stream)
                        }
                    }
                    val state = _state.value
                    if (state.error == null) flushSentence()
                    return state.sessions.firstOrNull { it.id == sid }?.messages
                        ?.firstOrNull { it.id == reply.id }?.takeIf {
                            !handedOff && it.text.isNotBlank() && state.error == null
                        }
                } catch (error: IOException) {
                    if (error is UnknownHostException || error is ConnectException || attempt >= MAX_RETRIES ||
                        hasAnswer || voiceOutputStarted
                    ) throw error
                    delay(backoffMs(attempt++))
                }
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            reportError("Server unreachable or request failed (${error.message}). Check LAN/Tailscale and host settings.")
            return null
        } finally {
            foregroundCancel.compareAndSet(cancel, null)
            _state.update { state ->
                state.editSession(sid) { session ->
                    session.copy(messages = session.messages.filterNot { it.id == reply.id && it.text.isBlank() })
                }.copy(streamingId = null)
            }
            history.save(_state.value)
        }
    }

    private fun registerBackgroundJob(sessionId: String, job: BackgroundJob) {
        _state.update { it.editSession(sessionId) { session ->
            if (session.hasFinished(job.jobId) || session.activeBackgroundJobs.any { it.jobId == job.jobId }) {
                session
            } else {
                session.copy(activeBackgroundJobs = session.activeBackgroundJobs + job, backgroundError = null)
            }
        } }
    }

    suspend fun observeVoiceEvents(sessionId: String, language: String) {
        client.observeVoiceEvents(sessionId) { event ->
            val update = ReadyBackgroundUpdate(event.jobId, event.role, event.spokenSummary, event.fullAnswer)
            _state.update { it.editSession(sessionId) { session ->
                if (session.hasFinished(event.jobId)) return@editSession session
                val finished = session.finishBackgroundJob(event.jobId)
                when (event.type) {
                    SseEvents.BACKGROUND_READY -> finished.copy(
                        messages = finished.messages + ChatMessage(
                            id = backgroundMessageId(event.jobId), text = update.fullAnswer,
                            role = update.role, language = language,
                        ),
                        readyBackgroundQueue = finished.readyBackgroundQueue + update,
                    )
                    SseEvents.BACKGROUND_FAILED -> finished.copy(
                        backgroundError = event.error.ifBlank { "Background request failed" },
                    )
                    SseEvents.BACKGROUND_CANCELLED -> finished
                    else -> session
                }
            } }
            if (event.type == SseEvents.BACKGROUND_READY) history.save(_state.value)
        }
    }

    suspend fun cancelVoiceJob(sessionId: String, jobId: String) {
        try {
            client.cancelVoiceJob(jobId)
            _state.update { it.editSession(sessionId) { session -> session.finishBackgroundJob(jobId) } }
        } catch (error: CancellationException) {
            throw error
        } catch (error: IOException) {
            _state.update { it.editSession(sessionId) { session ->
                if (session.hasFinished(jobId)) session
                else session.copy(backgroundError = "Could not cancel background job: ${error.message}")
            } }
        }
    }

    fun dismissBackgroundUpdate(sessionId: String, jobId: String) {
        _state.update { it.editSession(sessionId) { session ->
            session.copy(readyBackgroundQueue = session.readyBackgroundQueue.filterNot { it.jobId == jobId })
        } }
    }

    private fun ChatSession.hasFinished(jobId: String): Boolean =
        jobId in finishedBackgroundJobIds || messages.any { it.id == backgroundMessageId(jobId) }

    private fun ChatSession.finishBackgroundJob(jobId: String) = copy(
        activeBackgroundJobs = activeBackgroundJobs.filterNot { it.jobId == jobId },
        finishedBackgroundJobIds = finishedBackgroundJobIds + jobId,
    )

    private fun backgroundMessageId(jobId: String) = "background:$jobId"

    fun testConnection(endpoint: EndpointConfig): String {
        val request = Request.Builder().url(endpoint.apiBase + "/v1/ufh/drawer/status")
            .apply { token()?.let { header("Authorization", "Bearer $it") } }.get().build()
        return http.newCall(request).apply { timeout().timeout(5, TimeUnit.SECONDS) }.execute().use {
            if (it.code == 200) "Connected (200)" else "HTTP ${it.code} ${it.message}".trim()
        }
    }

    /** Images ride /chat as image_base64. PDFs retain the separate documents upload. */
    private suspend fun attach(attachment: ChatAttachment): String? {
        val (name, mime, bytes) = attachment
        AttachmentRules.validate(mime, bytes.size.toLong())
        if (mime.startsWith("image/")) {
            return withContext(Dispatchers.Default) { Base64.encodeToString(bytes, Base64.NO_WRAP) }
        }
        uploader.upload(name, mime, bytes)
        return null
    }

    suspend fun transcribe(wav: ByteArray, language: String, onPartial: (String) -> Unit = {}): String =
        voice.transcribe(wav, language, onPartial)

    suspend fun speak(message: ChatMessage) {
        val playback = StreamingAudioPlayer()
        player = playback
        try {
            voice.speak(message.text, message.language, playback::write)
            playback.finishUtterance()
            playback.drain()
        } finally {
            if (player === playback) player = null
            playback.release()
        }
    }

    suspend fun speakSentences(
        sentences: ReceiveChannel<String>,
        language: String,
        onStarted: () -> Unit,
    ) = coroutineScope {
        val playback = StreamingAudioPlayer()
        player = playback
        try {
            var started = false
            for (sentence in sentences) {
                voice.speak(sentence, language) { buffer, count ->
                    playback.write(buffer, count)
                    if (!started) {
                        started = true
                        launch { onStarted() }
                    }
                }
                playback.finishUtterance()
            }
            playback.drain()
        } finally {
            if (player === playback) player = null
            playback.release()
        }
    }

    /** Stop sound immediately, then cancel the coroutine and its HTTP call. */
    fun interrupt(job: Job) {
        voice.bargeIn(
            stopPlayback = { player?.stopAndFlush() },
            cancelRequests = { job.cancel() },
            cancelTurn = { foregroundCancel.getAndSet(null) },
        )
    }

    fun stopPlayback(job: Job) {
        player?.stopAndFlush()
        job.cancel()
    }

    suspend fun feedback(sessionId: String, message: ChatMessage, signal: String) {
        val selected = signal.takeUnless { it == message.feedback }
        _state.update { it.editSession(sessionId) { session ->
            session.copy(messages = session.messages.map {
                if (it.id == message.id) it.copy(feedback = selected) else it
            })
        } }
        history.save(_state.value)
        if (selected == null) return
        try {
            val req = Request.Builder().url(cfg().apiBase + Paths.UFH_FEEDBACK)
                .apply { token()?.let { header("Authorization", "Bearer $it") } }
                .post(FeedbackPayload(sessionId, message.id, selected).toJson()
                    .toRequestBody("application/json".toMediaType())).build()
            http.newCall(req).consume { if (!it.isSuccessful) throw IOException("HTTP ${it.code}") }
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            reportError("Feedback failed: ${error.message}")
        }
    }

    companion object {
        const val MAX_RETRIES = 4
        const val BACKOFF_CAP_MS = 8000L
        fun backoffMs(attempt: Int): Long = minOf(1000L shl attempt, BACKOFF_CAP_MS)
    }
}
