package org.epyc.ufh.ui

import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.*
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.epyc.ufh.audio.VadRecorder
import org.epyc.ufh.cua.CuaSenseDryRun
import org.epyc.ufh.repo.ChatMessage
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.repo.ReadyBackgroundUpdate
import org.epyc.ufh.transport.ChatTurn
import org.epyc.ufh.transport.Lang
import kotlin.math.PI
import kotlin.math.sin

private enum class VoicePhase(val label: String) {
    Listening("Listening…"), Thinking("Thinking…"), Speaking("Speaking…"),
}

@Composable
internal fun VoiceModeOverlay(repo: ChatRepository, turn: ChatTurn, onEnd: () -> Unit) {
    var phase by remember { mutableStateOf(VoicePhase.Listening) }
    var stageJob by remember { mutableStateOf<Job?>(null) }
    var loopJob by remember { mutableStateOf<Job?>(null) }
    var observerJob by remember { mutableStateOf<Job?>(null) }
    var cancellingJobs by remember { mutableStateOf(emptySet<String>()) }
    val scope = rememberCoroutineScope()
    var manualSend by remember { mutableStateOf<Channel<Unit>?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    val currentTurn by rememberUpdatedState(turn)
    val rms = remember { MutableStateFlow(0f) }
    val partial = remember { MutableStateFlow("") }
    val requestedUpdate = remember { MutableStateFlow<String?>(null) }
    var updateCaption by remember { mutableStateOf<Pair<String, String>?>(null) }
    val amplitude by rms.collectAsState()
    val partialText by partial.collectAsState()
    val state by repo.state.collectAsState()
    val session = state.active
    val activeSessionId = session.id
    val messages = session.messages
    val captions = rememberLazyListState()
    val captionCount = messages.size + listOfNotNull(partialText.takeIf { it.isNotBlank() }, updateCaption).size

    LaunchedEffect(captionCount, messages.lastOrNull()?.text, partialText, updateCaption) {
        if (captionCount > 0) captions.scrollToItem(0)
    }

    var duplexOn by remember { mutableStateOf(false) }

    fun interrupt() {
        if (duplexOn) org.epyc.ufh.cua.CuaDuplexController.current?.onSpokenInterruption("interrupt", "barge_in")
        stageJob?.let(repo::interrupt)
    }

    fun stopVoice() {
        observerJob?.cancel()
        interrupt()
        stageJob = null
        loopJob?.cancel()
    }

    fun end() {
        stopVoice()
        onEnd()
    }

    DisposableEffect(repo, activeSessionId) {
        onDispose { stopVoice() }
    }

    LaunchedEffect(repo, activeSessionId) {
        observerJob = coroutineContext[Job]
        while (true) {
            try {
                repo.observeVoiceEvents(activeSessionId, currentTurn.language)
                break
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (_: Exception) {
                kotlinx.coroutines.delay(1000)
            }
        }
    }

    fun readyUpdates() = repo.state.value.sessions.firstOrNull { it.id == activeSessionId }
        ?.readyBackgroundQueue.orEmpty()

    LaunchedEffect(repo, activeSessionId) {
        loopJob = coroutineContext[Job]
        val vad = VadRecorder()
        while (isActive) {
            rms.value = 0f
            val ready = readyUpdates()
            val requested = requestedUpdate.value
            requestedUpdate.value = null
            val update = ready.firstOrNull { it.jobId == requested } ?: ready.firstOrNull()
            if (update != null) {
                val summary = update.spokenText(currentTurn.language)
                repo.dismissBackgroundUpdate(activeSessionId, update.jobId)
                error = null
                val stage = launch {
                    try {
                        phase = VoicePhase.Speaking
                        updateCaption = update.role to summary
                        repo.speak(ChatMessage(text = summary, role = update.role, language = currentTurn.language))
                        delay(250)
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (failure: Exception) {
                        error = failure.message ?: "Background update playback failed"
                    } finally {
                        updateCaption = null
                    }
                }
                stageJob = stage
                stage.join()
                stageJob = null
                continue
            }

            phase = VoicePhase.Listening
            val trigger = Channel<Unit>(Channel.CONFLATED)
            manualSend = trigger
            val wav = try {
                vad.record(
                    trigger,
                    yieldToUpdate = { heardSpeech ->
                        requestedUpdate.value != null || (!heardSpeech && readyUpdates().isNotEmpty())
                    },
                    onSpeechStart = {
                        if (duplexOn) org.epyc.ufh.cua.CuaDuplexController.current?.onSpokenInterruption("", "barge_in")
                    },
                ) { rms.value = it }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                error = "Microphone unavailable: ${failure.message}"
                delay(500)
                null
            } finally {
                manualSend = null
                trigger.close()
            } ?: continue
            if (requestedUpdate.value != null) continue

            error = null
            phase = VoicePhase.Thinking
            val stage = launch {
                try {
                    val voiceTurn = currentTurn
                    val stageContext = coroutineContext
                    val user = repo.transcribe(wav, voiceTurn.language) {
                        if (stageContext.isActive) partial.value = it
                    }.trim()
                    partial.value = ""
                    if (user.isBlank()) return@launch
                    coroutineScope {
                        val sentences = Channel<String>(Channel.UNLIMITED)
                        try {
                            val ttsJob = launch {
                                repo.speakSentences(sentences, voiceTurn.language) {
                                    phase = VoicePhase.Speaking
                                }
                            }
                            val reply = repo.send(
                                voiceTurn.copy(
                                    prompt = user,
                                    routingEffort = if (voiceTurn.routingEffort == "ultra_fast") "ultra_fast" else "fast",
                                    terseness = maxOf(voiceTurn.terseness, 1.0),
                                ),
                                sentences = sentences,
                                voiceSessionId = activeSessionId,
                            )
                            sentences.close()
                            ttsJob.join()
                            if (reply != null) delay(250)
                        } finally {
                            sentences.cancel()
                        }
                    }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (failure: Exception) {
                    error = failure.message ?: "Voice request failed"
                    delay(500)
                } finally {
                    partial.value = ""
                }
            }
            stageJob = stage
            stage.join()
            stageJob = null
        }
    }

    BackHandler(onBack = ::end)
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().padding(horizontal = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(Modifier.fillMaxWidth().height(64.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Voice mode", Modifier.weight(1f), style = MaterialTheme.typography.titleLarge)
                IconButton(onClick = ::end) { Icon(Icons.Default.Close, "End voice mode") }
            }
            val action = if (phase == VoicePhase.Listening) "Tap orb to send now" else "Interrupt"
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    if (session.activeBackgroundJobs.isNotEmpty() || session.readyBackgroundQueue.isNotEmpty()) {
                        LazyColumn(
                            Modifier.heightIn(max = 144.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            items(session.readyBackgroundQueue, key = { "ready:${it.jobId}" }) { update ->
                                BackgroundVoicePill(update.role, currentTurn.language, ready = true) {
                                    requestedUpdate.value = update.jobId
                                    interrupt()
                                }
                            }
                            items(session.activeBackgroundJobs, key = { "active:${it.jobId}" }) { job ->
                                BackgroundVoicePill(
                                    job.role, currentTurn.language, ready = false,
                                    enabled = job.jobId !in cancellingJobs,
                                ) {
                                    cancellingJobs = cancellingJobs + job.jobId
                                    scope.launch {
                                        try {
                                            repo.cancelVoiceJob(activeSessionId, job.jobId)
                                        } finally {
                                            cancellingJobs = cancellingJobs - job.jobId
                                        }
                                    }
                                }
                            }
                        }
                    }
                    VoiceOrb(phase, amplitude, action) {
                        if (phase == VoicePhase.Listening) manualSend?.trySend(Unit) else interrupt()
                    }
                    Text(phase.label, style = MaterialTheme.typography.headlineSmall)
                    TextButton(
                        enabled = phase != VoicePhase.Listening || manualSend != null,
                        onClick = { if (phase == VoicePhase.Listening) manualSend?.trySend(Unit) else interrupt() },
                    ) { Text(action) }
                    if (CuaSenseDryRun.isAvailable()) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Switch(checked = duplexOn, onCheckedChange = { duplexOn = it })
                            Text("Continuous hands-free duplex (opt-in, LAN only)")
                        }
                        TextButton(onClick = {
                            val intent = partialText.ifBlank { messages.lastOrNull { it.user }?.text.orEmpty() }
                            CuaSenseDryRun.preview(intent)
                        }) { Text("Preview on screen (dry run)") }
                        TextButton(onClick = { CuaSenseDryRun.emergencyStop() }) { Text("Stop agent actions") }
                    }
                    (error ?: session.backgroundError ?: state.error)?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                }
            }
            LazyColumn(
                Modifier.fillMaxWidth().weight(0.65f),
                state = captions,
                reverseLayout = true,
                contentPadding = PaddingValues(vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                updateCaption?.let { (role, summary) ->
                    item(key = "background-caption") {
                        Text(role, color = MaterialTheme.colorScheme.secondary, style = MaterialTheme.typography.labelMedium)
                        Text(summary)
                    }
                }
                if (partialText.isNotBlank()) item(key = "partial") {
                    Text("You", color = MaterialTheme.colorScheme.secondary, style = MaterialTheme.typography.labelMedium)
                    Text(partialText)
                }
                items(messages.asReversed(), key = { it.id }) { message ->
                    if (message.text.isNotBlank()) {
                        if (message.role == "coder_escalation" || message.role == "architect_general") {
                            Surface(color = MaterialTheme.colorScheme.surfaceVariant, shape = CircleShape) {
                                Text(
                                    message.role, Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                                    style = MaterialTheme.typography.labelMedium,
                                )
                            }
                        } else {
                            Text(
                                if (message.user) "You" else "Beelzebub",
                                color = MaterialTheme.colorScheme.secondary,
                                style = MaterialTheme.typography.labelMedium,
                            )
                        }
                        MarkdownText(message.text)
                    }
                }
            }
        }
    }
}

private fun ReadyBackgroundUpdate.spokenText(language: String): String {
    val architect = role == "architect_general"
    val prefix = when {
        role == "research" && language == Lang.IT -> "Ecco cosa ho trovato: "
        role == "research" -> "Here's what I found: "
        language == Lang.IT && architect -> "Aggiornamento dall'architetto: "
        language == Lang.IT -> "Aggiornamento dallo specialista: "
        architect -> "Update from the architect: "
        else -> "Update from the specialist: "
    }
    return prefix + spokenSummary
}

@Composable
private fun BackgroundVoicePill(
    role: String,
    language: String,
    ready: Boolean,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    val label = when (role) {
        "research" -> if (language == Lang.IT) "ricerca" else "Research"
        "architect_general" -> "Architect"
        else -> "Specialist"
    }
    val text = when {
        role == "research" && ready && language == Lang.IT -> "Risposta pronta — tocca per ascoltare"
        role == "research" && ready -> "Answer ready — tap to hear"
        role == "research" && language == Lang.IT -> "Sto cercando..."
        role == "research" -> "Looking up..."
        ready -> "$label ready — tap to hear"
        else -> "$label thinking…"
    }
    val cancelLabel = if (role == "research" && language == Lang.IT) "Annulla ricerca" else "Cancel $label"
    val pulse by rememberInfiniteTransition(label = "Background job").animateFloat(
        0.30f, 0.72f, infiniteRepeatable(tween(1100), RepeatMode.Reverse), label = "Pill pulse",
    )
    val color = if (ready) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary
    val shape = CircleShape
    val border = BorderStroke(1.dp, color.copy(alpha = pulse))
    if (ready) {
        Surface(onClick = onClick, shape = shape, color = color.copy(alpha = pulse * 0.38f), border = border) {
            Text(text, Modifier.padding(horizontal = 16.dp, vertical = 10.dp))
        }
    } else {
        Surface(shape = shape, color = color.copy(alpha = pulse * 0.24f), border = border) {
            Row(Modifier.padding(start = 16.dp, end = 2.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(text, style = MaterialTheme.typography.labelLarge)
                IconButton(onClick = onClick, enabled = enabled, modifier = Modifier.size(44.dp)) {
                    Icon(Icons.Default.Close, cancelLabel, Modifier.size(16.dp))
                }
            }
        }
    }
}

@Composable
private fun VoiceOrb(phase: VoicePhase, rms: Float, action: String, onTap: () -> Unit) {
    val smoothed by animateFloatAsState((rms * 6f).coerceIn(0f, 1f), tween(100), label = "Microphone RMS")
    val animation = rememberInfiniteTransition(label = "Voice animation")
    val cycle by animation.animateFloat(
        0f, 1f, infiniteRepeatable(tween(3600, easing = LinearEasing)), label = "Orb cycle",
    )
    Canvas(
        Modifier.size(220.dp).clickable(
            interactionSource = remember { MutableInteractionSource() },
            indication = null, role = Role.Button, onClickLabel = action, onClick = onTap,
        ),
    ) {
        val wave = when (phase) {
            VoicePhase.Listening -> 0.63f + smoothed * 0.29f + 0.025f * sin(cycle * 2 * PI).toFloat()
            VoicePhase.Thinking -> 0.69f + 0.06f * sin(cycle * 2 * PI).toFloat()
            VoicePhase.Speaking -> 0.75f + 0.10f * sin(cycle * 8 * PI).toFloat()
        }
        val radius = size.minDimension * wave * 0.40f
        val glow = radius * 1.33f
        drawCircle(
            Brush.radialGradient(listOf(Color(0xFF4F8CFF).copy(alpha = wave), Color.Transparent), center, glow),
            radius = glow,
        )
        drawCircle(
            Brush.radialGradient(
                listOf(Color(0xFFCEFBFF), Color(0xFF4F8CFF), Color(0xFF203F9B)),
                center - androidx.compose.ui.geometry.Offset(radius * 0.25f, radius * 0.3f),
                radius * 1.32f,
            ),
            radius = radius,
        )
    }
}
