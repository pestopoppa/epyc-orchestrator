package org.epyc.ufh.ui

import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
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
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.transport.ChatTurn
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
    var manualSend by remember { mutableStateOf<Channel<Unit>?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    val currentTurn by rememberUpdatedState(turn)
    val rms = remember { MutableStateFlow(0f) }
    val partial = remember { MutableStateFlow("") }
    val amplitude by rms.collectAsState()
    val partialText by partial.collectAsState()
    val state by repo.state.collectAsState()
    val messages = state.active.messages
    val captions = rememberLazyListState()
    val captionCount = messages.size + if (partialText.isBlank()) 0 else 1

    LaunchedEffect(captionCount, messages.lastOrNull()?.text, partialText) {
        if (captionCount > 0) captions.scrollToItem(0)
    }

    fun interrupt() {
        stageJob?.let(repo::interrupt)
        phase = VoicePhase.Listening
    }
    fun end() {
        stageJob?.let(repo::interrupt)
        loopJob?.cancel()
        onEnd()
    }

    DisposableEffect(Unit) {
        onDispose {
            stageJob?.takeIf { it.isActive }?.let(repo::interrupt)
            loopJob?.cancel()
        }
    }

    LaunchedEffect(Unit) {
        loopJob = coroutineContext[Job]
        val vad = VadRecorder()
        while (isActive) {
            phase = VoicePhase.Listening
            rms.value = 0f
            val trigger = Channel<Unit>(Channel.CONFLATED)
            manualSend = trigger
            val wav = try {
                vad.record(trigger) { rms.value = it }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                error = "Microphone unavailable: ${failure.message}"
                return@LaunchedEffect
            } finally {
                manualSend = null
                trigger.close()
            } ?: continue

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
                    VoiceOrb(phase, amplitude, action) {
                        if (phase == VoicePhase.Listening) manualSend?.trySend(Unit) else interrupt()
                    }
                    Text(phase.label, style = MaterialTheme.typography.headlineSmall)
                    TextButton(
                        enabled = phase != VoicePhase.Listening || manualSend != null,
                        onClick = { if (phase == VoicePhase.Listening) manualSend?.trySend(Unit) else interrupt() },
                    ) { Text(action) }
                    (error ?: state.error)?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                }
            }
            LazyColumn(
                Modifier.fillMaxWidth().weight(0.65f),
                state = captions,
                reverseLayout = true,
                contentPadding = PaddingValues(vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                if (partialText.isNotBlank()) item(key = "partial") {
                    Text("You", color = MaterialTheme.colorScheme.secondary, style = MaterialTheme.typography.labelMedium)
                    Text(partialText)
                }
                items(messages.asReversed(), key = { it.id }) { message ->
                    if (message.text.isNotBlank()) {
                        Text(if (message.user) "You" else "Beelzebub",
                            color = MaterialTheme.colorScheme.secondary, style = MaterialTheme.typography.labelMedium)
                        MarkdownText(message.text)
                    }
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
