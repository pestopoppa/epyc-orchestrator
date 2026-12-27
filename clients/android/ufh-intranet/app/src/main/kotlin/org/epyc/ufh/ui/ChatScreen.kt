package org.epyc.ufh.ui

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.epyc.ufh.BuildConfig
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.transport.*

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(repo: ChatRepository, cfg: EndpointConfig, onCfg: (EndpointConfig) -> Unit) {
    val st by repo.state.collectAsState()
    val scope = rememberCoroutineScope()
    var prompt by remember { mutableStateOf("") }
    var effort by remember { mutableStateOf("balanced") }
    var terse by remember { mutableStateOf(0f) }
    var lang by remember { mutableStateOf(Lang.EN) }
    var showSettings by remember { mutableStateOf(false) }
    var host by remember { mutableStateOf(cfg.host) }
    var connectionStatus by remember { mutableStateOf<String?>(null) }
    var testing by remember { mutableStateOf(false) }

    val context = LocalContext.current
    var availableUpgrade by remember(cfg.host) { mutableStateOf<ApkRelease?>(null) }
    var upgradeStatus by remember(cfg.host) { mutableStateOf<String?>(null) }
    var upgradeError by remember(cfg.host) { mutableStateOf<String?>(null) }
    var upgrading by remember { mutableStateOf(false) }

    LaunchedEffect(cfg.host) {
        try {
            val latest = AppUpdater.checkLatest(cfg)
            if (!upgrading) {
                availableUpgrade = latest.takeIf { it.versionCode > AppUpdater.currentVersionCode(context) }
            }
        } catch (error: CancellationException) {
            throw error
        } catch (_: Exception) {
            // A manual check reports errors when the user requests an upgrade.
        }
    }

    var microphoneStatus by remember { mutableStateOf<String?>(null) }
    val microphonePermissionRequired = "Microphone permission required for push-to-talk"
    val microphonePermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        microphoneStatus = if (granted) "Hold to talk to start recording" else microphonePermissionRequired
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) scope.launch(Dispatchers.IO) {
            val mime = context.contentResolver.getType(uri) ?: "application/octet-stream"
            val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: ByteArray(0)
            repo.attach(uri.lastPathSegment ?: "attachment", mime, bytes)
        }
    }

    MaterialTheme { Column(Modifier.fillMaxSize().safeDrawingPadding().imePadding().padding(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            AssistChip(onClick = {}, label = { Text("role: ${st.role}") })
            Spacer(Modifier.weight(1f))
            TextButton(enabled = !upgrading, onClick = {
                host = cfg.host
                connectionStatus = null
                showSettings = true
            }) { Text("Settings") }
            TextButton(enabled = !upgrading, onClick = {
                upgrading = true
                upgradeError = null
                upgradeStatus = "Checking for updates..."
                scope.launch {
                    try {
                        val latest = AppUpdater.checkLatest(cfg)
                        if (latest.versionCode <= AppUpdater.currentVersionCode(context)) {
                            availableUpgrade = null
                            upgradeStatus = "Up to date (v${BuildConfig.VERSION_NAME})"
                        } else {
                            availableUpgrade = latest
                            val apk = AppUpdater.downloadAndVerify(context, cfg, latest) { status ->
                                withContext(Dispatchers.Main) { upgradeStatus = status }
                            }
                            upgradeStatus = "Launching installer..."
                            if (!AppUpdater.launchInstall(context, apk)) {
                                upgradeStatus = "Allow 'Install unknown apps' for UFH Intranet, then tap Upgrade again"
                            }
                        }
                    } catch (error: CancellationException) {
                        throw error
                    } catch (error: Exception) {
                        upgradeStatus = null
                        upgradeError = "Upgrade failed: ${error.message ?: error.javaClass.simpleName}"
                    } finally {
                        upgrading = false
                    }
                }
            }) { Text(availableUpgrade?.let { "Upgrade v${it.versionName}" } ?: "Upgrade") }
        }
        Text("host: ${cfg.host}")
        upgradeStatus?.let { Text(it) }
        upgradeError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Row { Effort.ALL.forEach { e -> FilterChip(selected = effort == e, onClick = { effort = e }, label = { Text(e) }) } }
        Text("Terseness ${"%.1f".format(terse)}")
        Slider(value = terse, onValueChange = { terse = it }, valueRange = 0f..2f)
        Row { listOf(Lang.EN, Lang.IT).forEach { l -> FilterChip(selected = lang == l, onClick = { lang = l }, label = { Text(l.uppercase()) }) } }
        Text(st.text, Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()))
        microphoneStatus?.let { Text(it) }
        st.status?.let { Text(it) }
        st.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Row { listOf(Feedback.ACCEPT, Feedback.REJECT, Feedback.REVISE).forEach { f -> TextButton(onClick = { scope.launch(Dispatchers.IO) { repo.feedback(f, if (f == Feedback.REVISE) prompt else null) } }) { Text(f) } } }
        OutlinedTextField(prompt, { prompt = it }, Modifier.fillMaxWidth())
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                enabled = prompt.isNotBlank() && !st.streaming && st.status == null,
                onClick = {
                    val turn = ChatTurn(prompt, effort, terse.toDouble(), language = lang)
                    scope.launch(Dispatchers.IO) { repo.send(turn) }
                },
            ) { Text("Send") }
            Button(onClick = { picker.launch("*/*") }) { Text("Attach") }
            Button(onClick = { scope.launch(Dispatchers.IO) { repo.cancel() } }) { Text("Cancel") }
        }
        Surface(
            tonalElevation = 4.dp,
            modifier = Modifier.fillMaxWidth().height(52.dp).pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val granted = ContextCompat.checkSelfPermission(
                        context, Manifest.permission.RECORD_AUDIO,
                    ) == PackageManager.PERMISSION_GRANTED
                    if (!granted) {
                        microphoneStatus = microphonePermissionRequired
                        microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                        return@awaitEachGesture
                    }
                    microphoneStatus = null
                    val selectedLanguage = lang
                    val selectedEffort = effort
                    val selectedTerseness = terse.toDouble()
                    val started = scope.async(Dispatchers.IO) { repo.pttPress() }
                    var released = false
                    try {
                        val up = waitForUpOrCancellation()
                        up?.consume()
                        released = up != null
                    } finally {
                        scope.launch(Dispatchers.IO) {
                            if (started.await()) {
                                val said = repo.pttRelease(selectedLanguage, transcribe = released)
                                if (said.isNotBlank()) {
                                    withContext(Dispatchers.Main) { prompt = said }
                                    repo.send(ChatTurn(said, selectedEffort, selectedTerseness, language = selectedLanguage))
                                    repo.speakAnswer()
                                }
                            }
                        }
                    }
                }
            },
        ) {
            Box(contentAlignment = Alignment.Center) {
                Text(if (st.recording) "Release to send" else "Hold to talk")
            }
        }
    } }
    if (showSettings) AlertDialog(
        onDismissRequest = { showSettings = false },
        confirmButton = {
            TextButton(enabled = !testing, onClick = {
                val trimmedHost = host.trim()
                if (EndpointConfig.isAllowedIntranetHost(trimmedHost)) {
                    onCfg(cfg.copy(host = trimmedHost))
                    showSettings = false
                } else connectionStatus = "Host must be LAN/Tailscale"
            }) { Text("Save") }
        },
        dismissButton = {
            TextButton(enabled = !testing, onClick = {
                val trimmedHost = host.trim()
                if (!EndpointConfig.isAllowedIntranetHost(trimmedHost)) {
                    connectionStatus = "Host must be LAN/Tailscale"
                    return@TextButton
                }
                val endpoint = cfg.copy(host = trimmedHost)
                testing = true
                connectionStatus = "Testing..."
                scope.launch {
                    try {
                        connectionStatus = withContext(Dispatchers.IO) { repo.testConnection(endpoint) }
                    } catch (error: CancellationException) {
                        throw error
                    } catch (error: Exception) {
                        connectionStatus = error.message ?: error.toString()
                    } finally {
                        testing = false
                    }
                }
            }) { Text("Test") }
        },
        title = { Text("LAN host") },
        text = {
            Column {
                OutlinedTextField(host, { host = it; connectionStatus = null }, enabled = !testing, singleLine = true)
                connectionStatus?.let { Text(it) }
            }
        },
    )
}
