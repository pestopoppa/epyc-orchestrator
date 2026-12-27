package org.epyc.ufh.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import org.epyc.ufh.transport.DashboardTab
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.*
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import java.io.ByteArrayOutputStream
import java.io.IOException
import kotlinx.coroutines.*
import org.epyc.ufh.BuildConfig
import org.epyc.ufh.audio.PushToTalkRecorder
import org.epyc.ufh.repo.ChatAttachment
import org.epyc.ufh.repo.ChatMessage
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.repo.DeviceTokenStore
import androidx.compose.ui.text.input.PasswordVisualTransformation
import org.epyc.ufh.transport.*

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    repo: ChatRepository, cfg: EndpointConfig, tokens: DeviceTokenStore,
    lockOnLaunch: Boolean, onLockOnLaunch: (Boolean) -> Unit, onCfg: (EndpointConfig) -> Unit,
) {
    val state by repo.state.collectAsState()
    val session = state.active
    val scope = rememberCoroutineScope()
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    val drawer = rememberDrawerState(DrawerValue.Closed)
    var deleting by remember { mutableStateOf<String?>(null) }
    var prompt by rememberSaveable(session.id) { mutableStateOf("") }
    var attachment by remember(session.id) { mutableStateOf<ChatAttachment?>(null) }
    var picking by remember { mutableStateOf(false) }
    var effort by rememberSaveable { mutableStateOf("balanced") }
    var terse by rememberSaveable { mutableFloatStateOf(0f) }
    var lang by rememberSaveable { mutableStateOf(Lang.EN) }
    var token by remember { mutableStateOf(tokens.get()) }
    var unlocked by remember { mutableStateOf(false) }
    var remoteUrl by remember(cfg.remoteUrl) { mutableStateOf(cfg.remoteUrl) }
    var password by remember { mutableStateOf("") }
    var authStatus by remember { mutableStateOf<String?>(null) }
    var authBusy by remember { mutableStateOf(false) }
    fun signIn() {
        val url = remoteUrl.trim().trimEnd('/')
        if (!EndpointConfig.isAllowedRemoteUrl(url)) { authStatus = "Remote URL must be https://"; return }
        authBusy = true; authStatus = "Signing in…"
        scope.launch {
            try {
                val t = RemoteAuthClient.login(url, password)
                tokens.set(t); token = t; unlocked = true; password = ""
                authStatus = "Signed in"
                onCfg(cfg.copy(remoteUrl = url, useRemote = true))
            } catch (e: CancellationException) { throw e
            } catch (e: Exception) { authStatus = e.message ?: "Sign-in failed"
            } finally { authBusy = false }
        }
    }
    fun signOut() {
        val old = token; val url = cfg.normalizedRemote.ifBlank { remoteUrl.trim().trimEnd('/') }
        tokens.clear(); token = null; unlocked = false; authStatus = "Signed out"
        if (!old.isNullOrBlank() && EndpointConfig.isAllowedRemoteUrl(url)) scope.launch { RemoteAuthClient.logout(url, old) }
    }
    var host by remember(cfg.host) { mutableStateOf(cfg.host) }
    var connectionStatus by remember(cfg.host) { mutableStateOf<String?>(null) }
    var testing by remember { mutableStateOf(false) }
    var chatJob by remember { mutableStateOf<Job?>(null) }
    var speechJob by remember { mutableStateOf<Job?>(null) }
    var speakingId by remember { mutableStateOf<String?>(null) }
    var pttJob by remember { mutableStateOf<Job?>(null) }
    var pttStatus by remember { mutableStateOf<String?>(null) }
    var voiceOpen by remember { mutableStateOf(false) }
    var dashboardOpen by rememberSaveable { mutableStateOf(false) }
    var initialTab by rememberSaveable { mutableStateOf(DashboardTab.AutoPilot) }
    val sessionLocked = state.streamingId != null || pttJob != null || picking
    val options = ChatTurn("", effort, terse.toDouble(), language = lang)

    var availableUpgrade by remember(cfg.host) { mutableStateOf<ApkRelease?>(null) }
    var upgradeStatus by remember(cfg.host) { mutableStateOf<String?>(null) }
    var upgrading by remember { mutableStateOf(false) }
    LaunchedEffect(cfg.host) {
        try {
            val latest = AppUpdater.checkLatest(cfg, token)
            if (!upgrading) {
                availableUpgrade = latest.takeIf { it.versionCode > AppUpdater.currentVersionCode(context) }
                upgradeStatus = if (availableUpgrade == null) "Up to date" else null
            }
        } catch (error: CancellationException) {
            throw error
        } catch (_: Exception) {
            if (!upgrading) upgradeStatus = "Update check unavailable"
        }
    }

    fun upgrade() {
        upgrading = true
        upgradeStatus = "Checking for updates…"
        scope.launch {
            try {
                val latest = AppUpdater.checkLatest(cfg, token)
                availableUpgrade = latest.takeIf { it.versionCode > AppUpdater.currentVersionCode(context) }
                if (availableUpgrade == null) {
                    upgradeStatus = "Up to date"
                } else {
                    val apk = AppUpdater.downloadAndVerify(context, cfg, latest, token) { status ->
                        withContext(Dispatchers.Main) { upgradeStatus = status }
                    }
                    upgradeStatus = if (AppUpdater.launchInstall(context, apk)) "Installer opened"
                    else "Allow installs from UFH Intranet, then tap Upgrade again"
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                upgradeStatus = "Upgrade failed: ${error.message}"
            } finally {
                upgrading = false
            }
        }
    }

    fun selectedEndpoint(): EndpointConfig? {
        val trimmedHost = host.trim()
        if (EndpointConfig.isAllowedIntranetHost(trimmedHost)) return cfg.copy(host = trimmedHost)
        connectionStatus = "Host must be LAN/Tailscale"
        return null
    }

    fun hasMicrophone() = ContextCompat.checkSelfPermission(
        context, Manifest.permission.RECORD_AUDIO,
    ) == PackageManager.PERMISSION_GRANTED

    var permissionForVoice by remember { mutableStateOf(false) }
    fun openVoice() {
        if (chatJob?.isActive == true || pttJob != null || picking) return
        speechJob?.let(repo::stopPlayback)
        speechJob = null
        speakingId = null
        pttStatus = null
        repo.reportError(null)
        focus.clearFocus()
        voiceOpen = true
    }

    val microphonePermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        pttStatus = when {
            !granted -> "Microphone permission required"
            !permissionForVoice -> "Hold to talk"
            else -> null
        }
        if (granted && permissionForVoice) openVoice()
    }
    fun requestVoice() {
        if (hasMicrophone()) openVoice() else {
            permissionForVoice = true
            microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            picking = true
            scope.launch {
                try {
                    attachment = withContext(Dispatchers.IO) { readAttachment(context, uri) }
                    repo.reportError(null)
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    repo.reportError("Attach failed: ${error.message}")
                } finally {
                    picking = false
                }
            }
        }
    }

    // Gesture completion and composition cancellation both release the recorder.
    val recorder = remember { PushToTalkRecorder() }
    val startPtt by rememberUpdatedState<(CompletableDeferred<Boolean>) -> Unit>({ released ->
        if (pttJob == null && chatJob?.isActive != true && !picking) {
            speechJob?.let(repo::stopPlayback)
            val language = lang
            pttStatus = "Recording… release to transcribe"
            pttJob = scope.launch(start = CoroutineStart.UNDISPATCHED) {
                var recording = false
                try {
                    var wav: ByteArray
                    val transcribe = try {
                        withContext(Dispatchers.IO) { recorder.start(); recording = true }
                        released.await()
                    } finally {
                        wav = if (recording) withContext(NonCancellable + Dispatchers.IO) { recorder.stop() }
                        else ByteArray(0)
                    }
                    if (transcribe && wav.size > 44) {
                        pttStatus = "Transcribing…"
                        val said = repo.transcribe(wav, language).trim()
                        if (said.isNotBlank()) prompt = listOf(prompt, said).filter { it.isNotBlank() }.joinToString(" ")
                    } else if (transcribe) {
                        repo.reportError("Recording too short")
                    }
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    repo.reportError("Microphone request failed: ${error.message}")
                } finally {
                    pttStatus = null
                    pttJob = null
                }
            }
        }
    })

    DisposableEffect(Unit) {
        onDispose { speechJob?.let(repo::stopPlayback) }
    }

    if (cfg.useRemote && (token.isNullOrBlank() || (lockOnLaunch && !unlocked))) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
            Column(
                Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding().padding(24.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically),
            ) {
                Text("UFH locked", style = MaterialTheme.typography.headlineSmall)
                OutlinedTextField(remoteUrl, { remoteUrl = it }, Modifier.fillMaxWidth(), singleLine = true,
                    label = { Text("Remote HTTPS URL") }, placeholder = { Text("https://beelzebub.<tailnet>.ts.net") })
                OutlinedTextField(password, { password = it }, Modifier.fillMaxWidth(), singleLine = true,
                    label = { Text("Password") }, visualTransformation = PasswordVisualTransformation())
                Button(enabled = !authBusy && password.isNotEmpty(), onClick = ::signIn) { Text("Sign In") }
                authStatus?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                TextButton(onClick = { onCfg(cfg.copy(useRemote = false)) }) { Text("Use Home LAN instead") }
            }
        }
        return
    }

    if (dashboardOpen) {
        DashboardScreen(cfg, initialTab, token) { dashboardOpen = false }
        return
    }

    if (voiceOpen) {
        VoiceModeOverlay(repo, options) { voiceOpen = false }
        return
    }

    ModalNavigationDrawer(
        drawerState = drawer,
        gesturesEnabled = drawer.isOpen,
        drawerContent = {
            ModalDrawerSheet(Modifier.widthIn(max = 340.dp), windowInsets = WindowInsets(0, 0, 0, 0)) {
                Column(
                    Modifier.fillMaxHeight().statusBarsPadding().navigationBarsPadding().imePadding()
                        .verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    FilledTonalButton(
                        enabled = !sessionLocked,
                        onClick = {
                            speechJob?.let(repo::stopPlayback)
                            repo.newSession()
                            scope.launch { drawer.close() }
                        },
                    ) { Icon(Icons.Default.Add, null); Spacer(Modifier.width(6.dp)); Text("New chat") }
                    FilledTonalButton(onClick = {
                        initialTab = DashboardTab.AutoPilot
                        dashboardOpen = true
                        scope.launch { drawer.close() }
                    }) { Icon(Icons.Default.Dashboard, null); Spacer(Modifier.width(6.dp)); Text("Dashboards (AutoPilot & Handoffs)") }
                    state.sessions.forEach { saved ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            NavigationDrawerItem(
                                label = { Text(saved.title, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                                selected = saved.id == session.id,
                                onClick = {
                                    if (!sessionLocked) {
                                        speechJob?.let(repo::stopPlayback)
                                        repo.selectSession(saved.id)
                                        scope.launch { drawer.close() }
                                    }
                                },
                                modifier = Modifier.weight(1f),
                            )
                            IconButton(enabled = !sessionLocked, onClick = { deleting = saved.id }) {
                                Icon(Icons.Default.DeleteOutline, "Delete ${saved.title}", Modifier.size(19.dp))
                            }
                        }
                    }
                    HorizontalDivider(Modifier.padding(vertical = 8.dp), color = ChatHairline)
                    Text("Settings", style = MaterialTheme.typography.titleMedium)
                    Text("Effort", color = MaterialTheme.colorScheme.secondary)
                    Effort.ALL.chunked(2).forEach { row ->
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            row.forEach { choice ->
                                FilterChip(selected = effort == choice, onClick = { effort = choice },
                                    label = { Text(choice) })
                            }
                        }
                    }
                    Text("Terseness ${"%.1f".format(terse)}")
                    Slider(value = terse, onValueChange = { terse = it }, valueRange = 0f..2f)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text("Language")
                        listOf(Lang.EN, Lang.IT).forEach { choice ->
                            FilterChip(selected = lang == choice, onClick = { lang = choice },
                                label = { Text(choice.uppercase()) })
                        }
                    }
                    Text("Connection mode", color = MaterialTheme.colorScheme.secondary)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(selected = !cfg.useRemote, onClick = { onCfg(cfg.copy(useRemote = false)) },
                            label = { Text("Home LAN") })
                        FilterChip(selected = cfg.useRemote, onClick = {
                            val url = remoteUrl.trim().trimEnd('/')
                            if (EndpointConfig.isAllowedRemoteUrl(url)) onCfg(cfg.copy(remoteUrl = url, useRemote = true))
                            else authStatus = "Enter an https:// remote URL first"
                        }, label = { Text("Away (HTTPS)") })
                    }
                    Text("Remote access", color = MaterialTheme.colorScheme.secondary)
                    OutlinedTextField(remoteUrl, { remoteUrl = it }, Modifier.fillMaxWidth(), singleLine = true,
                        label = { Text("Remote HTTPS URL (Tailscale Funnel)") },
                        placeholder = { Text("https://beelzebub.<tailnet>.ts.net") })
                    OutlinedTextField(password, { password = it }, Modifier.fillMaxWidth(), singleLine = true,
                        label = { Text("Password") }, visualTransformation = PasswordVisualTransformation())
                    Row {
                        TextButton(enabled = !authBusy && password.isNotEmpty(), onClick = ::signIn) { Text("Sign In") }
                        TextButton(enabled = !token.isNullOrBlank(), onClick = ::signOut) { Text("Sign Out") }
                    }
                    authStatus?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("Lock app on launch", Modifier.weight(1f))
                        Switch(checked = lockOnLaunch, onCheckedChange = onLockOnLaunch)
                    }
                    OutlinedTextField(
                        host, { host = it; connectionStatus = null },
                        Modifier.fillMaxWidth(), label = { Text("LAN host") }, singleLine = true,
                        enabled = !testing && !upgrading && !sessionLocked,
                    )
                    Row {
                        TextButton(enabled = !testing && !upgrading && !sessionLocked, onClick = {
                            selectedEndpoint()?.let(onCfg)
                        }) { Text("Save") }
                        TextButton(enabled = !testing, onClick = {
                            val endpoint = selectedEndpoint() ?: return@TextButton
                            testing = true
                            connectionStatus = "Testing…"
                            scope.launch {
                                try {
                                    connectionStatus = withContext(Dispatchers.IO) { repo.testConnection(endpoint) }
                                } catch (error: CancellationException) {
                                    throw error
                                } catch (error: Exception) {
                                    connectionStatus = "Connection failed: ${error.message}"
                                } finally {
                                    testing = false
                                }
                            }
                        }) { Text("Test") }
                    }
                    connectionStatus?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                    HorizontalDivider(Modifier.padding(vertical = 8.dp), color = ChatHairline)
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("1-Tap Upgrade", style = MaterialTheme.typography.titleSmall)
                            Text("Installed v${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.bodySmall)
                            availableUpgrade?.let { Text("Available v${it.versionName}", style = MaterialTheme.typography.bodySmall) }
                        }
                        TextButton(enabled = !upgrading, onClick = ::upgrade) { Text("Upgrade") }
                    }
                    upgradeStatus?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                }
            }
        },
    ) {
        Surface(color = MaterialTheme.colorScheme.background) {
            Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding()) {
                TopAppBar(
                    title = {
                        Column {
                            Text("Beelzebub", maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Text(effort, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = { focus.clearFocus(); scope.launch { drawer.open() } }) {
                            Icon(Icons.Default.Menu, "Open chat menu")
                        }
                    },
                    actions = {
                        availableUpgrade?.let {
                            AssistChip(onClick = { focus.clearFocus(); scope.launch { drawer.open() } },
                                label = { Text("Update") }, trailingIcon = {
                                    Icon(Icons.Default.SystemUpdate, "v${it.versionName} available", Modifier.size(16.dp))
                                })
                        }
                        IconButton(onClick = { focus.clearFocus(); dashboardOpen = true }) {
                            Icon(Icons.Default.Dashboard, "Open dashboards")
                        }
                        IconButton(enabled = !sessionLocked, onClick = ::requestVoice) {
                            Icon(Icons.Default.GraphicEq, "Conversational voice mode")
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
                    windowInsets = WindowInsets(0, 0, 0, 0),
                )

                val messages = session.messages
                if (messages.isEmpty()) {
                    Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                        Text("How can I help?", style = MaterialTheme.typography.headlineSmall)
                    }
                } else {
                    val listState = rememberLazyListState()
                    LaunchedEffect(session.id, messages.size, messages.last().text) {
                        listState.scrollToItem(0)
                    }
                    LazyColumn(
                        Modifier.weight(1f).fillMaxWidth(), state = listState, reverseLayout = true,
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(20.dp),
                    ) {
                        items(messages.asReversed(), key = { it.id }) { message ->
                            ChatRow(
                                message, state.streamingId == message.id, speakingId == message.id,
                                canSpeak = !sessionLocked,
                                onFeedback = { signal -> scope.launch { repo.feedback(session.id, message, signal) } },
                                onSpeak = {
                                    val stopping = speakingId == message.id
                                    speechJob?.let(repo::stopPlayback)
                                    if (!stopping) {
                                        speakingId = message.id
                                        speechJob = scope.launch {
                                            try {
                                                repo.speak(message)
                                            } catch (error: CancellationException) {
                                                throw error
                                            } catch (error: Exception) {
                                                repo.reportError("Speech failed: ${error.message}")
                                            } finally {
                                                if (speakingId == message.id) speakingId = null
                                            }
                                        }
                                    }
                                },
                            )
                        }
                    }
                }

                (pttStatus ?: state.error)?.let {
                    Text(it, Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                        color = if (pttStatus == null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.secondary,
                        style = MaterialTheme.typography.bodySmall)
                }
                val microphone = Modifier.pointerInput(context) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        if (!hasMicrophone()) {
                            permissionForVoice = false
                            microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                            return@awaitEachGesture
                        }
                        val released = CompletableDeferred<Boolean>()
                        startPtt(released)
                        try {
                            val up = waitForUpOrCancellation()
                            up?.consume()
                            released.complete(up != null)
                        } finally {
                            released.complete(false)
                        }
                    }
                }
                Composer(
                    prompt, { prompt = it }, attachment?.name, microphone, picking,
                    streaming = state.streamingId != null, busy = pttJob != null || picking,
                    onAttach = { picker.launch(arrayOf("image/*", "application/pdf")) },
                    onRemove = { attachment = null },
                    onStop = { chatJob?.let(repo::interrupt) },
                    onVoice = ::requestVoice,
                    onSend = {
                        if (chatJob?.isActive != true) {
                            val turn = options.copy(prompt = prompt)
                            val file = attachment
                            prompt = ""
                            attachment = null
                            speechJob?.let(repo::stopPlayback)
                            chatJob = scope.launch { repo.send(turn, file) }
                        }
                    },
                )
            }
        }
    }

    deleting?.let { id ->
        AlertDialog(
            onDismissRequest = { deleting = null },
            title = { Text("Delete this chat?") },
            confirmButton = {
                TextButton(enabled = !sessionLocked, onClick = {
                    speechJob?.let(repo::stopPlayback)
                    repo.deleteSession(id)
                    deleting = null
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { deleting = null }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun ChatRow(
    message: ChatMessage, streaming: Boolean, speaking: Boolean, canSpeak: Boolean,
    onFeedback: (String) -> Unit, onSpeak: () -> Unit,
) {
    if (message.user) {
        Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterEnd) {
            Surface(Modifier.fillMaxWidth(0.85f).wrapContentWidth(Alignment.End),
                color = ChatPill, shape = RoundedCornerShape(22.dp)) {
                Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                    message.attachment?.let {
                        Surface(color = MaterialTheme.colorScheme.surface, shape = CircleShape) {
                            Text(it, Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                                maxLines = 1, overflow = TextOverflow.Ellipsis,
                                style = MaterialTheme.typography.labelMedium)
                        }
                    }
                    if (message.text.isNotBlank()) Text(message.text, style = MaterialTheme.typography.bodyLarge)
                }
            }
        }
    } else {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            val info = listOfNotNull(message.role.takeUnless { it == "unknown" }, message.latencyMs?.let { "$it ms" })
            if (info.isNotEmpty()) {
                Surface(shape = CircleShape, color = MaterialTheme.colorScheme.surface, border = BorderStroke(1.dp, ChatHairline)) {
                    Text(info.joinToString(" · "), Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                        color = MaterialTheme.colorScheme.secondary, style = MaterialTheme.typography.labelSmall)
                }
            }
            if (message.text.isNotBlank()) MarkdownText(message.text)
            else if (streaming) Text("Thinking…", color = MaterialTheme.colorScheme.secondary)
            if (!streaming && message.text.isNotBlank()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    CopyButton(message.text)
                    listOf(Feedback.ACCEPT, Feedback.REJECT).forEach { signal ->
                        val up = signal == Feedback.ACCEPT
                        val selected = message.feedback == signal
                        IconToggleButton(selected, onCheckedChange = { onFeedback(signal) }) {
                            Icon(
                                if (up) Icons.Default.ThumbUp else Icons.Default.ThumbDown,
                                if (up) "Thumbs up" else "Thumbs down",
                                Modifier.size(19.dp),
                                tint = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary,
                            )
                        }
                    }
                    IconButton(enabled = canSpeak || speaking, onClick = onSpeak) {
                        Icon(if (speaking) Icons.Default.Stop else Icons.AutoMirrored.Filled.VolumeUp,
                            if (speaking) "Stop speaking" else "Speak reply", Modifier.size(19.dp),
                            tint = if (speaking) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary)
                    }
                }
            }
        }
    }
}

@Composable
private fun Composer(
    prompt: String, onPrompt: (String) -> Unit, filename: String?, microphone: Modifier, picking: Boolean,
    streaming: Boolean, busy: Boolean, onAttach: () -> Unit, onRemove: () -> Unit,
    onStop: () -> Unit, onVoice: () -> Unit, onSend: () -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 10.dp)) {
        if (filename != null || picking) {
            InputChip(
                selected = false, onClick = onRemove, enabled = !picking,
                label = { Text(filename ?: "Loading attachment…", maxLines = 1, overflow = TextOverflow.Ellipsis) },
                leadingIcon = { Icon(Icons.Default.AttachFile, null, Modifier.size(16.dp)) },
                trailingIcon = if (picking) null else {
                    { Icon(Icons.Default.Close, "Remove attachment", Modifier.size(16.dp)) }
                },
            )
        }
        Surface(color = ChatPill, shape = RoundedCornerShape(27.dp), border = BorderStroke(1.dp, ChatHairline)) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 2.dp),
                verticalAlignment = Alignment.Bottom,
            ) {
                IconButton(enabled = !busy && !streaming, onClick = onAttach) { Icon(Icons.Default.Add, "Attach image or PDF") }
                BasicTextField(
                    value = prompt, onValueChange = onPrompt, modifier = Modifier.weight(1f)
                        .padding(vertical = 13.dp),
                    textStyle = MaterialTheme.typography.bodyLarge.copy(color = MaterialTheme.colorScheme.onSurface),
                    cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                    minLines = 1, maxLines = 5,
                    decorationBox = { inner ->
                        Box {
                            if (prompt.isEmpty()) Text("Message Beelzebub...", maxLines = 1,
                                overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.secondary)
                            inner()
                        }
                    },
                )
                Box((if (streaming || picking) Modifier else microphone).size(48.dp), contentAlignment = Alignment.Center) {
                    Icon(Icons.Default.Mic, "Hold to talk", tint = MaterialTheme.colorScheme.secondary)
                }
                val send = prompt.isNotBlank() || filename != null
                FilledIconButton(
                    enabled = streaming || !busy,
                    onClick = when {
                        streaming -> onStop
                        send -> onSend
                        else -> onVoice
                    },
                ) {
                    when {
                        streaming -> Icon(Icons.Default.Stop, "Stop response")
                        send -> Icon(Icons.Rounded.ArrowUpward, "Send message")
                        else -> Icon(Icons.Default.GraphicEq, "Conversational voice mode")
                    }
                }
            }
        }
    }
}

private fun readAttachment(context: android.content.Context, uri: Uri): ChatAttachment {
    val resolver = context.contentResolver
    val mime = resolver.getType(uri) ?: throw IOException("Unknown attachment type")
    AttachmentRules.validate(mime, 1)
    val name = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
        if (it.moveToFirst()) it.getString(0) else null
    } ?: "Attachment"
    val bytes = resolver.openInputStream(uri)?.use { input ->
        val output = ByteArrayOutputStream()
        val buffer = ByteArray(8192)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            if (output.size() + count > AttachmentRules.MAX_BYTES) throw IOException("Attachment exceeds 20 MB")
            output.write(buffer, 0, count)
        }
        output.toByteArray()
    } ?: throw IOException("Cannot read attachment")
    AttachmentRules.validate(mime, bytes.size.toLong())
    return ChatAttachment(name, mime, bytes)
}
