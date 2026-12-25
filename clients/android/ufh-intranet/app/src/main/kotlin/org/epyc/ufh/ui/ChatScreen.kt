package org.epyc.ufh.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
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
    var hostErr by remember { mutableStateOf<String?>(null) }

    val ctx = LocalContext.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) scope.launch(Dispatchers.IO) {
            val mime = ctx.contentResolver.getType(uri) ?: "application/octet-stream"
            val bytes = ctx.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: ByteArray(0)
            repo.attach(uri.lastPathSegment ?: "attachment", mime, bytes)
        }
    }

    MaterialTheme { Column(Modifier.padding(12.dp)) {
        Row { AssistChip(onClick = {}, label = { Text("role: ${st.role}") })
            TextButton(onClick = { showSettings = true }) { Text("Settings") } }
        Row { Effort.ALL.forEach { e -> FilterChip(selected = effort == e, onClick = { effort = e }, label = { Text(e) }) } }
        Text("Terseness ${"%.1f".format(terse)}")
        Slider(value = terse, onValueChange = { terse = it }, valueRange = 0f..2f)
        Row { listOf(Lang.EN, Lang.IT).forEach { l -> FilterChip(selected = lang == l, onClick = { lang = l }, label = { Text(l.uppercase()) }) } }
        Text(st.text, Modifier.weight(1f))
        st.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Row { listOf(Feedback.ACCEPT, Feedback.REJECT, Feedback.REVISE).forEach { f -> TextButton(onClick = { scope.launch(Dispatchers.IO) { repo.feedback(f, if (f == Feedback.REVISE) prompt else null) } }) { Text(f) } } }
        OutlinedTextField(prompt, { prompt = it }, Modifier.fillMaxWidth())
        Row {
            Button(onClick = { scope.launch { withContext(Dispatchers.IO) {
                repo.send(ChatTurn(prompt, effort, terse.toDouble(), language = lang)) } } }) { Text("Send") }
            Button(onClick = { picker.launch("*/*") }) { Text("Attach") }
            Surface(tonalElevation = 4.dp, modifier = Modifier.padding(horizontal = 8.dp).pointerInput(Unit) {
                detectTapGestures(onPress = {
                    withContext(Dispatchers.IO) { repo.pttPress() }
                    tryAwaitRelease()
                    scope.launch(Dispatchers.IO) {
                        val said = repo.pttRelease()
                        if (said.isNotBlank()) { prompt = said
                            repo.send(ChatTurn(said, effort, terse.toDouble(), language = lang)); repo.speakAnswer() }
                    }
                })
            }) { Text(if (st.recording) "Release to send" else "Hold to talk", Modifier.padding(12.dp)) }
            Button(onClick = { scope.launch(Dispatchers.IO) { repo.cancel() } }) { Text("Cancel / barge-in") }
        }
    } }
    if (showSettings) AlertDialog(onDismissRequest = { showSettings = false },
        confirmButton = { TextButton(onClick = {
            if (EndpointConfig.isAllowedIntranetHost(host)) { onCfg(cfg.copy(host = host)); showSettings = false }
            else hostErr = "Host must be LAN/Tailscale" }) { Text("Save") } },
        title = { Text("LAN host") },
        text = { Column { OutlinedTextField(host, { host = it }); hostErr?.let { Text(it) } } })
}
