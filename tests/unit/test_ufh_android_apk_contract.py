"""UFH-ANDROID-INTRANET-APK-1 offline contract tests (no JDK/Android SDK needed)."""
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from src.api.models.requests import ChatRequest
from src.voice.tts_text_normalize import normalize_for_tts

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT / "clients/android/ufh-intranet"
KT = PROJ / "app/src/main/kotlin/org/epyc/ufh"
INSTALL = ROOT / "scripts/android/install.sh"
ANS = "{http://schemas.android.com/apk/res/android}"
TNS = "{http://schemas.android.com/tools}"


def _kt(rel: str) -> str:
    return (KT / rel).read_text()


def test_g41_schemas_align_with_server():
    s = _kt("transport/ApiSchemas.kt")
    for key in ("routing_effort", "x_terseness_scale", "x_verbosity", "language", "session_id", "cancel_token"):
        assert f'"{key}"' in s
    assert "val terseness: Double = 0.0" in s
    chat_json = s.split("data class ChatTurn(", 1)[1].split("data class VoiceTurn(", 1)[0]
    assert 'put("real_mode", true)' in chat_json
    assert 'put("mock_mode", false)' in chat_json
    fields = ChatRequest.model_fields
    assert {"routing_effort", "x_verbosity", "session_id", "image_base64"} <= set(fields)
    for e in ("ultra_fast", "fast", "balanced", "quality"):
        assert f'"{e}"' in s
    assert 'EN = "en"' in s and 'IT = "it"' in s
    up = _kt("transport/AttachmentUploader.kt")
    for f in ("file", "output_format", "max_pages", "extract_figures", "describe_figures"):
        assert f'"{f}"' in s
    assert "MultipartFields.FILE" in up
    assert 'DEFAULT_API_PORT = 8000' in _kt("transport/EndpointConfig.kt")
    for f in ("accept", "reject", "revise"):
        assert f'"{f}"' in s
    sse = _kt("transport/SseChatClient.kt")
    for marker in (
        '"unknown"', 'SseEvents.TOKEN -> j.optString("content")',
        'SseEvents.FINAL -> j.optString("answer")', 'parseRole(j.optString("role"))',
        'j.optLong("elapsed_ms", -1)',
    ):
        assert marker in sse


def test_g42_manifest_and_nsc():
    m = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    declarations = m.findall("uses-permission")
    removed = {p.get(ANS + "name") for p in declarations if p.get(TNS + "node") == "remove"}
    assert removed == {"${applicationId}.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION"}
    perms = {p.get(ANS + "name") for p in declarations} - removed
    assert perms == {
        "android.permission.INTERNET",
        "android.permission.RECORD_AUDIO",
        "android.permission.REQUEST_INSTALL_PACKAGES",
    }
    app = m.find("application")
    assert app.get(ANS + "allowBackup") == "false"
    assert app.get(ANS + "usesCleartextTraffic") == "false"
    assert app.get(ANS + "networkSecurityConfig") == "@xml/network_security_config"
    n = ET.parse(PROJ / "app/src/main/res/xml/network_security_config.xml").getroot()
    assert n.find("base-config").get("cleartextTrafficPermitted") == "false"
    cleartext = n.find("domain-config")
    assert cleartext.get("cleartextTrafficPermitted") == "true"
    domains = {d.text: d.get("includeSubdomains") for d in cleartext.findall("domain")}
    assert domains == {
        "localhost": "false",
        "127.0.0.1": "false",
        "192.168.2.121": "false",
        "192.168.2.123": "false",
        "beelzebub.local": "true",
        "beelzebub.ts.net": "true",
    }
    bad = re.compile(r"firebase|play-services|gms|crashlytics|analytics|sentry|agpl|cc-by-nc|mitnc", re.I)
    for p in PROJ.rglob("*"):
        if {"build", ".gradle"} & set(p.relative_to(PROJ).parts):
            continue
        if p.name in {"SensitiveSurfaceFilter.kt", "CuaSenseTest.kt"}:  # on-device denylist legitimately names blocked packages
            continue
        if p.suffix in {".kt", ".kts", ".properties", ".pro", ".xml"}:
            assert not bad.search(p.read_text()), p


def test_runtime_microphone_permission_and_window_insets():
    screen = _kt("ui/ChatScreen.kt")
    assert "LocalContext.current" in screen
    assert "ActivityResultContracts.RequestPermission()" in screen
    press = screen.split("awaitEachGesture {", 1)[1]
    assert "ContextCompat.checkSelfPermission(" in screen
    assert "== PackageManager.PERMISSION_GRANTED" in screen
    denied = press.split("if (!hasMicrophone())", 1)[1]
    assert denied.index("microphonePermission.launch(Manifest.permission.RECORD_AUDIO)") < denied.index(
        "return@awaitEachGesture"
    ) < denied.index("startPtt(released)")
    assert "awaitFirstDown(requireUnconsumed = false)" in press
    assert "down.consume()" in press and "waitForUpOrCancellation()" in press
    assert "withContext(Dispatchers.IO) { recorder.start()" in screen
    assert "withContext(NonCancellable + Dispatchers.IO) { recorder.stop() }" in screen
    assert "if (granted && permissionForVoice) openVoice()" in screen
    for modifier in ("statusBarsPadding()", "navigationBarsPadding()", "imePadding()"):
        assert modifier in screen
    assert "enableEdgeToEdge()" in _kt("ui/MainActivity.kt")
    manifest = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    assert manifest.find("application/activity").get(ANS + "windowSoftInputMode") == "adjustResize"


def test_g43_gradle_and_layout():
    for f in ("settings.gradle.kts", "build.gradle.kts", "gradle.properties", "app/build.gradle.kts", "app/proguard-rules.pro"):
        assert (PROJ / f).is_file()
    assert "org.gradle.caching=false" in (PROJ / "gradle.properties").read_text()
    deps = (PROJ / "app/build.gradle.kts").read_text()
    assert re.search(r"^\s*versionCode = 7$", deps, re.M)
    assert re.search(r'^\s*versionName = "0\.2\.3"$', deps, re.M)
    assert "okhttp:4.12.0" in deps and "compose-bom:2024.06.00" in deps
    assert 'implementation("androidx.compose.material:material-icons-extended")' in deps
    assert not re.search(r':\+"|latest\.release', deps)
    for d in ("ui", "repo", "transport", "audio"):
        assert (KT / d).is_dir()
    assert "100.64" in (PROJ / "README.md").read_text() or "Apache-2.0" in (PROJ / "README.md").read_text()


def _run(*args):
    return subprocess.run(["bash", str(INSTALL), *args], capture_output=True, text=True, cwd=ROOT)


def test_g44_install_script():
    assert subprocess.run(["bash", "-n", str(INSTALL)]).returncode == 0
    usb = _run("--dry-run")
    assert usb.returncode == 0 and "adb install -r" in usb.stdout
    lan = _run("--dry-run", "--host", "192.168.1.50:5555")
    assert lan.returncode == 0 and "adb connect 192.168.1.50:5555" in lan.stdout
    pub = _run("--dry-run", "--host", "8.8.8.8:5555")
    assert pub.returncode != 0 and "refusing" in pub.stderr


def test_g45_repository_backoff_and_error_state():
    r = _kt("repo/ChatRepository.kt")
    assert "BACKOFF_CAP_MS = 8000L" in r and "MAX_RETRIES" in r and "1000L shl attempt" in r
    assert "Server unreachable" in r and "catch (error: IOException)" in r


def test_g46_server_side_italian_tts_normalization():
    text = "Il router wifi a 2.4Ghz, nel 1963, con pH 7."
    it = normalize_for_tts(text, "it")
    assert it != text and "1963" not in it and "2.4Ghz" not in it
    en = "The router runs at 2.4Ghz in 1963 with pH 7."
    assert normalize_for_tts(en, "en") == normalize_for_tts(en, "en", normalize=False, respell=False) == en
    for p in KT.rglob("*.kt"):
        assert not re.search(r"normalize\w*tts|normalizeItalian|respell", p.read_text(), re.I), p


def test_endpoint_lan_helper_semantics():
    src = _kt("transport/EndpointConfig.kt")
    assert "o[0] == 10" in src and "in 16..31" in src and "192" in src and "in 64..127" in src


def test_option_a_voice_transport():
    schemas = _kt("transport/ApiSchemas.kt")
    voice = _kt("transport/VoiceStreamClient.kt")
    endpoints = _kt("transport/EndpointConfig.kt")
    assert "DEFAULT_STT_PORT = 9000" in endpoints
    assert "DEFAULT_TTS_PORT = 9002" in endpoints
    assert 'TTS_SPEECH = "/v1/audio/speech"' in schemas
    assert 'STT_TRANSCRIPTIONS = "/v1/audio/transcriptions"' in schemas
    assert 'OPTION_A = "nemotron_3_5_q8:1120"' in schemas
    assert '"/inference"' not in schemas + voice and "STT_INFERENCE" not in voice
    assert "cfg().sttBase + Paths.STT_TRANSCRIPTIONS" in voice
    assert 'addFormDataPart("language", language)' in voice
    assert 'addFormDataPart("model", SttModels.OPTION_A)' in voice
    assert "language == Lang.EN || language == Lang.IT" in voice
    assert 'addFormDataPart("stream", "true")' in voice
    assert 'snapshot.getBoolean("final")) return@consume text' in voice
    assert 'snapshot.getString("text")' in voice
    assert "invokeOnCancellation { cancel() }" in _kt("transport/CallResponse.kt")
    assert 'JSONObject().put("input", text).put("language", language)' in voice
    assert "cfg().ttsBase + Paths.TTS_SPEECH" in voice
    assert 'UFH_CANCEL = "/v1/ufh/cancel"' in schemas
    barge_in = voice.split("fun bargeIn", 1)[1]
    assert barge_in.index("stopPlayback()") < barge_in.index("cancelRequests()")
    assert barge_in.index("cancelRequests()") < barge_in.index("cfg().apiBase + Paths.UFH_CANCEL")


def test_wiring_feedback_cancel_and_buttons():
    s = _kt("transport/ApiSchemas.kt")
    assert '"/v1/ufh/feedback"' in s and '"/v1/ufh/cancel"' in s
    for k in ("turn_id", "actor", "revised_text", "cancel_token", "x_terseness_scale", "routing_effort"):
        assert f'"{k}"' in s
    for sig in ("accept", "reject", "revise", "regenerate", "effort_change"):
        assert f'"{sig}"' in s
    assert '"/chat/reward"' not in s
    v = _kt("transport/VoiceStreamClient.kt")
    assert "Paths.UFH_CANCEL" in v and v.index("stopPlayback()") < v.index("Paths.UFH_CANCEL")
    r = _kt("repo/ChatRepository.kt")
    for tok in ("Paths.UFH_FEEDBACK", "voice.bargeIn", "player?.stopAndFlush", "fun attach", "job.cancel()"):
        assert tok in r
    c = _kt("ui/ChatScreen.kt")
    assert not re.search(r"Button\(onClick = \{\s*\}\)\s*\{\s*Text\(", c)
    for tok in ("repo.feedback(session.id, message", "repo::interrupt", "repo.transcribe(", "picker.launch", "repo.send(turn, file)"):
        assert tok in c


def test_recording_is_uploaded_as_wav():
    recorder = _kt("audio/PushToTalkRecorder.kt")
    assert "WAV_HEADER_BYTES = 44" in recorder and "RATE = 16000" in recorder
    assert "fun pcm16ToWav(pcm: ByteArray, sampleRate: Int = RATE): ByteArray" in recorder
    assert "pcm16ToWav(out.toByteArray())" in recorder
    for marker in ('"RIFF"', '"WAVEfmt "', '"data"', "ByteOrder.LITTLE_ENDIAN"):
        assert marker in recorder
    repo = _kt("repo/ChatRepository.kt")
    assert "wav.size > 44" in _kt("ui/ChatScreen.kt")
    assert "voice.transcribe(wav, language, onPartial)" in repo
    assert "PushToTalkRecorder.pcm16ToWav" in _kt("audio/VadRecorder.kt")


def test_host_settings_persist_and_test_connection():
    activity = _kt("ui/MainActivity.kt")
    assert 'getSharedPreferences("ufh_settings", MODE_PRIVATE)' in activity
    assert 'getString("host", null)?.trim()' in activity
    assert 'putString("host", it.host.trim()).apply()' in activity
    assert '"192.168.2.121"' in activity
    screen = _kt("ui/ChatScreen.kt")
    assert 'Text("LAN host")' in screen and 'Text("Test")' in screen
    assert "val trimmedHost = host.trim()" in screen
    assert "withContext(Dispatchers.IO) { repo.testConnection(endpoint) }" in screen
    repo = _kt("repo/ChatRepository.kt")
    assert '"/v1/ufh/drawer/status"' in repo and '"Connected (200)"' in repo


def test_lan_apk_upgrade_contract():
    main = PROJ / "app/src/main"
    manifest = ET.parse(main / "AndroidManifest.xml").getroot()
    provider = manifest.find("application/provider")
    assert provider is not None
    assert provider.attrib == {
        ANS + "name": "androidx.core.content.FileProvider",
        ANS + "authorities": "${applicationId}.fileprovider",
        ANS + "exported": "false",
        ANS + "grantUriPermissions": "true",
    }
    assert provider.find("meta-data").attrib == {
        ANS + "name": "android.support.FILE_PROVIDER_PATHS",
        ANS + "resource": "@xml/file_paths",
    }
    paths = ET.parse(main / "res/xml/file_paths.xml").getroot()
    assert paths.tag == "paths"
    assert [(entry.tag, entry.attrib) for entry in paths] == [
        ("cache-path", {"name": "apk", "path": "updates/"}),
    ]

    schemas = _kt("transport/ApiSchemas.kt")
    assert 'UFH_APK_LATEST = "/v1/ufh/apk/latest"' in schemas
    assert 'UFH_APK_DOWNLOAD = "/v1/ufh/apk/download"' in schemas
    updater = _kt("transport/AppUpdater.kt")
    assert "cfg.apiBase + Paths.UFH_APK_LATEST" in updater
    assert "release.downloadPath != Paths.UFH_APK_DOWNLOAD" in updater
    assert "followRedirects(false)" in updater
    assert 'MessageDigest.getInstance("SHA-256")' in updater
    assert "digest.update(buffer, 0, count)" in updater
    mismatch = 'if (actualSha256 != release.sha256.lowercase()) throw IOException'
    assert updater.index(mismatch) < updater.index("partial.renameTo(apk)")
    assert "finally {" in updater and "partial.delete()" in updater
    assert "FileProvider.getUriForFile" in updater and "FLAG_GRANT_READ_URI_PERMISSION" in updater
    assert "canRequestPackageInstalls()" in updater and "ACTION_MANAGE_UNKNOWN_APP_SOURCES" in updater

    screen = _kt("ui/ChatScreen.kt")
    assert "LaunchedEffect(cfg.host)" in screen
    assert "it.versionCode > AppUpdater.currentVersionCode(context)" in screen
    assert 'Text("Update")' in screen and 'Text("1-Tap Upgrade"' in screen
    upgrade_button = screen.split("fun upgrade()", 1)[1].split("fun selectedEndpoint()", 1)[0]
    assert upgrade_button.index("AppUpdater.checkLatest") < upgrade_button.index("AppUpdater.downloadAndVerify")
    assert upgrade_button.index("AppUpdater.downloadAndVerify") < upgrade_button.index("AppUpdater.launchInstall")


def test_multi_session_markdown_chat_composer():
    screen = _kt("ui/ChatScreen.kt")
    for marker in (
        "ModalNavigationDrawer(", "repo.newSession()", "repo.selectSession(", "repo.deleteSession(",
        "LazyColumn(", "listState.scrollToItem(", "MarkdownText(message.text)", "IconToggleButton(",
        "repo.speak(message)", "BasicTextField(", "maxLines = 5", "Icons.Default.GraphicEq",
        'picker.launch(arrayOf("image/*", "application/pdf"))',
    ):
        assert marker in screen
    theme = _kt("ui/Theme.kt")
    assert "import androidx.compose.material3.darkColorScheme" in theme
    assert "MaterialTheme(" in theme
    history = _kt("repo/ChatHistory.kt")
    assert 'putString("chat_history"' in history and 'getString("chat_history"' in history
    markdown = _kt("ui/MarkdownText.kt")
    for marker in (
        "fun MarkdownText", "FontWeight.Bold", "FontStyle.Italic", "FontFamily.Monospace",
        'marker.startsWith("```")', "CopyButton(block.text", "setPrimaryClip(",
    ):
        assert marker in markdown


def test_hands_free_voice_loop_and_barge_in():
    overlay = _kt("ui/VoiceModeOverlay.kt")
    for marker in (
        "Canvas(", "animateFloatAsState", "vad.record(", "VoicePhase.Listening",
        "VoicePhase.Thinking", "VoicePhase.Speaking", "repo.transcribe(wav, voiceTurn.language)",
        "val reply = repo.send(", 'if (voiceTurn.routingEffort == "ultra_fast") "ultra_fast" else "fast"',
        "terseness = maxOf(voiceTurn.terseness, 1.0)", "delay(250)",
        "repo::interrupt", "DisposableEffect", "loopJob?.cancel()", "Tap orb to send now",
        "partial.collectAsState()", "MarkdownText(message.text)",
    ):
        assert marker in overlay
    vad = _kt("audio/VadRecorder.kt")
    for marker in (
        "AudioRecord.READ_NON_BLOCKING", "CALIBRATION_MS = 250", "TRAILING_SILENCE_MS = 650",
        "MAX_TURN_MS = 30_000", "maxOf(MIN_SPEECH_RMS, noiseFloor * 2.5f)",
        "record.release()", "sendNow.tryReceive()",
    ):
        assert marker in vad
    player = _kt("audio/StreamingAudioPlayer.kt")
    assert "rate: Int = 24000" in player and "AudioTrack.WRITE_NON_BLOCKING" in player
    stop = player.split("fun stopAndFlush()", 1)[1]
    assert stop.index("track.pause()") < stop.index("track.flush()")
    repo = _kt("repo/ChatRepository.kt")
    interrupt = repo.split("fun interrupt(", 1)[1].split("fun stopPlayback(", 1)[0]
    assert "stopPlayback = { player?.stopAndFlush() }" in interrupt
    assert "cancelRequests = { job.cancel() }" in interrupt


def test_pcm16_stream_alignment_buffering_and_fades():
    stream = _kt("transport/VoiceStreamClient.kt").split("suspend fun speak", 1)[1]
    for marker in (
        'put("voice", "beelzebub")', 'put("seed", 42)', "var hasCarry = false",
        "var carryByte: Byte = 0", "source.read(buffer, offset, 4096)",
        "if (hasCarry) buffer[0] = carryByte", "(totalBytes / 2) * 2",
        "carryByte = buffer[alignedBytes]", "onPcm(buffer, alignedBytes)",
    ):
        assert marker in stream

    player = _kt("audio/StreamingAudioPlayer.kt")
    for marker in (
        "maxOf(minBuf * 6, 48000)", "prebufferBytes = 4800",
        "bytesWritten >= prebufferBytes", "require(count % 2 == 0)",
        "fadeSamples = rate / 200", "fadeBytes = fadeSamples * 2",
        "pending.size - fadeBytes", "fadeIn(it)", "fun finishUtterance()",
        "samples - index - 1", "sample * gain / divisor",
    ):
        assert marker in player
    finish = player.split("fun finishUtterance()", 1)[1].split("private fun fadeIn", 1)[0]
    assert finish.index("writeFrames(ending)") < finish.index("track.play()")
    assert _kt("repo/ChatRepository.kt").count("playback.finishUtterance()") == 2


def test_conversational_voice_pipelines_sentences():
    overlay = _kt("ui/VoiceModeOverlay.kt")
    for marker in (
        "coroutineScope {", "Channel<String>(Channel.UNLIMITED)", "val ttsJob = launch",
        "repo.speakSentences(sentences, voiceTurn.language)", "sentences = sentences",
        "sentences.close()", "ttsJob.join()", "sentences.cancel()",
    ):
        assert marker in overlay
    assert overlay.index("val ttsJob = launch") < overlay.index("val reply = repo.send(")
    assert overlay.index("sentences.close()") < overlay.index("ttsJob.join()")

    repo = _kt("repo/ChatRepository.kt")
    for marker in (
        "sentences: SendChannel<String>?", "SseEvents.TOKEN -> appendAnswer(event.content)",
        "SseEvents.FINAL -> if (!hasAnswer) appendAnswer(event.content)",
        "SseEvents.TURN_START, SseEvents.TURN_END", "latencyMs = event.elapsedMs",
        r"char == '.' || char == '!' || char == '?' || char == '\n'",
        "sentenceBuffer.length >= 100 && char.isWhitespace()",
        "sentences.trySend(sentence)", "if (state.error == null) flushSentence()",
        "sentences: ReceiveChannel<String>", "for (sentence in sentences)",
        "voice.speak(sentence, language)", "playback.write(buffer, count)", "launch { onStarted() }",
    ):
        assert marker in repo


def test_dual_track_voice_wire_and_handoff():
    schemas = _kt("transport/ApiSchemas.kt")
    for path in ("converse", "events", "jobs"):
        assert f'UFH_VOICE_{path.upper()} = "/v1/ufh/voice/{path}"' in schemas
    for event in ("preamble", "escalation_started", "background_ready", "background_failed", "background_cancelled"):
        assert f'{event.upper()} = "{event}"' in schemas

    client = _kt("transport/SseChatClient.kt")
    converse = client.split("suspend fun converseStream", 1)[1].split("suspend fun observeVoiceEvents", 1)[0]
    assert "Paths.UFH_VOICE_CONVERSE" in converse
    assert "response.code == 404" in converse and "if (fallback) stream(turn)" in converse
    assert "turn.copy(verbosity = null, imageBase64 = null).toJson()" in converse
    assert "SseEvents.ESCALATION_STARTED" in converse
    assert converse.index("onEvent(VoiceConverseEvent(stream") < converse.index("!isHandoff &&")
    observer = client.split("suspend fun observeVoiceEvents", 1)[1].split("suspend fun cancelVoiceJob", 1)[0]
    for marker in (
        "Paths.UFH_VOICE_EVENTS", "addPathSegment(sessionId)", '.header("Accept", "text/event-stream")',
        "context.ensureActive()", "consume { response", "delay(backoffMs)", "coerceAtMost(8000L)",
    ):
        assert marker in observer
    cancel = client.split("suspend fun cancelVoiceJob", 1)[1]
    assert 'addPathSegment(jobId).addPathSegment("cancel")' in cancel
    assert "Paths.UFH_VOICE_JOBS" in cancel and ".post(" in cancel
    for field in ("job_id", "session_id", "spoken_summary", "full_answer", "error"):
        assert f'optString("{field}")' in client

    repo = _kt("repo/ChatRepository.kt")
    preamble = repo.split("SseEvents.PREAMBLE ->", 1)[1].split("SseEvents.TURN_START", 1)[0]
    assert preamble.index("appendAnswer(event.content)") < preamble.index("flushSentence()")
    handoff = repo.split("SseEvents.ESCALATION_STARTED", 1)[1].split("handleEvent(event.stream)", 1)[0]
    assert "handedOff = true" in handoff
    assert "foregroundCancel.compareAndSet(cancel, null)" in handoff
    assert "registerBackgroundJob(sid, BackgroundJob(" in handoff
    assert "!handedOff" in repo and "client.cancelVoiceJob(jobId)" in repo


def test_background_updates_queue_and_play():
    repo = _kt("repo/ChatRepository.kt")
    ready = repo.split("SseEvents.BACKGROUND_READY ->", 1)[1].split("SseEvents.BACKGROUND_FAILED ->", 1)[0]
    assert "messages = finished.messages + ChatMessage(" in ready
    assert "text = update.fullAnswer" in ready and "role = update.role" in ready
    assert "readyBackgroundQueue = finished.readyBackgroundQueue + update" in ready
    assert "activeBackgroundJobs = activeBackgroundJobs.filterNot" in repo
    assert "if (session.hasFinished(event.jobId))" in repo

    overlay = _kt("ui/VoiceModeOverlay.kt")
    for marker in (
        "repo.observeVoiceEvents(activeSessionId, currentTurn.language)", "voiceSessionId = activeSessionId",
        "session.activeBackgroundJobs", "session.readyBackgroundQueue", "repo.cancelVoiceJob(activeSessionId, job.jobId)",
        "observerJob?.cancel()", "stopVoice()", "requestedUpdate.value = update.jobId",
        "$label thinking…", "$label ready — tap to hear", "Update from the specialist:", "Update from the architect:",
        "Aggiornamento dallo specialista:", "Aggiornamento dall'architetto:",
        "Looking up...", "Sto cercando...", "Answer ready — tap to hear",
        "Risposta pronta — tocca per ascoltare", "Here's what I found:", "Ecco cosa ho trovato:",
        "updateCaption = update.role to summary", "repo.speak(ChatMessage(text = summary",
        "requestedUpdate.value != null || (!heardSpeech && readyUpdates().isNotEmpty())",
    ):
        assert marker in overlay
    vad = _kt("audio/VadRecorder.kt")
    assert vad.index("heardSpeech = true") < vad.index("if (yieldToUpdate(heardSpeech ||")


def test_cua_phase1_read_only_sense_contract():
    m = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    perms = {p.get(ANS + "name") for p in m.findall("uses-permission") if p.get(TNS + "node") != "remove"}
    assert len(perms) == 3  # zero added permissions
    svc = [s for s in m.find("application").findall("service")
           if s.get(ANS + "name") == "org.epyc.ufh.cua.UfhAccessibilityService"]
    assert len(svc) == 1
    assert svc[0].get(ANS + "permission") == "android.permission.BIND_ACCESSIBILITY_SERVICE"
    meta = svc[0].find("meta-data")
    assert meta.get(ANS + "name") == "android.accessibilityservice"
    assert meta.get(ANS + "resource") == "@xml/ufh_accessibility_service_config"
    cfg = ET.parse(PROJ / "app/src/main/res/xml/ufh_accessibility_service_config.xml").getroot()
    assert cfg.get(ANS + "canPerformGestures") == "true"  # Phase 2 guarded
    assert cfg.get(ANS + "canRetrieveWindowContent") == "true"
    cua = sorted((KT / "cua").glob("*.kt"))
    names = {f.name for f in cua}
    assert {"CuaSnapshot.kt", "SensitiveSurfaceFilter.kt", "GhostHighlightOverlay.kt",
            "SkyfallAxMatcher.kt", "UfhAccessibilityService.kt"} <= names
    for f in cua + [KT / "ui/VoiceModeOverlay.kt"]:
        if f.name == "AccessibilityActionDispatcher.kt":
            continue
        assert not re.search(r"dispatchGesture|performAction|performGlobalAction", f.read_text()), f
    assert "FLAG_NOT_TOUCHABLE" in (KT / "cua/GhostHighlightOverlay.kt").read_text()
    s = _kt("transport/ApiSchemas.kt")
    assert "/v1/cua/android/plan" in s and "AndroidCuaPlanRequest" in s and "AndroidCuaPlanResponse" in s
    gradle = (PROJ / "app/build.gradle.kts").read_text()
    assert not re.search(r"firebase|play-services|analytics|crashlytics", gradle, re.I)


def test_cua_phase2_guarded_exec_contract():
    m = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    perms = {p.get(ANS + "name") for p in m.findall("uses-permission") if p.get(TNS + "node") != "remove"}
    assert len(perms) == 3 and "android.permission.SYSTEM_ALERT_WINDOW" not in perms
    cfg = ET.parse(PROJ / "app/src/main/res/xml/ufh_accessibility_service_config.xml").getroot()
    assert cfg.get(ANS + "canPerformGestures") == "true"
    assert cfg.get(ANS + "canTakeScreenshot") == "true"
    ex = (KT / "cua/GuardedActionExecutor.kt").read_text()
    for sym in ("StaleScreenGenerationError", "EmergencyStopAbortedError", "AllowlistBlockedError",
                "ConfirmationRequiredError", "allowlistedPackages", "isHalted()", "SensitiveSurfaceFilter.evaluate"):
        assert sym in ex, sym
    assert "emptySet()" in ex
    assert "TYPE_ACCESSIBILITY_OVERLAY" in (KT / "cua/EmergencyStopOverlay.kt").read_text()
    assert "AtomicBoolean" in (KT / "cua/EmergencyStopOverlay.kt").read_text()
    sc = (KT / "cua/StagedConfirmationClient.kt").read_text()
    assert "voice" in sc and "button" in sc and "replayed" in sc and "expired" in sc
    fb = (KT / "cua/OptionalScreenshotFallback.kt").read_text()
    assert "optInEnabled: Boolean = false" in fb and "VERSION_CODES.R" in fb and "720" in fb
    s = _kt("transport/ApiSchemas.kt")
    assert "/v1/cua/android/confirm" in s and "/v1/cua/android/screenshot-fallback" in s
    for sym in ("AndroidCuaConfirmRequest", "AndroidCuaScreenshotFallbackResponse", "allowlistedPackages",
                "confirmationNonce", "requiresConfirmation"):
        assert sym in s, sym
    svc = (KT / "cua/UfhAccessibilityService.kt").read_text()
    assert "EmergencyStopOverlay" in svc and "GuardedActionExecutor" in svc
    assert "Phase 2" in svc


def test_cua_phase3_duplex_contract():
    m = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    perms = {p.get(ANS + "name") for p in m.findall("uses-permission") if p.get(TNS + "node") != "remove"}
    assert len(perms) == 3
    d = (KT / "cua/CuaDuplexController.kt").read_text()
    assert "optInEnabled: Boolean = false" in d and "isLanOrTailscaleHost" in d
    for sym in ("cancelledReqIds", "releaseActiveTouch()", "invalidateAll()", "barge_in_cancelled",
                "live_steering_applied", "turn_queued", "100", "ts.net", "MAX_IDLE_MS = 600_000L", "MAX_STEPS = 100"):
        assert sym in d, sym
    mon = (KT / "cua/ReactiveAxGuardMonitor.kt").read_text()
    for sym in ("dialog_appeared", "screen_unchanged", "step_ceiling_hit", "idle_timeout_hit", "wall_timeout_hit"):
        assert sym in mon, sym
    assert "SensitiveSurfaceFilter.evaluate" in (KT / "cua/AxTreeDeltaEncoder.kt").read_text()
    assert "fun invalidateAll()" in (KT / "cua/StagedConfirmationClient.kt").read_text()
    assert "fun releaseActiveTouch()" in (KT / "cua/AccessibilityActionDispatcher.kt").read_text()
    s = _kt("transport/ApiSchemas.kt")
    for p in ("session", "delta", "interrupt", "events", "close"):
        assert f"/v1/cua/android/duplex/{p}" in s
    assert "CuaDuplexController" in (KT / "ui/VoiceModeOverlay.kt").read_text()
    assert "mutableStateOf(false)" in (KT / "ui/VoiceModeOverlay.kt").read_text()
    assert "com.android.settings" not in d + mon
