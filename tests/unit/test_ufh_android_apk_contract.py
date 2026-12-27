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


def _kt(rel: str) -> str:
    return (KT / rel).read_text()


def test_g41_schemas_align_with_server():
    s = _kt("transport/ApiSchemas.kt")
    for key in ("routing_effort", "x_terseness_scale", "x_verbosity", "language", "session_id", "cancel_token"):
        assert f'"{key}"' in s
    assert "val terseness: Double = 0.0" in s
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
    assert '"unknown"' in _kt("transport/SseChatClient.kt")


def test_g42_manifest_and_nsc():
    m = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    perms = {p.get(ANS + "name") for p in m.findall("uses-permission")}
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
        if p.suffix in {".kt", ".kts", ".properties", ".pro", ".xml"}:
            assert not bad.search(p.read_text()), p


def test_runtime_microphone_permission_and_window_insets():
    screen = _kt("ui/ChatScreen.kt")
    assert "LocalContext.current" in screen
    assert "ActivityResultContracts.RequestPermission()" in screen
    press = screen.split("awaitEachGesture {", 1)[1]
    assert "ContextCompat.checkSelfPermission(" in press
    assert "== PackageManager.PERMISSION_GRANTED" in press
    denied = press.split("if (!granted)", 1)[1]
    assert denied.index("microphonePermission.launch(Manifest.permission.RECORD_AUDIO)") < denied.index(
        "return@awaitEachGesture"
    ) < denied.index("repo.pttPress()")
    assert "Modifier.fillMaxWidth().height(52.dp).pointerInput(Unit)" in screen
    assert "awaitFirstDown(requireUnconsumed = false)" in press
    assert "down.consume()" in press and "waitForUpOrCancellation()" in press
    assert "scope.async(Dispatchers.IO) { repo.pttPress() }" in press
    assert "Microphone permission required for push-to-talk" in screen
    assert "Modifier.fillMaxSize().safeDrawingPadding().imePadding().padding(12.dp)" in screen
    assert "verticalScroll(rememberScrollState())" in screen
    assert "enableEdgeToEdge()" in _kt("ui/MainActivity.kt")
    manifest = ET.parse(PROJ / "app/src/main/AndroidManifest.xml").getroot()
    assert manifest.find("application/activity").get(ANS + "windowSoftInputMode") == "adjustResize"


def test_g43_gradle_and_layout():
    for f in ("settings.gradle.kts", "build.gradle.kts", "gradle.properties", "app/build.gradle.kts", "app/proguard-rules.pro"):
        assert (PROJ / f).is_file()
    assert "org.gradle.caching=false" in (PROJ / "gradle.properties").read_text()
    deps = (PROJ / "app/build.gradle.kts").read_text()
    assert re.search(r"^\s*versionCode = 3$", deps, re.M)
    assert re.search(r'^\s*versionName = "0\.1\.2"$', deps, re.M)
    assert "okhttp:4.12.0" in deps and "compose-bom:2024.06.00" in deps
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
    assert "Server unreachable" in r and "catch (t: Throwable)" in r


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
    assert 'snapshot.getBoolean("final")) return snapshot.getString("text")' in voice
    assert 'JSONObject().put("input", text).put("language", language)' in voice
    assert "cfg().ttsBase + Paths.TTS_SPEECH" in voice
    assert 'UFH_CANCEL = "/v1/ufh/cancel"' in schemas
    barge_in = voice.split("fun bargeIn", 1)[1]
    assert barge_in.index("stopPlayback()") < barge_in.index("it.cancel()")
    assert barge_in.index("it.cancel()") < barge_in.index("cfg().apiBase + Paths.UFH_CANCEL")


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
    for tok in ("Paths.UFH_FEEDBACK", "voice.bargeIn", "player.stopAndFlush", "fun attach", "fun pttPress", "fun pttRelease"):
        assert tok in r
    c = _kt("ui/ChatScreen.kt")
    assert not re.search(r"Button\(onClick = \{\s*\}\)\s*\{\s*Text\(", c)
    for tok in ("repo.feedback(", "repo.cancel()", "repo.pttPress()", "repo.pttRelease(", "repo.attach(", "picker.launch"):
        assert tok in c


def test_recording_is_uploaded_as_wav():
    recorder = _kt("audio/PushToTalkRecorder.kt")
    assert "WAV_HEADER_BYTES = 44" in recorder and "RATE = 16000" in recorder
    assert "fun pcm16ToWav(pcm: ByteArray, sampleRate: Int = RATE): ByteArray" in recorder
    assert "pcm16ToWav(out.toByteArray())" in recorder
    for marker in ('"RIFF"', '"WAVEfmt "', '"data"', "ByteOrder.LITTLE_ENDIAN"):
        assert marker in recorder
    repo = _kt("repo/ChatRepository.kt")
    assert "wav.size <= 44" in repo and "voice.transcribe(wav, language)" in repo


def test_host_settings_persist_and_test_connection():
    activity = _kt("ui/MainActivity.kt")
    assert 'getSharedPreferences("ufh_settings", MODE_PRIVATE)' in activity
    assert 'getString("host", null)?.trim()' in activity
    assert 'putString("host", it.host.trim()).apply()' in activity
    assert '"192.168.2.121"' in activity
    screen = _kt("ui/ChatScreen.kt")
    assert 'Text("host: ${cfg.host}"' in screen and 'Text("Test")' in screen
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
    upgrade_button = screen.split('Text("Settings")', 1)[1].split('Text("host:', 1)[0]
    assert '?: "Upgrade"' in upgrade_button and '"Upgrade v' in upgrade_button
    assert upgrade_button.index("AppUpdater.checkLatest") < upgrade_button.index("AppUpdater.downloadAndVerify")
    assert upgrade_button.index("AppUpdater.downloadAndVerify") < upgrade_button.index("AppUpdater.launchInstall")
