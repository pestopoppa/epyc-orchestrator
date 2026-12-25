# UFH Intranet Android Client (LAN-only, sideload)

Kotlin/Jetpack Compose client for the orchestrator (`:8000` API, `:9000` STT, `:9002` TTS).
LAN/Tailscale only: no public ingress, Firebase, Play Services, analytics/crash SDKs or cloud push.
Permissions: `INTERNET`, `RECORD_AUDIO` only. `allowBackup=false`, cleartext only to local domains
(RFC1918 / 100.64/10 ranges enforced in `EndpointConfig.isAllowedIntranetHost`).

## Layout (`org.epyc.ufh`)
`transport/` (EndpointConfig, ApiSchemas, SseChatClient, AttachmentUploader, VoiceStreamClient),
`audio/` (PushToTalkRecorder 16 kHz, StreamingAudioPlayer), `repo/` (DeviceTokenStore, ChatRepository
with 1/2/4/8 s backoff), `ui/` (MainActivity, ChatScreen). TTS text is sent raw with a `language` tag;
the server normalizes (no on-device normalizer).

## Build (host needs JDK 17 + Android SDK; not preinstalled here)
```
sudo apt install openjdk-17-jdk
# Android cmdline-tools -> $ANDROID_HOME/cmdline-tools/latest, then:
sdkmanager "platform-tools" "platforms;android-34" "build-tools;34.0.0"
cd clients/android/ufh-intranet
gradle wrapper --gradle-version 8.7   # one-time, generates ./gradlew
./gradlew assembleDebug
```
APK: `app/build/outputs/apk/debug/app-debug.apk`.

## Install
`scripts/android/install.sh [--apk PATH] [--host 192.168.1.50:5555] [--dry-run]`
(USB by default; `--host` must be RFC1918 or Tailscale CGNAT).

## Dependency licenses
| Dependency | Version | License |
|---|---|---|
| Compose BOM / ui / material3 | 2024.06.00 | Apache-2.0 |
| androidx.activity:activity-compose | 1.9.0 | Apache-2.0 |
| androidx.security:security-crypto | 1.1.0-alpha06 | Apache-2.0 |
| OkHttp + okhttp-sse | 4.12.0 | Apache-2.0 |
| kotlinx-coroutines-android | 1.8.1 | Apache-2.0 |
| Kotlin / AGP (build) | 1.9.24 / 8.5.2 | Apache-2.0 |
