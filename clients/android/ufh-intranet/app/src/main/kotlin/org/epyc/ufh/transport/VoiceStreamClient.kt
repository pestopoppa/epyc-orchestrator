package org.epyc.ufh.transport

import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

/**
 * Push-to-talk upload to STT (:9000), streaming PCM from TTS (:9002).
 * Barge-in mirrors server barge_in.py ordering: stop local playback FIRST, then cancel
 * the in-flight TTS/voice calls (server stages: cancel vocoder, then orchestrator).
 */
class VoiceStreamClient(
    private val cfg: () -> EndpointConfig,
    private val token: () -> String? = { null },
    private val http: OkHttpClient = OkHttpClient(),
) {
    @Volatile var cancelToken: String = java.util.UUID.randomUUID().toString()
        private set
    @Volatile var sessionId: String? = null
    private val calls = java.util.concurrent.CopyOnWriteArrayList<Call>()

    fun transcribe(wav: ByteArray): String {
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", "ptt.wav", wav.toRequestBody("audio/wav".toMediaType()))
            .addFormDataPart("response_format", "json").build()
        val c = http.newCall(Request.Builder().url(cfg().sttBase + Paths.STT_INFERENCE).post(body).build())
        calls += c
        c.execute().use { return JSONObject(it.body!!.string()).optString("text") }
    }

    /** Sends the RAW text with a language tag; server normalizes (G4.6). */
    fun speak(text: String, language: String, onPcm: (ByteArray, Int) -> Unit) {
        val json = JSONObject().put("input", text).put("language", language)
            .put("response_format", "pcm").toString()
        val c = http.newCall(Request.Builder().url(cfg().ttsBase + Paths.TTS_SPEECH)
            .post(json.toRequestBody("application/json".toMediaType())).build())
        calls += c
        c.execute().use { r ->
            val src = r.body!!.source(); val buf = ByteArray(4096)
            while (true) { val n = src.read(buf); if (n <= 0) break; onPcm(buf, n) }
        }
    }

    /** Local stop FIRST (immediate), cancel in-flight calls, then notify server. Blocking: call on IO. */
    fun bargeIn(stopPlayback: () -> Unit) {
        stopPlayback()
        calls.forEach { it.cancel() }; calls.clear()
        val tok = cancelToken
        cancelToken = java.util.UUID.randomUUID().toString()
        runCatching {
            val req = Request.Builder().url(cfg().apiBase + Paths.UFH_CANCEL)
                .apply { token()?.let { header("Authorization", "Bearer $it") } }
                .post(CancelPayload(tok, sessionId).toJson().toRequestBody("application/json".toMediaType())).build()
            http.newCall(req).execute().close()
        }
    }
}
