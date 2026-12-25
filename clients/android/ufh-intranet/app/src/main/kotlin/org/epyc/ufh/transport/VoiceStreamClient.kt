package org.epyc.ufh.transport

import java.io.IOException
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

    fun transcribe(wav: ByteArray, language: String = Lang.EN): String {
        require(language == Lang.EN || language == Lang.IT) { "bad language" }
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", "ptt.wav", wav.toRequestBody("audio/wav".toMediaType()))
            .addFormDataPart("language", language)
            .addFormDataPart("model", SttModels.OPTION_A)
            .addFormDataPart("stream", "true")
            .build()
        val request = Request.Builder().url(cfg().sttBase + Paths.STT_TRANSCRIPTIONS)
            .header("Accept", "text/event-stream")
            .post(body).build()
        val c = http.newCall(request)
        calls += c
        try {
            c.execute().use { response ->
                if (!response.isSuccessful) throw IOException("STT HTTP ${response.code}")
                val source = response.body!!.source()
                val data = mutableListOf<String>()
                while (true) {
                    val line = source.readUtf8Line() ?: break
                    if (line.startsWith("data:")) {
                        data += line.removePrefix("data:").removePrefix(" ")
                    } else if (line.isEmpty() && data.isNotEmpty()) {
                        val snapshot = JSONObject(data.joinToString("\n"))
                        data.clear()
                        if (snapshot.getBoolean("final")) return snapshot.getString("text")
                    }
                }
                throw IOException("STT stream ended without a final transcript")
            }
        } finally {
            calls -= c
        }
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
