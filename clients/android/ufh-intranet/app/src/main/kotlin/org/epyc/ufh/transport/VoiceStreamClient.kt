package org.epyc.ufh.transport

import java.io.IOException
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
    private val http: OkHttpClient = OkHttpClient.Builder().followRedirects(false).build(),
) {
    suspend fun transcribe(
        wav: ByteArray,
        language: String = Lang.EN,
        onPartial: (String) -> Unit = {},
    ): String {
        require(language == Lang.EN || language == Lang.IT) { "bad language" }
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", "ptt.wav", wav.toRequestBody("audio/wav".toMediaType()))
            .addFormDataPart("language", language)
            .addFormDataPart("model", SttModels.OPTION_A)
            .addFormDataPart("stream", "true")
            .build()
        val request = Request.Builder().url(cfg().sttBase + Paths.STT_TRANSCRIPTIONS)
            .header("Accept", "text/event-stream")
            .apply { token()?.let { header("Authorization", "Bearer $it") } }
            .post(body).build()
        return http.newCall(request).consume { response ->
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
                    val text = snapshot.getString("text")
                    if (snapshot.getBoolean("final")) return@consume text
                    onPartial(text)
                }
            }
            throw IOException("STT stream ended without a final transcript")
        }
    }

    /** Sends the RAW text with a language tag; server normalizes (G4.6). */
    suspend fun speak(text: String, language: String, onPcm: (ByteArray, Int) -> Unit) {
        val json = JSONObject().put("input", text).put("language", language)
            .put("voice", "beelzebub").put("seed", 42)
            .put("response_format", "pcm").toString()
        val request = Request.Builder().url(cfg().ttsBase + Paths.TTS_SPEECH)
            .apply { token()?.let { header("Authorization", "Bearer $it") } }
            .post(json.toRequestBody("application/json".toMediaType())).build()
        http.newCall(request).consume { response ->
            if (!response.isSuccessful) throw IOException("TTS HTTP ${response.code}")
            val source = response.body!!.source()
            val buffer = ByteArray(4097)
            var hasCarry = false
            var carryByte: Byte = 0
            while (true) {
                val offset = if (hasCarry) 1 else 0
                val count = source.read(buffer, offset, 4096)
                if (count < 0) break
                if (hasCarry) buffer[0] = carryByte
                val totalBytes = offset + count
                val alignedBytes = (totalBytes / 2) * 2
                hasCarry = alignedBytes < totalBytes
                if (hasCarry) carryByte = buffer[alignedBytes]
                if (alignedBytes > 0) onPcm(buffer, alignedBytes)
            }
        }
    }

    /** Opt-in Phase 3 duplex SSE request (LAN/Tailscale hosts only; caller must check opt-in). */
    fun duplexEventsRequest(sessionId: String): Request? {
        val base = cfg().apiBase
        if (!org.epyc.ufh.cua.CuaDuplexController.isLanOrTailscaleHost(base)) return null
        return Request.Builder().url(base + Paths.CUA_ANDROID_DUPLEX_EVENTS + "?session_id=" + sessionId)
            .header("Accept", "text/event-stream")
            .apply { token()?.let { header("Authorization", "Bearer $it") } }.build()
    }

    /** Stop local sound and calls synchronously. Server notification runs independently. */
    fun bargeIn(
        stopPlayback: () -> Unit,
        cancelRequests: () -> Unit,
        cancelTurn: () -> CancelPayload?,
    ) {
        stopPlayback()
        val payload = cancelTurn()
        cancelRequests()
        if (payload == null) return
        val request = Request.Builder().url(cfg().apiBase + Paths.UFH_CANCEL)
            .apply { token()?.let { header("Authorization", "Bearer $it") } }
            .post(payload.toJson().toRequestBody("application/json".toMediaType()))
            .build()
        http.newCall(request).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: IOException) = Unit
            override fun onResponse(call: okhttp3.Call, response: okhttp3.Response) {
                response.close()
            }
        })
    }
}
