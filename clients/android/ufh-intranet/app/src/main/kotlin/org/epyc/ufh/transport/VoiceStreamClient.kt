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
    @Volatile var cancelToken: String = java.util.UUID.randomUUID().toString()
        private set
    @Volatile var sessionId: String? = null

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
            .put("response_format", "pcm").toString()
        val request = Request.Builder().url(cfg().ttsBase + Paths.TTS_SPEECH)
            .post(json.toRequestBody("application/json".toMediaType())).build()
        http.newCall(request).consume { response ->
            if (!response.isSuccessful) throw IOException("TTS HTTP ${response.code}")
            val source = response.body!!.source()
            val buffer = ByteArray(4096)
            while (true) {
                var count = source.read(buffer)
                if (count <= 0) break
                // AudioTrack expects complete PCM16 frames even when HTTP splits a sample.
                if (count % 2 != 0) {
                    buffer[count] = source.readByte()
                    count++
                }
                onPcm(buffer, count)
            }
        }
    }

    /** Stop local sound and calls synchronously. Server notification runs independently. */
    fun bargeIn(stopPlayback: () -> Unit, cancelRequests: () -> Unit) {
        stopPlayback()
        val tok = cancelToken
        cancelToken = java.util.UUID.randomUUID().toString()
        cancelRequests()
        val request = Request.Builder().url(cfg().apiBase + Paths.UFH_CANCEL)
            .apply { token()?.let { header("Authorization", "Bearer $it") } }
            .post(CancelPayload(tok, sessionId).toJson().toRequestBody("application/json".toMediaType()))
            .build()
        http.newCall(request).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: IOException) = Unit
            override fun onResponse(call: okhttp3.Call, response: okhttp3.Response) {
                response.close()
            }
        })
    }
}
