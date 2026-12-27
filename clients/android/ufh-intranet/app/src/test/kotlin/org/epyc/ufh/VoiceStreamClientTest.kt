package org.epyc.ufh

import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.MediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody
import okio.Buffer
import okio.BufferedSource
import okio.Source
import okio.Timeout
import okio.buffer
import org.epyc.ufh.transport.EndpointConfig
import org.epyc.ufh.transport.VoiceStreamClient
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceStreamClientTest {
    @Test
    fun speakAndTranscribeSendBearerToken() = runBlocking {
        val seen = mutableListOf<String?>()
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            seen += chain.request().header("Authorization")
            val data = if (chain.request().url.encodedPath.contains("transcriptions"))
                "data: {\"text\":\"hi\",\"final\":true}\n\n" else ""
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body(okhttp3.ResponseBody.create(null, data)).build()
        }.build()
        val client = VoiceStreamClient(cfg = { EndpointConfig() }, token = { "tok123" }, http = http)
        try {
            client.speak("Hello", "en") { _, _ -> }
            assertEquals("hi", client.transcribe(ByteArray(4)))
            assertEquals(listOf<String?>("Bearer tok123", "Bearer tok123"), seen)
        } finally { http.dispatcher.executorService.shutdown() }
    }

    @Test
    fun speakCarriesBytesAcrossOddAndFullSizeReads() = runBlocking {
        val chunkSizes = listOf(1, 3, 5, 4096, 1)
        val pcm = ByteArray(chunkSizes.sum()) { (it * 31 + 7).toByte() }
        val remaining = Buffer().write(pcm)
        val chunks = chunkSizes.iterator()
        val source = object : Source {
            override fun read(sink: Buffer, byteCount: Long): Long {
                if (!chunks.hasNext()) return -1
                val size = chunks.next().toLong()
                check(size <= byteCount)
                return remaining.read(sink, size)
            }

            override fun timeout(): Timeout = Timeout.NONE
            override fun close() = Unit
        }.buffer()

        val http = OkHttpClient.Builder().addInterceptor { chain ->
            Response.Builder()
                .request(chain.request())
                .protocol(Protocol.HTTP_1_1)
                .code(200)
                .message("OK")
                .body(object : ResponseBody() {
                    override fun contentType(): MediaType? = null
                    override fun contentLength() = pcm.size.toLong()
                    override fun source(): BufferedSource = source
                })
                .build()
        }.build()
        val client = VoiceStreamClient(cfg = { EndpointConfig() }, http = http)
        val output = Buffer()
        val emittedSizes = mutableListOf<Int>()

        try {
            withTimeout(5000) {
                client.speak("Hello", "en") { bytes, size ->
                    assertTrue("Expected positive, even PCM16 length, got $size", size > 0 && size % 2 == 0)
                    emittedSizes += size
                    output.write(bytes, 0, size)
                }
            }
            assertEquals(listOf(4, 4, 4096, 2), emittedSizes)
            assertArrayEquals(pcm, output.readByteArray())
        } finally {
            http.dispatcher.executorService.shutdown()
        }
    }
}
