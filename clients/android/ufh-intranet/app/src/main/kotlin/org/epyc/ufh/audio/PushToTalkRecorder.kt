package org.epyc.ufh.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 16 kHz mono PCM16 push-to-talk capture. */
class PushToTalkRecorder {
    private var rec: AudioRecord? = null
    private var reader: Thread? = null
    @Volatile private var running = false
    private val out = ByteArrayOutputStream()

    @SuppressLint("MissingPermission")
    fun start() {
        check(rec == null) { "Microphone is already recording" }
        val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        check(min > 0) { "Unsupported microphone format ($min)" }
        val r = AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, min * 2)
        rec = r
        try {
            check(r.state == AudioRecord.STATE_INITIALIZED) { "Could not initialize microphone" }
            r.startRecording()
            check(r.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Could not start microphone" }
            running = true
            reader = Thread {
                val buffer = ByteArray(min)
                while (running) {
                    val count = r.read(buffer, 0, buffer.size)
                    if (count < 0) break
                    if (count > 0) out.write(buffer, 0, count)
                }
            }.also { it.start() }
        } catch (error: Throwable) {
            release()
            throw error
        }
    }

    fun stop(): ByteArray {
        release()
        return pcm16ToWav(out.toByteArray()).also { out.reset() }
    }

    private fun release() {
        running = false
        rec?.let { record ->
            runCatching { record.stop() }
            reader?.join()
            record.release()
        }
        reader = null
        rec = null
    }

    companion object {
        const val RATE = 16000
        private const val WAV_HEADER_BYTES = 44

        fun pcm16ToWav(pcm: ByteArray, sampleRate: Int = RATE): ByteArray =
            ByteBuffer.allocate(WAV_HEADER_BYTES + pcm.size).order(ByteOrder.LITTLE_ENDIAN).apply {
                put("RIFF".toByteArray(Charsets.US_ASCII))
                putInt(36 + pcm.size)
                put("WAVEfmt ".toByteArray(Charsets.US_ASCII))
                putInt(16)
                putShort(1) // PCM
                putShort(1) // Mono
                putInt(sampleRate)
                putInt(sampleRate * 2)
                putShort(2) // Bytes per frame
                putShort(16) // Bits per sample
                put("data".toByteArray(Charsets.US_ASCII))
                putInt(pcm.size)
                put(pcm)
            }.array()
    }
}
