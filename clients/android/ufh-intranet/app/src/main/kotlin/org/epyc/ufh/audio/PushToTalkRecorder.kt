package org.epyc.ufh.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream

/** 16 kHz mono PCM16 push-to-talk capture. Always release(). */
class PushToTalkRecorder {
    private var rec: AudioRecord? = null
    @Volatile private var running = false
    private val out = ByteArrayOutputStream()

    @SuppressLint("MissingPermission")
    fun start() {
        val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val r = AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, min * 2)
        rec = r; running = true; r.startRecording()
        Thread {
            val b = ByteArray(min)
            while (running) { val n = r.read(b, 0, b.size); if (n > 0) synchronized(out) { out.write(b, 0, n) } }
        }.start()
    }

    fun stop(): ByteArray { running = false; release(); return synchronized(out) { out.toByteArray().also { out.reset() } } }

    fun release() { running = false; rec?.run { runCatching { stop() }; release() }; rec = null }

    companion object { const val RATE = 16000 }
}
