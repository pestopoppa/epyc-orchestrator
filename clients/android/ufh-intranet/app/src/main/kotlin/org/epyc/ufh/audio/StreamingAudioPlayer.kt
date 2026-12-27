package org.epyc.ufh.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlinx.coroutines.delay

/** Streams PCM16 utterances on one track, with a retained tail for the end fade. */
class StreamingAudioPlayer(rate: Int = 24000) {
    private val minBuf = AudioTrack.getMinBufferSize(
        rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT,
    )
    private val prebufferBytes = 19200
    private val fadeSamples = rate / 200 // 120 samples (5 ms) at 24 kHz
    private val fadeBytes = fadeSamples * 2
    private val track: AudioTrack? = runCatching { AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
        .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
        .setBufferSizeInBytes(maxOf(minBuf * 8, 96000))
        .setTransferMode(AudioTrack.MODE_STREAM).build() }.getOrNull()
        ?.takeIf { it.state == AudioTrack.STATE_INITIALIZED }
    private var stopped = false
    private var released = false
    private var bytesWritten = 0L

    private var tail = ByteArray(0)
    private var utteranceSamples = 0L

    fun write(buffer: ByteArray, count: Int) {
        require(count % 2 == 0) { "PCM16 requires complete samples" }
        val playable = synchronized(this) {
            if (stopped) return
            val pending = tail.copyOf(tail.size + count)
            buffer.copyInto(pending, tail.size, endIndex = count)
            // Keep the last 5 ms until EOF tells us which samples to fade out.
            val playableBytes = (pending.size - fadeBytes).coerceAtLeast(0)
            tail = pending.copyOfRange(playableBytes, pending.size)
            pending.copyOf(playableBytes).also { fadeIn(it) }
        }
        writeFrames(playable)
    }

    fun finishUtterance() {
        val ending = synchronized(this) {
            if (stopped) return
            fadeIn(tail)
            val samples = tail.size / 2
            for (index in 0 until samples) {
                scaleSample(tail, index, samples - index - 1, (samples - 1).coerceAtLeast(1))
            }
            tail.also {
                tail = ByteArray(0)
                utteranceSamples = 0
            }
        }
        writeFrames(ending)
        synchronized(this) {
            if (!stopped && bytesWritten > 0 && track != null &&
                track.playState != AudioTrack.PLAYSTATE_PLAYING) {
                runCatching { track?.play() }
            }
        }
    }

    private fun fadeIn(buffer: ByteArray) {
        val samples = buffer.size / 2
        val remaining = (fadeSamples - utteranceSamples).coerceIn(0, samples.toLong()).toInt()
        for (index in 0 until remaining) {
            scaleSample(buffer, index, utteranceSamples.toInt() + index, fadeSamples - 1)
        }
        utteranceSamples += samples
    }

    private fun scaleSample(buffer: ByteArray, index: Int, gain: Int, divisor: Int) {
        val offset = index * 2
        val sample = (buffer[offset + 1].toInt() shl 8) or (buffer[offset].toInt() and 0xff)
        val scaled = sample * gain / divisor
        buffer[offset] = scaled.toByte()
        buffer[offset + 1] = (scaled shr 8).toByte()
    }

    private fun writeFrames(buffer: ByteArray) {
        val t = track ?: return
        var offset = 0
        while (offset < buffer.size) {
            if (synchronized(this) { stopped }) return
            val count = runCatching {
                t.write(buffer, offset, buffer.size - offset, AudioTrack.WRITE_BLOCKING)
            }.getOrDefault(-1)
            if (count <= 0) return
            synchronized(this) {
                bytesWritten += count
                if (bytesWritten >= prebufferBytes && t.playState != AudioTrack.PLAYSTATE_PLAYING) {
                    runCatching { t.play() }
                }
            }
            offset += count
        }
    }

    suspend fun drain() {
        val t = track ?: return
        while (synchronized(this) {
            !stopped && runCatching {
                t.playbackHeadPosition.toUInt().toLong() < bytesWritten / 2
            }.getOrDefault(false)
        }) delay(10)
    }

    @Synchronized
    fun stopAndFlush() {
        if (stopped) return
        stopped = true
        tail = ByteArray(0)
        utteranceSamples = 0
        track?.let { t ->
            runCatching { if (t.playState == AudioTrack.PLAYSTATE_PLAYING) t.pause() }
            runCatching { t.flush() }
            runCatching { t.stop() }
        }
    }

    @Synchronized
    fun release() {
        if (released) return
        released = true
        stopAndFlush()
        runCatching { track?.release() }
    }
}
