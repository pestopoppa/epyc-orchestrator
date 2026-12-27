package org.epyc.ufh.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import java.io.IOException
import kotlinx.coroutines.delay

/** A single 24 kHz PCM16 playback. The lock only covers nonblocking AudioTrack operations. */
class StreamingAudioPlayer(rate: Int = 24000) {
    private val track = AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
        .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
        .setBufferSizeInBytes(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT))
        .setTransferMode(AudioTrack.MODE_STREAM).build().apply {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) setStartThresholdInFrames(1)
        }
    private var stopped = false
    private var released = false
    private var bytesWritten = 0L

    fun write(buffer: ByteArray, count: Int) {
        var offset = 0
        while (offset < count) {
            val written = synchronized(this) {
                if (stopped) return
                if (track.playState != AudioTrack.PLAYSTATE_PLAYING) track.play()
                track.write(buffer, offset, count - offset, AudioTrack.WRITE_NON_BLOCKING)
                    .also { if (it > 0) bytesWritten += it }
            }
            if (written < 0) throw IOException("AudioTrack write failed ($written)")
            if (written == 0) Thread.sleep(5)
            offset += written
        }
    }

    suspend fun drain() {
        while (synchronized(this) {
            !stopped && track.playbackHeadPosition.toUInt().toLong() < bytesWritten / 2
        }) delay(10)
    }

    @Synchronized
    fun stopAndFlush() {
        if (stopped) return
        stopped = true
        if (track.playState == AudioTrack.PLAYSTATE_PLAYING) track.pause()
        track.flush()
        track.stop()
    }

    @Synchronized
    fun release() {
        if (released) return
        released = true
        try {
            stopAndFlush()
        } finally {
            track.release()
        }
    }
}
