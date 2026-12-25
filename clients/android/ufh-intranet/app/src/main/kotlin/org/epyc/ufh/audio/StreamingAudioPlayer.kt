package org.epyc.ufh.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack

/** Streaming PCM16 playback (24 kHz, server TTS rate). stopAndFlush() is the <150ms barge-in path. */
class StreamingAudioPlayer(rate: Int = 24000) {
    private val track = AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
        .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
        .setBufferSizeInBytes(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT))
        .setTransferMode(AudioTrack.MODE_STREAM).build()

    fun write(buf: ByteArray, n: Int) { if (track.playState != AudioTrack.PLAYSTATE_PLAYING) track.play(); track.write(buf, 0, n) }
    fun stopAndFlush() { track.pause(); track.flush(); track.stop() }
    fun release() { track.release() }
}
