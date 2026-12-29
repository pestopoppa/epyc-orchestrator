package org.epyc.ufh.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import java.io.IOException
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** Captures a turn with a short pre-roll so onset detection preserves the first syllable. */
class VadRecorder {
    @SuppressLint("MissingPermission")
    suspend fun record(
        sendNow: ReceiveChannel<Unit>,
        yieldToUpdate: (heardSpeech: Boolean) -> Boolean,
        onSpeechStart: () -> Unit = {},
        onRms: (Float) -> Unit,
    ): ByteArray? = withContext(Dispatchers.IO) {
        val minBuffer = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        check(minBuffer > 0) { "Unsupported microphone format ($minBuffer)" }
        val record = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuffer * 2, FRAME_SAMPLES * 2),
        )
        try {
            check(record.state == AudioRecord.STATE_INITIALIZED) { "Could not initialize microphone" }
            record.startRecording()
            check(record.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Could not start microphone" }

            val samples = ShortArray(FRAME_SAMPLES)
            val pcm = ByteArray(FRAME_SAMPLES * 2)
            val captured = ByteArrayOutputStream()
            val preRoll = ArrayDeque<ByteArray>()
            var noiseFloor = 0f
            var total = 0
            var quietSamples = 0
            var heardSpeech = false
            var bufferedBytes = 0
            val deadline = SystemClock.elapsedRealtime() + MAX_TURN_MS
            while (total < samplesFor(MAX_TURN_MS) && SystemClock.elapsedRealtime() < deadline) {
                currentCoroutineContext().ensureActive()
                val count = record.read(samples, 0, samples.size, AudioRecord.READ_NON_BLOCKING)
                if (count < 0) throw IOException("Microphone read failed ($count)")
                if (count == 0) {
                    if (yieldToUpdate(true)) return@withContext null
                    delay(10)
                    continue
                }

                var sumSquares = 0.0
                for (i in 0 until count) {
                    val sample = samples[i].toInt()
                    sumSquares += sample.toDouble() * sample
                    pcm[i * 2] = sample.toByte()
                    pcm[i * 2 + 1] = (sample shr 8).toByte()
                }
                val rms = (sqrt(sumSquares / count) / 32768).toFloat()
                onRms(rms)
                val aboveThreshold = rms > maxOf(MIN_SPEECH_RMS, noiseFloor * 2.5f)
                val calibrating = total < samplesFor(CALIBRATION_MS)
                if (calibrating) {
                    noiseFloor = (noiseFloor * total + rms * count) / (total + count)
                } else if (!heardSpeech && !aboveThreshold) {
                    noiseFloor += (rms - noiseFloor) * 0.02f
                } else if (!heardSpeech) {
                    heardSpeech = true
                    onSpeechStart()
                    preRoll.forEach(captured::write)
                    preRoll.clear()
                }
                total += count

                if (heardSpeech) {
                    captured.write(pcm, 0, count * 2)
                    quietSamples = if (aboveThreshold) 0 else quietSamples + count
                } else {
                    preRoll.addLast(pcm.copyOf(count * 2))
                    bufferedBytes += count * 2
                    // Adjacent reads can be shorter than a frame. Keep the pre-roll in samples.
                    while (bufferedBytes - preRoll.first().size >= samplesFor(PRE_ROLL_MS) * 2) {
                        bufferedBytes -= preRoll.removeFirst().size
                    }
                }
                if (sendNow.tryReceive().isSuccess) {
                    preRoll.forEach(captured::write)
                    break
                }
                // Arbitrate after onset detection so an automatic update cannot cut off a turn.
                if (yieldToUpdate(heardSpeech || calibrating)) return@withContext null
                if (quietSamples >= samplesFor(TRAILING_SILENCE_MS)) break
            }
            captured.takeIf { it.size() > 0 }?.let { PushToTalkRecorder.pcm16ToWav(it.toByteArray()) }
        } finally {
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) record.stop()
            } finally {
                record.release()
            }
        }
    }

    private companion object {
        const val RATE = PushToTalkRecorder.RATE
        const val FRAME_SAMPLES = RATE / 50
        const val CALIBRATION_MS = 250
        const val PRE_ROLL_MS = 600
        const val TRAILING_SILENCE_MS = 900
        const val MAX_TURN_MS = 30_000
        const val MIN_SPEECH_RMS = 0.012f
        fun samplesFor(ms: Int) = RATE * ms / 1000
    }
}
