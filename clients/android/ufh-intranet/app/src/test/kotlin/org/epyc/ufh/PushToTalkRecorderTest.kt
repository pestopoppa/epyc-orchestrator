package org.epyc.ufh

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.epyc.ufh.audio.PushToTalkRecorder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class PushToTalkRecorderTest {
    @Test
    fun emptyPcmWritesOnlyTheDefaultRateHeader() {
        val pcm = byteArrayOf()
        assertWav(PushToTalkRecorder.pcm16ToWav(pcm), pcm, 16000)
    }

    @Test
    fun wavPreservesPcmAndUsesTheRequestedRate() {
        val pcm = byteArrayOf(0, -128, -1, 127, 42, 0)
        assertWav(PushToTalkRecorder.pcm16ToWav(pcm, 24000), pcm, 24000)
    }

    private fun assertWav(wav: ByteArray, pcm: ByteArray, rate: Int) {
        assertEquals(44 + pcm.size, wav.size)
        val header = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("RIFF", header.readTag())
        assertEquals(36 + pcm.size, header.int)
        assertEquals("WAVE", header.readTag())
        assertEquals("fmt ", header.readTag())
        assertEquals(16, header.int)
        assertEquals(1, header.short.toInt()) // PCM
        assertEquals(1, header.short.toInt()) // mono
        assertEquals(rate, header.int)
        assertEquals(rate * 2, header.int)
        assertEquals(2, header.short.toInt()) // block alignment
        assertEquals(16, header.short.toInt())
        assertEquals("data", header.readTag())
        assertEquals(pcm.size, header.int)
        assertEquals(44, header.position())
        assertArrayEquals(pcm, wav.copyOfRange(header.position(), wav.size))
    }

    private fun ByteBuffer.readTag() = ByteArray(4).also { get(it) }.toString(Charsets.US_ASCII)
}
