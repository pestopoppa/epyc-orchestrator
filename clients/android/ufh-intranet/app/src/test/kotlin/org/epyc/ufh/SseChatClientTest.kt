package org.epyc.ufh

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.epyc.ufh.transport.EndpointConfig
import org.epyc.ufh.transport.SseChatClient
import org.junit.Assert.assertEquals
import org.junit.Test

class SseChatClientTest {
    @Test
    fun observerRetriesAfterInvalidHostAndMalformedUrl() = runBlocking {
        var attempts = 0
        val client = SseChatClient(
            cfg = {
                when (++attempts) {
                    1 -> EndpointConfig(host = "invalid.example")
                    2 -> EndpointConfig(apiPort = -1)
                    else -> throw CancellationException("Stop after both retries")
                }
            },
            token = { null },
        )

        withTimeout(7000) {
            client.observeVoiceEvents("session") { error("Invalid endpoints cannot deliver events") }
        }
        assertEquals(3, attempts)
    }

    @Test
    fun observerStopsOnCancellationException() = runBlocking {
        var attempts = 0
        val client = SseChatClient(
            cfg = {
                attempts++
                if (attempts > 1) error("Observer retried after cancellation")
                throw CancellationException("Stop the observer")
            },
            token = { null },
        )

        withTimeout(5000) {
            client.observeVoiceEvents("session") { error("Cancelled observer delivered an event") }
        }
        assertEquals(1, attempts)
    }
}
