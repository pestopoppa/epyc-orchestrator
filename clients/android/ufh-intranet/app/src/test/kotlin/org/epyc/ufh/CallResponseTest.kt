package org.epyc.ufh

import java.io.IOException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody
import okio.Buffer
import okio.BufferedSource
import okio.ForwardingSource
import okio.Timeout
import okio.buffer
import org.epyc.ufh.transport.consume
import org.junit.Assert.assertTrue
import org.junit.Test

class CallResponseTest {
    @Test
    fun cancellationIgnoresLateCallbacksAndClosesTheResponse() = runBlocking {
        val call = PendingCall()
        val consumer = launch(start = CoroutineStart.UNDISPATCHED) {
            call.consume<Unit> { throw IOException("The response read failed after cancellation") }
            error("Cancelled consumer resumed")
        }
        consumer.cancelAndJoin()
        assertTrue(call.isCanceled())

        var closed = false
        val source = object : ForwardingSource(Buffer()) {
            override fun close() {
                closed = true
                super.close()
            }
        }.buffer()
        val response = Response.Builder()
            .request(call.request())
            .protocol(Protocol.HTTP_1_1)
            .code(200)
            .message("OK")
            .body(object : ResponseBody() {
                override fun contentType(): MediaType? = null
                override fun contentLength() = 0L
                override fun source(): BufferedSource = source
            })
            .build()

        call.callback.onFailure(call, IOException("Socket cancelled"))
        call.callback.onResponse(call, response)
        assertTrue("A late response must be closed", closed)
        assertTrue(consumer.isCancelled)
    }

    private class PendingCall : Call {
        private val request = Request.Builder().url("http://localhost/").build()
        lateinit var callback: Callback
            private set
        private var cancelled = false

        override fun request() = request
        override fun enqueue(responseCallback: Callback) {
            callback = responseCallback
        }
        override fun cancel() {
            cancelled = true
        }
        override fun isCanceled() = cancelled
        override fun isExecuted() = ::callback.isInitialized
        override fun timeout(): Timeout = Timeout.NONE
        override fun execute(): Response = error("Expected an asynchronous call")
        override fun clone(): Call = PendingCall()
    }
}
