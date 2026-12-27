package org.epyc.ufh

import org.epyc.ufh.transport.EndpointConfig
import org.junit.Assert.*
import org.junit.Test

class EndpointConfigTest {
    @Test
    fun acceptsIntranetHostsAndTrimsEndpointUrls() {
        val allowed = listOf(
            "192.168.2.121", "192.168.255.255", "10.0.0.1",
            "172.16.0.1", "172.31.255.254", "100.64.0.1", "100.127.255.254",
            "device.local", "device.tailnet.ts.net", "localhost", "127.0.0.1",
        )
        for (host in allowed) {
            assertTrue(host, EndpointConfig.isAllowedIntranetHost(" \t$host\n"))
        }

        val endpoint = EndpointConfig(host = " \t192.168.2.121\n")
        assertEquals("192.168.2.121", EndpointConfig().host)
        assertEquals("http://192.168.2.121:8000", endpoint.apiBase)
        assertEquals("http://192.168.2.121:9000", endpoint.sttBase)
        assertEquals("http://192.168.2.121:9002", endpoint.ttsBase)
    }

    @Test
    fun rejectsPublicAndMalformedHosts() {
        val rejected = listOf(
            "8.8.8.8", "192.169.2.121", "172.15.255.255", "172.32.0.0",
            "100.63.255.255", "100.128.0.0", "", "  ", "example.com",
            "192.168.2.256", "192.168.02.121", "192.168.2", "192.168.2.121:8000",
            "http://192.168.2.121", "192.168.2.121@public.example", "-bad.local", "a..ts.net",
        )
        for (host in rejected) {
            assertFalse(host, EndpointConfig.isAllowedIntranetHost(host))
            assertThrows(host, IllegalArgumentException::class.java) { EndpointConfig(host = host) }
        }
    }
}
