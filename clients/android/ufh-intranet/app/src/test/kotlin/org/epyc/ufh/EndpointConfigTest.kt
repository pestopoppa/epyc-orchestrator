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
    fun remoteUrlValidationAndUnifiedOrigin() {
        assertTrue(EndpointConfig.isAllowedRemoteUrl("https://beelzebub.tail1234.ts.net"))
        for (bad in listOf("http://public.example.com", "javascript:alert(1)", "https://user@host.example.com",
            "https://", "https://localhost", "https://a b.example.com", "")) assertFalse(bad, EndpointConfig.isAllowedRemoteUrl(bad))
        val c = EndpointConfig(remoteUrl = "https://beelzebub.tail1234.ts.net" + "/", useRemote = true)
        assertEquals("https://beelzebub.tail1234.ts.net", c.apiBase); assertEquals("https://beelzebub.tail1234.ts.net", c.sttBase); assertEquals("https://beelzebub.tail1234.ts.net", c.ttsBase)
        assertEquals("https://beelzebub.tail1234.ts.net" + "/machine", c.dashboardUrl(org.epyc.ufh.transport.DashboardTab.Machine))
        assertEquals("http://192.168.2.121:8000", EndpointConfig(remoteUrl = "https://beelzebub.tail1234.ts.net").apiBase)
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
