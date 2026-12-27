package org.epyc.ufh.transport

import org.junit.Assert.*
import org.junit.Test

class DashboardUrlTest {
    private val cfg = EndpointConfig()

    @Test fun dashboardUrlForAllTabs() {
        assertEquals("http://192.168.2.121:8000/autopilot", cfg.dashboardUrl(DashboardTab.AutoPilot))
        assertEquals("http://192.168.2.121:8000/handoffs", cfg.dashboardUrl(DashboardTab.Handoffs))
        assertEquals("http://192.168.2.121:8000/machine", cfg.dashboardUrl(DashboardTab.Machine))
    }

    @Test fun acceptsIntranetUrls() {
        assertTrue(EndpointConfig.isAllowedDashboardUrl("http://192.168.2.121:8000/autopilot"))
        assertTrue(EndpointConfig.isAllowedDashboardUrl("http://100.101.2.3:8000/machine"))
    }

    @Test fun remoteOriginAllowedOthersRejected() {
        val r = EndpointConfig(remoteUrl = "https://beelzebub.tail1234.ts.net", useRemote = true)
        assertTrue(EndpointConfig.isAllowedDashboardUrl("https://beelzebub.tail1234.ts.net" + "/autopilot", r))
        assertTrue(EndpointConfig.isAllowedDashboardUrl("http://192.168.2.121:8000/machine", r))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("https://evil.example.com/autopilot", r))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("http://beelzebub.tail1234.ts.net.evil.com/", r))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("https://beelzebub.tail1234.ts.net@evil.com/", r))
    }

    @Test fun rejectsNonIntranetUrls() {
        assertFalse(EndpointConfig.isAllowedDashboardUrl("https://example.com/autopilot"))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("javascript:alert(1)"))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("file:///etc/passwd"))
        assertFalse(EndpointConfig.isAllowedDashboardUrl("http://192.168.2.121@evil.com/"))
    }
}
