package org.epyc.ufh.transport

enum class DashboardTab(val path: String, val label: String) {
    AutoPilot("/autopilot", "AutoPilot"),
    Handoffs("/handoffs", "Handoffs"),
    Machine("/machine", "Machine"),
}

/** LAN/Tailscale endpoint config. Only intranet hosts are accepted (no public ingress). */
data class EndpointConfig(
    val host: String = "192.168.2.121",
    val apiPort: Int = DEFAULT_API_PORT,
    val sttPort: Int = DEFAULT_STT_PORT,
    val ttsPort: Int = DEFAULT_TTS_PORT,
) {
    init { require(isAllowedIntranetHost(host)) { "Host not on LAN/Tailscale intranet: $host" } }
    val apiBase get() = "http://${host.trim()}:$apiPort"
    fun dashboardUrl(tab: DashboardTab): String = apiBase + tab.path
    val sttBase get() = "http://${host.trim()}:$sttPort"
    val ttsBase get() = "http://${host.trim()}:$ttsPort"

    companion object {
        const val DEFAULT_API_PORT = 8000
        const val DEFAULT_STT_PORT = 9000
        const val DEFAULT_TTS_PORT = 9002

        private val DNS_LABEL = Regex("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")

        fun isAllowedDashboardUrl(url: String): Boolean {
            val u = url.trim()
            val scheme = when {
                u.startsWith("http://", true) -> "http://"
                u.startsWith("https://", true) -> "https://"
                else -> return false
            }
            val authority = u.substring(scheme.length).substringBefore('/').substringBefore('?').substringBefore('#')
            if (authority.contains('@') || authority.isEmpty()) return false
            return isAllowedIntranetHost(authority.substringBefore(':'))
        }

        fun isAllowedIntranetHost(host: String): Boolean {
            val h = host.trim().lowercase()
            if (h == "localhost" || h == "127.0.0.1") return true
            if (h.endsWith(".local") || h.endsWith(".ts.net")) {
                return h.length <= 253 && h.split('.').all { DNS_LABEL.matches(it) }
            }
            val p = h.split(".")
            if (p.size != 4) return false
            if (p.any { it.isEmpty() || it.any { digit -> digit !in '0'..'9' } }) return false
            val o = p.map { it.toIntOrNull() ?: return false }
            if (o.any { it !in 0..255 } || o.joinToString(".") != h) return false
            return o[0] == 10 ||
                (o[0] == 172 && o[1] in 16..31) ||
                (o[0] == 192 && o[1] == 168) ||
                (o[0] == 100 && o[1] in 64..127)
        }
    }
}
