package org.epyc.ufh.transport

enum class DashboardTab(val path: String, val label: String) {
    AutoPilot("/autopilot", "AutoPilot"),
    Handoffs("/handoffs", "Handoffs"),
    Machine("/machine", "Machine"),
}

/** LAN/Tailscale endpoint config (+ optional HTTPS remote). Only intranet hosts are accepted (no public ingress). */
data class EndpointConfig(
    val host: String = "192.168.2.121",
    val apiPort: Int = DEFAULT_API_PORT,
    val sttPort: Int = DEFAULT_STT_PORT,
    val ttsPort: Int = DEFAULT_TTS_PORT,
    val remoteUrl: String = "",
    val useRemote: Boolean = false,
) {
    init { require(isAllowedIntranetHost(host)) { "Host not on LAN/Tailscale intranet: $host" } }
    val remoteActive get() = useRemote && isAllowedRemoteUrl(remoteUrl)
    val normalizedRemote get() = remoteUrl.trim().trimEnd('/')
    val apiBase get() = if (remoteActive) normalizedRemote else "http://${host.trim()}:$apiPort"
    fun dashboardUrl(tab: DashboardTab): String = apiBase + tab.path
    val sttBase get() = if (remoteActive) normalizedRemote else "http://${host.trim()}:$sttPort"
    val ttsBase get() = if (remoteActive) normalizedRemote else "http://${host.trim()}:$ttsPort"

    companion object {
        const val DEFAULT_API_PORT = 8000
        const val DEFAULT_STT_PORT = 9000
        const val DEFAULT_TTS_PORT = 9002

        private val DNS_LABEL = Regex("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")

        private val REMOTE_HOST = Regex("[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+")

        /** Strictly https://host[:port][/] with a dotted hostname; no userinfo, whitespace, query or fragment. */
        fun isAllowedRemoteUrl(url: String): Boolean {
            val u = url.trim()
            if (!u.startsWith("https://", true) || u.any { it.isWhitespace() }) return false
            val rest = u.substring(8)
            val authority = rest.substringBefore('/')
            if (authority.isEmpty() || authority.contains('@') || rest.contains('?') || rest.contains('#')) return false
            val port = authority.substringAfter(':', "")
            if (authority.contains(':') && (port.isEmpty() || port.any { it !in '0'..'9' } || port.toInt() !in 1..65535)) return false
            return REMOTE_HOST.matches(authority.substringBefore(':'))
        }

        private fun origin(u: String): String? {
            val t = u.trim()
            if (!t.startsWith("https://", true)) return null
            val authority = t.substring(8).substringBefore('/').substringBefore('?').substringBefore('#')
            if (authority.isEmpty() || authority.contains('@')) return null
            return "https://" + authority.lowercase().removeSuffix(":443")
        }

        fun isAllowedDashboardUrl(url: String, cfg: EndpointConfig = EndpointConfig()): Boolean {
            if (cfg.remoteActive && origin(url) != null && origin(url) == origin(cfg.remoteUrl)) return true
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
