package org.epyc.ufh.cua

enum class PreviewKind { TAP, OPEN, BACK, HOME, SCROLL_DOWN, SCROLL_UP, NONE }

/** Preview only: nothing here is ever executed. */
data class MatchPreview(
    val kind: PreviewKind, val nodeId: String?, val bounds: List<Int>?, val label: String, val confidence: Double,
)

/** Deterministic on-device fast-path matcher mapping simple intents onto AX nodes. */
object SkyfallAxMatcher {
    private val TAP_VERBS = listOf("tap", "click", "press", "select", "touch")
    private val OPEN_VERBS = listOf("open", "launch", "start")

    fun match(intent: String, nodes: List<CuaNode>): MatchPreview {
        val s = intent.trim().lowercase()
        if (s.isEmpty() || SensitiveSurfaceFilter.isCaptchaText(s)) return none(s)
        if (s == "back" || s == "go back") return MatchPreview(PreviewKind.BACK, null, null, "Back", 1.0)
        if (s == "home" || s == "go home") return MatchPreview(PreviewKind.HOME, null, null, "Home", 1.0)
        if (s.startsWith("scroll")) {
            val up = s.contains("up")
            val n = nodes.firstOrNull { it.scrollable && !it.password }
            return MatchPreview(
                if (up) PreviewKind.SCROLL_UP else PreviewKind.SCROLL_DOWN, n?.nodeId, n?.bounds,
                if (up) "Scroll up" else "Scroll down", if (n != null) 0.9 else 0.0,
            )
        }
        val (kind, target) = verbAndTarget(s) ?: return none(s)
        var best: CuaNode? = null
        var bestScore = 0.0
        for (n in nodes) {
            if (n.password || n.bounds[2] <= n.bounds[0] || n.bounds[3] <= n.bounds[1]) continue
            val sc = score(target, n)
            if (sc > bestScore) { best = n; bestScore = sc }
        }
        return if (best != null && bestScore >= 0.5) {
            MatchPreview(kind, best.nodeId, best.bounds, "${kind.name.lowercase()} $target", bestScore)
        } else none(s)
    }

    private fun verbAndTarget(s: String): Pair<PreviewKind, String>? {
        for (v in TAP_VERBS) if (s.startsWith("$v ")) return PreviewKind.TAP to s.removePrefix("$v ").removePrefix("on ").removePrefix("the ").trim()
        for (v in OPEN_VERBS) if (s.startsWith("$v ")) return PreviewKind.OPEN to s.removePrefix("$v ").removePrefix("the ").trim()
        return null
    }

    private fun score(target: String, n: CuaNode): Double {
        if (target.isEmpty()) return 0.0
        val t = n.text.lowercase(); val d = n.contentDescription.lowercase()
        val id = n.resourceId.lowercase().substringAfterLast('/')
        return when {
            t == target || d == target -> 1.0 + if (n.clickable) 0.05 else 0.0
            id == target.replace(' ', '_') -> 0.95
            t.contains(target) || d.contains(target) -> 0.8
            id.contains(target.replace(' ', '_')) -> 0.6
            else -> 0.0
        }
    }

    private fun none(s: String) = MatchPreview(PreviewKind.NONE, null, null, s, 0.0)
}
