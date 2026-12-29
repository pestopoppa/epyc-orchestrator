package org.epyc.ufh.cua

import android.os.Build

data class FallbackResult(val captured: Boolean, val reason: String, val width: Int = 0, val height: Int = 0)

fun interface ScreenshotSource {
    /** Returns captured (already downscaled so max edge <= maxEdge) dimensions, or null on failure. */
    fun capture(maxEdge: Int): Pair<Int, Int>?
}

/** Opt-in (default OFF) visual fallback. Only for screens with zero usable AX labels; never FLAG_SECURE/denylisted. */
class OptionalScreenshotFallback(@Volatile var optInEnabled: Boolean = false, private val sdkInt: Int = Build.VERSION.SDK_INT) {
    fun refusalReason(s: CuaSnapshot): String? {
        if (!optInEnabled) return "opt_in_disabled"
        if (sdkInt < Build.VERSION_CODES.R) return "sdk_too_old"
        if (s.flagSecure) return "flag_secure"
        val d = SensitiveSurfaceFilter.evaluate(s)
        if (!d.allowed) return d.reason
        if (s.nodes.any { (it.clickable || it.editable) && (it.text.isNotBlank() || it.contentDescription.isNotBlank()) })
            return "ax_labels_present"
        return null
    }

    fun capture(s: CuaSnapshot, source: ScreenshotSource): FallbackResult {
        refusalReason(s)?.let { return FallbackResult(false, it) }
        val (w, h) = source.capture(MAX_EDGE) ?: return FallbackResult(false, "capture_failed")
        if (maxOf(w, h) > MAX_EDGE) return FallbackResult(false, "not_downscaled")
        return FallbackResult(true, "ok", w, h)
    }

    companion object {
        const val MAX_EDGE = 720
        fun scaledDims(w: Int, h: Int, maxEdge: Int = MAX_EDGE): Pair<Int, Int> {
            val m = maxOf(w, h)
            if (m <= maxEdge) return w to h
            val f = maxEdge.toDouble() / m
            return maxOf(1, (w * f).toInt()) to maxOf(1, (h * f).toInt())
        }
    }
}
