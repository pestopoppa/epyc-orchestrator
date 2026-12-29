package org.epyc.ufh.cua

/** Read-only hook used by the voice overlay. No network, no input dispatch. */
object CuaSenseDryRun {
    fun isAvailable(): Boolean = UfhAccessibilityService.instance != null

    fun preview(intent: String): MatchPreview? {
        if (intent.isBlank() || SensitiveSurfaceFilter.isCaptchaText(intent)) return null
        return UfhAccessibilityService.instance?.previewIntent(intent)
    }
}
