package org.epyc.ufh.cua

/** Read-only hook used by the voice overlay. No network, no input dispatch. */
object CuaSenseDryRun {
    fun isAvailable(): Boolean = UfhAccessibilityService.instance != null

    fun preview(intent: String): MatchPreview? {
        if (intent.isBlank() || SensitiveSurfaceFilter.isCaptchaText(intent)) return null
        return UfhAccessibilityService.instance?.previewIntent(intent)
    }

    /** Opt-in toggle for the screenshot fallback (default OFF). */
    fun setScreenshotFallback(on: Boolean) { UfhAccessibilityService.instance?.setScreenshotFallbackOptIn(on) }

    /** Emergency stop (also reachable from the always-visible pill). */
    fun emergencyStop() { UfhAccessibilityService.instance?.stopController?.halt() }

    /** Confirmation prompt hook: approve a staged proposal via "button" or "voice". */
    fun confirm(proposalId: String, channel: String): ConfirmationReceipt? {
        val svc = UfhAccessibilityService.instance ?: return null
        val gen = UfhAccessibilityService.latest?.generation ?: return null
        return runCatching { svc.confirmations.approve(proposalId, channel, gen) }.getOrNull()
    }
}
