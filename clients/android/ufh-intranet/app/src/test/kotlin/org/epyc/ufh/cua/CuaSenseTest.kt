package org.epyc.ufh.cua

import org.junit.Assert.*
import org.junit.Test
import java.io.File

class CuaSenseTest {
    private val ok = listOf(
        CuaNode("0", "android.widget.Button", text = "Send", resourceId = "app:id/send_button", bounds = listOf(10, 20, 110, 80), clickable = true),
        CuaNode("1", "android.widget.ScrollView", bounds = listOf(0, 100, 500, 900), scrollable = true),
    )

    @Test fun generationIsDeterministicAndSensitive() {
        val a = ScreenGeneration.of("org.x", 7, ok, 1)
        assertEquals(a, ScreenGeneration.of("org.x", 7, ok, 1))
        assertEquals(64, a.treeSha256.length)
        assertNotEquals(a.treeSha256, ScreenGeneration.of("org.x", 7, ok.reversed(), 1).treeSha256)
        assertNotEquals(a.treeSha256, ScreenGeneration.of("org.x", 7, ok.map { it.copy(text = "t") }, 1).treeSha256)
        assertEquals("org.x", CuaSnapshot(a, ok).toJson().getJSONObject("generation").getString("package"))
        assertEquals(1L, a.toJson().getLong("seq"))
    }

    private fun blocked(pkg: String, secure: Boolean = false, nodes: List<CuaNode> = ok) =
        !SensitiveSurfaceFilter.evaluate(pkg, secure, nodes).allowed

    @Test fun filterBlocksEverySensitiveCategory() {
        assertTrue(blocked("org.x", secure = true))
        for (p in listOf("com.x8bit.bitwarden", "com.agilebits.onepassword", "org.keepassdroid", "com.dashlane",
            "ch.protonpass", "com.mybank.app", "com.paypal.android.p2pmobile", "io.metamask", "com.android.settings",
            "com.android.systemui", "app.grapheneos.camera", "com.android.keychain", "com.android.vending",
            "com.google.android.gms", "com.google.android.apps.authenticator2", "com.android.lockscreen.x")) assertTrue(p, blocked(p))
        assertTrue(blocked("org.x", nodes = listOf(CuaNode("0", password = true, bounds = listOf(0, 0, 1, 1)))))
        for (t in listOf("Enter your OTP", "Unlock with fingerprint", "Two-factor code", "Card number")) assertTrue(t, blocked("org.x", nodes = listOf(CuaNode("0", text = t))))
        for (t in listOf("reCAPTCHA", "hCaptcha", "Cloudflare Turnstile", "Verify you are human", "Please solve the captcha"))
            assertEquals("captcha_marker", SensitiveSurfaceFilter.evaluate("org.x", false, listOf(CuaNode("0", text = t))).reason)
        assertTrue(blocked(""))
    }

    @Test fun filterAllowsNormalApps() {
        assertTrue(SensitiveSurfaceFilter.evaluate("org.mozilla.firefox", false, ok).allowed)
        assertTrue(SensitiveSurfaceFilter.evaluate("com.android.chrome", false, ok).allowed)
    }

    @Test fun overlayGeometryAndFlags() {
        val s = GhostHighlightState.preview(listOf(-5, 10, 2000, 90), "tap send", 1080, 1920)
        assertEquals(listOf(0, 10, 1080, 90), s.bounds)
        assertTrue(s.visible)
        assertFalse(GhostHighlightState.preview(listOf(5, 5, 5, 50), "x", 1080, 1920).visible)
        assertFalse(GhostHighlightState.preview(listOf(1, 2), "x", 1080, 1920).visible)
        assertEquals(2032, GhostHighlightOverlay.WINDOW_TYPE)
        assertEquals(0x8 or 0x10 or 0x100, GhostHighlightOverlay.WINDOW_FLAGS)
    }

    @Test fun matcherPreviews() {
        assertEquals("0", SkyfallAxMatcher.match("tap send", ok).nodeId)
        assertEquals("0", SkyfallAxMatcher.match("open the send button", ok).nodeId)
        assertEquals(PreviewKind.BACK, SkyfallAxMatcher.match("back", ok).kind)
        assertEquals(PreviewKind.HOME, SkyfallAxMatcher.match("home", ok).kind)
        assertEquals("1", SkyfallAxMatcher.match("scroll down", ok).nodeId)
        assertEquals(PreviewKind.NONE, SkyfallAxMatcher.match("tap nonexistent", ok).kind)
        assertEquals(PreviewKind.NONE, SkyfallAxMatcher.match("tap the captcha", ok).kind)
    }

    @Test fun phase1SourcesHaveNoLiveDispatch() {
        val dir = File("src/main/kotlin/org/epyc/ufh/cua")
        val files = dir.listFiles { f -> f.extension == "kt" }!!
        assertTrue(files.size >= 5)
        for (f in files.filter { it.name != "AccessibilityActionDispatcher.kt" }) for (tok in listOf("dispatchGesture", "performAction", "performGlobalAction"))
            assertFalse("$tok in ${f.name}", f.readText().contains(tok))
        assertTrue(File("src/main/res/xml/ufh_accessibility_service_config.xml").readText().contains("canPerformGestures=\"true\""))
    }
}
