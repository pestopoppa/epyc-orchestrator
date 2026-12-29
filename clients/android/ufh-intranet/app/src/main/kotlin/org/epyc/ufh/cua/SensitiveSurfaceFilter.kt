package org.epyc.ufh.cua

data class FilterDecision(val allowed: Boolean, val reason: String) {
    companion object {
        val ALLOW = FilterDecision(true, "ok")
        fun block(reason: String) = FilterDecision(false, reason)
    }
}

/** Fail-closed on-device denylist. Must pass BEFORE any snapshot leaves the device. Never solves/bypasses CAPTCHAs. */
object SensitiveSurfaceFilter {
    private val PACKAGE_PREFIXES = listOf(
        "com.android.settings", "com.android.systemui", "app.grapheneos.", "com.android.keychain",
        "com.android.vending", "com.google.android.gms", "com.android.packageinstaller",
        "com.android.permissioncontroller", "com.android.providers.settings",
        "com.agilebits.onepassword", "com.onepassword", "com.x8bit.bitwarden", "com.bitwarden",
        "org.keepassdroid", "com.kunzisoft.keepass", "keepass2android", "com.keepassdroid",
        "com.dashlane", "ch.protonpass", "proton.android.pass", "me.proton.android.pass",
        "com.lastpass", "com.callpod.android_apps.keeper", "com.nordpass", "org.proton.pass",
        "com.google.android.apps.authenticator2", "com.authy", "com.azure.authenticator",
        "org.fedorahosted.freeotp", "com.beemdevelopment.aegis", "org.shadowice.flocke.andotp",
        "io.stoplight.2fas", "com.yubico", "com.duosecurity",
        "com.paypal", "com.venmo", "com.squareup.cash", "com.google.android.apps.walletnfcrel",
        "com.google.android.apps.nbu.paisa", "com.coinbase", "io.metamask", "com.wallet.crypto.trustapp",
        "org.toshi", "com.binance", "com.revolut", "com.transferwise", "com.chase", "com.wf.wellsfargomobile",
        "com.infonow.bofa", "com.citi", "com.americanexpress", "com.samsung.android.spay", "de.number26",
        "it.intesasanpaolo", "com.unicredit", "com.stripe",
    )
    private val PACKAGE_KEYWORDS = listOf(
        "bank", "wallet", "payment", "banking", "authenticator", "otp", "keepass", "bitwarden",
        "1password", "dashlane", "protonpass", "lockscreen", "biometric", "fingerprint", "crypto",
    )
    private val TEXT_KEYWORDS = listOf(
        "one-time password", "one time password", "verification code", "2fa", "two-factor",
        "two factor", "otp", "authenticator", "enter pin", "enter your pin", "unlock", "biometric",
        "fingerprint", "face unlock", "lock screen", "card number", "cvv", "cvc", "iban",
        "routing number", "seed phrase", "recovery phrase", "wallet", "bank account", "credit card",
        "security code",
    )
    private val CAPTCHA_MARKERS = listOf(
        "recaptcha", "hcaptcha", "turnstile", "captcha", "verify you are human", "verify you're human",
        "are you a robot", "i'm not a robot", "anti-bot", "cf-challenge",
    )

    fun evaluate(packageName: String, flagSecure: Boolean, nodes: List<CuaNode>): FilterDecision {
        if (flagSecure) return FilterDecision.block("flag_secure")
        val pkg = packageName.lowercase()
        if (pkg.isBlank()) return FilterDecision.block("unknown_package")
        if (PACKAGE_PREFIXES.any { pkg.startsWith(it) }) return FilterDecision.block("denylisted_package")
        if (PACKAGE_KEYWORDS.any { pkg.contains(it) }) return FilterDecision.block("sensitive_package_keyword")
        if (nodes.any { it.password }) return FilterDecision.block("password_field")
        for (n in nodes) {
            val hay = "${n.text} ${n.contentDescription} ${n.resourceId} ${n.className}".lowercase()
            if (CAPTCHA_MARKERS.any { hay.contains(it) }) return FilterDecision.block("captcha_marker")
        }
        for (n in nodes) {
            val hay = "${n.text} ${n.contentDescription} ${n.resourceId}".lowercase()
            if (TEXT_KEYWORDS.any { hay.contains(it) }) return FilterDecision.block("sensitive_surface_text")
        }
        return FilterDecision.ALLOW
    }

    /** Hard refusal check for free-form intents/plans (CAPTCHA never reaches the network). */
    fun isCaptchaText(s: String): Boolean = s.lowercase().let { t -> CAPTCHA_MARKERS.any { t.contains(it) } }
}

fun SensitiveSurfaceFilter.evaluate(snapshot: CuaSnapshot): FilterDecision =
    evaluate(snapshot.generation.packageName, snapshot.flagSecure, snapshot.nodes)
