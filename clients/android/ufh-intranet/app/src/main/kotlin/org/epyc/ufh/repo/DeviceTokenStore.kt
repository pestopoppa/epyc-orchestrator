package org.epyc.ufh.repo

import android.content.Context
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey

/** Revocable device token in Android Keystore-backed encrypted prefs (local only). */
class DeviceTokenStore(ctx: Context) {
    private val prefs = EncryptedSharedPreferences.create(
        ctx, "ufh_device", MasterKey.Builder(ctx).setKeyScheme(MasterKey.KeyScheme.AES256_GCM).build(),
        EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
        EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM)

    fun get(): String? = prefs.getString("token", null)
    fun set(t: String) = prefs.edit().putString("token", t).apply()
    fun clear() = revoke()
    fun revoke() = prefs.edit().remove("token").apply()
}
