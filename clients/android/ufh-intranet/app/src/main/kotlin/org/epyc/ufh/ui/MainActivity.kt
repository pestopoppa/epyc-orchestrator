package org.epyc.ufh.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.enableEdgeToEdge
import androidx.activity.compose.setContent
import androidx.core.view.WindowCompat
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.repo.DeviceTokenStore
import androidx.compose.runtime.remember
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.epyc.ufh.transport.*

class MainActivity : ComponentActivity() {
    @Volatile private var cfg = EndpointConfig()
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }
        val preferences = getSharedPreferences("ufh_settings", MODE_PRIVATE)
        val savedHost = preferences.getString("host", null)?.trim()
        val savedRemote = preferences.getString("remoteUrl", "")?.trim().orEmpty()
        cfg = EndpointConfig(
            host = savedHost?.takeIf(EndpointConfig::isAllowedIntranetHost) ?: "192.168.2.121",
            remoteUrl = savedRemote.takeIf(EndpointConfig::isAllowedRemoteUrl) ?: "",
            useRemote = preferences.getBoolean("useRemote", false),
        )
        val tokens = DeviceTokenStore(this)
        val c = { cfg }
        val t = { tokens.get() }
        val repo = ChatRepository(SseChatClient(c, t), VoiceStreamClient(c, t), AttachmentUploader(c, t),
            c, t, preferences)
        setContent {
            var activeConfig by remember { mutableStateOf(cfg) }
            var lock by remember { mutableStateOf(preferences.getBoolean("lockOnLaunch", false)) }
            UfHTheme {
                ChatScreen(repo, activeConfig, tokens, lock, {
                    lock = it
                    preferences.edit().putBoolean("lockOnLaunch", it).apply()
                }) {
                    cfg = it
                    activeConfig = it
                    preferences.edit().putString("host", it.host.trim())
                        .putString("remoteUrl", it.remoteUrl.trim()).putBoolean("useRemote", it.useRemote).apply()
                }
            }
        }
    }
}
