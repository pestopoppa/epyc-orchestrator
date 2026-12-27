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
        cfg = EndpointConfig(host = savedHost?.takeIf(EndpointConfig::isAllowedIntranetHost) ?: "192.168.2.121")
        val tokens = DeviceTokenStore(this)
        val c = { cfg }
        val t = { tokens.get() }
        val repo = ChatRepository(SseChatClient(c, t), VoiceStreamClient(c, t), AttachmentUploader(c, t),
            c, t, preferences)
        setContent {
            var activeConfig by remember { mutableStateOf(cfg) }
            UfHTheme {
                ChatScreen(repo, activeConfig) {
                    cfg = it
                    activeConfig = it
                    preferences.edit().putString("host", it.host.trim()).apply()
                }
            }
        }
    }
}
