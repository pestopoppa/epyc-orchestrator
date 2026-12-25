package org.epyc.ufh.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import org.epyc.ufh.repo.ChatRepository
import org.epyc.ufh.repo.DeviceTokenStore
import org.epyc.ufh.transport.EndpointConfig
import org.epyc.ufh.audio.PushToTalkRecorder
import org.epyc.ufh.audio.StreamingAudioPlayer
import org.epyc.ufh.transport.*

class MainActivity : ComponentActivity() {
    private var cfg = EndpointConfig()
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val tokens = DeviceTokenStore(this)
        val c = { cfg }; val t = { tokens.get() }
        val repo = ChatRepository(SseChatClient(c, t), VoiceStreamClient(c, t), AttachmentUploader(c, t),
            PushToTalkRecorder(), StreamingAudioPlayer(), c, t)
        setContent { ChatScreen(repo, cfg) { cfg = it } }
    }
}
