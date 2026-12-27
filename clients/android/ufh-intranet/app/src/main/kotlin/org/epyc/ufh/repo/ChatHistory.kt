package org.epyc.ufh.repo

import android.content.SharedPreferences
import org.epyc.ufh.transport.Lang
import org.json.JSONArray
import org.json.JSONObject

internal class ChatHistory(private val preferences: SharedPreferences) {
    fun load(): ChatState = runCatching {
        val saved = JSONObject(preferences.getString("chat_history", null) ?: return ChatState())
        val sessions = saved.getJSONArray("sessions").objects { session ->
            ChatSession(session.getString("id"), session.getJSONArray("messages").objects { message ->
                ChatMessage(
                    id = message.getString("id"),
                    text = message.getString("text"),
                    user = message.getBoolean("user"),
                    attachment = message.optional("attachment"),
                    language = message.optString("language", Lang.EN),
                    role = message.optString("role", "unknown"),
                    latencyMs = message.optLong("latency_ms", -1).takeIf { it >= 0 },
                    feedback = message.optional("feedback"),
                )
            })
        }
        if (sessions.isEmpty()) return ChatState()
        val active = saved.optString("active")
        ChatState(sessions, sessions.firstOrNull { it.id == active }?.id ?: sessions.first().id)
    }.getOrElse { ChatState() }

    fun save(state: ChatState) {
        val sessions = JSONArray(state.sessions.map { session ->
            JSONObject().put("id", session.id).put("messages", JSONArray(session.messages
                .filterNot { it.id == state.streamingId }
                .map { message ->
                    JSONObject().put("id", message.id).put("text", message.text).put("user", message.user)
                        .put("attachment", message.attachment).put("language", message.language)
                        .put("role", message.role).put("latency_ms", message.latencyMs)
                        .put("feedback", message.feedback)
                }))
        })
        val saved = JSONObject().put("active", state.activeId).put("sessions", sessions)
        preferences.edit().putString("chat_history", saved.toString()).apply()
    }

    private fun JSONObject.optional(key: String) = if (isNull(key)) null else getString(key)
    private fun <T> JSONArray.objects(read: (JSONObject) -> T): List<T> =
        List(length()) { read(getJSONObject(it)) }
}
