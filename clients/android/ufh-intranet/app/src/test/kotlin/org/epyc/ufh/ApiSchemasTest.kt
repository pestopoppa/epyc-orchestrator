package org.epyc.ufh

import org.epyc.ufh.transport.ChatTurn
import org.epyc.ufh.transport.parseRole
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class ApiSchemasTest {
    @Test
    fun chatTurnSendsRealModeAndPreservesFields() {
        val turn = ChatTurn(
            prompt = "  Caffè & 42\n",
            routingEffort = "quality",
            terseness = 1.25,
            verbosity = "high",
            language = "it",
            sessionId = "session-1",
            cancelToken = "cancel-1",
            imageBase64 = "AQID",
        )
        val json = JSONObject(turn.toJson())
        assertEquals(true, json.get("real_mode"))
        assertEquals(false, json.get("mock_mode"))
        assertEquals(turn.prompt, json.getString("prompt"))
        assertEquals(turn.routingEffort, json.getString("routing_effort"))
        assertEquals(turn.terseness, json.getDouble("x_terseness_scale"), 0.0)
        assertEquals(turn.verbosity, json.getString("x_verbosity"))
        assertEquals(turn.language, json.getString("language"))
        assertEquals(turn.sessionId, json.getString("session_id"))
        assertEquals(turn.cancelToken, json.getString("cancel_token"))
        assertEquals(turn.imageBase64, json.getString("image_base64"))
    }

    @Test
    fun chatTurnOmitsUnsetOptionalFields() {
        val json = JSONObject(ChatTurn("Hello").toJson())
        for (field in listOf("x_verbosity", "session_id", "cancel_token", "image_base64")) {
            assertFalse(field, json.has(field))
        }
    }

    @Test
    fun parseRoleTrimsRolesAndFallsBackForMissingValues() {
        val roles = listOf(
            "frontdoor", "coder_escalation", "architect_general", "worker_general",
            "worker_math", "worker_summarize", "ingest_long_context", "unknown", "future_role",
        )
        for (role in roles) {
            assertEquals(role, parseRole(" \t$role\n"))
        }
        for (missing in listOf(null, "", " \t\n")) {
            assertEquals("unknown", parseRole(missing))
        }
    }
}
