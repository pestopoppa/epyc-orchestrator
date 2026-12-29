package org.epyc.ufh.cua

import org.json.JSONArray
import org.json.JSONObject
import java.security.MessageDigest

/** Compact accessibility node (read-only snapshot). bounds = [left, top, right, bottom]. */
data class CuaNode(
    val nodeId: String,
    val className: String = "",
    val text: String = "",
    val contentDescription: String = "",
    val resourceId: String = "",
    val bounds: List<Int> = listOf(0, 0, 0, 0),
    val clickable: Boolean = false,
    val editable: Boolean = false,
    val scrollable: Boolean = false,
    val focused: Boolean = false,
    val password: Boolean = false,
) {
    init { require(bounds.size == 4) { "bounds must be [l,t,r,b]" } }

    fun canonical(): String = listOf(
        nodeId, className, text, contentDescription, resourceId, bounds.joinToString(","),
        flag(clickable), flag(editable), flag(scrollable), flag(focused), flag(password),
    ).joinToString("\u001f")

    fun toJson(): JSONObject = JSONObject().put("node_id", nodeId).put("class_name", className)
        .put("text", text).put("content_description", contentDescription).put("resource_id", resourceId)
        .put("bounds", JSONArray(bounds)).put("clickable", clickable).put("editable", editable)
        .put("scrollable", scrollable).put("focused", focused).put("password", password)

    private fun flag(b: Boolean) = if (b) "1" else "0"
}

/** (package, windowId, tree_sha256, seq) identity of one observed screen state. */
data class ScreenGeneration(val packageName: String, val windowId: Int, val treeSha256: String, val seq: Long) {
    fun toJson(): JSONObject = JSONObject().put("package", packageName).put("window_id", windowId)
        .put("tree_sha256", treeSha256).put("seq", seq)

    companion object {
        fun treeHash(nodes: List<CuaNode>): String {
            val canon = nodes.joinToString("\u001e") { it.canonical() }
            return MessageDigest.getInstance("SHA-256").digest(canon.toByteArray(Charsets.UTF_8))
                .joinToString("") { "%02x".format(it) }
        }

        fun of(packageName: String, windowId: Int, nodes: List<CuaNode>, seq: Long) =
            ScreenGeneration(packageName, windowId, treeHash(nodes), seq)
    }
}

data class CuaSnapshot(val generation: ScreenGeneration, val nodes: List<CuaNode>, val flagSecure: Boolean = false) {
    fun toJson(): JSONObject = JSONObject().put("generation", generation.toJson())
        .put("nodes", JSONArray().apply { nodes.forEach { put(it.toJson()) } })
}
