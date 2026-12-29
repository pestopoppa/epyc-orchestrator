package org.epyc.ufh.cua

/** Compact incremental AX delta. changed=false => nothing goes on the wire. */
data class AxTreeDelta(
    val prevTreeSha256: String?,
    val snapshot: CuaSnapshot?,
    val addedNodeIds: List<String> = emptyList(),
    val removedNodeIds: List<String> = emptyList(),
    val changedNodeIds: List<String> = emptyList(),
    val changed: Boolean = false,
    val blocked: Boolean = false,
    val reason: String = "ok",
)

/** Tracks last emitted (package, windowId, treeSha256, per-node digests). Filter runs FIRST (fail-closed). */
class AxTreeDeltaEncoder {
    private var lastPkg: String? = null
    private var lastWindow: Int = -1
    private var lastSha: String? = null
    private var digests: Map<String, String> = emptyMap()

    @Synchronized fun reset() { lastPkg = null; lastWindow = -1; lastSha = null; digests = emptyMap() }

    @Synchronized fun encode(snapshot: CuaSnapshot): AxTreeDelta {
        val d = SensitiveSurfaceFilter.evaluate(snapshot)
        if (!d.allowed) return AxTreeDelta(lastSha, null, blocked = true, reason = d.reason)
        val g = snapshot.generation
        if (g.packageName == lastPkg && g.windowId == lastWindow && g.treeSha256 == lastSha) {
            return AxTreeDelta(lastSha, null, changed = false)
        }
        val now = snapshot.nodes.associate { it.nodeId to it.canonical() }
        val added = now.keys.filter { it !in digests }
        val removed = digests.keys.filter { it !in now }
        val changedIds = now.filter { (k, v) -> digests[k]?.let { it != v } == true }.keys.toList()
        val prev = lastSha
        lastPkg = g.packageName; lastWindow = g.windowId; lastSha = g.treeSha256; digests = now
        return AxTreeDelta(prev, snapshot, added, removed, changedIds, changed = true)
    }
}
