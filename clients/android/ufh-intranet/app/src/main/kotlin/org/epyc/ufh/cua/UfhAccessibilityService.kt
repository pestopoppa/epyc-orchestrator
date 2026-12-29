package org.epyc.ufh.cua

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import java.util.concurrent.atomic.AtomicLong

/** Phase 1: opt-in, READ-ONLY sense + ghost-highlight dry run. Never dispatches input of any kind. */
class UfhAccessibilityService : AccessibilityService() {
    private var overlay: GhostHighlightOverlay? = null
    private val seq = AtomicLong(0)

    override fun onServiceConnected() {
        super.onServiceConnected()
        overlay = GhostHighlightOverlay(this)
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        when (event.eventType) {
            AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED,
            AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED -> senseNow()
        }
    }

    override fun onInterrupt() { overlay?.hide() }

    override fun onDestroy() {
        overlay?.hide()
        if (instance === this) instance = null
        super.onDestroy()
    }

    /** Walk the active window; returns null (fail-closed) if the filter blocks it. */
    fun senseNow(): CuaSnapshot? {
        val root = rootInActiveWindow
        val pkg = root?.packageName?.toString().orEmpty()
        val nodes = ArrayList<CuaNode>()
        if (root != null) walk(root, "0", nodes)
        val decision = SensitiveSurfaceFilter.evaluate(pkg, flagSecure = root == null, nodes = nodes)
        if (!decision.allowed) {
            latestBlock = decision
            latest = null
            overlay?.hide()
            return null
        }
        val gen = ScreenGeneration.of(pkg, root!!.windowId, nodes, seq.incrementAndGet())
        return CuaSnapshot(gen, nodes).also { latest = it; latestBlock = decision }
    }

    /** Dry-run: match intent against the latest snapshot and draw a ghost box. */
    fun previewIntent(intent: String): MatchPreview? {
        val snap = senseNow() ?: return null
        val m = SkyfallAxMatcher.match(intent, snap.nodes)
        val dm = resources.displayMetrics
        val b = m.bounds
        if (b != null) overlay?.show(GhostHighlightState.preview(b, m.label, dm.widthPixels, dm.heightPixels))
        else overlay?.hide()
        return m
    }

    private fun walk(n: AccessibilityNodeInfo, path: String, out: MutableList<CuaNode>) {
        if (out.size >= MAX_NODES) return
        val r = Rect(); n.getBoundsInScreen(r)
        out.add(CuaNode(
            nodeId = path, className = n.className?.toString().orEmpty(),
            text = if (n.isPassword) "" else n.text?.toString().orEmpty(),
            contentDescription = n.contentDescription?.toString().orEmpty(),
            resourceId = n.viewIdResourceName.orEmpty(),
            bounds = listOf(r.left, r.top, r.right, r.bottom),
            clickable = n.isClickable, editable = n.isEditable, scrollable = n.isScrollable,
            focused = n.isFocused, password = n.isPassword,
        ))
        for (i in 0 until n.childCount) n.getChild(i)?.let { walk(it, "$path.$i", out) }
    }

    companion object {
        const val MAX_NODES = 400
        @Volatile var instance: UfhAccessibilityService? = null
            private set
        @Volatile var latest: CuaSnapshot? = null
            private set
        @Volatile var latestBlock: FilterDecision? = null
            private set
    }
}
