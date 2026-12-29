package org.epyc.ufh.cua

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.view.View
import android.view.WindowManager

/** Pure, JVM-testable geometry/visibility state for the ghost preview. */
data class GhostHighlightState(val bounds: List<Int>, val label: String, val visible: Boolean) {
    companion object {
        val HIDDEN = GhostHighlightState(listOf(0, 0, 0, 0), "", false)

        fun preview(bounds: List<Int>, label: String, screenW: Int, screenH: Int): GhostHighlightState {
            if (bounds.size != 4) return HIDDEN
            val l = bounds[0].coerceIn(0, screenW); val t = bounds[1].coerceIn(0, screenH)
            val r = bounds[2].coerceIn(0, screenW); val b = bounds[3].coerceIn(0, screenH)
            return if (r > l && b > t) GhostHighlightState(listOf(l, t, r, b), label, true) else HIDDEN
        }
    }
}

/** Non-interactive overlay: draws only, never consumes or emits touch. */
class GhostHighlightView(context: Context) : View(context) {
    var state: GhostHighlightState = GhostHighlightState.HIDDEN
        set(v) { field = v; invalidate() }
    private val fill = Paint().apply { color = Color.argb(60, 0, 150, 255); style = Paint.Style.FILL }
    private val stroke = Paint().apply { color = Color.argb(200, 0, 150, 255); style = Paint.Style.STROKE; strokeWidth = 4f }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 36f; isAntiAlias = true }

    override fun onDraw(canvas: Canvas) {
        val s = state
        if (!s.visible) return
        val (l, t, r, b) = s.bounds.map { it.toFloat() }
        canvas.drawRect(l, t, r, b, fill)
        canvas.drawRect(l, t, r, b, stroke)
        if (s.label.isNotBlank()) canvas.drawText(s.label, l + 8f, (t - 8f).coerceAtLeast(40f), textPaint)
    }
}

class GhostHighlightOverlay(private val context: Context) {
    private var view: GhostHighlightView? = null

    fun show(state: GhostHighlightState) {
        if (!state.visible) { hide(); return }
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val v = view ?: GhostHighlightView(context).also {
            wm.addView(it, layoutParams())
            view = it
        }
        v.state = state
    }

    fun hide() {
        val v = view ?: return
        (context.getSystemService(Context.WINDOW_SERVICE) as WindowManager).removeViewImmediate(v)
        view = null
    }

    companion object {
        const val WINDOW_TYPE = WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
        const val WINDOW_FLAGS = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN

        fun layoutParams() = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT,
            WINDOW_TYPE, WINDOW_FLAGS, PixelFormat.TRANSLUCENT,
        )
    }
}
