package org.epyc.ufh.cua

import android.accessibilityservice.AccessibilityService
import android.graphics.PixelFormat
import android.graphics.Color
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean

/** Thread-safe kill switch. halt() preempts any in-flight/queued gesture sequence immediately. */
class EmergencyStopController {
    private val halted = AtomicBoolean(false)
    private val pending = CopyOnWriteArrayList<() -> Unit>()

    fun isHalted(): Boolean = halted.get()
    fun registerPending(cb: () -> Unit) { pending.add(cb) }
    fun unregisterPending(cb: () -> Unit) { pending.remove(cb) }

    fun halt() { halted.set(true); cancelPendingCallbacks() }
    fun resume() { halted.set(false) }

    fun cancelPendingCallbacks() {
        val snapshot = pending.toList()
        pending.clear()
        snapshot.forEach { runCatching { it() } }
    }
}

/** Always-visible floating Pause/Kill pill (TYPE_ACCESSIBILITY_OVERLAY, needs no extra permission). One tap = halt(). */
class EmergencyStopOverlay(private val service: AccessibilityService, private val controller: EmergencyStopController) {
    private var pill: Button? = null

    fun show() {
        if (pill != null) return
        val wm = service.getSystemService(AccessibilityService.WINDOW_SERVICE) as WindowManager
        val b = Button(service).apply {
            text = "STOP"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#CCB00020"))
            setOnClickListener { controller.halt(); text = "HALTED" }
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply { gravity = Gravity.TOP or Gravity.END; y = 120 }
        runCatching { wm.addView(b, lp); pill = b }
    }

    fun hide() {
        val b = pill ?: return
        pill = null
        val wm = service.getSystemService(AccessibilityService.WINDOW_SERVICE) as WindowManager
        runCatching { wm.removeView(b) }
    }

    /** Re-arm after the user explicitly resumes. */
    fun resumeAndReset() { controller.resume(); pill?.text = "STOP" }
}
