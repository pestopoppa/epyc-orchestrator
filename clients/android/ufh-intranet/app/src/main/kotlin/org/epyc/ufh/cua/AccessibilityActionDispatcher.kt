package org.epyc.ufh.cua

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Path
import android.os.Build
import android.os.Bundle
import android.view.Display
import android.view.accessibility.AccessibilityNodeInfo

/** Real dispatcher; only file allowed to call dispatchGesture/performAction/performGlobalAction. */
class AccessibilityActionDispatcher(
    private val service: AccessibilityService,
    private val stop: EmergencyStopController,
) : ActionDispatcher {
    @Volatile private var touchActive = false

    override fun releaseActiveTouch(): Boolean { val was = touchActive; touchActive = false; return was }

    override fun dispatch(action: GuardedAction): Boolean {
        if (stop.isHalted()) return false
        return when (action.kind) {
            GuardedKind.TAP -> gesture(action.x, action.y, action.x, action.y, 50)
            GuardedKind.LONG_PRESS -> gesture(action.x, action.y, action.x, action.y, 600)
            GuardedKind.SWIPE -> gesture(action.x, action.y, action.x2, action.y2, 300)
            GuardedKind.BACK -> service.performGlobalAction(AccessibilityService.GLOBAL_ACTION_BACK)
            GuardedKind.HOME -> service.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME)
            GuardedKind.RECENTS -> service.performGlobalAction(AccessibilityService.GLOBAL_ACTION_RECENTS)
            GuardedKind.OPEN_APP -> {
                val i = service.packageManager.getLaunchIntentForPackage(action.packageName) ?: return false
                service.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)); true
            }
            GuardedKind.SET_TEXT -> {
                val n = findNode(action.nodeId) ?: return false
                val args = Bundle().apply {
                    putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, action.text)
                }
                n.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
            }
        }
    }

    private fun gesture(x1: Int, y1: Int, x2: Int, y2: Int, durMs: Long): Boolean {
        val p = Path().apply { moveTo(x1.toFloat(), y1.toFloat()); if (x1 != x2 || y1 != y2) lineTo(x2.toFloat(), y2.toFloat()) }
        val g = GestureDescription.Builder().addStroke(GestureDescription.StrokeDescription(p, 0, durMs)).build()
        // Halt blocks all further dispatches; an in-flight stroke lasts at most 600ms.
        touchActive = true
        val cb = object : AccessibilityService.GestureResultCallback() {
            override fun onCompleted(d: GestureDescription?) { touchActive = false }
            override fun onCancelled(d: GestureDescription?) { touchActive = false }
        }
        return service.dispatchGesture(g, cb, null).also { if (!it) touchActive = false }
    }

    private fun findNode(path: String?): AccessibilityNodeInfo? {
        var n: AccessibilityNodeInfo = service.rootInActiveWindow ?: return null
        val parts = (path ?: return null).split(".").drop(1)
        for (p in parts) n = n.getChild(p.toIntOrNull() ?: return null) ?: return null
        return n
    }

    /** Android 11+ screenshot, downscaled to max edge. */
    fun screenshotSource(onDone: (Pair<Int, Int>?) -> Unit) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) { onDone(null); return }
        service.takeScreenshot(Display.DEFAULT_DISPLAY, service.mainExecutor,
            object : AccessibilityService.TakeScreenshotCallback {
                override fun onSuccess(r: AccessibilityService.ScreenshotResult) {
                    val hw = Bitmap.wrapHardwareBuffer(r.hardwareBuffer, r.colorSpace)
                    val (w, h) = OptionalScreenshotFallback.scaledDims(hw?.width ?: 0, hw?.height ?: 0)
                    hw?.let { Bitmap.createScaledBitmap(it.copy(Bitmap.Config.ARGB_8888, false), w, h, true) }
                    r.hardwareBuffer.close()
                    onDone(if (hw == null) null else w to h)
                }
                override fun onFailure(errorCode: Int) = onDone(null)
            })
    }
}
