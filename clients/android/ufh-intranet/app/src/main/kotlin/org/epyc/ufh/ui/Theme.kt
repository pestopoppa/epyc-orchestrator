package org.epyc.ufh.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

internal val ChatPill = Color(0xFF1A1D24)
internal val ChatHairline = Color(0xFF2A2F3A)
private val ChatColors = darkColorScheme(
    background = Color(0xFF0D0F12),
    surface = Color(0xFF14171E),
    surfaceVariant = ChatPill,
    onBackground = Color(0xFFF2F4F8),
    onSurface = Color(0xFFF2F4F8),
    onSurfaceVariant = Color(0xFF9BA3B4),
    secondary = Color(0xFF9BA3B4),
    primary = Color(0xFF4F8CFF),
    onPrimary = Color(0xFF07152B),
    outlineVariant = ChatHairline,
)

@Composable
internal fun UfHTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = ChatColors, content = content)
}
