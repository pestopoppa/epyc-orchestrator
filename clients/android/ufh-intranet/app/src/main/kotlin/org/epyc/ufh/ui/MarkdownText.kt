package org.epyc.ufh.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.BorderStroke
import kotlinx.coroutines.delay

private val heading = Regex("^(#{1,3})[ \\t]+(.+)$")
private val bullet = Regex("^\\s*[-*+][ \\t]+(.+)$")
private val inline = Regex("""`([^`]+)`|\*\*(.+?)\*\*|\*([^*]+)\*""")

private data class MarkdownBlock(val text: String, val heading: Int = 0, val bullet: Boolean = false, val code: String? = null)

private fun blocks(markdown: String): List<MarkdownBlock> = buildList {
    var fence: String? = null
    val code = mutableListOf<String>()
    val paragraph = mutableListOf<String>()
    fun endParagraph() {
        if (paragraph.isNotEmpty()) add(MarkdownBlock(paragraph.joinToString("\n")))
        paragraph.clear()
    }
    fun endFence(language: String) {
        add(MarkdownBlock(code.joinToString("\n"), code = language))
        code.clear()
        fence = null
    }

    markdown.lineSequence().forEach { line ->
        val marker = line.trim()
        val openFence = fence
        val title = heading.matchEntire(line)
        val item = bullet.matchEntire(line)
        when {
            openFence != null -> if (marker == "```") endFence(openFence) else code.add(line)
            marker.startsWith("```") -> {
                endParagraph()
                fence = marker.removePrefix("```").trim()
            }
            title != null -> {
                endParagraph()
                add(MarkdownBlock(title.groupValues[2], heading = title.groupValues[1].length))
            }
            item != null -> {
                endParagraph()
                add(MarkdownBlock(item.groupValues[1], bullet = true))
            }
            line.isBlank() -> endParagraph()
            else -> paragraph.add(line)
        }
    }
    fence?.let(::endFence)
    endParagraph()
}

@Composable
internal fun MarkdownText(markdown: String) {
    val parsed = remember(markdown) { blocks(markdown) }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        parsed.forEach { block ->
            if (block.code != null) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(14.dp),
                    border = BorderStroke(1.dp, ChatHairline),
                ) {
                    Column {
                        Row(
                            Modifier.fillMaxWidth().padding(start = 12.dp, end = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(block.code.ifBlank { "Code" }, Modifier.weight(1f),
                                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
                            CopyButton(block.text, "Copy code")
                        }
                        HorizontalDivider(color = ChatHairline)
                        Text(
                            block.text,
                            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(12.dp),
                            fontFamily = FontFamily.Monospace, softWrap = false,
                        )
                    }
                }
            } else {
                val styled = remember(block.text) {
                    buildAnnotatedString {
                        var end = 0
                        inline.findAll(block.text).forEach { match ->
                            append(block.text.substring(end, match.range.first))
                            val (code, bold, italic) = match.destructured
                            when {
                                code.isNotEmpty() -> withStyle(SpanStyle(fontFamily = FontFamily.Monospace, background = ChatPill)) {
                                    append(code)
                                }
                                bold.isNotEmpty() -> withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(bold) }
                                else -> withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(italic) }
                            }
                            end = match.range.last + 1
                        }
                        append(block.text.substring(end))
                    }
                }
                Row {
                    if (block.bullet) Text("•", Modifier.padding(end = 10.dp), style = MaterialTheme.typography.bodyLarge)
                    Text(styled, style = when (block.heading) {
                        1 -> MaterialTheme.typography.headlineSmall
                        2 -> MaterialTheme.typography.titleLarge
                        3 -> MaterialTheme.typography.titleMedium
                        else -> MaterialTheme.typography.bodyLarge
                    })
                }
            }
        }
    }
}

@Composable
internal fun CopyButton(text: String, label: String = "Copy reply") {
    val context = LocalContext.current
    var copied by remember(text) { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1500)
            copied = false
        }
    }
    IconButton(onClick = {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText(label, text))
        copied = true
    }) {
        Icon(
            if (copied) Icons.Default.Check else Icons.Default.ContentCopy,
            if (copied) "Copied" else label,
            Modifier.size(19.dp),
            tint = if (copied) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.secondary,
        )
    }
}
