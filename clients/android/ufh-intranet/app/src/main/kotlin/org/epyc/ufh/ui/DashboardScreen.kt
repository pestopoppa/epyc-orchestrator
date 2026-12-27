package org.epyc.ufh.ui

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.webkit.CookieManager
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import org.epyc.ufh.transport.DashboardTab
import org.epyc.ufh.transport.EndpointConfig

@OptIn(ExperimentalMaterial3Api::class)
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun DashboardScreen(cfg: EndpointConfig, initialTab: DashboardTab, token: String? = null, onClose: () -> Unit) {
    var tab by rememberSaveable { mutableStateOf(initialTab) }
    var progress by remember { mutableIntStateOf(0) }
    var loading by remember { mutableStateOf(true) }
    var error by remember { mutableStateOf<String?>(null) }
    var webView by remember { mutableStateOf<WebView?>(null) }
    var loadedTab by remember { mutableStateOf<DashboardTab?>(null) }

    BackHandler {
        val w = webView
        if (w != null && w.canGoBack()) w.goBack() else onClose()
    }
    DisposableEffect(Unit) {
        onDispose { webView?.let { it.stopLoading(); it.destroy() }; webView = null }
    }
    fun load(w: WebView, url: String) {
        if (!token.isNullOrBlank()) {
            val cm = CookieManager.getInstance()
            cm.setAcceptCookie(true)
            cm.setCookie(cfg.apiBase, "ufh_session=$token; Path=/" + if (cfg.apiBase.startsWith("https://")) "; Secure" else "")
            cm.flush()
            w.loadUrl(url, mapOf("Authorization" to "Bearer $token"))
        } else w.loadUrl(url)
    }
    LaunchedEffect(tab, webView) {
        val w = webView ?: return@LaunchedEffect
        if (loadedTab != tab) {
            loadedTab = tab
            error = null
            load(w, cfg.dashboardUrl(tab))
        }
    }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding()) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back to chat") }
                PrimaryTabRow(
                    selectedTabIndex = tab.ordinal,
                    modifier = Modifier.weight(1f),
                    containerColor = MaterialTheme.colorScheme.background,
                ) {
                    DashboardTab.values().forEach { t ->
                        Tab(selected = t == tab, onClick = { tab = t }, text = { Text(t.label, maxLines = 1) })
                    }
                }
                IconButton(onClick = { error = null; webView?.reload() }) { Icon(Icons.Default.Refresh, "Reload dashboard") }
            }
            if (loading) {
                LinearProgressIndicator(progress = { progress / 100f }, modifier = Modifier.fillMaxWidth().height(2.dp))
            } else Spacer(Modifier.height(2.dp))
            error?.let { msg ->
                Surface(color = MaterialTheme.colorScheme.errorContainer, modifier = Modifier.fillMaxWidth()) {
                    Row(Modifier.padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(msg, Modifier.weight(1f), color = MaterialTheme.colorScheme.onErrorContainer)
                        TextButton(onClick = { error = null; webView?.let { load(it, cfg.dashboardUrl(tab)) } }) { Text("Retry") }
                    }
                }
            }
            AndroidView(
                modifier = Modifier.fillMaxWidth().weight(1f),
                factory = { ctx ->
                    WebView(ctx).apply {
                        settings.javaScriptEnabled = true
                        settings.domStorageEnabled = true
                        settings.useWideViewPort = true
                        settings.loadWithOverviewMode = true
                        settings.builtInZoomControls = true
                        settings.displayZoomControls = false
                        setBackgroundColor(android.graphics.Color.parseColor("#0D0F14"))
                        webViewClient = object : WebViewClient() {
                            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean =
                                !EndpointConfig.isAllowedDashboardUrl(request.url.toString(), cfg)
                            override fun onPageStarted(view: WebView, url: String?, favicon: Bitmap?) { loading = true }
                            override fun onPageFinished(view: WebView, url: String?) { loading = false }
                            override fun onReceivedError(view: WebView, request: WebResourceRequest, err: WebResourceError) {
                                if (request.isForMainFrame) error = "Dashboard unreachable: ${err.description}"
                            }
                            override fun onReceivedHttpError(view: WebView, request: WebResourceRequest, resp: WebResourceResponse) {
                                if (request.isForMainFrame) error = "Dashboard HTTP ${resp.statusCode}"
                            }
                        }
                        webChromeClient = object : WebChromeClient() {
                            override fun onProgressChanged(view: WebView, newProgress: Int) { progress = newProgress }
                        }
                        webView = this
                    }
                },
                onRelease = { it.stopLoading(); it.destroy() },
            )
        }
    }
}
