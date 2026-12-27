package org.epyc.ufh.transport

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.security.MessageDigest

data class ApkRelease(
    val versionCode: Long,
    val versionName: String,
    val sha256: String,
    val sizeBytes: Long,
    val downloadPath: String,
)

object AppUpdater {
    private val client = OkHttpClient.Builder().followRedirects(false).build()

    fun currentVersionCode(context: Context): Long {
        val installed = context.packageManager.getPackageInfo(context.packageName, 0)
        return PackageInfoCompat.getLongVersionCode(installed)
    }

    suspend fun checkLatest(cfg: EndpointConfig, token: String? = null): ApkRelease = withContext(Dispatchers.IO) {
        val request = Request.Builder().url(cfg.apiBase + Paths.UFH_APK_LATEST).get()
            .apply { if (!token.isNullOrBlank()) header("Authorization", "Bearer $token") }.build()
        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IOException("Update check failed (HTTP ${response.code})")
            val body = response.body ?: throw IOException("Missing update metadata")
            val json = JSONObject(body.string())
            ApkRelease(
                versionCode = json.getLong("version_code"),
                versionName = json.getString("version_name"),
                sha256 = json.getString("sha256"),
                sizeBytes = json.getLong("size_bytes"),
                downloadPath = json.getString("download_path"),
            )
        }
    }

    suspend fun downloadAndVerify(
        context: Context,
        cfg: EndpointConfig,
        release: ApkRelease,
        token: String? = null,
        onStatus: suspend (String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        if (release.downloadPath != Paths.UFH_APK_DOWNLOAD) throw IOException("Unexpected APK download path")
        if (release.sizeBytes <= 0) throw IOException("Invalid APK size")

        val apk = File(context.cacheDir, "updates/ufh-intranet.apk")
        val directory = apk.parentFile!!
        if (!directory.mkdirs() && !directory.isDirectory) throw IOException("Cannot create update cache")
        if (apk.exists() && !apk.delete()) throw IOException("Cannot clear previous APK")

        val partial = File.createTempFile("ufh-intranet-", ".part", directory)
        try {
            onStatus("Downloading v${release.versionName}...")
            val digest = MessageDigest.getInstance("SHA-256")
            val request = Request.Builder().url(cfg.apiBase + release.downloadPath).get()
                .apply { if (!token.isNullOrBlank()) header("Authorization", "Bearer $token") }.build()
            var size = 0L
            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful) throw IOException("APK download failed (HTTP ${response.code})")
                val body = response.body ?: throw IOException("Missing APK download")
                body.byteStream().use { input ->
                    partial.outputStream().buffered().use { output ->
                        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                        while (true) {
                            ensureActive()
                            val count = input.read(buffer)
                            if (count < 0) break
                            size += count
                            if (size > release.sizeBytes) throw IOException("APK exceeds advertised size")
                            digest.update(buffer, 0, count)
                            output.write(buffer, 0, count)
                        }
                    }
                }
            }

            onStatus("Verifying SHA-256...")
            val actualSha256 = digest.digest().joinToString("") { "%02x".format(it) }
            if (actualSha256 != release.sha256.lowercase()) throw IOException("APK SHA-256 mismatch")
            if (size != release.sizeBytes) throw IOException("APK size mismatch")
            ensureActive()
            if (!partial.renameTo(apk)) throw IOException("Cannot save verified APK")
            apk
        } finally {
            partial.delete()
        }
    }

    fun launchInstall(context: Context, apkFile: File): Boolean {
        if (!context.packageManager.canRequestPackageInstalls()) {
            context.startActivity(
                Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${context.packageName}"))
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            )
            return false
        }

        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", apkFile)
        context.startActivity(
            Intent(Intent.ACTION_VIEW)
                .setDataAndType(uri, "application/vnd.android.package-archive")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK),
        )
        return true
    }
}
