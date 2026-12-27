package org.epyc.ufh.transport

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody

object AttachmentRules {
    const val MAX_BYTES = 20 * 1024 * 1024
    val ALLOWED_MIME = setOf("image/png", "image/jpeg", "image/webp", "application/pdf")
    fun validate(mime: String, size: Long) {
        require(mime in ALLOWED_MIME) { "Unsupported type: $mime" }
        require(size in 1..MAX_BYTES) { "Attachment size out of bounds: $size" }
    }
}

class AttachmentUploader(
    private val cfg: () -> EndpointConfig,
    private val token: () -> String?,
    private val http: OkHttpClient = OkHttpClient.Builder().followRedirects(false).build(),
) {
    /** Multipart upload to /v1/documents/process/upload (field `file`). Returns response JSON. */
    suspend fun upload(name: String, mime: String, bytes: ByteArray): String {
        AttachmentRules.validate(mime, bytes.size.toLong())
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart(MultipartFields.FILE, name, bytes.toRequestBody(mime.toMediaType()))
            .addFormDataPart(MultipartFields.OUTPUT_FORMAT, "bbox")
            .addFormDataPart(MultipartFields.MAX_PAGES, "100")
            .addFormDataPart(MultipartFields.EXTRACT_FIGURES, "true")
            .addFormDataPart(MultipartFields.DESCRIBE_FIGURES, "false").build()
        val req = Request.Builder().url(cfg().apiBase + Paths.DOCUMENT_UPLOAD)
            .apply { token()?.let { header("Authorization", "Bearer $it") } }.post(body).build()
        return http.newCall(req).consume {
            if (!it.isSuccessful) throw java.io.IOException("HTTP ${it.code}")
            it.body!!.string()
        }
    }
}
