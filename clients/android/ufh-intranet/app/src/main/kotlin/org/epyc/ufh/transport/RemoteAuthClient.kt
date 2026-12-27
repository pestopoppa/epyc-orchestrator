package org.epyc.ufh.transport

import java.io.IOException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

object RemoteAuthClient {
    private val client = OkHttpClient.Builder().followRedirects(false).build()
    private val JSON = "application/json".toMediaType()

    suspend fun login(baseUrl: String, password: String, http: OkHttpClient = client): String = withContext(Dispatchers.IO) {
        val body = JSONObject().put("password", password).toString().toRequestBody(JSON)
        val req = Request.Builder().url(baseUrl.trimEnd('/') + "/v1/ufh/auth/login").post(body).build()
        http.newCall(req).execute().use { resp ->
            when (resp.code) {
                200 -> JSONObject(resp.body?.string() ?: throw IOException("Empty response")).getString("token")
                401 -> throw IOException("Wrong password")
                429 -> throw IOException("Too many attempts — locked out briefly")
                else -> throw IOException("HTTP ${resp.code}")
            }
        }
    }

    suspend fun logout(baseUrl: String, token: String, http: OkHttpClient = client) {
        withContext(Dispatchers.IO) {
            try {
                val req = Request.Builder().url(baseUrl.trimEnd('/') + "/v1/ufh/auth/logout")
                    .header("Authorization", "Bearer $token")
                    .post("{}".toRequestBody(JSON)).build()
                http.newCall(req).execute().close()
            } catch (_: Exception) { }
        }
    }
}
