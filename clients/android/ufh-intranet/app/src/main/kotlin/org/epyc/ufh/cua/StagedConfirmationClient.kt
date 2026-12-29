package org.epyc.ufh.cua

/** Server-issued single-use HMAC confirmation proposal (signature is verified server-side on /v1/cua/android/confirm). */
data class ConfirmationProposal(
    val proposalId: String, val nonce: String, val signature: String, val expiresAt: Long,
    val summary: String, val plannedGeneration: ScreenGeneration,
)

data class ConfirmationReceipt(
    val proposalId: String, val nonce: String, val approvalChannel: String, val plannedGeneration: ScreenGeneration,
)

class ConfirmationRejectedException(val reason: String) : RuntimeException(reason)

/** Local state machine; rejects expired/replayed/drifted/unknown proposals before any network call. */
class StagedConfirmationClient(
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    /** POST /v1/cua/android/confirm; true if server accepted. Null = local-only. */
    private val transport: ((ConfirmationProposal, String) -> Boolean)? = null,
) {
    private val proposals = HashMap<String, ConfirmationProposal>()
    private val usedNonces = HashSet<String>()      // approved at least once
    private val consumedNonces = HashSet<String>()  // receipt spent by executor

    @Synchronized fun stage(p: ConfirmationProposal) { proposals[p.proposalId] = p }

    @Synchronized fun approve(proposalId: String, channel: String, live: ScreenGeneration): ConfirmationReceipt {
        if (channel != "button" && channel != "voice") throw ConfirmationRejectedException("bad_channel")
        val p = proposals[proposalId] ?: throw ConfirmationRejectedException("unknown_proposal")
        if (p.signature.isBlank() || p.nonce.isBlank()) throw ConfirmationRejectedException("unsigned")
        if (clockMs() >= p.expiresAt) throw ConfirmationRejectedException("expired")
        if (p.nonce in usedNonces) throw ConfirmationRejectedException("replayed")
        if (drifted(p.plannedGeneration, live)) throw ConfirmationRejectedException("generation_drift")
        if (transport != null && !transport.invoke(p, channel)) throw ConfirmationRejectedException("server_rejected")
        usedNonces.add(p.nonce)
        return ConfirmationReceipt(p.proposalId, p.nonce, channel, p.plannedGeneration)
    }

    /** Spend a receipt exactly once. */
    @Synchronized fun consume(r: ConfirmationReceipt): Boolean = consumedNonces.add(r.nonce)

    /** Barge-in: drop every pending proposal and mark its nonce spent so stale nonces cannot be replayed. */
    @Synchronized fun invalidateAll(): Int {
        val n = proposals.size
        proposals.values.forEach { usedNonces.add(it.nonce); consumedNonces.add(it.nonce) }
        proposals.clear()
        return n
    }

    @Synchronized fun isSpent(r: ConfirmationReceipt): Boolean = r.nonce in consumedNonces

    companion object {
        fun drifted(a: ScreenGeneration, b: ScreenGeneration) =
            a.packageName != b.packageName || a.windowId != b.windowId || a.treeSha256 != b.treeSha256
    }
}
