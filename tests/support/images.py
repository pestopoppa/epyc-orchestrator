"""Shared image payloads for tests."""

import base64

# Minimal valid 1x1 RGB PNG.
PNG_1X1_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
    "53de0000000c4944415408d763f8ffffff0005fe02fedccc59e70000000049"
    "454e44ae426082"
)
PNG_1X1_B64 = base64.b64encode(PNG_1X1_BYTES).decode()
