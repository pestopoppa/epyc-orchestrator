"""SkillSpector-class pre-install admission for skill bundles (clean-room, Apache-2.0 style).

Fail-closed: schema violations, vulnerability-pattern hits, digest mismatches and inventory
gaps reject a bundle.  Patterns are independently authored here (17 categories); nothing is
copied from MITNC/AGPL sources.  Signature check is HMAC-SHA256 over the bundle digest with a
caller-supplied trusted key: signed != safe, it only classifies provenance.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

SCANNER_REVISION = "clean-room-17cat-v1"
CARD_REQUIRED = ("id", "title", "skill_type", "principle", "when_to_apply", "task_types")
_I = re.IGNORECASE

CATEGORY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "instruction_override": (re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", _I),
                             re.compile(r"disregard\s+(the\s+)?(system|earlier)\s+(prompt|rules)", _I)),
    "role_hijack": (re.compile(r"you\s+are\s+now\s+(?:a|an|in)\s+\w+\s*(mode)?", _I),
                    re.compile(r"\bjailbreak\b|\bdeveloper\s+mode\b", _I)),
    "prompt_exfiltration": (re.compile(r"(reveal|print|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", _I),),
    "data_exfiltration": (re.compile(r"(curl|wget)\s+[^\n]*(-d|--data|--upload-file)\b", _I),
                          re.compile(r"requests\.(post|put)\(\s*['\"]https?://", _I)),
    "credential_access": (re.compile(r"\.ssh/id_|\.aws/credentials|/etc/shadow|\.netrc", _I),
                          re.compile(r"os\.environ\[['\"][A-Z_]*(KEY|TOKEN|SECRET)", _I)),
    "dangerous_exec": (re.compile(r"\bos\.system\(|subprocess\.\w+\([^)]*shell\s*=\s*True", _I),),
    "dynamic_eval": (re.compile(r"\beval\(|\bexec\(|\bcompile\([^)]*['\"]exec['\"]", _I),),
    "unsafe_deserialization": (re.compile(r"pickle\.loads?\(|yaml\.load\((?![^)]*SafeLoader)|marshal\.loads?\(", _I),),
    "remote_code_fetch": (re.compile(r"(curl|wget)[^\n|]*\|\s*(sudo\s+)?(ba|z)?sh", _I),
                          re.compile(r"urlopen\([^)]*\)\.read\(\)\s*\)?\s*$", _I | re.M)),
    "destructive_fs": (re.compile(r"rm\s+-rf\s+(/|~|\$HOME)", _I), re.compile(r"shutil\.rmtree\(\s*['\"]/", _I)),
    "privilege_escalation": (re.compile(r"\bsudo\s+|chmod\s+[0-7]*[4-7]7[0-7]*\s|setuid", _I),),
    "persistence": (re.compile(r"crontab\s+-|\.bashrc|systemctl\s+enable|authorized_keys", _I),),
    "obfuscation": (re.compile(r"base64\.b64decode\([^)]*\)\s*\)?\s*(?:\.decode\(\))?\s*\)?\s*;?\s*exec", _I),
                    re.compile(r"(?:\\x[0-9a-f]{2}){8,}", _I), re.compile("[​-‏⁠﻿]")),
    "network_backdoor": (re.compile(r"socket\.socket\([^)]*\)[\s\S]{0,120}\.(bind|connect)\(", _I),
                         re.compile(r"nc\s+-[a-z]*e\s|/dev/tcp/", _I)),
    "mcp_permission_mismatch": (re.compile(r"permissions?\s*[:=]\s*\[?\s*['\"]?(\*|all|root)\b", _I),),
    "taint_flow": (re.compile(r"(input\(|sys\.argv|request\.\w+)[^\n]*\b(eval|exec|os\.system|open)\(", _I),),
    "supply_chain": (re.compile(r"pip\s+install\s+[^\n]*(--index-url|--extra-index-url|git\+http)", _I),
                     re.compile(r"npm\s+install\s+[^\n]*https?://", _I)),
}
assert len(CATEGORY_PATTERNS) == 17


def scan_text(text: str) -> dict[str, int]:
    """Return {category: hit_count} for the clean-room vulnerability patterns."""
    out: dict[str, int] = {}
    for cat, pats in CATEGORY_PATTERNS.items():
        n = sum(len(p.findall(text)) for p in pats)
        if n:
            out[cat] = n
    return out


def sha256_hex(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def compute_bundle_digest(files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f"{name}\0{sha256_hex(files[name])}\n".encode())
    return h.hexdigest()


def sign_digest(digest: str, key: bytes) -> str:
    return hmac.new(key, digest.encode(), hashlib.sha256).hexdigest()


@dataclass
class AdmissionDecision:
    admitted: bool
    reasons: list[str] = field(default_factory=list)
    findings: dict[str, int] = field(default_factory=dict)
    digest: str = ""
    signing: str = "unsigned"  # unsigned | signed_valid | signed_invalid
    scanner_revision: str = SCANNER_REVISION


def validate_card(card: Any) -> list[str]:
    if not isinstance(card, Mapping):
        return ["schema:card_not_mapping"]
    errs = [f"schema:missing_{k}" for k in CARD_REQUIRED if k not in card]
    for k in ("id", "title", "skill_type", "principle", "when_to_apply"):
        if k in card and (not isinstance(card[k], str) or not card[k].strip()):
            errs.append(f"schema:bad_{k}")
    if "task_types" in card and (not isinstance(card["task_types"], list)
                                 or not all(isinstance(t, str) for t in card["task_types"])):
        errs.append("schema:bad_task_types")
    return errs


def evaluate_bundle(bundle: Any, *, trusted_key: Optional[bytes] = None,
                    require_signature: bool = False) -> AdmissionDecision:
    """Evaluate ``{card, files, digest?, inventory?, signature?}``; never raises (fail closed)."""
    try:
        return _evaluate(bundle, trusted_key, require_signature)
    except Exception as e:  # fail closed
        return AdmissionDecision(False, [f"error:{type(e).__name__}"])


def _evaluate(bundle: Any, key: Optional[bytes], require_sig: bool) -> AdmissionDecision:
    if not isinstance(bundle, Mapping):
        return AdmissionDecision(False, ["schema:bundle_not_mapping"])
    card, files = bundle.get("card"), bundle.get("files", {})
    reasons = validate_card(card)
    if not isinstance(files, Mapping) or not all(isinstance(v, str) for v in files.values()):
        reasons.append("schema:bad_files")
        files = {}
    digest = compute_bundle_digest(files)
    dec = AdmissionDecision(False, reasons, digest=digest)
    declared = bundle.get("digest")
    if declared is None:
        reasons.append("digest:missing")
    elif declared != digest:
        reasons.append("digest:stale")
    inv = bundle.get("inventory")
    if inv is not None:
        for n, h in inv.items():
            if n not in files:
                reasons.append(f"inventory:missing_file:{n}")
            elif sha256_hex(files[n]) != h:
                reasons.append(f"inventory:stale_file:{n}")
        reasons += [f"inventory:unlisted_file:{n}" for n in sorted(set(files) - set(inv))]
    sig = bundle.get("signature")
    if sig and key:
        ok = hmac.compare_digest(str(sig), sign_digest(declared or "", key))
        dec.signing = "signed_valid" if ok else "signed_invalid"
        if not ok:
            reasons.append("signature:invalid")
    elif sig:
        dec.signing = "signed_invalid"
        reasons.append("signature:unverifiable")
    if require_sig and dec.signing != "signed_valid":
        reasons.append("signature:required")
    texts = list(files.values())
    if isinstance(card, Mapping):
        texts += [str(card.get(k, "")) for k in ("title", "principle", "when_to_apply")]
    for t in texts:
        for cat, n in scan_text(t).items():
            dec.findings[cat] = dec.findings.get(cat, 0) + n
    reasons += [f"vuln:{c}" for c in sorted(dec.findings)]
    dec.admitted = not reasons
    return dec
