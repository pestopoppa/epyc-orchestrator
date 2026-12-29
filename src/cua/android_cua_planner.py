"""Plan one Android action from a generation-bound accessibility snapshot."""

from __future__ import annotations

import json
import re
import secrets
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StrictBool, model_validator

from src.cua.bounded_events_guards import DriftConflictError, StagedProposalManager, StagingError
from src.cua.linux_sandbox_harness import (
    CaptchaChallengeRefusedError,
    StaleScreenGenerationError,
    detect_and_refuse_challenge,
    frame_digest,
)
from src.tools import flashcua_ril as ril

if TYPE_CHECKING:
    from src.api.a2ui_preference_capture import SignedActionCallback

_PackageName = Annotated[
    str, Field(strict=True, max_length=255, pattern=r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$")
]
_WindowId = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
_SequenceNumber = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
_Sha256 = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]
_NodeId = (
    Annotated[int, Field(strict=True, ge=0, le=ril.ANDROID_RIL_MAX_NODE_ID)]
    | Annotated[
        str,
        Field(
            strict=True,
            min_length=1,
            max_length=ril.ANDROID_RIL_MAX_APP,
            pattern=r"^[^\x00-\x1f]+$",
        ),
    ]
)
_AxLabel = Annotated[str, Field(strict=True, max_length=4096, pattern=r"^[^\x1e\x1f]*$")]
_Coordinate = Annotated[int, Field(strict=True, ge=0, le=ril.ANDROID_RIL_MAX_COORDINATE)]
_Boundary = Annotated[int, Field(strict=True, ge=-(2**31), le=2**31 - 1)]
_Bbox = tuple[_Boundary, _Boundary, _Boundary, _Boundary]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AndroidAxNode(_Contract):
    node_id: _NodeId
    bounds: _Bbox  # Left, top, right, bottom in screen pixels. Right and bottom are exclusive.
    class_name: _AxLabel = ""
    text: _AxLabel = ""
    content_description: _AxLabel = Field(
        default="", validation_alias=AliasChoices("content_description", "content_desc")
    )
    resource_id: _AxLabel = ""
    clickable: StrictBool = False
    editable: StrictBool = False
    scrollable: StrictBool = False
    focused: StrictBool = False
    focusable: StrictBool = False
    password: StrictBool = False

    @model_validator(mode="after")
    def check_bounds(self) -> AndroidAxNode:
        left, top, right, bottom = self.bounds
        if left > right or top > bottom:
            raise ValueError("AX bounds must be ordered left, top, right, bottom")
        return self


class AndroidAxSnapshot(_Contract):
    package_name: _PackageName
    window_id: _WindowId
    seq: _SequenceNumber
    flag_secure: StrictBool
    app_label: _AxLabel = ""
    nodes: tuple[AndroidAxNode, ...] = Field(max_length=2048)

    @model_validator(mode="after")
    def check_node_ids(self) -> AndroidAxSnapshot:
        if len({node.node_id for node in self.nodes}) != len(self.nodes):
            raise ValueError("AX node IDs must be unique within a snapshot")
        return self


class _GenerationFields(_Contract):
    package_name: _PackageName = Field(validation_alias=AliasChoices("package_name", "package"))
    window_id: _WindowId
    tree_sha256: _Sha256
    seq: _SequenceNumber


class ScreenGeneration(_GenerationFields):
    composite_hash: _Sha256


class AndroidCuaPlanRequest(_Contract):
    snapshot: AndroidAxSnapshot
    screen_generation: ScreenGeneration
    utterance: Annotated[str, Field(strict=True, min_length=1, max_length=4608)] = Field(
        validation_alias=AliasChoices("utterance", "intent")
    )
    dry_run: StrictBool = True
    allowlisted_packages: list[str] = Field(default_factory=list)
    execution_mode: Literal["dry_run", "guarded_exec"] = "dry_run"
    session_id: Annotated[str, Field(strict=True, max_length=255)] | None = None

    @model_validator(mode="before")
    @classmethod
    def unpack_device_snapshot(cls, data: object) -> object:
        # The device submits the nested generation after its on-device surface check.
        if not isinstance(data, dict) or not isinstance(data.get("snapshot"), dict):
            return data
        snapshot = data["snapshot"]
        if "generation" not in snapshot:
            return data
        if "screen_generation" in data or {"package_name", "window_id", "seq"} & snapshot.keys():
            raise ValueError("Provide one Android screen generation envelope")
        if data.get("dry_run") is not True and data.get("execution_mode") != "guarded_exec":
            raise ValueError("Device snapshots must explicitly request dry_run")
        fields = _GenerationFields.model_validate(snapshot["generation"]).model_dump()
        return {
            **data,
            "snapshot": {
                "flag_secure": False,
                **{key: value for key, value in snapshot.items() if key != "generation"},
                **{key: fields[key] for key in ("package_name", "window_id", "seq")},
            },
            "screen_generation": {**fields, "composite_hash": _canonical_sha256(fields)},
        }


class AndroidTargetBounds(_Contract):
    x: _Coordinate
    y: _Coordinate
    bbox: _Bbox


class AndroidCuaPlanResponse(_Contract):
    status: Literal["planned", "blocked", "no_match"]
    screen_generation: ScreenGeneration
    dry_run: bool = True
    execute: bool = False
    live_dispatch_allowed: bool = False
    ok: bool = True
    blocked: bool = False
    reason: str | None = None
    allowlist_checked: bool = False
    requires_confirmation: bool = False
    confirmation_proposal_id: str | None = None
    confirmation_nonce: str | None = None
    confirmation_signature: str | None = None
    confirmation_expires_at: float | None = None
    confirmation_summary: str | None = None
    blocked_reason: str | None = None
    matched_node_id: _NodeId | None = None
    target_bounds: AndroidTargetBounds | None = None
    ril_token: str | None = None
    action: dict[str, int | str] | None = None
    fast_path: bool = False


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return frame_digest(payload.encode("utf-8"))


def compute_screen_generation_hash(
    package_name: str,
    window_id: int,
    nodes: Sequence[AndroidAxNode | Mapping[str, object]],
    seq: int,
) -> ScreenGeneration:
    """Hash the device's ordered AX encoding, then hash the compact JSON generation fields."""
    canonical_nodes = []
    for raw_node in nodes:
        node = AndroidAxNode.model_validate(raw_node)
        # Device IDs are strings. Reserve a control prefix for server-side integer IDs.
        node_id = node.node_id if isinstance(node.node_id, str) else f"\x1d{node.node_id}"
        canonical_nodes.append(
            "\x1f".join(
                (
                    node_id,
                    node.class_name,
                    node.text,
                    node.content_description,
                    node.resource_id,
                    ",".join(map(str, node.bounds)),
                    str(int(node.clickable)),
                    str(int(node.editable)),
                    str(int(node.scrollable)),
                    str(int(node.focused)),
                    str(int(node.password)),
                    # Keep the Phase 1 digest when focusable is absent.
                    *(("focusable",) if node.focusable else ()),
                )
            )
        )
    tree_sha256 = frame_digest("\x1e".join(canonical_nodes).encode("utf-8"))
    fields = {
        "package_name": package_name,
        "window_id": window_id,
        "tree_sha256": tree_sha256,
        "seq": seq,
    }
    return ScreenGeneration(**fields, composite_hash=_canonical_sha256(fields))


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _surface_words(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = "".join(char for char in value if unicodedata.category(char) != "Cf")
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


_SETTINGS_PACKAGES = (
    "com.android.settings",
    "com.android.security",
    "com.android.systemui",
    "com.android.permissioncontroller",
    "com.google.android.permissioncontroller",
    "com.google.android.security",
    "com.google.android.settings",
    "app.grapheneos",
    "com.android.keychain",
    "com.android.vending",
    "com.google.android.gms",
    "com.android.packageinstaller",
    "com.android.providers.settings",
)
_OTHER_SENSITIVE_PACKAGES = {
    "password_manager": (
        "com.agilebits.onepassword",
        "com.onepassword",
        "com.x8bit.bitwarden",
        "com.bitwarden",
        "org.keepassdroid",
        "com.kunzisoft.keepass",
        "keepass2android",
        "com.keepassdroid",
        "com.dashlane",
        "ch.protonpass",
        "proton.android.pass",
        "me.proton.android.pass",
        "com.lastpass",
        "com.callpod.android_apps.keeper",
        "com.nordpass",
        "org.proton.pass",
    ),
    "authentication_or_lock_screen": (
        "com.google.android.apps.authenticator2",
        "com.authy",
        "com.azure.authenticator",
        "org.fedorahosted.freeotp",
        "com.beemdevelopment.aegis",
        "org.shadowice.flocke.andotp",
        "io.stoplight.2fas",
        "com.yubico",
        "com.duosecurity",
    ),
    "banking_wallet_or_payment": (
        "com.paypal",
        "com.venmo",
        "com.squareup.cash",
        "com.google.android.apps.walletnfcrel",
        "com.google.android.apps.nbu.paisa",
        "com.coinbase",
        "io.metamask",
        "com.wallet.crypto.trustapp",
        "org.toshi",
        "com.binance",
        "com.revolut",
        "com.transferwise",
        "com.chase",
        "com.wf.wellsfargomobile",
        "com.infonow.bofa",
        "com.citi",
        "com.americanexpress",
        "com.samsung.android.spay",
        "de.number26",
        "it.intesasanpaolo",
        "com.unicredit",
        "com.stripe",
    ),
}
_SENSITIVE_PACKAGE_KEYWORDS = {
    "banking_wallet_or_payment": ("bank", "wallet", "payment", "crypto"),
    "password_manager": ("keepass", "bitwarden", "1password", "dashlane", "protonpass"),
    "authentication_or_lock_screen": (
        "authenticator",
        "otp",
        "lockscreen",
        "biometric",
        "fingerprint",
    ),
}
_SETTINGS_LABELS = re.compile(
    r"\b(?:security settings|android (?:settings|security)|"
    r"graphene ?os (?:settings|security)|permission controller|security and privacy|"
    r"privacy and security|device security|security center)\b"
)
_FINANCE = re.compile(
    r"\b(?:bank\w*|wallet\w*|payments?|pay|checkout|credit unions?|card number|"
    r"paypal|venmo|cashapp|revolut|wise transfer|chime|chase|zelle|stripe|"
    r"coinbase|binance|metamask|trustwallet|monzo|n26|wellsfargo|bankofamerica|"
    r"capitalone|citibank|citi|hsbc|gpay|spay|googlepay|samsungpay|"
    r"iban|cvv|cvc|routing number|seed phrase|recovery phrase|credit card)\b"
)
_PASSWORD_MANAGERS = re.compile(
    r"\b(?:password (?:manager|vault)|bitwarden|keepass\w*|lastpass|1password|onepassword|"
    r"agilebits|dashlane|proton ?pass|nord ?pass|keepersecurity|enpass|roboform|"
    r"passbolt|pwsafe|lasso|keeper password)\b"
)
_AUTH = re.compile(
    r"\b(?:[2m] ?fa|otp|totp|hotp|passkeys?|password|passcodes?|auth\w*|"
    r"two (?:factor|step)|multi factor|verification code|"
    r"security (?:code|key)|one time (?:code|password|pin)|enter (?:your )?pin|"
    r"pin (?:code|entry)|log ?in|sign ?in|unlock|lock ?screen|keyguard|"
    r"device lock|screen lock|biometric\w*|fingerprint|duosecurity|duo mobile)\b"
)
_ANTI_BOT = re.compile(
    r"\b(?:anti ?bot|human verification|verify (?:that )?you(?: are| re) (?:a )?human|"
    r"confirm (?:that )?you(?: are| re) (?:a )?human|"
    r"prove (?:that )?you(?: are| re) (?:a )?human|"
    r"checking your browser|i(?: am| m) not a robot|bot (?:check|detection)|cf challenge)\b"
)


class SensitiveSurfaceDenylist:
    """Conservatively refuse sensitive surfaces from supplied Android metadata."""

    @staticmethod
    def is_captcha(value: str) -> bool:
        words = _surface_words(value)
        try:
            detect_and_refuse_challenge(words)
        except CaptchaChallengeRefusedError:
            return True
        return bool(_ANTI_BOT.search(words))

    @classmethod
    def refusal_reason(
        cls,
        snapshot: AndroidAxSnapshot,
        *,
        app_target: str = "",
        bare_pay_target: AndroidAxNode | None = None,
    ) -> str | None:
        if snapshot.flag_secure:
            return "flag_secure"
        for package in (snapshot.package_name, app_target):
            package = package.casefold()
            for reason, prefixes in (
                ("settings_or_security", _SETTINGS_PACKAGES),
                *_OTHER_SENSITIVE_PACKAGES.items(),
            ):
                if package.startswith(prefixes):
                    return reason
            for reason, keywords in _SENSITIVE_PACKAGE_KEYWORDS.items():
                if any(keyword in package for keyword in keywords):
                    return reason
        if "settings" in map(_normalize, (snapshot.app_label, app_target)):
            return "settings_or_security"
        labels = [snapshot.package_name, snapshot.app_label, app_target]
        for node in snapshot.nodes:
            labels.append(" ".join((node.text, node.content_description, node.resource_id)))
            if cls.is_captcha(node.class_name):
                return "captcha_or_anti_bot"
        if any(cls.is_captcha(value) for value in labels):
            return "captcha_or_anti_bot"
        words = [_surface_words(value) for value in labels]
        finance_words = words
        if bare_pay_target is not None:
            # A bare button verb can be staged. Other finance indicators still block.
            finance_words = words[:3] + [
                _surface_words(
                    " ".join(
                        label
                        for label in (node.text, node.content_description, node.resource_id)
                        if not (node is bare_pay_target and _normalize(label) == "pay")
                    )
                )
                for node in snapshot.nodes
            ]
        for pattern, reason in (
            (_SETTINGS_LABELS, "settings_or_security"),
            (_FINANCE, "banking_wallet_or_payment"),
            (_PASSWORD_MANAGERS, "password_manager"),
            (_AUTH, "authentication_or_lock_screen"),
        ):
            if any(
                pattern.search(value) for value in (finance_words if pattern is _FINANCE else words)
            ):
                return reason
        if any(node.password for node in snapshot.nodes):
            return "authentication_or_lock_screen"
        return None


_NODE_INTENT = re.compile(r"(tap|click|long press)\s+(.+)", re.IGNORECASE | re.DOTALL)
_TYPE_INTENT = re.compile(r"type\s(.*)\sinto\s+(.+)", re.IGNORECASE | re.DOTALL)
_OPEN_INTENT = re.compile(r"open\s+(.+)", re.IGNORECASE)
_SWIPE_INTENT = re.compile(r"swipe (up|down|left|right)")
_NAVIGATION = {"go back": ril.back, "go home": ril.home, "open recents": ril.recents}


def _area(node: AndroidAxNode) -> int:
    left, top, right, bottom = node.bounds
    limit = ril.ANDROID_RIL_MAX_COORDINATE + 1
    if not (0 <= left < right <= limit and 0 <= top < bottom <= limit):
        return 0
    return (right - left) * (bottom - top)


def _match_node(
    nodes: Sequence[AndroidAxNode], label: str, *, editable: bool
) -> AndroidAxNode | None:
    label = _normalize(label)
    if not label:
        return None
    visible = [
        node for node in nodes if _area(node) and (node.editable if editable else node.clickable)
    ]
    matches = [
        node for node in visible if label in map(_normalize, (node.text, node.content_description))
    ]
    if not matches:
        matches = [
            node
            for node in visible
            if label in map(_normalize, (node.resource_id, node.resource_id.rsplit("/", 1)[-1]))
        ]
    return matches[0] if len(matches) == 1 else None


def _target_bounds(node: AndroidAxNode) -> AndroidTargetBounds:
    left, top, right, bottom = node.bounds
    return AndroidTargetBounds(x=(left + right) // 2, y=(top + bottom) // 2, bbox=node.bounds)


def _swipe_match(
    nodes: Sequence[AndroidAxNode], direction: str
) -> tuple[dict | None, AndroidAxNode | None]:
    axis = 0 if direction in {"left", "right"} else 1
    candidates = [
        node
        for node in nodes
        if node.scrollable and _area(node) and node.bounds[axis + 2] - node.bounds[axis] >= 2
    ]
    node = max(candidates, key=_area, default=None)
    if node is None or sum(_area(candidate) == _area(node) for candidate in candidates) > 1:
        return None, None
    target = _target_bounds(node)
    low, high = node.bounds[axis], node.bounds[axis + 2] - 1
    inset = (high - low) // 4
    start, end = low + inset, high - inset
    if direction in {"up", "left"}:
        start, end = end, start
    if axis == 0:
        return ril.swipe(start, target.y, end, target.y), node
    return ril.swipe(target.x, start, target.x, end), node


def _match_action(
    utterance: str, nodes: Sequence[AndroidAxNode], app_target: str
) -> tuple[dict | None, AndroidAxNode | None]:
    command = _normalize(utterance)
    if command in _NAVIGATION:
        return _NAVIGATION[command](), None
    if app_target:
        return ril.open_app(app_target), None
    if match := _SWIPE_INTENT.fullmatch(command):
        return _swipe_match(nodes, match[1])
    if match := _NODE_INTENT.fullmatch(utterance):
        node = _match_node(nodes, match[2], editable=False)
        if node is not None:
            target = _target_bounds(node)
            action = ril.long_press if match[1].casefold() == "long press" else ril.tap
            return action(target.x, target.y), node
    if match := _TYPE_INTENT.fullmatch(utterance):
        node = _match_node(nodes, match[2], editable=True)
        if node is not None:
            return ril.set_text(node.node_id, match[1]), node
    return None, None


def plan_android_cua_action(
    req: AndroidCuaPlanRequest,
    *,
    confirmation_service: AndroidCuaConfirmationService | None = None,
) -> AndroidCuaPlanResponse:
    """Verify the snapshot and plan one action under the requested dispatch policy."""
    snapshot = req.snapshot
    generation = req.screen_generation

    def blocked(reason: str, *, checked: bool = False) -> AndroidCuaPlanResponse:
        return AndroidCuaPlanResponse(
            status="blocked",
            blocked_reason=reason,
            reason=reason,
            ok=False,
            blocked=True,
            screen_generation=generation,
            dry_run=req.dry_run,
            allowlist_checked=checked,
        )

    observed = _snapshot_generation(snapshot)
    if req.dry_run and observed != generation:
        return blocked("screen_generation_mismatch")

    utterance = req.utterance.lstrip()
    if SensitiveSurfaceDenylist.is_captcha(utterance):
        return blocked("captcha_or_anti_bot")
    app_match = _OPEN_INTENT.fullmatch(utterance)
    app_target = (
        app_match[1].strip() if app_match and _normalize(utterance) != "open recents" else ""
    )
    bare_pay_target = None
    if not req.dry_run and (match := _NODE_INTENT.fullmatch(utterance)):
        if _normalize(match[2]) == "pay":
            bare_pay_target = _match_node(snapshot.nodes, match[2], editable=False)
    if reason := SensitiveSurfaceDenylist.refusal_reason(
        snapshot, app_target=app_target, bare_pay_target=bare_pay_target
    ):
        return blocked(reason)

    if not req.dry_run:
        try:
            verify_screen_generation(generation, observed)
        except StaleScreenGenerationError:
            return blocked("stale_screen_generation")
        if observed != generation:
            return blocked("screen_generation_mismatch")
        for package in (snapshot.package_name, app_target):
            if package and package not in req.allowlisted_packages:
                return blocked(f"package_not_allowlisted:{package}", checked=True)

    unmatched = AndroidCuaPlanResponse(
        status="no_match",
        ok=False,
        screen_generation=generation,
        dry_run=req.dry_run,
        allowlist_checked=not req.dry_run,
    )

    action, node = _match_action(utterance, snapshot.nodes, app_target)
    if action is None:
        return unmatched
    try:
        token = ril.encode_android_ril_action(action)
    except ril.RilParseError:
        return unmatched
    execute = not req.dry_run and not is_mutating_android_action(action, node)
    confirmation = {}
    if not req.dry_run and not execute:
        service = confirmation_service or android_cua_confirmation_service
        callback = service.stage(action, generation, req.session_id or "")
        verb = action["kind"].replace("_", " ").capitalize()
        if node and action["kind"] != "set_text":
            label = node.text or node.content_description or node.resource_id
            verb = f"{verb} {label}"
        confirmation = {
            "requires_confirmation": True,
            "confirmation_proposal_id": callback.action_id,
            "confirmation_nonce": callback.nonce,
            "confirmation_signature": callback.signature,
            "confirmation_expires_at": callback.expires_at,
            "confirmation_summary": f"{verb} in {snapshot.package_name}",
        }
    return AndroidCuaPlanResponse(
        status="planned",
        dry_run=req.dry_run,
        execute=execute,
        live_dispatch_allowed=execute,
        allowlist_checked=not req.dry_run,
        screen_generation=generation,
        matched_node_id=node.node_id if node else None,
        target_bounds=_target_bounds(node) if node else None,
        ril_token=token,
        action=action,
        fast_path=True,
        **confirmation,
    )


_MUTATING_VERBS = re.compile(
    r"\b(?:send|delete|call|pay|submit|install|remove|purchase|transfer|uninstall|erase|reset)\b"
)
_Action = dict[str, int | str]


def is_mutating_android_action(
    action: Mapping[str, int | str], target_node: AndroidAxNode | None
) -> bool:
    kind = action.get("kind")
    if kind == "set_text":
        return True
    return (
        kind in {"tap", "long_press"}
        and target_node is not None
        and any(
            _MUTATING_VERBS.search(_surface_words(label))
            for label in (
                target_node.text,
                target_node.content_description,
                target_node.resource_id,
            )
        )
    )


def _generation_binding(generation: ScreenGeneration) -> tuple[str, int, str]:
    return generation.package_name, generation.window_id, generation.tree_sha256


def verify_screen_generation(expected: ScreenGeneration, current: ScreenGeneration) -> None:
    if _generation_binding(expected) != _generation_binding(current):
        raise StaleScreenGenerationError("Android screen generation changed")


class AndroidCuaConfirmRequest(_Contract):
    proposal_id: str
    nonce: str
    signature: str
    approved: StrictBool
    approval_channel: Literal["button", "voice"] = "button"
    current_generation: ScreenGeneration
    emergency_stopped: StrictBool = False


class AndroidCuaConfirmResponse(_Contract):
    ok: bool = False
    approved: bool = False
    blocked: bool = False
    execute: bool = False
    reason: str | None = None
    action: _Action | None = None


@dataclass(frozen=True)
class _PendingConfirmation:
    manager: StagedProposalManager
    generation: ScreenGeneration
    callback: SignedActionCallback


class AndroidCuaConfirmationService:
    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = Lock()
        self._pending: dict[str, _PendingConfirmation] = {}
        self._authority = None

    def stage(
        self, action: _Action, generation: ScreenGeneration, session_id: str
    ) -> SignedActionCallback:
        # API initialization also imports the Android routes.
        from src.api.a2ui_preference_capture import ActionNonceAuthority

        proposal_id = secrets.token_hex(16)
        binding = _canonical_sha256(_generation_binding(generation))
        manager = StagedProposalManager(commit=lambda staged: staged)
        manager.stage(dict(action), binding)
        with self._lock:
            if self._authority is None:
                self._authority = ActionNonceAuthority(secrets.token_bytes(32), clock=self._clock)
            now = self._clock()
            for expired_id in [
                key for key, pending in self._pending.items() if pending.callback.expires_at < now
            ]:
                self._pending.pop(expired_id).manager.discard()
            callback = self._authority.issue(session_id, proposal_id, binding)
            self._pending[proposal_id] = _PendingConfirmation(manager, generation, callback)
        return callback

    def invalidate_session(self, session_id: str) -> int:
        """Discard and revoke every confirmation staged for this session."""
        from src.api.a2ui_preference_capture import NonceError

        with self._lock:
            proposal_ids = [
                key
                for key, pending in self._pending.items()
                if pending.callback.session_id == session_id
            ]
            for proposal_id in proposal_ids:
                pending = self._pending.pop(proposal_id)
                pending.manager.discard()
                callback = pending.callback
                try:
                    self._authority.verify_and_consume(
                        callback, session_id, proposal_id, callback.component_id
                    )
                except NonceError:
                    # An expired or already consumed callback is already unusable.
                    pass
            return len(proposal_ids)

    def confirm_android_cua_action(
        self, req: AndroidCuaConfirmRequest
    ) -> AndroidCuaConfirmResponse:
        from src.api.a2ui_preference_capture import NonceError

        with self._lock:
            pending = self._pending.get(req.proposal_id)
            if req.emergency_stopped:
                if pending is not None:
                    self._pending.pop(req.proposal_id).manager.discard()
                return AndroidCuaConfirmResponse(blocked=True, reason="emergency_stop_active")
            if pending is None or self._authority is None or not req.signature.isascii():
                return AndroidCuaConfirmResponse(blocked=True, reason="invalid_or_replayed_nonce")
            callback = pending.callback
            try:
                self._authority.verify_and_consume(
                    replace(callback, nonce=req.nonce, signature=req.signature),
                    callback.session_id,
                    req.proposal_id,
                    callback.component_id,
                )
            except NonceError:
                return AndroidCuaConfirmResponse(blocked=True, reason="invalid_or_replayed_nonce")
            self._pending.pop(req.proposal_id)
            try:
                verify_screen_generation(pending.generation, req.current_generation)
                if not req.approved:
                    return AndroidCuaConfirmResponse(ok=True, reason="user_rejected")
                action = pending.manager.apply(
                    _canonical_sha256(_generation_binding(req.current_generation))
                )
            except (StaleScreenGenerationError, DriftConflictError):
                return AndroidCuaConfirmResponse(blocked=True, reason="stale_screen_generation")
            except StagingError:
                return AndroidCuaConfirmResponse(blocked=True, reason="invalid_or_replayed_nonce")
            finally:
                pending.manager.discard()
            return AndroidCuaConfirmResponse(ok=True, approved=True, execute=True, action=action)


android_cua_confirmation_service = AndroidCuaConfirmationService()


def _snapshot_generation(snapshot: AndroidAxSnapshot) -> ScreenGeneration:
    return compute_screen_generation_hash(
        snapshot.package_name, snapshot.window_id, snapshot.nodes, snapshot.seq
    )


class AndroidCuaScreenshotFallbackRequest(_Contract):
    snapshot: AndroidAxSnapshot
    screen_generation: ScreenGeneration
    screenshot_b64: str | None = None
    width: Annotated[int, Field(strict=True, ge=0)] = 0
    height: Annotated[int, Field(strict=True, ge=0)] = 0
    opt_in_enabled: StrictBool = Field(
        default=False, validation_alias=AliasChoices("opt_in_enabled", "opt_in")
    )
    utterance: str = ""

    @model_validator(mode="before")
    @classmethod
    def unpack_device_snapshot(cls, data: object) -> object:
        if not isinstance(data, dict) or not isinstance(data.get("snapshot"), dict):
            return data
        snapshot = data["snapshot"]
        if "generation" not in snapshot:
            return data
        fields = _GenerationFields.model_validate(snapshot["generation"]).model_dump()
        return {
            **data,
            "snapshot": {
                "flag_secure": False,
                **{key: value for key, value in snapshot.items() if key != "generation"},
                **{key: fields[key] for key in ("package_name", "window_id", "seq")},
            },
            "screen_generation": {**fields, "composite_hash": _canonical_sha256(fields)},
        }


class AndroidCuaScreenshotFallbackResponse(_Contract):
    ok: bool = False
    accepted: bool = False
    reason: str | None = None
    width: int = 0
    height: int = 0


def evaluate_screenshot_fallback(
    req: AndroidCuaScreenshotFallbackRequest,
) -> AndroidCuaScreenshotFallbackResponse:
    if not req.opt_in_enabled:
        return AndroidCuaScreenshotFallbackResponse(reason="screenshot_fallback_not_opted_in")
    if SensitiveSurfaceDenylist.refusal_reason(req.snapshot) or SensitiveSurfaceDenylist.is_captcha(
        req.utterance
    ):
        return AndroidCuaScreenshotFallbackResponse(reason="denylisted_or_flag_secure")
    if any(
        (node.clickable or node.focusable or node.focused or node.editable)
        and (node.text.strip() or node.content_description.strip())
        for node in req.snapshot.nodes
    ):
        return AndroidCuaScreenshotFallbackResponse(reason="ax_labels_present")
    if _snapshot_generation(req.snapshot) != req.screen_generation:
        return AndroidCuaScreenshotFallbackResponse(reason="stale_screen_generation")
    if not req.width or not req.height:
        return AndroidCuaScreenshotFallbackResponse(reason="invalid_screenshot_dimensions")
    longest_side = max(req.width, req.height, 720)
    return AndroidCuaScreenshotFallbackResponse(
        ok=True,
        accepted=True,
        width=max(1, req.width * 720 // longest_side),
        height=max(1, req.height * 720 // longest_side),
    )
