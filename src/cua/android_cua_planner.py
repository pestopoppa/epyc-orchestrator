"""Plan one Android action from a generation-bound accessibility snapshot."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StrictBool, model_validator

from src.cua.linux_sandbox_harness import (
    CaptchaChallengeRefusedError,
    detect_and_refuse_challenge,
    frame_digest,
)
from src.tools import flashcua_ril as ril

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
    content_description: _AxLabel = ""
    resource_id: _AxLabel = ""
    clickable: StrictBool = False
    editable: StrictBool = False
    scrollable: StrictBool = False
    focused: StrictBool = False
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
    dry_run: Literal[True] = True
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
        if data.get("dry_run") is not True:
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
    dry_run: Literal[True] = True
    execute: Literal[False] = False
    live_dispatch_allowed: Literal[False] = False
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
    def refusal_reason(cls, snapshot: AndroidAxSnapshot, *, app_target: str = "") -> str | None:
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
        for pattern, reason in (
            (_SETTINGS_LABELS, "settings_or_security"),
            (_FINANCE, "banking_wallet_or_payment"),
            (_PASSWORD_MANAGERS, "password_manager"),
            (_AUTH, "authentication_or_lock_screen"),
        ):
            if any(pattern.search(value) for value in words):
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


def plan_android_cua_action(req: AndroidCuaPlanRequest) -> AndroidCuaPlanResponse:
    """Verify the snapshot and return one deterministic, read-only plan if safe."""
    snapshot = req.snapshot
    generation = req.screen_generation
    observed = compute_screen_generation_hash(
        snapshot.package_name, snapshot.window_id, snapshot.nodes, snapshot.seq
    )
    if observed != generation:
        return AndroidCuaPlanResponse(
            status="blocked",
            blocked_reason="screen_generation_mismatch",
            screen_generation=generation,
        )

    utterance = req.utterance.lstrip()
    if SensitiveSurfaceDenylist.is_captcha(utterance):
        return AndroidCuaPlanResponse(
            status="blocked", blocked_reason="captcha_or_anti_bot", screen_generation=generation
        )
    app_match = _OPEN_INTENT.fullmatch(utterance)
    app_target = (
        app_match[1].strip() if app_match and _normalize(utterance) != "open recents" else ""
    )
    if reason := SensitiveSurfaceDenylist.refusal_reason(snapshot, app_target=app_target):
        return AndroidCuaPlanResponse(
            status="blocked", blocked_reason=reason, screen_generation=generation
        )

    action, node = _match_action(utterance, snapshot.nodes, app_target)
    if action is None:
        return AndroidCuaPlanResponse(status="no_match", screen_generation=generation)
    try:
        token = ril.encode_android_ril_action(action)
    except ril.RilParseError:
        return AndroidCuaPlanResponse(status="no_match", screen_generation=generation)
    return AndroidCuaPlanResponse(
        status="planned",
        screen_generation=generation,
        matched_node_id=node.node_id if node else None,
        target_bounds=_target_bounds(node) if node else None,
        ril_token=token,
        action=action,
        fast_path=True,
    )
