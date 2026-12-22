"""Deterministic, recipient-counted escalation evidence packets (opt-in)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.prompt_builders.untrusted_data import wrap_untrusted_data_field

TokenCounter = Callable[[str], int]


def arm1_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_ESC_ARM1_PACKET", "0") == "1"


@dataclass(frozen=True)
class Track:
    action: str
    status: str  # failed test / considered only / unverified
    observation: str
    pointer: str

    def render(self) -> str:
        if self.status not in {"failed test", "considered only", "unverified"}:
            raise ValueError("unsupported track status")
        if self.status == "failed test" and not self.pointer:
            raise ValueError("a failed test requires an evidence pointer")
        return f"- {self.status}: {self.action}; {self.observation}; {self.pointer}"


@dataclass(frozen=True)
class EditSpan:
    path: str
    start: int
    text: str
    sha256: str

    def render(self) -> str:
        if self.start < 1 or not self.text or self.sha256 != digest(self.text):
            raise ValueError("invalid or stale edit-site span")
        end = self.start + len(self.text.splitlines()) - 1
        raw = f"{self.path}:L{self.start}-{end} sha256={self.sha256}\n{self.text}"
        rendered = wrap_untrusted_data_field("verbatim edit-site evidence", raw)
        if raw not in rendered:
            raise ValueError("edit-site contains reserved transport markers; retrieve separately")
        return rendered


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ControlPacket:
    prefix: str
    tail: str
    brief_tokens: int
    evidence_tokens: int
    top_up_tokens: int
    missing: tuple[str, ...]

    @property
    def text(self) -> str:
        return self.prefix + self.tail


def build_packet(
    *,
    rules: str,
    task: str,
    snapshot: str,
    spans: Sequence[EditSpan],
    tracks: Sequence[Track],
    pointers: Sequence[str],
    count_tokens: TokenCounter,
    latest_error: str = "",
    next_action: str = "",
    remaining_budget: str = "",
    top_up_allowance: int = 0,
    missing: Sequence[str] = (),
) -> ControlPacket:
    """Use only switch-visible facts. Never crop an objective, pointer or code line.

    ``count_tokens`` must use the destination tokenizer including its transport
    template. Overflow spans stay missing until an explicit, charged allowance.
    No model is called to create or select the brief.
    """
    if not snapshot or top_up_allowance < 0:
        raise ValueError("snapshot and nonnegative top-up allowance required")
    if len(tracks) > 3:
        raise ValueError("at most three tracks")
    brief = (
        "Already-Considered / Dead-End Tracks:\n"
        "Only the recorded observations below are evidence. A considered action is not a tested "
        "action, and an unverified hypothesis is not a result. Consult the exact pointers before "
        "repeating prior work. No additional failed tracks are established by this packet. "
        "Preserve the task constraints and verify the next change against the stated tests."
    )
    omitted = list(missing)
    for track in tracks:
        line = track.render()
        if count_tokens(brief + "\n" + line) <= 150:
            brief += "\n" + line
        else:
            omitted.append("brief detail (see exact pointers): " + line)
    brief_tokens = count_tokens(brief)
    if not 50 <= brief_tokens <= 150:
        raise ValueError("brief must be 50–150 destination tokens")
    evidence = ""
    for span in spans:
        rendered = span.render()
        candidate = evidence + "\n\n" + rendered
        if count_tokens(candidate) <= 1024 + top_up_allowance:
            evidence = candidate
        else:
            omitted.append(f"{span.path}:L{span.start} sha256={span.sha256}; retrieve full span")
    evidence_tokens = count_tokens(evidence)
    prefix = f"{rules}\n\nTask and constraints:\n{task}\n\nSnapshot: {snapshot}\n{evidence}\n\n"
    tail = wrap_untrusted_data_field(
        "handoff facts",
        f"Latest error/test facts:\n{latest_error}\n\n{brief}\n\n"
        + "Exact symbol/error pointers:\n"
        + "\n".join(pointers)
        + "\nMissing evidence:\n"
        + ("\n".join(omitted) or "none")
        + f"\nNext action:\n{next_action}\nRemaining budget: {remaining_budget}",
    )
    return ControlPacket(
        prefix, tail, brief_tokens, evidence_tokens, max(0, evidence_tokens - 1024), tuple(omitted)
    )


def bound_seed(base: str, seed: str, budget: int, count_tokens: TokenCounter) -> str:
    """Share one allowance; keep seed spans intact, drop whole base lines first."""
    if not seed:
        return base
    if count_tokens(seed) > budget:
        notice = "DCP evidence exceeds allowance; retrieve full spans through tools."
        return notice if count_tokens(notice) <= budget else ""
    if not base:
        return seed
    head = "\n\n[DCP pre-assembled context]\n"
    lines = base.splitlines(keepends=True)
    while lines and count_tokens("".join(lines) + head + seed) > budget:
        lines.pop()
    return "".join(lines) + head + seed if lines else seed


def recipient_token_counter(primitives, role: str) -> TokenCounter:
    """Use the destination endpoint, with no heuristic or cross-model fallback.

    This callable is created only for opt-in live packet rendering. Offline users
    pass a frozen local destination tokenizer directly to ``build_packet``.
    """
    from functools import lru_cache

    urls = primitives.server_urls
    url = urls.get(role) if isinstance(urls, dict) else None
    if isinstance(url, (list, tuple)):
        url = url[0] if url else None
    if not isinstance(url, str) or not url:
        raise ValueError("Arm 1 requires the destination tokenizer endpoint")

    @lru_cache(maxsize=32)
    def count(text: str) -> int:
        import httpx

        response = httpx.post(url.rstrip("/") + "/tokenize", json={"content": text}, timeout=2.0)
        response.raise_for_status()
        tokens = response.json().get("tokens")
        if not isinstance(tokens, list) or not tokens and text:
            raise ValueError("destination tokenizer returned invalid tokens")
        return len(tokens)

    return count


def visible_edit_spans(text: str) -> tuple[tuple[EditSpan, ...], tuple[str, ...]]:
    """Resolve only explicit switch-visible file/line pointers inside the task root.

    Read exact current lines, never a reference solution or inferred code. A file
    change changes its span hash and invalidates the prefix on the next render.
    Relevant imports are carried separately; absent callers/contracts stay missing.
    """
    import re
    from pathlib import Path

    from src.repl_environment.task_root import get_task_root

    root = Path(get_task_root()).resolve()
    pattern = r"(?P<path>[\w./-]+\.(?:py|cpp|cc|c|h|hpp|rs|go|js|ts)):(?:L)?(?P<start>\d+)(?:-(?:L)?(?P<end>\d+))?"
    spans: list[EditSpan] = []
    missing: list[str] = []
    seen: set[tuple[str, int, int]] = set()
    for match in re.finditer(pattern, text):
        path = match["path"]
        start = int(match["start"])
        end = int(match["end"] or start)
        if (path, start, end) in seen:
            continue
        seen.add((path, start, end))
        try:
            target = (root / path).resolve()
            if not target.is_relative_to(root):
                raise ValueError("pointer outside task root")
            with target.open(encoding="utf-8", newline="") as handle:
                lines = handle.readlines()
            if not 1 <= start <= end <= len(lines):
                raise ValueError("pointer outside current file")
            # Include surrounding signature/control flow without cutting lines.
            lo, hi = max(1, start - 8), min(len(lines), end + 8)
            body = "".join(lines[lo - 1 : hi])
            spans.append(EditSpan(path, lo, body, digest(body)))
            if path.endswith(".py") and lo > 1:
                for i, line in enumerate(lines[: lo - 1], 1):
                    if line.startswith(("import ", "from ")) and not line.rstrip().endswith("("):
                        spans.append(EditSpan(path, i, line, digest(line)))
        except (OSError, UnicodeError, ValueError):
            missing.append(
                f"{match.group(0)}: unavailable; verify pointer against current task files"
            )
    if not spans:
        missing.append(
            "No readable edit-site line pointer supplied; retrieve exact file spans through tools."
        )
    return tuple(spans), tuple(missing)
