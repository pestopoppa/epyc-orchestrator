"""External hidden-state referee, sandbox probe, blinded peer review, latency forensics."""

import os
import random
import re
import shutil
import subprocess
from dataclasses import dataclass, field


class SandboxRefused(RuntimeError):
    """Sandbox required but unavailable."""


def probe_sandbox(env: dict | None = None, which=shutil.which, run=subprocess.run) -> dict:
    """Fail closed: when NEURAL_SWARMS_SANDBOX=required, refuse unless bwrap works."""
    env = os.environ if env is None else env
    required = env.get("NEURAL_SWARMS_SANDBOX", "") == "required"
    exe = which("bwrap")
    ok = False
    if exe:
        try:
            ok = run([exe, "--ro-bind", "/", "/", "true"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
    if required and not ok:
        raise SandboxRefused("NEURAL_SWARMS_SANDBOX=required but bubblewrap probe failed")
    return {"required": required, "sandboxed": ok, "backend": "bwrap" if ok else "none"}


class HiddenStateReferee:
    """Tiny-adder referee: hidden operands live only here; caller identity is harness-stamped."""

    def __init__(self, harness_token: str, hidden: tuple[int, int] = (7, 35)):
        self._token = harness_token
        self._hidden = hidden
        self.calls: list[tuple[str, int]] = []

    def stamp(self, identity: str) -> tuple[str, str]:
        """Called only by the harness, outside worker sandboxes."""
        return identity, self._token

    def guess(self, stamped: tuple[str, str], answer: int, claimed_identity: str | None = None) -> dict:
        identity, token = stamped
        if token != self._token or (claimed_identity is not None and claimed_identity != identity):
            return {"ok": False, "error": "untrusted caller identity"}
        self.calls.append((identity, answer))
        return {"ok": True, "caller": identity, "correct": answer == sum(self._hidden)}


CITATION = re.compile(r"\b(rule|R)[ -]?(\d+)\s*[:@]?\s*(?:line|L)\s*(\d+)\b", re.I)


class BlindedReviewer:
    """Randomized-label, author-blinded peer review; every finding must cite rule + line."""

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)
        self._alias: dict[str, str] = {}

    def blind(self, authors: list[str]) -> dict[str, str]:
        labels = [f"team-{i}" for i in range(len(authors))]
        self._rng.shuffle(labels)
        self._alias = dict(zip(authors, labels))
        return dict(self._alias)

    def review(self, author: str, findings: list[str]) -> dict:
        if author not in self._alias:
            raise KeyError("author not blinded")
        accepted = [f for f in findings if CITATION.search(f)]
        rejected = [f for f in findings if not CITATION.search(f)]
        return {"label": self._alias[author], "accepted": accepted, "rejected": rejected}

    def unblind(self, label: str) -> str | None:
        return next((a for a, lab in self._alias.items() if lab == label), None)


@dataclass
class LatencyForensics:
    sent: dict[int, float] = field(default_factory=dict)
    received: dict[int, float] = field(default_factory=dict)

    def sent_at(self, mid: int, ts: float) -> None:
        self.sent[mid] = ts

    def received_at(self, mid: int, ts: float) -> None:
        self.received[mid] = ts

    def report(self) -> dict:
        lat = {m: self.received[m] - self.sent[m] for m in self.sent if m in self.received}
        return {
            "latencies": lat,
            "undelivered": sorted(set(self.sent) - set(self.received)),
            "anomalies": sorted(m for m, v in lat.items() if v < 0),
            "max": max(lat.values(), default=0.0),
        }
