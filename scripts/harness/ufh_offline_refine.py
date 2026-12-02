#!/usr/bin/env python3
"""UFH-OFFLINE-LOOP-BUILD-1 CLI: cloud-assisted offline refinement of a user-facing skill.

Emits a sealed human-review bundle (never auto-merges). ``--dry-run`` uses a mocked cloud proposer
and a mocked local A/B evaluator: no network, no inference. Live runs need ``WINDOW_CONFIRMED=1``
and, for cloud egress, an explicit ``--egress-clearance EGRESS|SUITE|CLEARED_BY``.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, ROOT.as_posix())
_PKG = "src." + "harness_loop"  # dynamic: the package has no importer under scripts/ (HIL-6j)


def _m(name: str) -> Any:
    return importlib.import_module(f"{_PKG}.{name}")


MOCK_SKILL = "# Skill\nAnswer concisely.\nUse tools when needed.\nCite sources.\n"
MOCK_TRACES = [
    {"session_id": "s1", "parts": [{"type": "text", "_role": "user", "text": "fix my build"},
                                   {"type": "tool", "tool": "bash_error"}]},
    {"session_id": "s2", "parts": [{"type": "text", "_role": "user", "text": "summarise doc"},
                                   {"type": "tool", "tool": "bash_error"}]},
]


class MockCloudProposer:
    """Deterministic stand-in for the cloud editor (zero network)."""

    model_id = "mock-cloud-editor"

    def propose(self, view: Any, *, max_candidates: int) -> Any:
        iface = _m("interfaces")
        scope = "INV" if "SCOPE=INV" in view.selection_rule else "DOM"
        lines = view.incumbent_text.split("\n")
        if scope == "INV":
            lines.insert(1, "Verify each tool result before answering.")
        else:
            lines.insert(len(lines) - 1, "Prefer build logs over guesses for build failures.")
        cand = iface.Candidate(
            candidate_id=f"mock-{scope.lower()}", feature_id=view.feature_id, home=view.home,
            target_path=view.target_path, target_kind=view.target_kind,
            original_text=view.incumbent_text, mutated_text="\n".join(lines),
            proposer_model=self.model_id, rationale=f"{scope} edit for recurring tool errors")
        return iface.ProposalResult((cand,), (iface.TokenCount(100, 20, 0, "proposer"),))


class MockAB:
    """Deterministic local A/B: arm outcome is a pure function of its text bytes."""

    QIDS = [f"q{i}" for i in range(12)]

    def run(self, arm_id: str, text: str, base_text: str) -> Any:
        iface = _m("interfaces")
        gain = len(text.split("\n")) - len(base_text.split("\n"))
        out = {q: (i < 6 or i < 6 + 3 * gain) for i, q in enumerate(self.QIDS)}
        return iface.ArmResult(
            arm_id=arm_id, split_id="mock-ab", metric="pass_rate",
            value=sum(out.values()) / len(out), unit="fraction", direction="higher_better",
            scored=len(out), attempted=len(out), item_outcomes=out, fence_state="active")


def _write_sealed(out: Path, files: dict[str, str]) -> None:
    out.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, body in files.items():
        f = out / name
        f.write_text(body, encoding="utf-8")
        digests[name] = hashlib.sha256(body.encode()).hexdigest()
        f.chmod(0o444)
    seal = out / "SEALED.json"
    seal.write_text(json.dumps({"sha256": digests, "merge": "human-review-only"}, indent=2))
    seal.chmod(0o444)


def run(args: argparse.Namespace) -> int:
    iface, ad, sc = _m("interfaces"), _m("opencode_trace_adapter"), _m("scoped_composer")
    tr = _m("transport")
    if not args.dry_run:
        if os.environ.get("WINDOW_CONFIRMED") != "1":
            print("refused: live inference requires WINDOW_CONFIRMED=1", file=sys.stderr)
            return 2
        if not args.egress_clearance:
            print("refused: live cloud egress requires --egress-clearance", file=sys.stderr)
            return 3
        eg, suite, who = (args.egress_clearance.split("|", 2) + ["", ""])[:3]
        tr.EgressClearance(eg, suite, who)  # raises on an incomplete clearance
        print("refused: live proposer/evaluator wiring is out of MVP scope", file=sys.stderr)
        return 4
    try:
        target = iface.validate_ufh_target_path(args.target, skill_dir=args.skill_dir)
        iface.validate_ufh_target_kind(args.target_kind)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 5
    tf = Path(args.repo_root) / target
    incumbent = tf.read_text(encoding="utf-8") if tf.is_file() else MOCK_SKILL
    out = Path(args.out)
    if out.exists():
        print(f"refused: {out} exists (bundles are sealed, never overwritten)", file=sys.stderr)
        return 6
    try:
        if args.source:
            tags = frozenset(args.tag or ())
            kind = "sqlite" if args.source.endswith((".db", ".sqlite")) else "jsonl"
            bundle = ad.extract_bundle(ad.TraceSource(args.source, kind, tags),
                                       scrubber=ad.regex_scrubber,
                                       allow_personal_traces=args.allow_personal_traces)
            traces, rule = bundle.traces, bundle.selection_rule
        else:
            traces = tuple(iface.TraceRef(s["session_id"], "user_session", ("bash_error",),
                                          s["parts"][0]["text"]) for s in MOCK_TRACES)
            rule = "mock sessions"
    except (ad.TraceSourceRefused, _m("driver").TripwireTripped) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 7
    view = iface.ProposerView("ufh", "3.4", "ufh/target.md", "prompt", incumbent, traces, rule)
    comp = sc.ScopedComposer(MockCloudProposer(), budget=sc.Budget(args.max_tokens, 0.002))
    res = comp.compose(view)
    ab = MockAB()
    inc_r = ab.run("incumbent", incumbent, incumbent)
    cand_r = ab.run("candidate", res.mutated_text, incumbent)
    dec = iface.PairedWinShare(alpha=0.05).decide(inc_r, cand_r)
    diff = "".join(difflib.unified_diff(incumbent.splitlines(True), res.mutated_text.splitlines(True),
                                        f"a/{target}", f"b/{target}"))
    summary = lambda r: {"arm": r.arm_id, "value": r.value, "scored": r.scored}  # noqa: E731
    _write_sealed(out, {
        "patch.diff": diff,
        "ab_readout.json": json.dumps({"mode": "dry-run-mock", "incumbent": summary(inc_r),
                                       "candidate": summary(cand_r), "keep": dec.keep,
                                       "reason": dec.reason, "claim_grade": dec.claim_grade},
                                      indent=2),
        "decision_lines.md": "\n".join(f"- {ln}" for ln in res.decision_lines) + "\n",
        "lesson_entry.json": json.dumps(res.lesson, indent=2),
        "cost_summary.json": json.dumps({"tokens": res.tokens_spent, "usd": res.usd_spent,
                                         "calls": res.calls, "network": False,
                                         "inference": False, "notes": list(res.notes)}, indent=2),
    })
    print(f"sealed bundle: {out} decision={res.decision} keep={dec.keep} (human review required)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="harness/opencode-skills/demo.md")
    ap.add_argument("--target-kind", default="ufh_skill")
    ap.add_argument("--skill-dir", default="harness/opencode-skills")
    ap.add_argument("--repo-root", default=str(ROOT))
    ap.add_argument("--source", help="opencode sqlite DB or frozen benchmark JSONL (read-only)")
    ap.add_argument("--tag", action="append", help="source tag, e.g. personal")
    ap.add_argument("--allow-personal-traces", action="store_true")
    ap.add_argument("--egress-clearance", help="EGRESS|SUITE|CLEARED_BY")
    ap.add_argument("--max-tokens", type=int, default=5000)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
