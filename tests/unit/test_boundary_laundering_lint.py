"""AEI-BOUNDARY-LAUNDER-LINT: static check for boundary laundering.

Boundary laundering = a value from an untrusted source (tool output, worker
output, document text, retrieved chunk, report) is interpolated into the
natural-language *instruction* handed to a child role, instead of travelling in
a separate data field (``context_slice`` of ``llm_call``, a schema payload...).
Interpolated, the untrusted text is promoted to instruction authority.

The test walks every delegation call site under ``src/`` and ``orchestration/``
(an ``llm_call*`` call carrying a child ``role=``, or a REPL ``_delegate*`` call),
runs a name-based intra-function taint pass over the instruction argument, and
requires every site to be in exactly one of three buckets:

* ``clean``       -- no untrusted-source name reaches the instruction;
* ``ALLOWLIST``   -- accepted with a written reason (not a defect);
* ``KNOWN_VIOLATIONS`` -- a real laundering path, recorded here so the test is
  green today and a NEW violation fails. Fixing these is follow-up work; do NOT
  silence a new site by adding it here without a ticket.

AEI-LAUNDER-FIX-1: the lint is flag-aware. Behind ``delegation_untrusted_data_field`` the
untrusted text travels in a labelled data block (``append_untrusted_data_field``), not the
instruction. The scan therefore runs in two views of the same source: ``flag_on`` keeps the
flag-on branches (``if delegation_untrusted_data_field():``) and must have EMPTY
``KNOWN_VIOLATIONS``; ``flag_off`` keeps the legacy branches and must match
``FLAG_OFF_VIOLATIONS`` (the default behaviour, kept byte-identical; delete the registry and the
legacy branches together when the flag becomes the default). A call whose name contains
``data_field`` is the sanctioned carrier (taint stops there); in the flag-on view the
prompt builders in ``_DATA_FIELD_BUILDERS`` are carriers too (their own returns are still scanned).

Stale allowlist entries (site no longer exists / no longer flagged) fail too.
This is a heuristic (names, one function at a time): it cannot see taint that
crosses a function boundary under an innocuous name. Run with ``-s`` to print the
full per-site table.
"""

from __future__ import annotations

from pathlib import Path


from tests.support.boundary_lint_helpers import Site, analyze_source

REPO = Path(__file__).resolve().parents[2]
SCAN_ROOTS = ("src", "orchestration")

def collect_sites(flag_on: bool | None = None) -> list[Site]:
    sites: list[Site] = []
    for root in SCAN_ROOTS:
        for p in sorted((REPO / root).rglob("*.py")):
            rel = p.relative_to(REPO).as_posix()
            try:
                sites += analyze_source(p.read_text(encoding="utf-8"), rel, flag_on)
            except SyntaxError:
                continue
    return sites


# --- classification registries ------------------------------------------------
# Accepted: flagged by the heuristic but not a laundering defect. Reason required.
ALLOWLIST: dict[str, str] = {}

# Real violations at the time of writing (see report). Reason = the laundering path.
_M = " Mitigation today: neutralise_control_tokens (CT-12.3c) strips control tokens only; the text still carries instruction authority."
FLAG_OFF_VIOLATIONS: dict[str, str] = {
    "src/api/routes/chat_pipeline/stream_adapter.py::_stream_repl::llm_call#1": (
        "same path as chat.py: previous-turn REPL output/error interpolated into root_prompt."
    ),
    "src/api/routes/chat_pipeline/stages.py::_execute_react::llm_call#1": (
        "react_last_output/react_last_error (tool/REPL observations) interpolated into the ReAct instruction."
    ),
    "src/prompt_builders/builder.py::build_root_lm_prompt::return#1": (
        "builder source of the chat.py/stream_adapter/stages laundering: last_output/last_error substituted into the instruction text."
    ),
    "src/api/routes/chat_delegation.py::_run_architect_decision::llm_call#1": (
        "arch_last_output (architect-turn REPL output) interpolated into the architect decision prompt."
    ),
    "src/api/routes/chat_delegation.py::_run_specialist_loop::llm_call#1": (
        "deleg_last_output/deleg_last_error (specialist REPL output/error) interpolated into the specialist prompt via _build_compact_specialist_prompt."
    ),
    "src/api/routes/chat_delegation_reports.py::_build_compact_specialist_prompt::return#1": (
        "builder source of the specialist-loop laundering: last_output/last_error appended under 'Previous turn signals' in the instruction."
    ),
    "src/api/routes/chat_delegation.py::_architect_delegated_answer_inner::llm_call#1": (
        "forced-synthesis prompt joins the last 3 specialist reports into the architect instruction text."
    ),
    "src/api/routes/chat_delegation_reports.py::_maybe_summarize_specialist_report::llm_call#1": (
        "specialist report text (up to 12000 chars) interpolated into the worker_summarize instruction."
    ),
    "src/prompt_builders/review.py::build_architect_synthesis_prompt::return#1": (
        "specialist report substituted into the architect synthesis template; CT-21 adds a boundary sentence (flag-gated) but the report is still in the instruction."
    ),
}
FLAG_OFF_VIOLATIONS = {k: v + _M for k, v in FLAG_OFF_VIOLATIONS.items()}

# AEI-LAUNDER-FIX-1: every site above is fixed behind ``delegation_untrusted_data_field``; each entry
# was deleted from this registry as its site moved to a data block. Empty under the flag.
KNOWN_VIOLATIONS: dict[str, str] = {}


# --- self-tests of the linter -------------------------------------------------
def test_lint_flags_fstring_interpolation():
    src = (
        "def f(p, tool_output):\n"
        "    return p.llm_call(f'Summarise: {tool_output}', role='worker')\n"
    )
    (s,) = analyze_source(src, "x.py")
    assert s.verdict == "violation" and s.tainted == ("tool_output",)


def test_lint_flags_indirect_and_concat_and_format():
    src = (
        "def f(p, report, doc_text, chunks):\n"
        "    a = 'Review ' + report\n"
        "    b = 'Do {}'.format(doc_text)\n"
        "    c = '\\n'.join(chunks)\n"
        "    p.llm_call(a, role='r')\n"
        "    p.llm_call(b, role='r')\n"
        "    p.llm_call(c, role='r')\n"
    )
    assert [s.verdict for s in analyze_source(src, "x.py")] == ["violation"] * 3


def test_lint_clean_when_untrusted_value_is_data_field():
    src = (
        "def f(p, tool_output):\n"
        "    return p.llm_call('Summarise the data.', tool_output, role='worker')\n"
    )
    (s,) = analyze_source(src, "x.py")
    assert s.verdict == "clean"


def test_lint_flags_delegate_brief():
    src = "def f(self, worker_result):\n    self._delegate(f'Fix: {worker_result}', to='w')\n"
    (s,) = analyze_source(src, "x.py")
    assert s.verdict == "violation"


def test_lint_forwarder_is_not_a_violation():
    src = "def f(self, *args, **kwargs):\n    return self.p.llm_call(*args, **kwargs)\n"
    (s,) = analyze_source(src, "x.py")
    assert s.verdict == "forwarder"


def test_lint_flag_views_and_data_field_carrier():
    src = (
        "def f(p, tool_output):\n"
        "    if delegation_untrusted_data_field():\n"
        "        prompt = append_untrusted_data_field('Summarise.', [('d', tool_output)])\n"
        "    else:\n"
        "        prompt = f'Summarise: {tool_output}'\n"
        "    return p.llm_call(prompt, role='worker')\n"
    )
    assert [s.verdict for s in analyze_source(src, "x.py", flag_on=True)] == ["clean"]
    assert [s.verdict for s in analyze_source(src, "x.py", flag_on=False)] == ["violation"]
    assert [s.verdict for s in analyze_source(src, "x.py")] == ["violation"]  # unpruned: legacy branch still seen


# --- the repository check -----------------------------------------------------
def test_every_delegation_call_site_is_classified_flag_on(capsys):
    """Under delegation_untrusted_data_field: KNOWN_VIOLATIONS is empty and no site is flagged."""
    assert KNOWN_VIOLATIONS == {}
    _check_view(capsys, True, KNOWN_VIOLATIONS)


def test_every_delegation_call_site_is_classified_flag_off(capsys):
    """Default behaviour (legacy branches): exactly the recorded legacy violations."""
    _check_view(capsys, False, FLAG_OFF_VIOLATIONS)


def _check_view(capsys, flag_on, KNOWN_VIOLATIONS):
    sites = collect_sites(flag_on)
    assert sites, "no delegation call sites found: scanner is vacuous"

    rows: list[tuple[str, str, str]] = []
    unclassified: list[Site] = []
    flagged_keys: set[str] = set()
    for s in sites:
        if s.verdict in ("clean", "forwarder"):
            rows.append((s.key, s.verdict, ""))
            continue
        flagged_keys.add(s.key)
        if s.key in ALLOWLIST:
            rows.append((s.key, "allowlisted", ALLOWLIST[s.key]))
        elif s.key in KNOWN_VIOLATIONS:
            rows.append((s.key, "KNOWN-VIOLATION", KNOWN_VIOLATIONS[s.key]))
        else:
            unclassified.append(s)

    with capsys.disabled():
        print(f"\n[boundary-laundering lint] {len(sites)} delegation call sites")
        for key, verdict, reason in rows:
            print(f"  {verdict:16s} {key}" + (f"  -- {reason}" if reason else ""))

    assert not unclassified, "new boundary-laundering call sites (untrusted value in instruction):\n" + "\n".join(
        f"  {s.key} line {s.line} tainted={list(s.tainted)}" for s in unclassified
    )
    stale = (set(ALLOWLIST) | set(KNOWN_VIOLATIONS)) - flagged_keys
    assert not stale, f"stale allowlist/known-violation entries: {sorted(stale)}"
    both = set(ALLOWLIST) & set(KNOWN_VIOLATIONS)
    assert not both, f"in both registries: {sorted(both)}"
    for reg in (ALLOWLIST, KNOWN_VIOLATIONS):
        assert all(r.strip() for r in reg.values()), "every entry needs a reason"
