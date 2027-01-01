"""Shared intent checks for self-contained code and tool-output requests."""

from __future__ import annotations

import os
import re

_FENCED_BLOCK_RE = re.compile(
    r"(?ms)^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>[^\r\n]*)\r?\n"
    r"(?P<body>.*?)^ {0,3}(?P=fence)[ \t]*\r?$"
)
_CODE_CONTEXT_RE = re.compile(
    r"(?m)^\s*(?:"
    r"(?:async\s+)?def\s+\w+\s*\(|class\s+\w+\s*[:({]|"
    r"(?:export\s+)?function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|"
    r"\w+\s*=\s*\S|#include\s*[<\"])"
)
_SOURCE_PATH_RE = re.compile(
    r"(?<![\w/])(?:[\w.-]+/)*[\w.-]+\."
    r"(?:py|pyi|js|jsx|mjs|cjs|ts|tsx|go|rs|rb|sh|java|kt|scala|cs|c|h|cc|cpp|hpp|"
    r"swift|php|sql|vue|svelte|lua|ex|exs)\b",
    re.IGNORECASE,
)
_CODE_FENCE_TAGS = frozenset(
    "python py javascript js typescript ts tsx jsx go rust rs ruby rb bash sh shell "
    "java kotlin scala cs c cpp c++ swift php sql lua elixir".split()
)
_PATCH_REQUEST_RE = re.compile(
    r"\b(?:return|output|emit|provide|produce|write|generate|show|give|respond\s+with|must\s+be)\s+"
    r"(?:(?:only|the|a|an|single|valid|complete|minimal|git)\s+){0,6}"
    r"[`*]*(?:(?:unified|multi-file)[- ]+)?(?:diff|patch)\b|"
    r"\bas\s+(?:(?:the|a|an|git|unified)\s+){0,4}(?:diff|patch)\b|"
    r"\bin\s+(?:the\s+)?(?:diff|patch)\s+format\b|"
    r"\bin\s+(?:(?:a|an|git|unified)[- ]+){1,3}(?:diff|patch)\b|"
    r"\bunified[- ]diff\s+(?:only|required)\b",
    re.IGNORECASE,
)
_EXTERNAL_ACTION_RE = re.compile(
    r"\b(?:run|execute|invoke|call|use|using)\s+(?:(?:the|a|an|any)\s+)?"
    r"(?:(?:repo(?:sitory)?\s+)?tools?\b|commands?\b|shell\b|git\s+|grep\b|rg\b|pytest\b|tests?\b)|"
    r"\b(?:inspect|search|open|read|scan|browse)\s+(?:(?:the|this|local)\s+){0,2}"
    r"(?:repo(?:sitory)?|codebase|workspace|filesystem|working tree)\b",
    re.IGNORECASE,
)
_NEGATED_ACTION_RE = re.compile(r"(?:\b(?:do not|don't|never|without|avoid|no))\s+$", re.IGNORECASE)

_COMPACTION_RE = re.compile(
    r"\b(?:compact|compress|summari[sz]e|condense|shorten)\b[^.!?;]{0,120}"
    r"\b(?:outputs?|logs?|stdout|stderr|traces?|transcripts?|(?:tool|command)\s+results?)\b",
    re.IGNORECASE,
)
_OUTPUT_CEILING_PREFIX = (
    r"(?:<=|≤|<|\b(?:under|below|within|at\s+most|no\s+more\s+than|"
    r"less\s+than|max(?:imum)?(?:\s+of)?|limit(?:ed)?\s+to)\s*)"
)
_OUTPUT_LIMIT_RE = re.compile(
    _OUTPUT_CEILING_PREFIX + r"\s*(?P<limit>[1-9]\d{0,8})\s*(?P<unit>tokens?|words?)\b",
    re.IGNORECASE,
)
_OUTPUT_CEILING_RE = re.compile(
    _OUTPUT_CEILING_PREFIX + r"\s*\d+\s*(?:tokens?|words?|characters?|chars?)\b"
    r"|\b\d+\s*(?:-\s*)?(?:tokens?|words?|characters?|chars?)\s+"
    r"(?:limit|ceiling|cap|maximum|max|or\s+(?:less|fewer))\b",
    re.IGNORECASE,
)
_CODE_CHANGE_REQUEST_RE = re.compile(
    r"\b(?:fix\s+(?:only\s+)?(?:the\s+)?bugs?|implement|refactor|"
    r"(?:write|edit|modify|change|update|rewrite|patch|add)\s+"
    r"(?:(?:the|this|a|an|new|existing|source|Python|JavaScript|TypeScript|Java|Rust|Go)\s+){0,3}"
    r"(?:code|files?|scripts?|programs?|functions?|classes?|methods?|tests?))\b",
    re.IGNORECASE,
)
_AUDIT_ACTION_RE = re.compile(
    r"\b(?:audit|list|enumerate|identify|report|find|trace|map|review|"
    r"which|what|what's)\b",
    re.IGNORECASE,
)
_AUDIT_TARGET_RE = re.compile(
    r"\b(?:(?:affected|impacted|dependent|changed)\s+"
    r"(?:(?:production|test|source|repository|and)\s+){0,4}(?:files|symbols|modules|tests)|"
    r"callers?|call[- ]?sites?|references|dependencies|blast radius|"
    r"impact\s+(?:of|on)|(?:files|symbols|modules|tests)\b[^.!?;\n]{0,70}"
    r"\b(?:affected|impacted|change|need\s+(?:edits?|updates?)))\b",
    re.IGNORECASE,
)
_CHANGE_CONTEXT_RE = re.compile(
    r"\b(?:diff|patch|refactor\w*|renam\w*|migration|signature|"
    r"(?:code|API|breaking|proposed|architectural|structural|design|this|these|following)\s+changes?)\b",
    re.IGNORECASE,
)
_DIFF_INPUT_RE = re.compile(r"(?m)^--- [^\r\n]+\r?\n\+\+\+ [^\r\n]+\r?\n@@ -\d")
_AUDIT_CODE_ARTIFACT_RE = re.compile(r"\b(?:src|tests|scripts)/[\w.-]", re.IGNORECASE)
_AUDIT_CODE_SUBJECT_RE = re.compile(
    r"\b(?:code|callers|call[- ]?sites?|functions?|symbols?|modules?|test\s+suite|"
    r"repo(?:sitory)?|codebase|imports?)\b",
    re.IGNORECASE,
)
_AUDIT_CODE_CONTEXT_RE = re.compile(
    r"\b(?:source\s+code|repository\s+callers|function\s+signatures?|"
    r"module\s+imports?|test\s+suite)\b",
    re.IGNORECASE,
)
_NUMBERED_LINE_EXCERPT_RE = re.compile(r"(?:^|\n|\\n|\"\s*)\s*1:\s+\S")

_PROOF_RE = re.compile(
    r"\b(?:prove\s+that|show\s+that\s+for\s+(?:all|every|any)|"
    r"find\s+all\s+(?:functions|pairs|triples|integers|positive\s+integers)\s+(?:such\s+that|\(?\w)|"
    r"formal\s+proof|rigorous\s+proof|competition\s+math|mathematical\s+induction|prove\s+by\s+contradiction)",
    re.IGNORECASE,
)
_COMBINATORIAL_RE = re.compile(
    r"\b(?:how\s+many\s+(?:ways|permutations|arrangements|subsets|sequences)|"
    r"number\s+of\s+(?:permutations|arrangements|subsets)|"
    r"(?:modulo|mod)\s+10\^?\s*9|\bpigeonhole\b|\binclusion[- ]exclusion\b)",
    re.IGNORECASE,
)
_ALGO_IO_RE = re.compile(
    r"(?:\b(?:standard\s+input|stdin)\b.*\b(?:standard\s+output|stdout)\b|"
    r"\binput\s+format\b.*\boutput\s+format\b)",
    re.IGNORECASE | re.DOTALL,
)
_ALGO_LIMITS_RE = re.compile(
    r"(?:\b(?:time|memory)\s+limits?\b|\b(?:O\([^)]{1,20}\))|"
    r"\b\d+\s*(?:<=|\u2264|\\le)\s*\w+\s*(?:<=|\u2264|\\le)\s*(?:10\^\d+|\d{5,}))",
    re.IGNORECASE,
)
_TRACE_RE = re.compile(
    r"\b(?:predict|determine|what\s+(?:is|will\s+be))\s+(?:the\s+)?(?:exact\s+)?"
    r"(?:input|output)\b.{0,80}\b(?:function|program|code)\b",
    re.IGNORECASE | re.DOTALL,
)
_CODE_DELIVERABLE_RE = re.compile(
    r"\b(?:write|implement|create|generate|refactor|fix|complete|finish|rewrite|modify|edit|"
    r"patch|correct|debug|design|develop|supply|provide|return)\s+"
    r"(?:(?:me|the|this|my|a|an|your|new|working|corrected|existing|following|given|"
    r"source|sample|pseudocode|efficient|optimal|recursive|iterative|"
    r"python|javascript|typescript|java|rust|go|c\+\+\d*|sql)\s+){0,6}"
    r"(?:code|programs?|algorithms?|functions?|classes|class|scripts?|methods?|queries|"
    r"patch(?:es)?|tests?|solution|implementation|pseudocode|def)\b|"
    r"(?:^|[.!?:;\n]|\b(?:please|then|also)\b)\s*(?:implement|refactor)\s+\S|"
    r"\b(?:fix|resolve|correct)\s+(?:(?:only|the|this|a|following)\s+){0,4}"
    r"(?:bugs?|regressions?|errors?\s+in\s+(?:the|this|my)\s+(?:code|function|program))\b|"
    r"\b(?:reads?\s+from\s+(?:standard\s+input|stdin)|"
    r"(?:time|space)\s+complexity\s+of)\b",
    re.IGNORECASE,
)
_EXECUTION_QUESTION_RE = re.compile(
    r"\b(?:what|which)\b[^.!?\n]{0,80}\b(?:print|prints|output|outputs|return|returns)\b|"
    r"\b(?:trace|simulate|dry[- ]run|predict|compute|determine)\s+(?:the\s+)?"
    r"(?:execution|program|code|function|algorithm|output|return\s+value)\b",
    re.IGNORECASE,
)
_CODE_SUBJECT_RE = re.compile(r"\b(?:program|source\s+code|function|algorithm|snippet)\b", re.I)
_SOURCE_SYNTAX_RE = re.compile(
    r"\b(?:(?:async\s+)?def\s+\w+\s*(?:\(|$)|class\s+\w+\s*[:({]|"
    r"from\s+\w+(?:\.\w+)*\s+import\s+\w+)|#include\s*[<\"]",
    re.MULTILINE,
)
_STEM_REASONING_RE = re.compile(
    r"\b(?:(?:graduate[- ]level|advanced)\s+(?:stem|math\w*|physics|chemistry)|"
    r"prove|disprove|solve\s+for|(?:solve|derive|balance)\b[^.!?;\n]{0,50}"
    r"\b(?:equations?|inequalit(?:y|ies)|expressions?|reaction)|"
    r"find\s+the\s+value\s+of|(?:calculate|compute|evaluate|determine|derive)\s+"
    r"(?:the\s+)?(?:integral|limit|derivative|probability|expected\s+value|variance|"
    r"force|velocity|acceleration|voltage|current|energy|mass|pH|concentration|yield)\b|"
    r"differential\s+equations?|eigenvalues?|eigenvectors?|hamiltonian|lagrangian|"
    r"wave\s*functions?|hermitian|quantum\s+(?:mechanics|states?|systems?|operators?|field)|"
    r"schrödinger|central\s+potential|inertial\s+frames?|chemical\s+equilibrium|"
    r"(?:general|special)\s+relativity|stoichiometry|enthalpy|gibbs\s+free\s+energy|"
    r"reaction\s+(?:kinetics|mechanisms?)|partition\s+function|hilbert\s+space|"
    r"banach\s+space|compact\s+operators?|measurable\s+(?:sets?|functions?)|"
    r"topological\s+spaces?)\b",
    re.IGNORECASE,
)
_CHOICE_RE = re.compile(r"(?m)^\s*\(?[A-H][).:]\s+")
_SCIENTIFIC_TOPIC_RE = re.compile(
    r"\b(?:physics|chemistry|molecules?|molecular|atoms?|electrons?|ions?|"
    r"acids?|bases?|compounds?|reactions?|isomers?|oxidation|thermodynamics|"
    r"kinetic|momentum|angular|gravitational|magnetic|electric|fields?|"
    r"circuits?|wavelength|frequency|forces?|acceleration|velocity|entropy|"
    r"quantum|polynomial|matrix|matrices|vectors?|integrals?|derivatives?|"
    r"probability|theorems?|equations?)\b",
    re.IGNORECASE,
)
_MATH_SYNTAX_RE = re.compile(
    r"\\(?:[()\[\]]|frac\b|sqrt\b|sum\b|int\b|prod\b|lim\b|begin\{)|"
    r"\$\$|\$[^$\n]*[=^_\\][^$\n]*\$|[∫∑√∂∀∃]|"
    r"\b\d+\s*[+*^]\s*\d+\b|"
    r"\b(?:[a-z]|\w+\([^()\n]{1,30}\))\s*(?:=(?!=)|≤|≥)\s*[-+]?\s*(?:\d|[a-z]\b)",
    re.IGNORECASE,
)
_CONTEXT_DIVIDER_RE = re.compile(r"\n---\s*CONTEXT\s*---\n", re.IGNORECASE)
_READ_ONLY_ANALYSIS_RE = re.compile(
    r"\b(?:(?:inspect(?:ing)?|analy[sz](?:e|ing)|diagnos(?:e|ing)|debug(?:ging)?|"
    r"triag(?:e|ing)|review(?:ing)?|summari[sz](?:e|ing)|interpret(?:ing)?|explain(?:ing)?|"
    r"identify(?:ing)?|classify(?:ing)?|compar(?:e|ing)|find|determine)\b.{0,180}?|"
    r"(?:based\s+on|given)\s+(?:the\s+|these\s+|this\s+)?|"
    r"(?:what|which|why)\b.{0,180}?\b(?:these|this|the\s+following|the\s+attached|the\s+provided)\s+)"
    r"\b(?:logs?(?!\s*(?:\(|base\b|of\s+\d))|stdout|stderr|error\s+outputs?|failure\s+modes?|"
    r"exit\s+(?:codes?|status)|timestamps?|status\s+records?|incident\s+(?:reports?|timelines?)|"
    r"stack\s+traces?|diffs?|patch(?:es)?|commits?|PRs?|pull\s+requests?)\b|"
    r"\b(?:scope|plan|prioriti[sz]e|partition|split|dispatch|assign|schedule|"
    r"route|propose|define|draft|create|produce|build|generate)\b.{0,180}?\b(?:tasks?|work[- ]slices?|"
    r"work[- ]plans?|dispatch\s+plans?|file\s+ownership|disjoint\s+(?:files?|changes?)|"
    r"dispatch|routing|ownership|waves?)\b",
    re.IGNORECASE | re.DOTALL,
)


CODE_IMPACT_AUDIT_HINT = (
    "Include both production and test callers and files (including tests/), "
    "and follow the exact requested output schema verbatim."
)
INLINE_PATCH_ROLES = frozenset({"coder_escalation", "architect_critic"})


def _has_affirmative_match(pattern: re.Pattern[str], directive: str) -> bool:
    return any(
        not _NEGATED_ACTION_RE.search(directive[max(0, match.start() - 24) : match.start()])
        for match in pattern.finditer(directive)
    )


def _requests_external_action(directive: str) -> bool:
    return _has_affirmative_match(_EXTERNAL_ACTION_RE, directive)


def _is_inline_patch_prompt(prompt: str, context: str | None = None) -> bool:
    """Recognize requests to generate a patch from supplied source."""
    directive = _directive_without_context(prompt)
    if not _has_affirmative_match(_PATCH_REQUEST_RE, directive) or _requests_external_action(
        directive
    ):
        return False
    text = f"{prompt}\n{context or ''}"
    if _CODE_CONTEXT_RE.search(text) or _DIFF_INPUT_RE.search(text):
        return True
    if _SOURCE_PATH_RE.search(text) and (
        bool(context and context.strip()) or _NUMBERED_LINE_EXCERPT_RE.search(text)
    ):
        return True
    for block in _FENCED_BLOCK_RE.finditer(text):
        if not block["body"].strip():
            continue
        tag = block["info"].strip().lower().split()
        if (tag and tag[0] in _CODE_FENCE_TAGS) or _SOURCE_PATH_RE.search(directive):
            return True
    return False


def _strict_compaction_limit(prompt: str) -> tuple[int, str] | None:
    directive = _directive_without_context(prompt)
    match = _OUTPUT_LIMIT_RE.search(directive)
    if (
        match
        and _COMPACTION_RE.search(directive)
        and not _has_affirmative_match(_PATCH_REQUEST_RE, directive)
        and not _CODE_CHANGE_REQUEST_RE.search(directive)
        and not _requests_external_action(directive)
    ):
        return int(match["limit"]), match["unit"].lower().rstrip("s")
    return None


def _is_strict_budget_compaction_prompt(prompt: str) -> bool:
    return _strict_compaction_limit(prompt) is not None


def has_explicit_output_ceiling(prompt: str) -> bool:
    """Recognize stated output ceilings outside quoted source blocks."""
    return bool(_OUTPUT_CEILING_RE.search(_directive_without_context(prompt)))


def _is_code_impact_audit_prompt(prompt: str, context: str = "") -> bool:
    raw_directive = _FENCED_BLOCK_RE.sub("\n", _directive_without_context(prompt))
    directive = (
        f"{raw_directive[:1500]}\n{raw_directive[-1500:]}"
        if len(raw_directive) > 3000
        else raw_directive
    )
    evidence_text = f"{directive}\n{context[:2500]}"
    text = f"{prompt}\n{context}"
    diff_input = _DIFF_INPUT_RE.search(text)
    return bool(
        _AUDIT_ACTION_RE.search(directive)
        and _AUDIT_TARGET_RE.search(directive)
        and (_CHANGE_CONTEXT_RE.search(directive) or diff_input)
        and not _PATCH_REQUEST_RE.search(directive)
        and not _is_strict_budget_compaction_prompt(prompt)
        and (
            diff_input
            or _SOURCE_PATH_RE.search(evidence_text)
            or _AUDIT_CODE_ARTIFACT_RE.search(evidence_text)
            or _AUDIT_CODE_SUBJECT_RE.search(directive)
            or _AUDIT_CODE_CONTEXT_RE.search(evidence_text)
            or _SOURCE_SYNTAX_RE.search(evidence_text)
            or any(
                block["info"].strip().lower().partition(" ")[0] in _CODE_FENCE_TAGS
                for block in _FENCED_BLOCK_RE.finditer(text)
            )
        )
    )


def _has_algorithmic_io_and_limits(text: str) -> bool:
    return bool(_ALGO_IO_RE.search(text) and _ALGO_LIMITS_RE.search(text))


def _directive_without_context(prompt: str) -> str:
    head = _CONTEXT_DIVIDER_RE.split(prompt, maxsplit=1)[0]
    return _FENCED_BLOCK_RE.sub("\n", head)


def _has_coder_specialist_intent(prompt: str, context: str) -> bool:
    """Protect requested code changes, execution reasoning, and technical problems."""
    if _is_inline_patch_prompt(prompt, context) or _is_code_impact_audit_prompt(prompt, context):
        return True

    directive = _directive_without_context(prompt)
    text = f"{prompt}\n{context}"
    trace_subject = (
        _SOURCE_SYNTAX_RE.search(text)
        or _CODE_SUBJECT_RE.search(directive)
        or any(
            block["info"].strip().lower().partition(" ")[0] in _CODE_FENCE_TAGS
            for block in _FENCED_BLOCK_RE.finditer(text)
        )
    )
    return bool(
        _has_affirmative_match(_PATCH_REQUEST_RE, directive)
        or _has_affirmative_match(_CODE_DELIVERABLE_RE, directive)
        or _has_algorithmic_io_and_limits(text)
        or (
            trace_subject
            and (_TRACE_RE.search(directive) or _EXECUTION_QUESTION_RE.search(directive))
        )
        or _PROOF_RE.search(directive)
        or _COMBINATORIAL_RE.search(directive)
        or _STEM_REASONING_RE.search(directive)
        or _MATH_SYNTAX_RE.search(directive)
        or (_SCIENTIFIC_TOPIC_RE.search(directive) and len(_CHOICE_RE.findall(directive)) >= 2)
    )


def _is_read_only_analysis_prompt(prompt: str, context: str) -> bool:
    return (
        os.environ.get("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", "1") != "0"
        and not _has_coder_specialist_intent(prompt, context)
        and bool(_READ_ONLY_ANALYSIS_RE.search(_directive_without_context(prompt)))
    )


def _should_keep_on_frontdoor_over_coder(prompt: str, context: str = "") -> bool:
    """Recognize read-only work and prose that need no specialist execution."""
    if os.environ.get("ORCHESTRATOR_FRONTDOOR_OVER_CODER_GUARD", "1") == "0":
        return False
    if not prompt.strip() or _has_coder_specialist_intent(prompt, context):
        return False

    if _READ_ONLY_ANALYSIS_RE.search(_directive_without_context(prompt)):
        return True

    text = f"{prompt}\n{context}"
    return not (
        "```" in text
        or _FENCED_BLOCK_RE.search(text)
        or _CODE_CONTEXT_RE.search(text)
        or _SOURCE_SYNTAX_RE.search(text)
        or _DIFF_INPUT_RE.search(text)
        or _MATH_SYNTAX_RE.search(text)
        or re.search(r"\bdebug(?:ging)?\b", prompt, re.IGNORECASE)
    )


def _has_diff_or_dense_source_paths(text: str) -> bool:
    return bool(
        _DIFF_INPUT_RE.search(text)
        or re.search(r"\bunified[- ]diff\b", text, re.IGNORECASE)
        or len(set(_SOURCE_PATH_RE.findall(text))) >= 3
    )
