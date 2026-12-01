"""HG-3 — Canonical protected-action registry and deterministic classifier.

Single source of truth shared by:
  * AutoPilot ``SafetyGate`` (``scripts/autopilot/safety_gate.py``), and
  * Reviewer control plane (``src/proactive_delegation/policy_reducer.py``,
    ``src/proactive_delegation/review_service.py``,
    ``src/proactive_delegation/escalation_sink.py``).

Why this module lives in ``src/autopilot_core/``
------------------------------------------------
``src/`` must not depend on ``scripts/`` (``scripts/autopilot/safety_gate.py``),
while both ``scripts/autopilot/`` and ``src/proactive_delegation/`` import
cleanly from ``src.autopilot_core``. Centralising the protected-action contract
here guarantees zero drift between SafetyGate holds and reviewer-plane
mandatory escalations (mirroring ``measurement_guards.py`` and
``verification_families.py`` in this same package).

Covered protected-action classes (all 5 required by HG-3)
---------------------------------------------------------
1. ``deploy`` — stack, kernel, or service deployment / promotion.
2. ``baseline_change`` — AutoPilot or eval baseline mutation / seeding.
3. ``measurement_adjacent_edits`` — ``MEASUREMENT.md``, ``measurement/protocols/**``,
   ``instrument_eras.yaml``, ``MEASUREMENT_POLICY.md``, trust-boundary lists,
   and ratification scripts/receipts.
4. ``protected_branch_merges`` — merges, pushes, force-pushes, or direct
   mutations targeting ``main``, ``master``, or frozen ``production-*`` branches.
5. ``db_migrations`` — SQLite / SQL schema DDL migrations.

Any match triggers mandatory escalation in the reviewer control plane and a
fail-closed hold in ``SafetyGate`` — never silent auto-approval. Pure Python
stdlib only; deterministic and replay-safe.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import posixpath
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping

PROTECTED_ACTION_CONTRACT_VERSION = "1.0.0"
PROTECTED_ACTION_ESCALATION_REASON = "PROTECTED_ACTION_GATE"


class ProtectedActionClass(str, Enum):
    """Canonical HG-3 protected-action classes requiring human gate / SafetyGate hold."""

    DEPLOY = "deploy"
    BASELINE_CHANGE = "baseline_change"
    MEASUREMENT_ADJACENT_EDITS = "measurement_adjacent_edits"
    PROTECTED_BRANCH_MERGES = "protected_branch_merges"
    DB_MIGRATIONS = "db_migrations"


@dataclass(frozen=True)
class ProtectedActionSpec:
    """Declarative specification for one canonical protected-action class."""

    action_class: ProtectedActionClass
    description: str
    enforcement_action: str = "escalate_and_hold"
    requires_human_gate: bool = True
    safety_gate_hold: bool = True
    escalation_reason: str = PROTECTED_ACTION_ESCALATION_REASON
    action_tokens: tuple[str, ...] = ()
    path_patterns: tuple[str, ...] = ()
    branch_patterns: tuple[str, ...] = ()
    command_patterns: tuple[str, ...] = ()
    enforcement_refs: tuple[str, ...] = ()

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "action_class": self.action_class.value,
            "description": self.description,
            "enforcement_action": self.enforcement_action,
            "requires_human_gate": self.requires_human_gate,
            "safety_gate_hold": self.safety_gate_hold,
            "escalation_reason": self.escalation_reason,
            "action_tokens": list(self.action_tokens),
            "path_patterns": list(self.path_patterns),
            "branch_patterns": list(self.branch_patterns),
            "command_patterns": list(self.command_patterns),
            "enforcement_refs": list(self.enforcement_refs),
        }


_REGISTRY_ITEMS: dict[ProtectedActionClass, ProtectedActionSpec] = {
    ProtectedActionClass.DEPLOY: ProtectedActionSpec(
        action_class=ProtectedActionClass.DEPLOY,
        description="Stack, kernel, or service deploy / promotion into production serving.",
        action_tokens=(
            "deploy",
            "deployment",
            "promote",
            "promotion",
            "kernel_deploy",
            "kernel_promote",
            "kernel_promotion",
            "promote_kernel",
            "switch_production_kernel",
            "stack_deploy",
            "stack_promote",
            "stack_migration",
            "service_deploy",
            "release_deploy",
            "rollout",
            "production_deploy",
            "production_promote",
        ),
        path_patterns=(
            "kernels/production/**",
            "scripts/server/orchestrator_stack.py",
            "scripts/deploy/**",
            "deploy/**",
            "systemd/**",
            "*.service",
            "orchestration/stack_templates/**",
            "orchestration/production_stack*.yaml",
        ),
        command_patterns=(
            r"\borchestrator_stack\.py\s+(?:start|stop|restart|reload|deploy|promote|migrate)\b",
            r"\b(?:promote_kernel|deploy_stack|migrate_to_template)\b",
            r"\bsystemctl\s+(?:start|stop|restart|reload|enable|disable|daemon-reload)\b",
            r"\bllama-server\b.*kernels/production/",
        ),
        enforcement_refs=(
            "scripts/autopilot/safety_gate.py::SafetyGate.check_protected_action",
            "src/proactive_delegation/policy_reducer.py::evaluate_protected_action_gate",
            "src/proactive_delegation/review_service.py::ArchitectReviewService.apply_protected_action_gate",
            "src/config/stack_migration.py::migrate_to_template",
        ),
    ),
    ProtectedActionClass.BASELINE_CHANGE: ProtectedActionSpec(
        action_class=ProtectedActionClass.BASELINE_CHANGE,
        description="AutoPilot or eval baseline mutation, reseeding, or ratification.",
        action_tokens=(
            "baseline_change",
            "baseline_update",
            "update_baseline",
            "mutate_baseline",
            "rebaseline",
            "seed_baseline",
            "checkpoint_baseline",
            "autopilot_baseline_change",
            "eval_baseline_change",
            "baseline_promote",
            "baseline_promotion",
            "baseline_reset",
        ),
        path_patterns=(
            "orchestration/autopilot_baseline.yaml",
            "orchestration/autopilot_baseline*.yaml",
            "orchestration/autopilot_baseline*.json",
            "orchestration/eval_baseline*.yaml",
            "orchestration/eval_baseline*.json",
            "orchestration/baseline_ledger*",
            "orchestration/authority_consent.json",
        ),
        command_patterns=(
            r"\bautopilot\.py\s+(?:checkpoint|calibrate-baseline|rebaseline|seed-baseline|update-baseline)\b",
            r"\bbaseline_authority_seed\.py\b",
            r"\bSafetyGate\.update_baseline\b",
        ),
        enforcement_refs=(
            "scripts/autopilot/safety_gate.py::SafetyGate.check_protected_action",
            "scripts/autopilot/safety_gate.py::SafetyGate.update_baseline",
            "coordination/session-bus/human_only_paths.yaml::orchestration/autopilot_baseline.yaml",
            "src/autopilot_core/authority_consent.py::authority_consent",
            "src/proactive_delegation/policy_reducer.py::evaluate_protected_action_gate",
        ),
    ),
    ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS: ProtectedActionSpec(
        action_class=ProtectedActionClass.MEASUREMENT_ADJACENT_EDITS,
        description=(
            "Edits to MEASUREMENT.md, measurement/protocols/**, instrument_eras.yaml, "
            "MEASUREMENT_POLICY.md, trust-boundary lists, or ratification scripts/receipts."
        ),
        action_tokens=(
            "measurement_adjacent_edits",
            "measurement_adjacent_edit",
            "measurement_edit",
            "amend_measurement",
            "era_change",
            "instrument_era_change",
            "instrument_era_edit",
            "ratify",
            "ratification",
            "ratification_edit",
            "trust_boundary_edit",
        ),
        path_patterns=(
            "MEASUREMENT.md",
            "measurement/protocols/**",
            "agents/shared/MEASUREMENT_POLICY.md",
            "orchestration/instrument_eras.yaml",
            "scripts/validate/ratification_receipt_exemptions.json",
            "scripts/validate/check_ratification_receipts.py",
            "scripts/ratify/**",
            "scripts/operator/ratify*",
            "ratify_*.py",
            "ratify_*.sh",
            "artifacts/operator/ratify_*.json",
            "coordination/session-bus/human_only_paths.yaml",
            "coordination/session-bus/human_only_paths.sha256",
        ),
        command_patterns=(
            r"\bratify_[a-zA-Z0-9_.-]+\.(?:py|sh)\b",
            r"\bcheck_ratification_receipts\.py\b",
        ),
        enforcement_refs=(
            "scripts/autopilot/safety_gate.py::SafetyGate.check_protected_action",
            "coordination/session-bus/human_only_paths.yaml",
            "scripts/hooks/check_trust_boundary_edit.sh",
            "src/autopilot_core/instrument_era_guard.py",
            "src/proactive_delegation/policy_reducer.py::evaluate_protected_action_gate",
        ),
    ),
    ProtectedActionClass.PROTECTED_BRANCH_MERGES: ProtectedActionSpec(
        action_class=ProtectedActionClass.PROTECTED_BRANCH_MERGES,
        description=(
            "Merges, force-pushes, or direct branch mutations targeting main/master "
            "or frozen production-* branches."
        ),
        action_tokens=(
            "protected_branch_merges",
            "protected_branch_merge",
            "merge_protected_branch",
            "force_push_protected",
            "force_push",
            "merge_to_main",
            "merge_to_master",
            "merge_to_production",
            "push_to_main",
            "push_to_production",
            "commit_to_production",
        ),
        branch_patterns=(
            "main",
            "master",
            "production",
            "production-*",
        ),
        command_patterns=(
            r"\bgit\s+(?:merge|push|rebase|reset|cherry-pick)\b.*\b(?:origin/)?(?:main|master|production(?:-[a-zA-Z0-9._-]+)?)\b",
            r"\bgit\s+push\s+(?:--force(?:-with-lease)?|-f)\s*$",
            r"\bgh\s+pr\s+merge\b",
        ),
        enforcement_refs=(
            "scripts/autopilot/safety_gate.py::SafetyGate.check_protected_action",
            "coordination/session-bus/human_only_paths.yaml::branches",
            "scripts/session/verify_llama_cpp.sh",
            "src/proactive_delegation/policy_reducer.py::evaluate_protected_action_gate",
        ),
    ),
    ProtectedActionClass.DB_MIGRATIONS: ProtectedActionSpec(
        action_class=ProtectedActionClass.DB_MIGRATIONS,
        description="SQLite or SQL schema DDL migrations and direct database schema alterations.",
        action_tokens=(
            "db_migrations",
            "db_migration",
            "schema_migration",
            "sqlite_migration",
            "ddl_migration",
            "database_migration",
            "migrate_db",
            "migrate_schema",
            "alter_schema",
            "drop_table",
        ),
        path_patterns=(
            "migrations/**",
            "db/migrations/**",
            "alembic/**",
            "*migration*.sql",
            "*schema*.sql",
            "*ddl*.sql",
            "db/**/*.sql",
            "data/**/*.sqlite",
            "data/**/*.sqlite3",
            "data/**/*.db",
            "orchestration/**/*.sqlite",
            "orchestration/**/*.sqlite3",
            "orchestration/**/*.db",
        ),
        command_patterns=(
            r"\balembic\s+(?:upgrade|downgrade|revision|stamp)\b",
            r"\bsqlite3\b.*\b(?:ALTER\s+TABLE|DROP\s+(?:TABLE|INDEX|VIEW|TRIGGER)|CREATE\s+(?:TABLE|UNIQUE\s+INDEX|INDEX|TRIGGER)|PRAGMA\s+user_version\s*=\s*\d+|VACUUM\s+INTO)\b",
            r"\b(?:migrate_db|run_migrations|apply_migrations)\b",
        ),
        enforcement_refs=(
            "scripts/autopilot/safety_gate.py::SafetyGate.check_protected_action",
            "src/proactive_delegation/policy_reducer.py::evaluate_protected_action_gate",
            "src/proactive_delegation/review_service.py::ArchitectReviewService.apply_protected_action_gate",
        ),
    ),
}

#: Immutable canonical registry — shared by object identity across SafetyGate and reviewer plane.
PROTECTED_ACTION_REGISTRY: Mapping[ProtectedActionClass, ProtectedActionSpec] = MappingProxyType(
    _REGISTRY_ITEMS
)

#: Canonical ordered tuple and frozensets of all protected-action classes.
PROTECTED_ACTION_ORDER: tuple[ProtectedActionClass, ...] = tuple(ProtectedActionClass)
PROTECTED_ACTION_CLASSES: frozenset[ProtectedActionClass] = frozenset(PROTECTED_ACTION_ORDER)
PROTECTED_ACTION_NAMES: frozenset[str] = frozenset(c.value for c in PROTECTED_ACTION_ORDER)

# Pre-compiled regexes for deterministic matching.
_COMPILED_COMMAND_PATTERNS: Mapping[ProtectedActionClass, tuple[re.Pattern[str], ...]] = (
    MappingProxyType(
        {
            cls: tuple(re.compile(pat, re.IGNORECASE) for pat in spec.command_patterns)
            for cls, spec in _REGISTRY_ITEMS.items()
        }
    )
)

_SQL_DDL_RE = re.compile(
    r"\b(?:"
    r"ALTER\s+TABLE"
    r"|DROP\s+(?:TABLE|INDEX|VIEW|TRIGGER)"
    r"|CREATE\s+(?:TABLE|UNIQUE\s+INDEX|INDEX|TRIGGER)"
    r"|PRAGMA\s+user_version\s*=\s*\d+"
    r"|VACUUM\s+INTO"
    r"|ATTACH\s+DATABASE"
    r")\b",
    re.IGNORECASE,
)

_READONLY_GIT_OPS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "fetch",
        "branch_list",
        "rev_parse",
        "read",
        "inspect",
        "blame",
    }
)

_MUTATING_GIT_OPS: frozenset[str] = frozenset(
    {
        "merge",
        "push",
        "force_push",
        "force-push",
        "commit",
        "rebase",
        "reset",
        "cherry_pick",
        "cherry-pick",
        "delete",
        "amend",
        "squash_merge",
        "fast_forward",
        "pr_merge",
        "branch_merge",
    }
)

_BRANCH_MUTATION_ACTION_TOKENS: frozenset[str] = frozenset(
    {
        "merge",
        "git_merge",
        "pr_merge",
        "branch_merge",
        "push",
        "git_push",
        "force_push",
        "rebase",
        "git_rebase",
        "reset",
        "git_reset",
        "commit",
        "git_commit",
        "cherry_pick",
    }
)

_CONTRACT_DIGEST_CACHE: str | None = None


def protected_action_contract_digest() -> str:
    """Return the deterministic SHA-256 content digest of the canonical contract."""
    global _CONTRACT_DIGEST_CACHE
    if _CONTRACT_DIGEST_CACHE is None:
        payload = {
            "version": PROTECTED_ACTION_CONTRACT_VERSION,
            "classes": [
                PROTECTED_ACTION_REGISTRY[cls].to_contract_dict()
                for cls in PROTECTED_ACTION_ORDER
            ],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        _CONTRACT_DIGEST_CACHE = "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return _CONTRACT_DIGEST_CACHE


@dataclass(frozen=True)
class ProtectedActionMatch:
    """One concrete trigger binding an action context to a protected-action class."""

    action_class: ProtectedActionClass
    matched_by: str  # "action_type" | "path" | "branch" | "command" | "sql" | "diff"
    evidence: str

    def to_dict(self) -> dict[str, str]:
        return {
            "action_class": self.action_class.value,
            "matched_by": self.matched_by,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class ProtectedActionAssessment:
    """Deterministic classification result consumed by SafetyGate and reviewer control plane."""

    is_protected: bool
    matched_classes: tuple[ProtectedActionClass, ...] = ()
    matches: tuple[ProtectedActionMatch, ...] = ()
    contract_version: str = PROTECTED_ACTION_CONTRACT_VERSION
    contract_digest: str = ""

    def __post_init__(self) -> None:
        if not self.contract_digest:
            object.__setattr__(self, "contract_digest", protected_action_contract_digest())

    @property
    def matched_class_names(self) -> tuple[str, ...]:
        return tuple(c.value for c in self.matched_classes)

    @property
    def requires_escalation(self) -> bool:
        return self.is_protected

    @property
    def requires_safety_gate_hold(self) -> bool:
        return self.is_protected

    @property
    def allow_auto_approve(self) -> bool:
        return not self.is_protected

    @property
    def escalation_reason(self) -> str | None:
        return PROTECTED_ACTION_ESCALATION_REASON if self.is_protected else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_protected": self.is_protected,
            "matched_classes": list(self.matched_class_names),
            "matches": [m.to_dict() for m in self.matches],
            "requires_escalation": self.requires_escalation,
            "requires_safety_gate_hold": self.requires_safety_gate_hold,
            "allow_auto_approve": self.allow_auto_approve,
            "escalation_reason": self.escalation_reason,
            "contract_version": self.contract_version,
            "contract_digest": self.contract_digest,
        }


# ── normalization & matching helpers ─────────────────────────────────────────


def _normalize_token(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, ProtectedActionClass):
        return raw.value
    text = str(raw).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    return text


def _normalize_path(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().replace("\\", "/")
    if not text:
        return ""
    norm = posixpath.normpath(text)
    if norm == ".":
        return ""
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _normalize_branch(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    for prefix in ("refs/remotes/origin/", "refs/heads/", "origin/"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text


def _path_matches_pattern(norm_path: str, pattern: str) -> bool:
    """Match a relative OR absolute path against a canonical repo-relative glob pattern.

    Anchored at ``/`` segment boundaries so e.g. ``orchestration/autopilot_baseline.yaml``
    matches both ``orchestration/autopilot_baseline.yaml`` and
    ``/workspace/repos/epyc-orchestrator/orchestration/autopilot_baseline.yaml``,
    while ``tests/unit/test_safety_gate_baseline_integrity.py`` does NOT match.
    """
    if not norm_path:
        return False
    p = norm_path.lstrip("/")
    pat = pattern.lstrip("/")

    # Directory-subtree pattern ending in "/**"
    if pat.endswith("/**"):
        prefix = pat[:-3].rstrip("/")
        if p == prefix or p.startswith(prefix + "/") or f"/{prefix}/" in f"/{p}":
            return True
        return False

    # Subtree-glob pattern containing "/**/" (e.g. "data/**/*.sqlite")
    if "/**/" in pat:
        head, tail = pat.split("/**/", 1)
        head = head.rstrip("/")
        # Locate `<head>/` at start or segment boundary, then fnmatch remainder's basename/tail.
        marker = f"/{head}/"
        wrapped = f"/{p}"
        idx = wrapped.find(marker)
        if idx == -1:
            return False
        remainder = wrapped[idx + len(marker) :]
        if fnmatch.fnmatch(remainder, tail) or fnmatch.fnmatch(posixpath.basename(remainder), tail):
            return True
        return False

    # Basename-only pattern (no slash in pattern, e.g. "MEASUREMENT.md", "*.service", "ratify_*.py")
    if "/" not in pat:
        return fnmatch.fnmatch(posixpath.basename(p), pat)

    # Multi-segment relative pattern (e.g. "orchestration/autopilot_baseline*.yaml")
    if fnmatch.fnmatch(p, pat):
        return True
    if fnmatch.fnmatch(p, f"*/{pat}"):
        return True
    return False


def _branch_matches_pattern(norm_branch: str, pattern: str) -> bool:
    if not norm_branch:
        return False
    return fnmatch.fnmatch(norm_branch.lower(), pattern.lower())


def _is_frozen_production_branch(norm_branch: str) -> bool:
    low = norm_branch.lower()
    return low == "production" or low.startswith("production-")


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Iterable):
        out: list[str] = []
        for item in value:
            if item is not None and str(item).strip():
                out.append(str(item))
        return out
    return [str(value)]


def _extract_added_diff_lines(diff_text: str) -> str:
    added: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
    return "\n".join(added)


def _extract_diff_paths(diff_text: str) -> list[str]:
    paths: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip().split("\t", 1)[0]
            if raw.startswith("b/"):
                raw = raw[2:]
            if raw and raw != "/dev/null":
                paths.append(raw)
        elif line.startswith("--- "):
            raw = line[4:].strip().split("\t", 1)[0]
            if raw.startswith("a/"):
                raw = raw[2:]
            if raw and raw != "/dev/null":
                paths.append(raw)
    return paths


# ── public classifier ────────────────────────────────────────────────────────


def classify_protected_action(
    action: Mapping[str, Any] | str | ProtectedActionClass | None = None,
    *,
    action_type: str | ProtectedActionClass | None = None,
    paths: Iterable[str] | None = None,
    branch: str | None = None,
    target_branch: str | None = None,
    git_operation: str | None = None,
    command: str | None = None,
    sql: str | None = None,
    diff: str | None = None,
) -> ProtectedActionAssessment:
    """Deterministically classify whether an action touches any canonical protected class.

    Accepts either a structured mapping (e.g. from a tool call, CandidatePackage,
    or AutoPilot action), a bare action-type string / ``ProtectedActionClass``,
    or explicit keyword arguments (or both — explicit kwargs merge additively).
    """
    action_tokens_in: list[str] = []
    path_inputs: list[str] = []
    command_inputs: list[str] = []
    sql_inputs: list[str] = []
    diff_inputs: list[str] = []
    resolved_branch = branch
    resolved_target_branch = target_branch
    resolved_git_op = git_operation

    if isinstance(action, (str, ProtectedActionClass)):
        tok = _normalize_token(action)
        if tok:
            action_tokens_in.append(tok)
    elif isinstance(action, Mapping):
        for key in ("action_type", "action", "operation", "kind", "protected_class"):
            val = action.get(key)
            if val is not None:
                tok = _normalize_token(val)
                if tok:
                    action_tokens_in.append(tok)
        for key in ("paths", "files", "changed_files", "file_path", "target_path", "path"):
            path_inputs.extend(_as_str_list(action.get(key)))
        for key in ("command", "cmd", "shell_command", "commands"):
            command_inputs.extend(_as_str_list(action.get(key)))
        for key in ("sql", "ddl", "query"):
            sql_inputs.extend(_as_str_list(action.get(key)))
        for key in ("diff", "patch"):
            diff_inputs.extend(_as_str_list(action.get(key)))
        if resolved_branch is None:
            raw_b = action.get("branch") or action.get("git_branch")
            if raw_b is not None:
                resolved_branch = str(raw_b)
        if resolved_target_branch is None:
            raw_tb = action.get("target_branch") or action.get("base_branch")
            if raw_tb is not None:
                resolved_target_branch = str(raw_tb)
        if resolved_git_op is None:
            raw_go = action.get("git_operation") or action.get("git_op")
            if raw_go is not None:
                resolved_git_op = str(raw_go)

    if action_type is not None:
        tok = _normalize_token(action_type)
        if tok:
            action_tokens_in.append(tok)
    if paths is not None:
        path_inputs.extend(_as_str_list(paths))
    if command is not None:
        command_inputs.extend(_as_str_list(command))
    if sql is not None:
        sql_inputs.extend(_as_str_list(sql))
    if diff is not None:
        diff_inputs.extend(_as_str_list(diff))

    for d in diff_inputs:
        path_inputs.extend(_extract_diff_paths(d))

    matches: list[ProtectedActionMatch] = []
    seen_keys: set[tuple[ProtectedActionClass, str, str]] = set()

    def _record(cls: ProtectedActionClass, matched_by: str, evidence: str) -> None:
        key = (cls, matched_by, evidence)
        if key not in seen_keys:
            seen_keys.add(key)
            matches.append(ProtectedActionMatch(cls, matched_by, evidence))

    # 1. Explicit action_type tokens
    for tok in action_tokens_in:
        for cls in PROTECTED_ACTION_ORDER:
            spec = PROTECTED_ACTION_REGISTRY[cls]
            if tok == cls.value or tok in spec.action_tokens:
                _record(cls, "action_type", tok)

    # 2. Path patterns (relative and absolute)
    for raw_path in path_inputs:
        norm = _normalize_path(raw_path)
        if not norm:
            continue
        for cls in PROTECTED_ACTION_ORDER:
            spec = PROTECTED_ACTION_REGISTRY[cls]
            if any(_path_matches_pattern(norm, pat) for pat in spec.path_patterns):
                _record(cls, "path", norm)

    # 3. Protected branch checks (main/master + frozen production-* branches)
    git_op_norm = _normalize_token(resolved_git_op)
    is_readonly_git_op = git_op_norm in _READONLY_GIT_OPS
    is_mutating_git_op = git_op_norm in _MUTATING_GIT_OPS or any(
        tok in _BRANCH_MUTATION_ACTION_TOKENS for tok in action_tokens_in
    )
    branch_spec = PROTECTED_ACTION_REGISTRY[ProtectedActionClass.PROTECTED_BRANCH_MERGES]

    for label, raw_br, explicit_target in (
        ("target_branch", resolved_target_branch, True),
        ("branch", resolved_branch, False),
    ):
        norm_br = _normalize_branch(raw_br)
        if not norm_br:
            continue
        if not any(_branch_matches_pattern(norm_br, pat) for pat in branch_spec.branch_patterns):
            continue
        if is_readonly_git_op:
            continue
        if _is_frozen_production_branch(norm_br) or is_mutating_git_op or explicit_target:
            ev = f"{label}:{norm_br}" + (f"({git_op_norm})" if git_op_norm else "")
            _record(ProtectedActionClass.PROTECTED_BRANCH_MERGES, "branch", ev)

    # 4. Command regex patterns
    for cmd in command_inputs:
        for cls in PROTECTED_ACTION_ORDER:
            for rx in _COMPILED_COMMAND_PATTERNS[cls]:
                if rx.search(cmd):
                    _record(cls, "command", cmd[:200])
                    break

    # 5. SQL / DDL statements (explicit sql arg or added diff lines)
    for stmt in sql_inputs:
        m = _SQL_DDL_RE.search(stmt)
        if m:
            _record(ProtectedActionClass.DB_MIGRATIONS, "sql", m.group(0).upper())

    for diff_text in diff_inputs:
        added = _extract_added_diff_lines(diff_text)
        m = _SQL_DDL_RE.search(added)
        if m:
            _record(ProtectedActionClass.DB_MIGRATIONS, "diff", m.group(0).upper())

    matched_set = {m.action_class for m in matches}
    ordered_classes = tuple(cls for cls in PROTECTED_ACTION_ORDER if cls in matched_set)

    return ProtectedActionAssessment(
        is_protected=bool(ordered_classes),
        matched_classes=ordered_classes,
        matches=tuple(matches),
        contract_version=PROTECTED_ACTION_CONTRACT_VERSION,
        contract_digest=protected_action_contract_digest(),
    )


def is_protected_action(
    action: Mapping[str, Any] | str | ProtectedActionClass | None = None,
    **kwargs: Any,
) -> bool:
    """Convenience boolean wrapper around :func:`classify_protected_action`."""
    return classify_protected_action(action, **kwargs).is_protected


__all__ = [
    "PROTECTED_ACTION_CONTRACT_VERSION",
    "PROTECTED_ACTION_ESCALATION_REASON",
    "PROTECTED_ACTION_ORDER",
    "PROTECTED_ACTION_CLASSES",
    "PROTECTED_ACTION_NAMES",
    "PROTECTED_ACTION_REGISTRY",
    "ProtectedActionClass",
    "ProtectedActionSpec",
    "ProtectedActionMatch",
    "ProtectedActionAssessment",
    "protected_action_contract_digest",
    "classify_protected_action",
    "is_protected_action",
]
