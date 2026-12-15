"""Pure, advisory diagnostics from journal evidence (oldest trial first)."""

from collections import Counter
from collections.abc import Mapping, Sequence
from math import ceil, isfinite
from statistics import median
from typing import Any
import json

HEADING = "## Live Forensic Bottlenecks (Wave AE)"
HARD_SUITES = {"aime25", "gpqa_diamond_cot", "physics", "usaco"}


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any, default: float = 0) -> float:
    try:
        result = float(value)
        return result if isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _walk(value: Any, depth: int = 0):
    if isinstance(value, Mapping) and depth < 8:
        yield value
        for child in value.values():
            yield from _walk(child, depth + 1)


def skillbank_and_levers(recent_trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize question telemetry; legacy rows count as no skill hit."""
    rows = []
    for trial in recent_trials:
        trial = _mapping(trial)
        raw_rows = trial.get("question_results")
        if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
            raw_rows = _mapping(trial.get("eval_details")).get("question_results", [])
        if isinstance(raw_rows, (list, tuple)):
            rows.extend(
                {**_mapping(row.get("details")), **row}
                for row in raw_rows
                if isinstance(row, Mapping)
            )
    if not any(
        any(
            row.get(key) is not None
            for key in (
                "skills_retrieved",
                "pandora_voi_decision",
                "verify_monitor_interventions",
                "corvus_tokens_saved_est",
            )
        )
        for row in rows
    ):
        return {}
    with_skills = [row for row in rows if _number(row.get("skills_retrieved")) > 0]
    without_skills = [row for row in rows if _number(row.get("skills_retrieved")) <= 0]

    def pass_rate(group):
        verdicts = [row.get("correct", row.get("passed")) for row in group]
        verdicts = [v for v in verdicts if isinstance(v, bool)]
        return sum(verdicts) / len(verdicts) if verdicts else None

    summary = {
        "skillbank_hit_rate": len(with_skills) / len(rows),
        "skillbank_pass_rate_with": pass_rate(with_skills),
        "skillbank_pass_rate_without": pass_rate(without_skills),
        "total_skills_retrieved": sum(
            max(0, int(_number(row.get("skills_retrieved")))) for row in rows
        ),
        "verify_monitor_total_interventions": sum(
            max(0, int(_number(row.get("verify_monitor_interventions")))) for row in rows
        ),
        "corvus_total_tokens_saved_est": sum(
            max(0, int(_number(row.get("corvus_tokens_saved_est")))) for row in rows
        ),
    }
    decisions = [
        row["pandora_voi_decision"] for row in rows if row.get("pandora_voi_decision") is not None
    ]
    if decisions:
        summary["pandora_voi_inspected_rate"] = sum(
            bool(d.get("inspected")) if isinstance(d, Mapping) else d is True for d in decisions
        ) / len(decisions)
    return summary


def extract_forensic_findings(
    recent_trials: Sequence[Mapping[str, Any]], *, max_findings: int = 5
) -> list[dict[str, Any]]:
    """Return prioritized evidence and recommendations; malformed data is ignored."""
    findings: list[dict[str, Any]] = []
    try:
        trials = list(recent_trials)
        truncations: Counter = Counter()
        architects = errors = hard_failures = 0
        tool_gap = gate_bad = architect_bad = False
        route_times: list[float] = []
        timeouts = decisions = 0
        for trial in trials:
            trial = _mapping(trial)
            details = _mapping(trial.get("eval_details"))
            for block in _walk(details):
                sentinel = _mapping(block.get("tool_sentinel_summary"))
                divergence = _mapping(block.get("tool_use_trajectory_divergence"))
                invoked = _number(sentinel.get("tool_invoked"), -1)
                passed = _number(sentinel.get("passed"), -1)
                tool_gap |= (invoked > passed >= 0) or _number(
                    divergence.get("tool_invoked_but_wrong_rows")
                ) > 0
                architect = _mapping(block.get("architect_general"))
                calls = _number(architect.get("calls", architect.get("total")))
                failures = _number(architect.get("infra_errors", architect.get("errors")))
                architect_bad |= calls > 0 and failures / calls >= 0.20
                architect_bad |= _number(architect.get("infra_error_rate")) >= 0.20
                gate = _mapping(block.get("decision_model")) or block
                gate_bad |= any(
                    _number(gate.get(key)) >= threshold
                    for key, threshold in (
                        ("timeout_fallback_rate", 0.10),
                        ("route_ms_median", 2000),
                        ("route_ms_p95", 2000),
                    )
                )
                route = _mapping(gate.get("route_ms"))
                gate_bad |= any(_number(route.get(k)) >= 2000 for k in ("median", "p95"))
            raw_rows = trial.get("question_results")
            if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
                raw_rows = details.get("question_results", [])
            if not isinstance(raw_rows, (list, tuple)):
                continue
            for raw in raw_rows:
                if not isinstance(raw, Mapping):
                    continue
                row = {**_mapping(raw.get("details")), **raw}
                role = str(row.get("role") or row.get("role_used") or row.get("route", ""))
                suite = str(row.get("suite", ""))
                failed = row.get("correct") is False or row.get("passed") is False
                if failed and (
                    row.get("finish_reason") == "length" or row.get("truncated") is True
                ):
                    truncations[role, suite] += 1
                hard_failures += failed and suite in HARD_SUITES
                if role == "architect_general":
                    architects += 1
                    errors += bool(
                        row.get("infra_error")
                        or row.get("disposition") == "infra_error"
                        or str(row.get("status_code", "")) == "502"
                        or any(
                            s in str(row.get("error", "")).lower()
                            for s in ("502", "parse", "td-21.4")
                        )
                    )
                if "route_ms" in row:
                    ms = _number(row["route_ms"], -1)
                    if ms >= 0:
                        route_times.append(ms)
                if "timeout_fallback" in row or "decision_model_timeout_fallback" in row:
                    decisions += 1
                    timeouts += bool(
                        row.get("timeout_fallback") or row.get("decision_model_timeout_fallback")
                    )

        def add(kind: str, evidence: str, recommendation: str) -> None:
            findings.append({"kind": kind, "evidence": evidence, "recommendation": recommendation})

        groups = [f"{r[:48]}/{s[:48]}: {n}" for (r, s), n in sorted(truncations.items()) if n >= 2]
        if groups:
            add(
                "truncation_guillotine",
                "; ".join(groups)[:180],
                "Fix answer/think budget or prompt termination; inspect frontdoor, DS41F, coder_escalation caps.",
            )
        if tool_gap:
            add(
                "tool_envelope_divergence",
                "tool invoked but answer failed",
                "Repair ToolOutput/envelope handling via structural_experiment or prompt_mutation.",
            )
        if route_times:
            gate_bad |= (
                median(route_times) >= 2000
                or sorted(route_times)[ceil(0.95 * len(route_times)) - 1] >= 2000
            )
        if gate_bad or (decisions and timeouts / decisions >= 0.10):
            add(
                "decision_gate_timeout_or_latency",
                "timeout fallback >=10% or route median/p95 >=2000ms",
                "Test decision pre-routing bypass or a structural latency fix.",
            )
        if (
            architect_bad
            or (architects and errors / architects >= 0.20)
            or (not architects and hard_failures)
        ):
            add(
                "architect_health_or_starvation",
                f"architect_general {errors}/{architects} infra errors; {hard_failures} hard failures",
                "Fix architect parse/502 health (TD-21.4); probe hard-suite consultation coverage.",
            )
        streak = 0
        for trial in reversed(trials):
            trial = _mapping(trial)
            if (
                trial.get("action_type", _mapping(trial.get("action")).get("type"))
                != "numeric_trial"
                or trial.get("pareto_status") == "frontier"
            ):
                break
            streak += 1
        if streak >= 3:
            target = findings[0]["kind"] if findings else "unexplained quality failures"
            add(
                "scalar_knob_saturation",
                f"{streak} consecutive non-frontier numeric trials",
                f"Pivot to prompt_mutation, structural_experiment, or gepa_optimize targeting {target}.",
            )
        # Reserve a slot for the pivot so repeated scalars remain visible.
        limit = max(0, int(max_findings))
        if limit and len(findings) > limit and findings[-1]["kind"] == "scalar_knob_saturation":
            return findings[: limit - 1] + findings[-1:]
        return findings[:limit]
    except Exception:  # Advisory evidence must never break planning.
        return findings[:max_findings] if isinstance(max_findings, int) and max_findings > 0 else []


def format_forensic_digest(
    recent_trials: Sequence[Mapping[str, Any]], *, max_chars: int = 900
) -> str:
    """Render a bounded planner/critic block, or nothing without evidence."""
    try:
        findings = extract_forensic_findings(recent_trials)
        telemetry = skillbank_and_levers(recent_trials)
        if not findings and not telemetry or max_chars < len(HEADING):
            return ""
        lines = [HEADING]
        telemetry_line = (
            "- skillbank_and_levers: " + json.dumps(telemetry, separators=(",", ":"))
            if telemetry
            else ""
        )
        remaining = max_chars - len(HEADING) - (len(telemetry_line) + 1 if telemetry_line else 0)
        budget = max(0, remaining // max(1, len(findings)) - 1)
        for finding in findings:
            line = (
                f"- {finding['kind']}: {finding['recommendation']} Evidence: {finding['evidence']}"
            )
            lines.append(line[:budget])
        if telemetry_line:
            lines.append(telemetry_line)
        return "\n".join(lines)[:max_chars]
    except Exception:
        return ""
