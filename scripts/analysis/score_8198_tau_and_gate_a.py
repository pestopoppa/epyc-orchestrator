#!/usr/bin/env python3
"""Score an idle Decision Model sidecar and emit a JSON report to stdout."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import roc_auc_score

KEYS = "ABCD"
TAUS = tuple(i / 100 for i in range(10, 76, 5))
TRIALS = {
    "quality": (1907, 1901, 1922),
    "balanced": (1927, 1924, 1923),
    "fast": (1928, 1926, 1925),
}

# The question bank and wire text are shared by the v2 and v3 training bundles.
_NATIVE_INSTRUCTIONS = """\
Answer the numbered questions below. Each block ends with its own
"Answer (one of: ...):" cue. The decoder writes each question, in order, as
"Q <id>: <question text>" followed by that cue, and allows EXACTLY ONE answer
token at each cue; the token must be one of the block's declared candidates.
Answer every question with one of its declared candidates, in question order.
Emit nothing else: no separators, prose, punctuation or explanation."""
QUESTIONS = {
    "pre_routing": (
        (
            "route_tier",
            "Which reasoning tier best fits the request's actual work? Use simple_worker "
            "for routine tasks, hard_code_math for non-trivial coding/debugging, and "
            "architect_consult for deep quantitative/scientific derivation or complex "
            "architectural reasoning. Respect confident coder_escalation/architect_general "
            "memrl_priors, but select hard_code_math or architect_consult whenever task "
            "semantics clearly require them even if historical priors defaulted to "
            "frontdoor. Q and similarity are not win probabilities. Use uncertain only "
            "when genuinely ambiguous between tiers or insufficiently confident.",
            ("simple_worker", "hard_code_math", "architect_consult", "uncertain"),
            (
                "Direct factual lookup, short QA, translation, summarization, formatting, "
                "document extraction, or straightforward single-step tool/file operations "
                "handled fast by frontdoor.",
                "Writing, debugging, refactoring, tracing, or optimizing non-trivial code, "
                "algorithmic programming, data structures, or software engineering tasks "
                "suited for coder_escalation.",
                "Deep multi-step mathematical derivations or proofs, competition-level math, "
                "graduate-level physics/chemistry/biology/quantitative science, formal "
                "logic/combinatorics, or complex multi-constraint architectural reasoning "
                "suited for architect_general.",
                "Genuinely ambiguous between tiers or insufficient confidence; escalate "
                "for second opinion.",
            ),
        ),
        (
            "thinking_tier",
            "What reasoning depth does the request need before emitting the final answer?",
            ("none", "concise", "deep"),
            (
                "Direct lookup, formatting, or simple QA; no reasoning needed.",
                "Moderate reasoning, multiple-choice analysis, or standard coding/debugging.",
                "Hard multi-step mathematical/scientific derivation, proof, or complex "
                "algorithmic design.",
            ),
        ),
    ),
    "post_frontdoor": (
        (
            "decision",
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?",
            ("accept", "escalate"),
            (
                "Candidate answer is correct and complete; return it directly.",
                "Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
            ),
        ),
    ),
    "post_specialist": (
        (
            "decision",
            "Given the request and specialist candidate answer, should the answer be "
            "finalized or sent back for reinvestigation?",
            ("finalize", "reinvestigate"),
            (
                "Specialist answer is correct and ready to finalize.",
                "Specialist answer has errors or gaps and should be reinvestigated.",
            ),
        ),
    ),
}
_CONTROL_PATTERN = re.compile(
    r'<(?=[|｜][\w:.\-/▁"]{1,64}[|｜]?>)|<(?=[\w\-]{1,32}[|｜]>)'
    r"|<(?=/?s>)|<(?=(?:start|end)_of_turn>)|<(?=(?:bos|eos|pad|unk|mask)>)"
    r"|<(?=[|｜]DSML[|｜])|<(?=/?dsml:)|<(?=SPECIAL_\d{1,5}>)|<(?=tts_[a-z_]{1,24}>)"
    r"|\[(?=/?(?:CLS|SEP|MASK|PAD|UNK|INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS|IMG|IMG_BREAK|IMG_END)\])",
    re.ASCII,
)


QUESTIONS["fast_worker_gate"] = (
    (
        "decision",
        "Should this request be routed to worker_fast?",
        ("yes", "no"),
        ("Use worker_fast for this request.", "Continue through the standard routing path."),
    ),
)


def render_prefix(edge, features):
    state = json.dumps(
        {key: value for key, value in features.items() if value is not None},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(state) > 1800:
        state = state[:892] + " ... " + state[-892:]
    state = _CONTROL_PATTERN.sub(lambda match: match[0] + "\u200b", state)
    lines = [_NATIVE_INSTRUCTIONS, "", f"STATE:\n{state}", "", "QUESTION SEQUENCE:"]
    for index, (qid, question, options, descriptions) in enumerate(QUESTIONS[edge], 1):
        keys = KEYS[: len(options)]
        lines.extend(
            [
                f"{index}. id={qid} kind=choice",
                f"   question: {question}",
                "   candidates: " + " | ".join(f"{key} = {opt}" for key, opt in zip(keys, options)),
            ]
        )
        for label, description in zip(options, descriptions):
            lines.append(f"   candidate description [{label}]: {description}")
        lines.append(f"   Answer with the key (one of: {', '.join(keys)}):")
    return "\n".join(lines) + "\n"


def choice_logprobs(response, keys):
    """Match the native sidecar's stripped tokens, max aliases, and top-k floor."""
    entry = response["completion_probabilities"][0]
    tops = entry.get("top_logprobs")
    if tops is None:
        tops = entry.get("probs") or []
    found = {}
    observed = []
    for item in tops:
        token = item["token"].strip()
        score = item.get("logprob")
        if score is None and (item.get("prob") or 0) > 0:
            score = math.log(item["prob"])
        if score is not None and math.isfinite(float(score)):
            score = float(score)
            observed.append(score)
            if token in keys:
                found[token] = max(score, found.get(token, -math.inf))
    if not found:
        raise ValueError("Completion returned no candidate key logprobs")
    floor = min(observed) - 2
    return np.array([found.get(key, floor) for key in keys])


def score_row(client, url, row, route_only=False):
    edge = row["edge"]
    prompt = render_prefix(edge, row["features"])
    results = {}
    questions = QUESTIONS[edge][:1] if route_only else QUESTIONS[edge]
    for qid, _, options, _ in questions:
        keys = KEYS[: len(options)]
        prompt += f"\n{qid}: "
        start = perf_counter()
        try:
            response = client.post(
                url.rstrip("/") + "/completion",
                json={
                    "prompt": prompt,
                    "n_predict": 1,
                    "temperature": 0.0,
                    "n_probs": 16,
                    "post_sampling_probs": False,
                    "cache_prompt": True,
                },
            )
            response.raise_for_status()
            logits = choice_logprobs(response.json(), keys)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            for remaining, *_ in questions[len(results) :]:
                results[remaining] = None
            break
        results[qid] = (logits, (perf_counter() - start) * 1000)
        prompt += keys[logits.argmax()]
    return results


def calibration_metrics(logits, labels, fixed_temperature=None):
    if not labels:
        return dict.fromkeys(("uncalibrated", "refit", "fixed"))
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    rows = np.arange(len(labels))
    classes = logits.shape[1]

    def nll(log_temp):
        return float(-log_softmax(logits / math.exp(log_temp), axis=1)[rows, labels].mean())

    def metrics(temperature):
        probs = np.exp(log_softmax(logits / temperature, axis=1))
        correct = probs.argmax(axis=1) == labels
        confidence = probs.max(axis=1)
        bins = np.minimum((confidence * 15).astype(int), 14)
        ece = sum(
            take.mean() * abs(correct[take].mean() - confidence[take].mean())
            for bucket in range(15)
            if (take := bins == bucket).any()
        )
        auc = None
        if classes == 2 and len(set(labels)) == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        elif len(set(labels)) == classes:
            auc = roc_auc_score(labels, probs, multi_class="ovr")
        return {
            "temperature": temperature,
            "accuracy": float(correct.mean()),
            "auroc": auc,
            "ece_15bin": float(ece),
            "nll": nll(math.log(temperature)),
        }

    log_temp = 0.0
    if len(set(labels)) > 1:
        fit = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20)), method="bounded")
        if not fit.success:
            raise RuntimeError("Temperature fitting failed")
        log_temp = min((0.0, float(fit.x)), key=nll)
    return {
        "uncalibrated": metrics(1.0),
        "refit": metrics(math.exp(log_temp)),
        "fixed": metrics(fixed_temperature) if fixed_temperature is not None else None,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def holdout_ids(summary):
    return set(read_json(summary)["t4_holdout_qids"])


def load_split(path, split, excluded):
    rows = list(jsonl(path))
    for row in rows:
        if row["split"] != split or row["metadata"]["question_id"] in excluded:
            raise ValueError(f"Unexpected split or excluded QID in {path}")
    return rows


def fixed_temperatures(path):
    if path is None:
        return {}
    result = {}
    for edge, questions in read_json(path)["edges"].items():
        for question, entry in questions.items():
            value = float(
                entry["fixed"]["temperature"] if entry.get("fixed") else entry["temperature"]
            )
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid fixed temperature for {edge}/{question}")
            result[edge, question] = value
    return result


def summarize_validation(rows, scores, temperatures):
    groups = defaultdict(list)
    for row, results in zip(rows, scores, strict=True):
        edge = row["edge"]
        for qid, _, options, _ in QUESTIONS[edge]:
            sample = results[qid]
            groups[edge, qid].append((sample, options.index(row["labels"][qid])))
    report = {}
    for (edge, qid), entries in groups.items():
        valid = [(sample, gold) for sample, gold in entries if sample is not None]
        times = [sample[1] for sample, _ in valid]
        quantiles = np.percentile(times, [50, 95]).tolist() if times else [None, None]
        report.setdefault(edge, {})[qid] = {
            "n": len(entries),
            "errors": len(entries) - len(valid),
            "p50_ms": quantiles[0],
            "p95_ms": quantiles[1],
            **calibration_metrics(
                [sample[0] for sample, _ in valid],
                [gold for _, gold in valid],
                temperatures.get((edge, qid)),
            ),
        }
    return report


def load_arms(path):
    from scripts.analysis.wave_dk_routing_effort_counterfactual import is_architect, load_source

    arms = {}
    for arm, trials in TRIALS.items():
        rows, meta = load_source(",".join(map(str, trials)), path)
        if any(part.get("missing") for part in meta["parts"]):
            raise ValueError(f"Missing journal trials for {arm}: {meta['parts']}")
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["question_id"]].append(row)
        arms[arm] = {
            qid: (
                mean(row["passed"] for row in repeats),
                mean(row["elapsed_s"] for row in repeats),
                mean(is_architect(row["role"]) for row in repeats),
            )
            for qid, repeats in grouped.items()
        }
    return arms


def tau_sweep(probabilities, tiers, quality, lower):
    """Replay paired outcomes and maximize goodput, then correct count, then lower tau."""
    paired = sorted(quality.keys() & lower.keys() & probabilities.keys())
    ids = [qid for qid in paired if tiers[qid] in (2, 3)]
    result = {"n_paired": len(paired), "n_t2_t3": len(ids), "tau_star": None, "rows": []}
    if not ids:
        return result
    quality_time = mean(quality[qid][1] for qid in ids)
    tier_indices = {tier: [i for i, qid in enumerate(ids) if tiers[qid] == tier] for tier in (2, 3)}
    for tau in TAUS:
        escalate = [probabilities[qid] >= tau for qid in ids]
        outcomes = [quality[qid] if high else lower[qid] for qid, high in zip(ids, escalate)]
        solved = sum(row[0] for row in outcomes)
        latency = mean(row[1] for row in outcomes)
        result["rows"].append(
            {
                "tau": tau,
                **{
                    f"t{tier}_accuracy": mean(outcomes[i][0] for i in indices) if indices else None
                    for tier, indices in tier_indices.items()
                },
                "architect_call_rate": mean(escalate),
                "observed_architect_call_rate": mean(row[2] for row in outcomes),
                "mean_latency_saved_s": quality_time - latency,
                "solved": solved,
                "goodput_qph_per_slot": solved * 3600 / (latency * len(ids)) if latency else 0.0,
            }
        )
    result["tau_star"] = max(
        result["rows"], key=lambda row: (row["goodput_qph_per_slot"], row["solved"], -row["tau"])
    )["tau"]
    return result


def pool_prompts(path, wanted):
    """Stream the pool and decode only records with requested IDs."""
    found = {}
    identity = re.compile(r'"(?:id|qid|question_id)"\s*:\s*("(?:[^"\\]|\\.)*")')
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not any(json.loads(match[1]) in wanted for match in identity.finditer(line)):
                continue
            row = json.loads(line)
            qid = row.get("id") or row.get("qid") or row.get("question_id")
            prompt = row.get("prompt")
            if qid in wanted and isinstance(prompt, str) and prompt.strip():
                found.setdefault(qid, prompt)
                if len(found) == len(wanted):
                    break
    return found


def load_gate_a(path, pool, excluded=()):
    """Return index-aligned (QID, prompt, binary label) captures and coverage."""
    with np.load(path, allow_pickle=False) as data:
        labels = data["y"]
        qid_key = next((key for key in ("qids", "question_ids", "qid") if key in data), None)
        text_key = next((key for key in ("prompts", "prompt", "texts") if key in data), None)
        if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
            raise ValueError("Gate A requires one binary label per capture")
        if qid_key is None and text_key is None:
            return [], {"n_captures": len(labels), "n_joined": 0, "status": "unjoinable"}
        qids = data[qid_key].astype(str) if qid_key else [None] * len(labels)
        if np.shape(qids) != labels.shape:
            raise ValueError("Gate A QIDs must align with labels")
        texts = data[text_key].astype(str) if text_key else [""] * len(labels)
        if np.shape(texts) != labels.shape:
            raise ValueError("Gate A prompts must align with labels")
    eligible = [
        (qid, text.strip(), int(label))
        for qid, text, label in zip(qids, texts, labels)
        if qid not in excluded
    ]
    wanted = {qid for qid, text, _ in eligible if qid and not text}
    lookup = pool_prompts(pool, wanted) if wanted else {}
    joined = [
        (qid, text or lookup.get(qid), label)
        for qid, text, label in eligible
        if text or qid in lookup
    ]
    return joined, {
        "n_captures": len(labels),
        "n_excluded": len(labels) - len(eligible),
        "n_missing_prompts": len(eligible) - len(joined),
        "n_joined": len(joined),
        "status": "joined" if joined else "unjoinable",
    }


def gate_a_comparison(captures, scores, screen):
    probe = {
        name: entry["probe_auroc"]
        for name, entry in screen["results"]["a"].items()
        if isinstance(entry, dict) and "probe_auroc" in entry
    }
    rows = []
    for (qid, _, label), result in zip(captures, scores, strict=True):
        sample = result["route_tier"]
        if sample is None:
            continue
        log_p = log_softmax(sample[0])
        p = np.exp(log_p)
        options = QUESTIONS["pre_routing"][0][2]
        rows.append(
            {
                "qid": qid,
                "label": label,
                "p_route_tier": dict(zip(options, p.tolist())),
                "entropy": float(-np.dot(p, log_p)),
            }
        )
    labels = [row["label"] for row in rows]
    aucs = {}
    for key in ("entropy", *QUESTIONS["pre_routing"][0][2]):
        values = [row["entropy"] if key == "entropy" else row["p_route_tier"][key] for row in rows]
        auc = float(roc_auc_score(labels, values)) if len(set(labels)) == 2 else None
        aucs[key] = {
            "auroc": auc,
            "delta_vs_recorded_probe": {name: auc - value for name, value in probe.items()}
            if auc is not None
            else None,
        }
    return {
        "n_scored": len(rows),
        "errors": len(captures) - len(rows),
        "recorded_probe_auroc": probe,
        "comparison_scope": "Sidecar AUROC uses joined captures; probe AUROC is from the screen receipt",
        "sidecar": aucs,
        "rows": rows,
    }


def run_validation(args, client, dataset, journal, excluded, calibration):
    prefix = f"dm_counterfactual_v{args.version}_dropin"
    train_path, val_path = (dataset / f"{prefix}_{split}.jsonl" for split in ("train", "val"))
    train = load_split(train_path, "train", excluded)
    val = load_split(val_path, "val", excluded)
    arms = load_arms(journal)
    temperatures = fixed_temperatures(calibration)
    train_routes = [row for row in train if row["edge"] == "pre_routing"]
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        val_scores = list(executor.map(lambda row: score_row(client, args.url, row), val))
        train_scores = list(
            executor.map(
                lambda row: score_row(client, args.url, row, route_only=True), train_routes
            )
        )
    route_options = QUESTIONS["pre_routing"][0][2]
    arch_index = route_options.index("architect_consult")
    tiers = {}
    grouped = defaultdict(list)
    for row, scores in zip(train_routes + val, train_scores + val_scores, strict=True):
        if row["edge"] != "pre_routing":
            continue
        qid = row["metadata"]["question_id"]
        tiers[qid] = int(row["metadata"]["tier"])
        sample = scores["route_tier"]
        if sample is not None:
            grouped[qid].append(float(np.exp(log_softmax(sample[0]))[arch_index]))
    probabilities = {qid: mean(scores) for qid, scores in grouped.items()}
    sweeps = {
        arm: tau_sweep(probabilities, tiers, arms["quality"], arms[arm])
        for arm in ("balanced", "fast")
    }
    return {
        "label": f"v{args.version}_counterfactual",
        "url": args.url,
        "dataset": str(val_path),
        "edges": summarize_validation(val, val_scores, temperatures),
        "prompts": sum(len(QUESTIONS[row["edge"]]) for row in val),
        "calibration_json": str(calibration) if calibration else None,
        "temperature_fit_split": "val",
        "p_architect_consult": probabilities,
        "route_qids_missing_scores": len(tiers.keys() - probabilities.keys()),
        "tau_star": sweeps["balanced"]["tau_star"],
        "tau_sweep": sweeps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("val-and-tau", "gate-a"))
    parser.add_argument("--url", default="http://127.0.0.1:8198")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--version", type=int, choices=(2, 3), default=2)
    for flag in (
        "dataset-dir",
        "journal",
        "calibration-json",
        "holdout-summary",
        "pregen-npz",
        "question-pool",
        "screen-json",
    ):
        parser.add_argument(f"--{flag}", type=Path)
    args = parser.parse_args()
    if args.concurrency < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--concurrency and --timeout must be positive")

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get_config

    paths = get_config().paths
    dataset = args.dataset_dir or paths.tmp_dir / f"dm_lora_v{args.version}_counterfactual"
    summary = args.holdout_summary or dataset / "summary.json"
    excluded = holdout_ids(summary)
    if args.mode == "val-and-tau":
        journal = args.journal or (
            paths.llm_root / "epyc-orchestrator/orchestration/autopilot_journal_1.jsonl"
        )
        calibration = args.calibration_json
        default_calibration = dataset / f"live_8198_v{args.version}_val.json"
        if calibration is None and default_calibration.is_file():
            calibration = default_calibration
        with httpx.Client(timeout=args.timeout, trust_env=False) as client:
            report = run_validation(args, client, dataset, journal, excluded, calibration)
    else:
        directory = paths.tmp_dir / "colab_results/act_probe_deadend_screen"
        pool = args.question_pool or (
            paths.llm_root / "epyc-inference-research/benchmarks/prompts/question_pool.jsonl"
        )
        captures, report = load_gate_a(
            args.pregen_npz or directory / "phase1_qwen4_pregen.npz", pool, excluded
        )
        screen = read_json(args.screen_json or directory / "phase4_screen.json")
        scores = []
        if captures:

            def score(capture):
                row = {"edge": "pre_routing", "features": {"request": capture[1], "context": ""}}
                return score_row(client, args.url, row, route_only=True)

            with httpx.Client(timeout=args.timeout, trust_env=False) as client:
                with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                    scores = list(executor.map(score, captures))
        report.update(gate_a_comparison(captures, scores, screen))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
