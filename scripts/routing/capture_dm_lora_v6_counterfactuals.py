#!/usr/bin/env python3
"""Capture offline-graded routing counterfactuals from explicitly non-eval inputs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.benchmark.debug_scorer import score_answer
from src.api.routes.worker_fast_tier0 import verify_dm_fast_worker_draft
from src.autopilot_core.question_identity import stable_question_qid
from src.config import get_config
from src.tools.worker_fast_tools import (
    build_default_worker_fast_registry,
    select_packs_for_prompt,
)

FILES = {
    "train": "dm_counterfactual_v{version}_dropin_train.jsonl",
    "val": "dm_counterfactual_v{version}_dropin_val.jsonl",
    "hardneg_val": "dm_counterfactual_v{version}_hardneg_val.jsonl",
}
ROLES = ("worker_fast", "frontdoor", "coder_escalation")
ID_KEYS = ("qid", "task_id", "question_id", "id", "stable_qid", "group_key")
ID_LIST = re.compile(r"(?:.*_)?(?:ids|qids|task_ids|question_ids)(?:_by_tier)?$")
WORD = re.compile(r"[^\W_]+")
EVAL_NAME = re.compile(r"(^|[_-])(eval|holdouts?|t[234]|question_pool)([_.-]|$)", re.I)
SCORERS = {
    "exact_match",
    "numeric",
    "regex",
    "reference",
    "code_execution",
    "multiple_choice",
    "substring",
    "f1",
    "f1_list",
    "math_verify",
    "structural_exact_match",
}
ALIASES = {"exact": "exact_match", "code-test": "code_execution", "code_test": "code_execution"}


def documents(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    else:
        yield json.loads(path.read_bytes())


def rows(path):
    for value in documents(path):
        for row in value if isinstance(value, list) else [value]:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected an object")
            yield row


def strings(value):
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def identities(item):
    result = set(item.get("source_identities") or ())
    for source in (item, item.get("metadata") or {}):
        for key in ID_KEYS:
            value = source.get(key)
            if isinstance(value, (str, int)) and str(value).strip():
                result.add(str(value).strip())
    if isinstance(item.get("prompt"), str) and item.get("suite"):
        result.add(stable_question_qid(item["suite"], item["prompt"]))
    for value in tuple(result):
        result.add(re.sub(r":(?:coder_escalation|architect_general)$", "", value))
    return result


def signatures(value):
    return tuple(WORD.findall(unicodedata.normalize("NFKC", value).casefold()))


def grams(words):
    return zip(*(words[i:] for i in range(7)), strict=False) if len(words) >= 7 else ()


def texts(item):
    features = item.get("features") or {}
    fields = [item.get(key) for key in ("prompt", "request", "question", "context")]
    fields.extend(features.get(key) for key in ("request", "context"))
    for value in fields:
        parts = list(strings(value))
        yield from parts
        if len(parts) > 1:
            yield " ".join(parts)
    yield " ".join(part for value in fields for part in strings(value))


def discover(root, repo):
    """Discover canonical EvalTower pools and release bundles separately from training."""
    runtime = root / "tmp" / "autopilot-e23-runtime"
    eval_paths = set()
    train_paths = set()
    research = Path(os.environ.get("EPYC_RESEARCH_ROOT", root / "epyc-inference-research"))
    canonical = research / "benchmarks/prompts/question_pool.jsonl"
    if canonical.exists():
        eval_paths.add(canonical)
    for base in (repo, runtime, root, research, root / "epyc-orchestrator"):
        for relative in (
            "data/question_pool",
            "data/eval_tower",
            "data/autopilot/eval_tower",
            "data/autopilot_state",
            "autopilot_state/eval_tower",
            "orchestration/autopilot_state/eval_tower",
            "orchestration/eval_tower",
            "data/eval",
            "data/autopilot",
            "orchestration",
        ):
            directory = base / relative
            recursive = relative not in {"orchestration", "data/autopilot"}
            paths = directory.rglob("*.json*") if recursive else directory.glob("*.json*")
            for path in paths:
                if path.suffix not in {".json", ".jsonl"} or not path.is_file():
                    continue
                name = path.stem.lower()
                if re.search(r"(?:^|[_-])(?:non_eval|train(?:ing)?)[_-](?:pool|candidates)", name):
                    train_paths.add(path)
                elif (
                    relative.endswith(("question_pool", "eval_tower", "autopilot_state"))
                    or (EVAL_NAME.search(name) and re.search(r"pool|manifest|holdout", name))
                    or (
                        relative == "data/eval"
                        and any(
                            EVAL_NAME.search(part) for part in path.relative_to(directory).parts
                        )
                    )
                ):
                    eval_paths.add(path)
        # EvalTower persists ID-only collections in the daemon's state.
        state = base / "orchestration/autopilot_state.json"
        if state.is_file():
            eval_paths.add(state)
    return sorted({p.resolve() for p in eval_paths}), sorted({p.resolve() for p in train_paths})


def holdout_items(value):
    """Walk suite maps, manifest collections, eval state, and direct rows."""
    if isinstance(value, dict):
        if value.get("__pool_metadata__"):
            return
        if identities(value) or any(text.strip() for text in texts(value)):
            yield value
        for key, child in value.items():
            if ID_LIST.fullmatch(key):
                yield from ({"qid": qid} for qid in strings(child))
            elif key not in {"context", "features", "metadata", "oracle", "scoring_config"}:
                yield from holdout_items(child)
    elif isinstance(value, list):
        for child in value:
            yield from holdout_items(child)


def manifest_paths(path, value, root):
    files = value.get("files") if isinstance(value, dict) else None
    if not isinstance(files, (dict, list)):
        return
    for name in files:
        if not isinstance(name, str) or Path(name).suffix not in {".json", ".jsonl"}:
            continue
        targets = (path.parent / name, root / "data/eval/t4_live_work_v1" / name)
        target = next((p for p in targets if p.is_file()), None)
        if target is None:
            raise ValueError(f"{path}: missing manifest member {name}")
        receipt = files.get(name) if isinstance(files, dict) else None
        if isinstance(receipt, dict) and receipt.get("sha256"):
            if digest(target) != receipt["sha256"]:
                raise ValueError(f"{path}: checksum mismatch for {target}")
        yield target.resolve()


def holdouts(root, paths):
    pending = list(dict.fromkeys(Path(path).resolve() for path in paths))
    for path in pending:
        found = False
        for value in documents(path):
            for target in manifest_paths(path, value, root):
                found = True
                if target not in pending:
                    pending.append(target)
            items = holdout_items(value)
            if isinstance(value, list):
                items = chain(
                    items,
                    ({"qid": item, "prompt": item} for item in value if isinstance(item, str)),
                )
            for item in items:
                found = True
                yield item
        if not found and path.name != "autopilot_state.json":
            raise ValueError(f"{path}: no recognizable holdout records")


def filter_candidates(candidates, eval_items, val_items):
    """Index the bounded candidate side so the large eval pool streams once."""
    id_index, text_index, gram_index = {}, {}, {}
    overlaps = {
        key: set()
        for key in (
            "t2_t3_t4_holdout_overlap",
            "val_qid_overlap",
            "exact_text_overlap",
            "7gram_overlap",
        )
    }
    for i, candidate in enumerate(candidates):
        for identity in identities(candidate):
            id_index.setdefault(identity, set()).add(i)
        rendered = routing_features(candidate)
        for text in (*texts(candidate), rendered["request"], rendered["context"]):
            words = signatures(text)
            if words:
                text_index.setdefault(words, set()).add(i)
                for gram in grams(words):
                    gram_index.setdefault(gram, set()).add(i)
    for key, items in zip(tuple(overlaps)[:2], (eval_items, val_items), strict=True):
        for item in items:
            for identity in identities(item):
                overlaps[key].update(id_index.get(identity, ()))
            for text in dict.fromkeys(texts(item)):
                words = signatures(text)
                overlaps["exact_text_overlap"].update(text_index.get(words, ()))
                for gram in grams(words):
                    match = gram_index.get(gram)
                    if match:
                        overlaps["7gram_overlap"].update(match)
    rejected = set().union(*overlaps.values())
    accepted = set(range(len(candidates))) - rejected
    proof = {key: len(hits & accepted) for key, hits in overlaps.items()}
    proof["rejected_by_check"] = {key: len(hits) for key, hits in overlaps.items()}
    proof["rejected_candidates"] = len(rejected)
    return [candidate for i, candidate in enumerate(candidates) if i in accepted], proof


def fold_hard_negatives(exports, candidates):
    by_id = {}
    for candidate in candidates:
        for identity in identities(candidate):
            by_id.setdefault(identity, []).append(candidate)
    folded = []
    unresolved = 0
    for item in exports:
        label = item.get("recommended_fast_worker_label")
        if item.get("source_trial_id") != 1950 or label not in {"no", "yes_with_chat_template"}:
            raise ValueError("Invalid T#1950 hard-negative export")
        matches = {
            id(candidate): candidate for qid in identities(item) for candidate in by_id.get(qid, ())
        }
        candidate = next(iter(matches.values())) if len(matches) == 1 else {}
        request = (
            request_text(candidate)
            if candidate
            else (item.get("request") or item.get("request_head_800", ""))
        )
        context = candidate.get("context", item.get("context", item.get("context_head_200", "")))
        if (
            len(matches) > 1
            or not request.strip()
            or len(request) != item.get("request_chars")
            or len(context) != item.get("context_chars")
            or not request.startswith(item.get("request_head_800", ""))
            or not context.startswith(item.get("context_head_200", ""))
        ):
            unresolved += 1
            continue
        folded.append(
            {
                **candidate,
                "request": request,
                "context": context,
                "hard_negative": item["failure_class"],
                "observed_gate_label": "no" if label == "no" else None,
                "qid": item["qid"],
                "question_id": item["question_id"],
                "source_identities": sorted(identities(candidate) | identities(item)),
            }
        )
    return folded, unresolved


def grading(item):
    config = dict(item.get("scoring_config") or {})
    method = item.get("scoring_method", "exact_match")
    expected = item.get("expected", item.get("reference_answer", item.get("gold_answer")))
    method = ALIASES.get(method, method)
    if method == "reference":
        reference_method = config.get("method", "exact_match")
        method = ALIASES.get(reference_method, reference_method)
    return method, expected, config


def grade(item, answer):
    method, expected, config = grading(item)
    if method not in SCORERS or method == "reference":
        raise ValueError(f"Unsupported deterministic scorer {method}")
    if method == "regex":
        return bool(re.fullmatch(config.get("pattern", expected), answer.strip(), re.DOTALL))
    if method == "numeric":
        try:
            actual = float(answer.strip())
        except ValueError:
            return False
        target = float(expected)
        return (
            math.isfinite(actual)
            and math.isfinite(target)
            and math.isclose(
                actual,
                target,
                rel_tol=float(config.get("rel_tol", 1e-9)),
                abs_tol=float(config.get("abs_tol", 0)),
            )
        )
    if method == "code_execution":
        return grade_code(answer, config)
    return score_answer(answer, expected, method, config)


def grade_code(answer, config):
    """Run Python code tests inside an isolated, networkless bubblewrap namespace."""
    if config.get("language", "python") != "python":
        raise ValueError("Code grading supports Python tests")
    tests = config.get("test_code", config.get("tests"))
    if isinstance(tests, list) and all(isinstance(test, str) for test in tests):
        tests = "\n".join(tests)
    entry, cases = config.get("entry_point"), config.get("entry_point_cases")
    if not tests and cases and isinstance(entry, str) and entry.isidentifier():
        cases = [
            (case.get("args", []), case.get("kwargs", {}), case["expected"])
            if isinstance(case, dict)
            else (case[0], {}, case[1])
            for case in cases
        ]
        tests = (
            f"for _args, _kwargs, _expected in {cases!r}:\n"
            f"    assert {entry}(*_args, **_kwargs) == _expected"
        )
    if not isinstance(tests, str) or not any(
        isinstance(node, ast.Assert) for node in ast.walk(ast.parse(tests))
    ):
        raise ValueError("Code grading requires Python assertion source or entry-point cases")
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Code grading requires bubblewrap")
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL)
    source = fenced[1] if fenced else answer
    # Compile generated code independently so it cannot change the assertion source.
    receipt = secrets.token_hex(16)
    program = (
        f"exec(compile({source!r}, '<answer>', 'exec'), globals())\n{tests}\nprint({receipt!r})"
    )
    command = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--clearenv",
        "/usr/bin/python3",
        "-I",
        "-B",
        "-c",
        "import resource,sys; resource.setrlimit(resource.RLIMIT_CPU,(3,3)); "
        "resource.setrlimit(resource.RLIMIT_AS,(268435456,268435456)); "
        "resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576)); "
        "exec(compile(sys.stdin.read(), '<test>', 'exec'))",
    ]
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        try:
            completed = subprocess.run(
                command,
                input=program,
                text=True,
                stdout=stdout,
                stderr=stderr,
                timeout=8,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Sandboxed code test timed out") from exc
        stderr.seek(0)
        error = stderr.readline(4096).decode(errors="replace")
        if error.startswith("bwrap:"):
            raise RuntimeError(error.strip())
        stdout.seek(0)
        return completed.returncode == 0 and stdout.read().splitlines()[-1:] == [receipt.encode()]


def post(url, payload, timeout):
    request = Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def capture_tier(item, role, url, dispatch, tools, timeout, transport):
    started = monotonic()
    prompt, context = request_text(item), item.get("context", "")
    messages = [{"role": "user", "content": prompt}]
    tool_names = {schema["function"]["name"] for schema in tools}
    calls = []
    tokens = thinking = 0
    for turn in range(3):
        payload = {"model": role, "messages": messages.copy(), "temperature": 0, "max_tokens": 4096}
        if role == "worker_fast":
            payload["logprobs"] = True
        if tools and turn < 2:
            payload["tools"] = tools
        response = transport(url, payload, timeout)
        usage = response.get("usage") or {}
        choice = response["choices"][0]
        message = choice["message"]
        generated = usage.get("completion_tokens") or 0
        tokens += generated
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens")
        if reasoning is None:
            reasoning_text = message.get("reasoning_content") or message.get("reasoning") or ""
            reasoning = len(reasoning_text.split())
        thinking += reasoning
        emitted = message.get("tool_calls") or []
        if not emitted or turn == 2:
            break
        messages.append(
            {"role": "assistant", "content": message.get("content"), "tool_calls": emitted}
        )
        for call in emitted:
            function = call["function"]
            name = function["name"]
            result = (
                dispatch(name, function["arguments"])
                if name in tool_names
                else {"ok": False, "error": "Tool was not offered"}
            )
            calls.append({"name": name, "ok": result["ok"]})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, default=str),
                }
            )
    answer = message.get("content") or ""
    finish = choice.get("finish_reason")
    meta = {**(response.get("_meta") or {}), "completion_reason": finish}
    logprobs = (choice.get("logprobs") or {}).get("content") or []
    if logprobs and meta.get("confidence") is None:
        meta["confidence"] = math.exp(sum(token["logprob"] for token in logprobs) / len(logprobs))
    clean = (
        bool(answer.strip())
        and not answer.lstrip().startswith("[ERROR")
        and (finish == "stop" and not emitted)
    )
    passed = clean and grade(item, answer)
    verified, reason = (
        verify_dm_fast_worker_draft(item.get("prompt") or prompt, context, answer, meta)
        if role == "worker_fast"
        else (None, None)
    )
    return {
        "answer": answer,
        "passed": passed,
        "tokens": tokens,
        "thinking_tokens": thinking,
        "tool_calls": calls,
        "latency_ms": round((monotonic() - started) * 1000, 3),
        "verifier_accepted": verified,
        "verifier_reason": reason,
        "finish_reason": finish,
    }


def capture(items, urls, workers, timeout, transport=post):
    registry = build_default_worker_fast_registry(include_symbolic=True)
    inbox = Queue()

    def dispatch(name, arguments):
        result = Future()
        inbox.put((result, name, arguments))
        return result.result()

    prepared = [
        (
            item,
            registry.openai_schemas(
                select_packs_for_prompt(
                    item.get("prompt") or request_text(item), item.get("context", "")
                )
            ),
        )
        for item in items
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = []
        for item, tools in prepared:
            jobs.append(
                {
                    role: executor.submit(
                        capture_tier, item, role, urls[role], dispatch, tools, timeout, transport
                    )
                    for role in ROLES
                }
            )
        pending = sum(len(job) for job in jobs)
        for job in jobs:
            for future in job.values():
                future.add_done_callback(lambda _: inbox.put(None))
        # The registry forks bounded workers. Dispatch on the main thread so forked children
        # do not inherit an active ThreadPoolExecutor worker as their current thread.
        while pending:
            request = inbox.get()
            if request is None:
                pending -= 1
            else:
                result, name, arguments = request
                try:
                    result.set_result(registry.dispatch(name, arguments))
                except Exception as exc:
                    result.set_exception(exc)
        return [{role: future.result() for role, future in job.items()} for job in jobs]


def question_id(item):
    return str(
        next(
            item[key]
            for key in ("question_id", "id", "qid", "task_id", "stable_qid")
            if item.get(key)
        )
    )


def request_text(item):
    if item.get("request"):
        return item["request"]
    context = item.get("context")
    return f"Context:\n{context}\n\n{item['prompt']}" if context else item["prompt"]


def window(text, limit):
    if len(text) <= limit:
        return text
    half = (limit - 3) // 2
    return text[:half] + "..." + text[-half:]


def routing_features(item):
    return {
        "request": window(item.get("prompt") or request_text(item), 800),
        "context": window(item.get("context", ""), 200),
    }


def training_rows(item, results=None):
    qid = question_id(item)
    routing = routing_features(item)
    request = routing["request"]
    failure = item.get("hard_negative") or item.get("failure_class") or ""
    hard_negative = failure.startswith(("router_multidoc", "router_code"))
    oracle = None
    if results:
        worker, frontdoor, specialist = (results[role] for role in ROLES)
        gate = worker["passed"] and worker["verifier_accepted"] and not hard_negative
        oracle = next(
            (
                role
                for role, passed in zip(
                    ROLES, (gate, frontdoor["passed"], specialist["passed"]), strict=True
                )
                if passed
            ),
            None,
        )
    route = {
        "worker_fast": "simple_worker",
        "frontdoor": "simple_worker",
        "coder_escalation": "hard_code_math",
        None: "uncertain",
    }[oracle]
    thought = results[oracle]["thinking_tokens"] if oracle else None
    if oracle == "coder_escalation" and (
        thought >= 256 or item.get("specialist") == "architect_general"
    ):
        route = "architect_consult"
    thinking = "concise" if thought is None or thought else "none"
    if thought is not None and thought >= 256:
        thinking = "deep"
    oracle_specialist = "architect_general" if route == "architect_consult" else "coder_escalation"
    executing_specialist = item.get("executing_specialist")
    if executing_specialist not in ("coder_escalation", "architect_general"):
        executing_specialist = "coder_escalation"
    metadata = {
        "group_key": qid,
        "question_id": qid,
        "tier": int(item.get("tier", 2)),
        "oracle_role": oracle_specialist if oracle == "coder_escalation" else oracle or "frontdoor",
        "role_attribution": {role: "solo" for role in (*ROLES, "architect_general")},
    }

    def row(edge, features, labels, suffix=""):
        return {
            "edge": edge,
            "task_id": qid + suffix,
            "features": features,
            "labels": labels,
            "metadata": metadata,
            "split": "train",
        }

    if results is None:
        return [row("fast_worker_gate", routing, {"decision": "no"})]
    return [
        row("pre_routing", routing, {"route_tier": route, "thinking_tier": thinking}),
        row("fast_worker_gate", routing, {"decision": "yes" if gate else "no"}),
        row(
            "post_frontdoor",
            {
                "request": request,
                "candidate_answer": window(frontdoor["answer"], 400),
                "answer_chars": len(frontdoor["answer"]),
                "tokens_generated": frontdoor["tokens"],
            },
            {"decision": "accept" if frontdoor["passed"] else "escalate"},
        ),
        row(
            "post_specialist",
            {
                "request": request,
                "candidate_answer": window(specialist["answer"], 400),
                "answer_chars": len(specialist["answer"]),
                "specialist": executing_specialist,
            },
            {"decision": "finalize" if specialist["passed"] else "reinvestigate"},
            ":" + executing_specialist,
        ),
    ]


def synthetic_results(items):
    return [
        {
            role: {
                "answer": "4",
                "passed": True,
                "tokens": 1,
                "thinking_tokens": 0,
                "tool_calls": [],
                "latency_ms": 0,
                "verifier_accepted": role == "worker_fast",
                "verifier_reason": "synthetic",
                "finish_reason": "stop",
            }
            for role in ROLES
        }
        for _ in items
    ]


def jsonlines(records):
    return "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records
    ).encode()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def counts(data):
    edges, qids, labels = Counter(), set(), {}
    for line in data.splitlines():
        if line.strip():
            row = json.loads(line)
            edge = row["edge"]
            edges[edge] += 1
            qids.add(row["metadata"]["question_id"])
            for name, value in row["labels"].items():
                labels.setdefault(f"{edge}.{name}", Counter())[value] += 1
    return {"rows": sum(edges.values()), "qids": len(qids), "edges": edges, "labels": labels}


def emit(out, base, summary_bytes, appended, raw, stats, proof):
    filenames = {split: name.format(version=6) for split, name in FILES.items()}
    train = base["train"]
    separator = b"\n" if appended and train and not train.endswith(b"\n") else b""
    data = {**base, "train": train + separator + jsonlines(appended)}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".capture-") as directory:
        stage = Path(directory)
        for split, filename in filenames.items():
            (stage / filename).write_bytes(data[split])
        (stage / "raw_3tier_capture.jsonl").write_bytes(jsonlines(raw))
        proof.update(
            {
                "v5_val_byte_identical": (stage / filenames["val"]).read_bytes() == base["val"],
                "v5_hardneg_val_byte_identical": (
                    (stage / filenames["hardneg_val"]).read_bytes() == base["hardneg_val"]
                ),
                "v5_train_prefix_byte_identical": (stage / filenames["train"])
                .read_bytes()
                .startswith(train),
                "scope": "appended_v6_candidates",
            }
        )
        hashes = {path.name: digest(path) for path in sorted(stage.iterdir())}
        summary = {
            **json.loads(summary_bytes),
            "prefix": "dm_counterfactual_v6_dropin",
            "files": filenames,
            "counts": {split: counts(content) for split, content in data.items()},
            "sha256": hashes,
            "sources_sha256": {
                **{
                    name.format(version=5): hashlib.sha256(base[split]).hexdigest()
                    for split, name in FILES.items()
                },
                "summary.json": hashlib.sha256(summary_bytes).hexdigest(),
            },
            "anti_leakage": proof,
            "capture": stats,
        }
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        hashes["summary.json"] = digest(stage / "summary.json")
        (stage / "SHA256SUMS").write_text(
            "".join(f"{sha}  {name}\n" for name, sha in sorted(hashes.items()))
        )
        for name in (*hashes, "SHA256SUMS"):
            os.replace(stage / name, out / name)
    return summary


def eligible_candidate(item):
    method, expected, config = grading(item)
    return bool(
        identities(item)
        and (item.get("request") or item.get("prompt"))
        and item.get("split") in (None, "train", "training")
        and isinstance(item.get("context", ""), str)
        and not item.get("image_path")
        and not item.get("requires_worktree")
        and method in SCORERS - {"reference"}
        and (
            expected is not None
            or (method == "regex" and config.get("pattern"))
            or (
                method == "code_execution"
                and (
                    config.get("test_code")
                    or config.get("tests")
                    or config.get("entry_point_cases")
                )
            )
        )
    )


def main(argv=None):
    config = get_config()
    root = config.paths.llm_root
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--synthetic-dry-run", action="store_true")
    parser.add_argument("--holdout-paths", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument(
        "--candidate-paths",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="JSONL or JSON arrays of independently sourced training items",
    )
    parser.add_argument("--v5-dir", type=Path, default=root / "artifacts/dm_lora_v5_train")
    parser.add_argument("--out-dir", type=Path, default=root / "artifacts/dm_lora_v6_train")
    parser.add_argument(
        "--hard-negatives",
        type=Path,
        default=(root / "tmp/dm_lora_hard_negatives_t1950_worker_fast_20261229.jsonl"),
    )
    parser.add_argument("--worker-fast-url", default="http://127.0.0.1:8102")
    parser.add_argument("--frontdoor-url", default="http://127.0.0.1:8070")
    parser.add_argument("--specialist-url", default="http://127.0.0.1:8083")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args(argv)
    if min(args.workers, args.limit, args.timeout) <= 0 or not math.isfinite(args.timeout):
        parser.error("--workers, --limit and --timeout must be positive")
    eval_paths, train_paths = discover(root, Path(__file__).resolve().parents[2])
    eval_paths = sorted(set(eval_paths) | {path.resolve() for path in args.holdout_paths})
    candidate_paths = sorted(
        (set(train_paths) | {path.resolve() for path in args.candidate_paths}) - set(eval_paths)
    )
    if args.live and not candidate_paths:
        parser.error("No non-eval candidate pool discovered. Supply --candidate-paths.")
    if args.live and not eval_paths:
        parser.error("No EvalTower holdout pool discovered. Supply --holdout-paths.")
    if args.out_dir.resolve() == args.v5_dir.resolve():
        parser.error("Output directory must differ from the v5 input directory")
    summary_bytes = (args.v5_dir / "summary.json").read_bytes()
    base_summary = json.loads(summary_bytes)
    base = {}
    for split, pattern in FILES.items():
        name = pattern.format(version=5)
        base[split] = (args.v5_dir / name).read_bytes()
        if hashlib.sha256(base[split]).hexdigest() != base_summary["sha256"][name]:
            raise ValueError(f"{split} v5 artifact checksum mismatch")
    t4 = base_summary["t4_holdout_qids"]
    if not isinstance(t4, list) or not t4 or not all(isinstance(qid, str) and qid for qid in t4):
        raise ValueError("v5 summary must contain t4_holdout_qids")
    val = [
        json.loads(line)
        for split in ("val", "hardneg_val")
        for line in base[split].splitlines()
        if line.strip()
    ]
    existing_train_ids = set().union(
        *(identities(json.loads(line)) for line in base["train"].splitlines() if line.strip())
    )
    if not val or any(
        not identities(item) or not any(signatures(text) for text in texts(item)) for item in val
    ):
        raise ValueError("v5 validation rows require identities and prompt text")
    exports = list(rows(args.hard_negatives))
    candidates = [row for path in candidate_paths for row in rows(path) if eligible_candidate(row)]
    folded, unresolved = fold_hard_negatives(exports, candidates)
    if args.synthetic_dry_run and not candidates:
        candidates = [
            {"qid": "v6_synthetic_four", "prompt": "Evaluate 2 + 2.", "expected": "4"},
            {"qid": "v6_synthetic_four_alt", "prompt": "Compute 8 / 2.", "expected": "4"},
        ]
    seen = set().union(*(identities(item) for item in exports))
    unique = []
    for item in candidates:
        ids = identities(item)
        if not ids & seen:
            unique.append(item)
            seen.update(ids)
    accepted, proof = filter_candidates(
        folded + unique,
        chain(({"qid": qid} for qid in t4), holdouts(root, eval_paths)),
        val,
    )
    novel = [item for item in accepted if not identities(item) & existing_train_ids]
    folded_accepted = [item for item in novel if item.get("hard_negative")]
    selected = [item for item in novel if eligible_candidate(item)][: args.limit]
    # Historical negatives without an oracle supply just their observed gate label.
    gate_only = [
        item
        for item in folded_accepted
        if not eligible_candidate(item) and item.get("observed_gate_label") == "no"
    ]
    if args.live and not selected:
        parser.error("No scoreable candidates survived the holdout filter.")
    if args.live and any(grading(item)[0] == "code_execution" for item in selected):
        if not shutil.which("bwrap"):
            parser.error("Code grading requires bubblewrap before live capture can start.")
    urls = dict(
        zip(ROLES, (args.worker_fast_url, args.frontdoor_url, args.specialist_url), strict=True)
    )
    results = (
        capture(selected, urls, args.workers, args.timeout)
        if args.live
        else synthetic_results(selected)
    )
    appended = [row for item in gate_only for row in training_rows(item)]
    raw = []
    for item, result in zip(selected, results, strict=True):
        appended.extend(training_rows(item, result))
        raw.append(
            {
                "qid": question_id(item),
                "hard_negative": item.get("hard_negative"),
                "tiers": result,
                "synthetic": args.synthetic_dry_run,
            }
        )
    stats = {
        "mode": "live" if args.live else "synthetic",
        "captured_items": len(raw),
        "appended_rows": len(appended),
        "already_in_v5_train": len(accepted) - len(novel),
        "candidate_paths": list(map(str, candidate_paths)),
        "holdout_paths": list(map(str, eval_paths)),
        "hard_negative_exports": len(exports),
        "hard_negatives_unresolved": unresolved,
        "hard_negatives_admitted": len(gate_only)
        + sum(bool(item.get("hard_negative")) for item in selected),
        "hard_negatives_without_oracle": sum(
            not eligible_candidate(item) and item.get("observed_gate_label") is None
            for item in folded_accepted
        ),
        "passes_by_tier": {
            role: sum(row["tiers"][role]["passed"] for row in raw) for role in ROLES
        },
    }
    emit(args.out_dir, base, summary_bytes, appended, raw, stats, proof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
