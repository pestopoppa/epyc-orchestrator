#!/usr/bin/env python3
"""M-12k: frontdoor memory-on vs memory-off paired answer-quality A/B runner.

Paired /chat requests (ChatRequest.episodic_lookups=True vs False). UNSERVED/INFRA
pairs (non-200 HTTP or in-band [ERROR) are voided in BOTH arms, never scored wrong.
Episodic store custody is checked before/after and fails closed on any mutation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

REQUIRED_ROLES = ("frontdoor", "architect_general", "architect_critic", "coder_escalation")
UNSERVED_STATUS = frozenset({429, 500, 502, 503, 504})
FUTILITY_VOID_FRACTION = 0.10
FUTILITY_REASON = "FUTILITY_UNSERVED_ROUTING"
ROUTING_FUTILITY = "FUTILITY_NO_ROUTING_DIVERGENCE"
DEFAULT_LOOKS = (100, 200, 300)
ROUTING_FIELDS = ("routed_to", "routing_strategy", "mode", "tokens_generated")
MC_LETTER = re.compile(r"[A-J]", re.IGNORECASE | re.ASCII)
MC_EXPLICIT = re.compile(
    r"\\boxed\s*\{\s*([A-J])\s*\}|"
    r"\b(?:answer(?:\s+is\b\s*[:=]?\s*|\s*[:=]\s*|\s+)(?:option\s+)?|option\s+)"
    r"\*{0,2}(?:\(([A-J])\)|([A-J])(?=\s*[.):,;!*]|\s*$))",
    re.IGNORECASE | re.ASCII,
)
MC_LEADING = re.compile(r"^(?:\(([A-J])\)|([A-J])[.):])(?:\s|$)", re.IGNORECASE | re.ASCII)
DEFAULT_DB = "/mnt/raid0/llm/epyc-orchestrator/orchestration/repl_memory/sessions/episodic.db"

Sender = Callable[[dict[str, Any]], dict[str, Any]]


def r6(x: float | None) -> float | None:
    return None if x is None else round(float(x), 6)


def rounded_json(data: Any) -> Any:
    if isinstance(data, float):
        return r6(data)
    if isinstance(data, dict):
        return {key: rounded_json(value) for key, value in data.items()}
    if isinstance(data, list):
        return [rounded_json(value) for value in data]
    return data


def extract_mc_letter(text: str) -> str | None:
    text = text.strip().strip("*").strip()
    if MC_LETTER.fullmatch(text):
        return text.upper()
    explicit = {letter.upper() for match in MC_EXPLICIT.findall(text) for letter in match if letter}
    if explicit:
        return next(iter(explicit)) if len(explicit) == 1 else None
    match = MC_LEADING.match(text)
    return (match[1] or match[2]).upper() if match else None


def is_correct(item: dict[str, Any], text: str) -> bool:
    answer = str(item["answer"]).strip()
    if item.get("scoring_method") == "multiple_choice" or MC_LETTER.fullmatch(answer):
        return extract_mc_letter(text) == answer.upper()
    return answer.lower() in text.lower()


def load_prompts(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    return [
        {**item, "answer": item["expected"], "suite": suite}
        for suite, items in data["suites"].items()
        for item in items
    ]


def is_unserved(status: int, text: str) -> bool:
    """INFRA/UNSERVED: non-200 error statuses OR HTTP 200 with in-band [ERROR marker."""
    if status in UNSERVED_STATUS or status != 200:
        return True
    return "[ERROR" in (text or "")


def abba_order(n: int) -> list[tuple[str, str]]:
    """Deterministic per-pair arm order: ABBA alternating (on,off),(off,on),(off,on),(on,off)..."""
    out: list[tuple[str, str]] = []
    for i in range(n):
        on_first = (i % 4) in (0, 3)
        out.append(("on", "off") if on_first else ("off", "on"))
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts b (on-only right), c (off-only right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def preflight(roles_status: dict[str, bool], required: Sequence[str] = REQUIRED_ROLES) -> list[str]:
    """Return missing/unhealthy required roles."""
    return [r for r in required if not roles_status.get(r)]


def parse_health_roles(data: dict[str, Any]) -> dict[str, bool]:
    """Parse /health payload (including slash-grouped backend_probes keys) into role->healthy."""
    out: dict[str, bool] = {}
    probes = data.get("backend_probes")
    if isinstance(probes, dict) and probes:
        for k, v in probes.items():
            ok = bool(v.get("ok", v.get("healthy", False)) if isinstance(v, dict) else v)
            for role in str(k).split("/"):
                role = role.strip()
                if role:
                    out[role] = ok
    roles = data.get("backend_roles") or data.get("roles") or data.get("backends") or {}
    if isinstance(roles, dict):
        for k, v in roles.items():
            if isinstance(v, dict):
                ok = bool(v.get("ok", v.get("healthy", v.get("state") == "closed")))
            else:
                ok = bool(v)
            for role in str(k).split("/"):
                role = role.strip()
                if role and role not in out:
                    out[role] = ok
    return out


def fetch_roles(base_url: str, timeout: float = 10.0) -> dict[str, bool]:  # pragma: no cover
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read())
    return parse_health_roles(data)


def episodic_snapshot(db_path: str) -> dict[str, Any]:
    """Read-only custody snapshot: row count, WAL mtime/size, main-file sha256."""
    p = Path(db_path)
    if not p.exists():
        return {"exists": False}
    wal = Path(db_path + "-wal")
    rows = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        except sqlite3.Error:
            rows = con.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        rows = None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    wal_stat = wal.stat() if wal.exists() else None
    return {
        "exists": True,
        "rows": rows,
        "sha256": h.hexdigest(),
        "wal_mtime": wal_stat.st_mtime if wal_stat else None,
        "wal_mtime_ns": wal_stat.st_mtime_ns if wal_stat else None,
        "wal_size": wal_stat.st_size if wal_stat else None,
    }


def custody_ok(before: dict[str, Any], after: dict[str, Any]) -> bool:
    return before == after


def run_ab(
    prompts: Sequence[dict[str, Any]],
    sender: Sender,
    base_url: str = "http://localhost:8000",
    seed: int = 0,
    *,
    concurrency: int = 1,
    completed: Sequence[dict[str, Any]] = (),
    futility_looks: Sequence[int] = DEFAULT_LOOKS,
    stop_on_futility: bool = False,
    save: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """prompts: [{id, prompt, answer}]. sender(payload)->{status,text,latency_s,cost}."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    order = abba_order(len(prompts))
    pairs = list(completed)
    checks = []
    n_scored = 0

    def check_look(pair: dict[str, Any], prefix_length: int) -> bool:
        nonlocal n_scored
        if pair["voided"]:
            return False
        n_scored += 1
        if n_scored not in futility_looks:
            return False
        summary = summarize(pairs[:prefix_length], seed)
        keys = ("routing_divergences", "discordant_on_only", "discordant_off_only")
        counts = {key: summary[key] for key in keys}
        futile = not any(counts.values())
        checks.append({"look": n_scored, **counts, "verdict": ROUTING_FUTILITY if futile else "OK"})
        return futile and stop_on_futility

    def run_pair(item: dict[str, Any], arms: tuple[str, str]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for arm in arms:
            payload = {
                "prompt": item["prompt"],
                "episodic_lookups": arm == "on",
                "real_mode": True,
                "seed": seed,
                "_url": base_url,
            }
            t0 = time.monotonic()
            r = sender(payload)
            r.setdefault("latency_s", time.monotonic() - t0)
            res[arm] = r
        unserved = any(
            is_unserved(int(res[a].get("status", 0)), res[a].get("text", "")) for a in res
        )
        pair = {"id": item["id"], "order": list(arms), "voided": unserved}
        if "suite" in item:
            pair["suite"] = item["suite"]
        for arm in ("on", "off"):
            pair[arm] = {
                "correct": None if unserved else is_correct(item, str(res[arm].get("text", ""))),
                "latency_s": r6(res[arm].get("latency_s", 0.0)),
                "cost": r6(res[arm].get("cost", 0.0)),
                **{field: res[arm].get(field) for field in ROUTING_FIELDS},
            }
        return pair

    stopped = any(check_look(pair, index) for index, pair in enumerate(pairs, start=1))
    executor_context = (
        ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else nullcontext()
    )
    with executor_context as executor:
        while not stopped and len(pairs) < len(prompts):
            start = len(pairs)
            size = concurrency
            if stop_on_futility:
                # Each pair can contribute at most one scored result. Voids may delay the look.
                next_look = min(
                    (look for look in futility_looks if look > n_scored),
                    default=n_scored + size,
                )
                size = min(size, next_look - n_scored)
            if executor is None:
                pairs.append(run_pair(prompts[start], order[start]))
            else:
                end = start + size
                batch = list(executor.map(run_pair, prompts[start:end], order[start:end]))
                pairs.extend(batch)
            if save is not None:
                save(pairs)
            stopped = any(check_look(pairs[index], index + 1) for index in range(start, len(pairs)))
    summary = summarize(pairs, seed)
    summary["futility_checks"] = checks
    if stopped and summary["verdict"] == "OK":
        summary["verdict"] = ROUTING_FUTILITY
    return summary


def summarize(pairs: list[dict[str, Any]], seed: int = 0) -> dict[str, Any]:
    scored = [p for p in pairs if not p["voided"]]
    voided = len(pairs) - len(scored)
    frac = voided / len(pairs) if pairs else 0.0
    b = sum(1 for p in scored if p["on"]["correct"] and not p["off"]["correct"])
    c = sum(1 for p in scored if p["off"]["correct"] and not p["on"]["correct"])
    arms: dict[str, Any] = {}
    for arm in ("on", "off"):
        n = len(scored)
        arms[arm] = {
            "accuracy": r6(sum(1 for p in scored if p[arm]["correct"]) / n) if n else None,
            "mean_latency_s": r6(sum(p[arm]["latency_s"] for p in scored) / n) if n else None,
            "total_cost": r6(sum(p[arm]["cost"] for p in scored)),
        }
    futile = frac > FUTILITY_VOID_FRACTION
    return {
        "n_pairs": len(pairs),
        "n_scored": len(scored),
        "n_voided": voided,
        "void_fraction": r6(frac),
        "verdict": FUTILITY_REASON if futile else "OK",
        "discordant_on_only": b,
        "discordant_off_only": c,
        "routing_divergences": sum(
            p["on"].get("routed_to") != p["off"].get("routed_to") for p in scored
        ),
        "role_counts": {
            arm: dict(Counter(p[arm]["routed_to"] for p in scored if p[arm].get("routed_to")))
            for arm in ("on", "off")
        },
        "mcnemar_p": None if futile else r6(mcnemar_exact(b, c)),
        "arms": arms,
        "seed": seed,
        "pairs": pairs,
    }


def dry_run_fixture(concurrency: int = 1) -> dict[str, Any]:
    items = [{"id": f"q{i}", "prompt": f"p{i}", "answer": "yes"} for i in range(8)]

    def sender(p: dict[str, Any]) -> dict[str, Any]:
        good = True
        return {"status": 200, "text": "yes" if good else "no", "latency_s": 0.1, "cost": 0.0}

    return {"mode": "dry-run", **run_ab(items, sender, concurrency=concurrency)}


def write_checkpoint(path: Path, data: dict[str, Any]) -> None:
    """Replace the checkpoint atomically after a complete batch."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(rounded_json(data), f)
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--episodic-db", default=DEFAULT_DB)
    ap.add_argument("--prompts", help="JSON prompt list or nested UFH-13 suite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--checkpoint", type=Path, help="Save completed pairs after each batch")
    ap.add_argument("--concurrency", type=int, default=1, help="Maximum concurrent pairs")
    ap.add_argument("--resume", action="store_true", help="Continue from --checkpoint")
    ap.add_argument("--max-items", type=int, help="Cap total pairs, including resumed pairs")
    ap.add_argument(
        "--futility-looks",
        type=int,
        nargs="+",
        default=DEFAULT_LOOKS,
        help="Scored pair counts for interim routing futility checks",
    )
    ap.add_argument("--stop-on-futility", action="store_true")
    a = ap.parse_args(argv)
    if a.concurrency < 1:
        ap.error("--concurrency must be positive")
    if any(look < 1 for look in a.futility_looks):
        ap.error("--futility-looks must be positive")
    if a.resume and not a.checkpoint:
        ap.error("--resume requires --checkpoint")
    if a.max_items is not None and a.max_items < 1:
        ap.error("--max-items must be positive")
    if a.dry_run and (a.checkpoint or a.max_items is not None):
        ap.error("checkpointing and --max-items require a live run")
    if not a.dry_run and not a.prompts:
        ap.error("--prompts is required for a live run")
    if a.checkpoint and any(
        name and Path(name).resolve() == a.checkpoint.resolve()
        for name in (a.prompts, a.out, a.episodic_db)
    ):
        ap.error("--checkpoint must use a separate file")
    if a.checkpoint and a.checkpoint.exists() and not a.resume:
        ap.error("checkpoint already exists, use --resume")
    if a.dry_run:
        receipt = dry_run_fixture(concurrency=a.concurrency)
        rc = 0
    else:
        import urllib.error
        import urllib.request

        missing = preflight(fetch_roles(a.base_url))
        if missing:
            print(json.dumps({"verdict": "PREFLIGHT_FAIL", "missing_roles": missing}))
            return 3
        before = episodic_snapshot(a.episodic_db)
        prompts = load_prompts(Path(a.prompts))
        metadata = {
            "version": 1,
            "prompts_sha256": hashlib.sha256(
                json.dumps(prompts, sort_keys=True).encode()
            ).hexdigest(),
            "seed": a.seed,
            "base_url": a.base_url,
            "episodic_db": str(Path(a.episodic_db).resolve()),
            "custody": before,
        }
        prompts = prompts[: a.max_items]
        completed = []
        if a.resume:
            try:
                checkpoint = json.loads(a.checkpoint.read_text())
                completed = checkpoint["pairs"]
                if checkpoint["metadata"] != rounded_json(metadata):
                    ap.error("checkpoint does not match the inputs or episodic custody snapshot")
                if len(completed) > len(prompts) or any(
                    pair["id"] != item["id"] or pair["order"] != list(arms)
                    for pair, item, arms in zip(completed, prompts, abba_order(len(prompts)))
                ):
                    ap.error("checkpoint pairs do not match the requested run")
            except (OSError, ValueError, TypeError, KeyError) as e:
                ap.error(f"invalid checkpoint: {e}")

        def save(pairs: list[dict[str, Any]]) -> None:
            write_checkpoint(a.checkpoint, {"metadata": metadata, "pairs": pairs})

        if a.checkpoint and not a.resume:
            save(completed)

        def sender(p: dict[str, Any]) -> dict[str, Any]:
            body = json.dumps({k: v for k, v in p.items() if not k.startswith("_")}).encode()
            req = urllib.request.Request(
                f"{a.base_url}/chat",
                body,
                {"Content-Type": "application/json", "X-Suppress-Memory-Write": "1"},
            )
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310
                    d = json.loads(r.read())
                    return {
                        "status": r.status,
                        "text": d.get("answer", ""),
                        "latency_s": time.monotonic() - t0,
                        "cost": d.get("cost", 0.0),
                        **{field: d.get(field) for field in ROUTING_FIELDS},
                    }
            except urllib.error.HTTPError as e:
                return {"status": e.code, "text": "", "latency_s": time.monotonic() - t0}
            except OSError:
                return {"status": 504, "text": "", "latency_s": time.monotonic() - t0}

        receipt = run_ab(
            prompts,
            sender,
            a.base_url,
            a.seed,
            concurrency=a.concurrency,
            completed=completed,
            futility_looks=a.futility_looks,
            stop_on_futility=a.stop_on_futility,
            save=save if a.checkpoint else None,
        )
        after = episodic_snapshot(a.episodic_db)
        receipt["custody"] = {"ok": custody_ok(before, after), "before": before, "after": after}
        rc = 0
        if not receipt["custody"]["ok"]:
            receipt["verdict"] = "CUSTODY_VIOLATION"
            rc = 4
        elif receipt["verdict"] == FUTILITY_REASON:
            rc = 3
    text = json.dumps(rounded_json(receipt), indent=2, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    return rc


if __name__ == "__main__":
    sys.exit(main())
