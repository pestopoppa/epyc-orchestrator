"""Score paired RI-20 graph runs without recording prompts or model responses.

Capture each arm's JSONL from stdout. Before each real run, launch :8000 with
ORCHESTRATOR_GRAPH_ROUTING_INTELLIGENCE=0 (off) or =1 (on); --arm labels the
capture and cannot read or change the serving process environment. Keep the
remaining server configuration fixed and alternate which arm runs first across
blocks. The stub's synthetic scores exercise the comparison, not inference.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Case:
    id: str
    task: str
    expected: dict


COHORT = (
    Case(
        "coding",
        "Trace this Python routine on [3, 1, 3, 2, 1]. Return the resulting list "
        'under "result".\n'
        "def f(xs):\n"
        "    seen = set()\n"
        "    out = []\n"
        "    for x in reversed(xs):\n"
        "        if x not in seen:\n"
        "            out.append(x * 2)\n"
        "            seen.add(x)\n"
        "    return out[::-1]",
        {"result": [6, 4, 2]},
    ),
    Case(
        "architecture",
        "Two workers process the same payment event. They share a database and must "
        "atomically commit both a deduplication marker and the ledger increment. "
        "Pick the only valid design: A = process-local mutex; B = unique event key "
        "and ledger update in a single transaction, updating only after a successful "
        "insert; C = query marker then update without a uniqueness constraint; "
        'D = mark processed in a separate transaction before updating. Return "design".',
        {"design": "B"},
    ),
    Case(
        "math",
        "A box has five red and four blue balls. Draw three uniformly without "
        "replacement. Compute the probability of exactly two red balls as a reduced "
        'fraction with integer keys "numerator" and "denominator".',
        {"numerator": 10, "denominator": 21},
    ),
    Case(
        "search_delegation",
        "Search this synthetic runbook index using only the supplied records. "
        "Find the active entry for failed snapshot verification in the west region "
        "and name its delegated team. Records (id, region, signal, state, team): "
        "(K4, west, snapshot verify, retired, grove); "
        "(J2, east, snapshot verify, active, elm); "
        "(P7, west, snapshot verify, active, ash); "
        '(M3, west, snapshot create, active, pine). Return "id" and "team".',
        {"id": "P7", "team": "ash"},
    ),
    Case(
        "multi_step",
        "A batch starts with 48 items. Reject one quarter, reserve one third of "
        "the remainder, then pack the unreserved items into boxes of five. "
        'Return integer keys "reserved", "full_boxes", and "leftover".',
        {"reserved": 12, "full_boxes": 4, "leftover": 4},
    ),
    Case(
        "dependency_plan",
        "Tasks A and B have no prerequisites. C needs A and B, D needs B, and "
        "E needs C and D. With unlimited workers and unit-duration tasks, return "
        'the earliest possible rounds under "rounds" as a list of lists, '
        "with task names alphabetically sorted within each round.",
        {"rounds": [["A", "B"], ["C", "D"], ["E"]]},
    ),
)
CASE_IDS = frozenset(case.id for case in COHORT)
MAX_BLOCK = 9999
TIMEOUT_S = 300
MAX_LATENCY_MS = 1_000_000
API_URL = "http://127.0.0.1:8000"


def compact(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def score(case: Case, answer: str) -> bool:
    # Accept an optional Markdown JSON fence, but require the whole answer to parse.
    answer = answer.strip()
    lines = answer.splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        answer = "\n".join(lines[1:-1])
    try:
        return compact(json.loads(answer)) == compact(case.expected)
    except (ValueError, RecursionError):
        return False


def request_payload(case: Case) -> dict:
    return {
        "prompt": f"{case.task}\nReturn only the JSON object with the requested keys.",
        "force_mode": "repl",
        "real_mode": True,
        "mock_mode": False,
        "eval_question_id": f"ri20-{case.id}",
        "eval_anti_memorization": True,
        "x_request_source": "probe",
        "timeout_s": TIMEOUT_S,
    }


def chat_endpoint(api_url: str) -> str:
    url = urlsplit(api_url)
    if (
        url.scheme != "http"
        or url.netloc not in {"127.0.0.1:8000", "localhost:8000", "[::1]:8000"}
        or url.path not in ("", "/", "/chat")
        or url.query
        or url.fragment
    ):
        raise ValueError("use a loopback HTTP :8000 base URL or /chat URL")
    return f"http://{url.netloc}/chat"


def live_request(client, endpoint: str, case: Case) -> tuple[str, str, int]:
    import httpx

    start = perf_counter()
    status, answer = "error", ""
    try:
        response = client.post(endpoint, json=request_payload(case))
        response.raise_for_status()
        result = response.json()
        if (
            isinstance(result, dict)
            and result.get("mode") == "repl"
            and result.get("real_mode") is True
            and result.get("mock_mode") is False
            and type(result.get("turns")) is int
            and result["turns"] > 0
            and result.get("error_code") is None
            and isinstance(result.get("answer"), str)
        ):
            status, answer = "ok", result["answer"]
    except (httpx.HTTPError, ValueError, RecursionError):
        pass
    return status, answer, min(MAX_LATENCY_MS, round((perf_counter() - start) * 1000))


def stub_request(case: Case, arm: str) -> tuple[str, str, int]:
    answer = {} if arm == "off" and case.id == "search_delegation" else case.expected
    return "ok", compact(answer), 0


def capture(arm, block, mode, request):
    offset = block % len(COHORT)
    for case in COHORT[offset:] + COHORT[:offset]:
        status, answer, latency_ms = request(case)
        yield {
            "arm": arm,
            "block": block,
            "case": case.id,
            "mode": mode,
            "status": status,
            "passed": status == "ok" and score(case, answer),
            "latency_ms": latency_ms,
        }


def read_arm(path: Path, arm: str) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                raise ValueError("invalid capture JSONL") from None
            if (
                not isinstance(row, dict)
                or row.get("arm") != arm
                or type(row.get("block")) is not int
                or not 0 <= row["block"] <= MAX_BLOCK
                or not isinstance(row.get("case"), str)
                or row["case"] not in CASE_IDS
                or row.get("mode") not in ("stub", "real")
                or row.get("status") not in ("ok", "error")
                or type(row.get("passed")) is not bool
                or (row["status"] == "error" and row["passed"])
                or type(row.get("latency_ms")) is not int
                or not 0 <= row["latency_ms"] <= MAX_LATENCY_MS
            ):
                raise ValueError("invalid capture row")
            key = row["block"], row["case"]
            if key in rows:
                raise ValueError("duplicate block and case in capture")
            rows[key] = row
    if not rows or len(rows) != len({block for block, _ in rows}) * len(COHORT):
        raise ValueError("each arm must contain a complete cohort for every block")
    return rows


def compare(off_path: Path, on_path: Path) -> dict:
    off, on = read_arm(off_path, "off"), read_arm(on_path, "on")
    if off.keys() != on.keys():
        raise ValueError("arms must cover identical blocks and cases")
    modes = {row["mode"] for rows in (off, on) for row in rows.values()}
    if len(modes) != 1:
        raise ValueError("capture modes must match across all rows")
    wins = losses = errors = 0
    latency_deltas = []
    for key, baseline in off.items():
        treatment = on[key]
        if baseline["status"] == treatment["status"] == "ok":
            wins += treatment["passed"] and not baseline["passed"]
            losses += baseline["passed"] and not treatment["passed"]
            latency_deltas.append(treatment["latency_ms"] - baseline["latency_ms"])
        else:
            errors += 1
    verdict = "KEEP_OFF"
    if not errors and wins != losses:
        verdict = "WIRE_GRAPH_PATH" if wins > losses else "REMOVE_FROM_STREAMING"
    return {
        "mode": modes.pop(),
        "blocks": len(off) // len(COHORT),
        "pairs": len(off),
        "on_only_correct": wins,
        "off_only_correct": losses,
        "error_pairs": errors,
        "median_paired_latency_delta_ms": median(latency_deltas) if latency_deltas else None,
        "verdict": verdict,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stub", action="store_true")
    mode.add_argument("--real", action="store_true")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("OFF_JSONL", "ON_JSONL"))
    parser.add_argument("--host-quiet-confirmed", action="store_true")
    parser.add_argument("--arm", choices=("off", "on"))
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--api-url", default=API_URL)
    args = parser.parse_args(argv)
    if args.compare:
        try:
            print(compact(compare(*args.compare)))
        except OSError:
            parser.error("could not read capture files")
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    if not 0 <= args.block <= MAX_BLOCK:
        parser.error(f"--block must be between 0 and {MAX_BLOCK}")
    if args.real:
        if not args.host_quiet_confirmed or args.arm is None:
            parser.error("--real requires --host-quiet-confirmed and an explicit --arm")
        try:
            endpoint = chat_endpoint(args.api_url)
        except ValueError:
            parser.error("--api-url must be a loopback HTTP :8000 base URL or /chat URL")
        import httpx

        with httpx.Client(timeout=TIMEOUT_S + 15, trust_env=False) as client:
            for row in capture(
                args.arm, args.block, "real", lambda case: live_request(client, endpoint, case)
            ):
                print(compact(row), flush=True)
    else:
        arm = args.arm or "off"
        for row in capture(arm, args.block, "stub", lambda case: stub_request(case, arm)):
            print(compact(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
