#!/usr/bin/env python3
"""Build an offline panel-diversity report from saved responses."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.review.kstar_diversity import (  # noqa: E402
    check_mast_failure_modes,
    compare_panel_diversity,
    compute_kstar,
    condition_on_single_agent_baseline,
)

ROLES = {"frontdoor", "coder_escalation", "architect_critic", "architect_general"}


def embed(text: str, url: str, offline: bool) -> list[float]:
    if offline:
        raw = hashlib.shake_256(text.encode()).digest(128)
        return [
            (int.from_bytes(raw[i : i + 2], "big") - 32768) / 32768 for i in range(0, len(raw), 2)
        ]
    payload = json.dumps({"input": text[:2000]}).encode()
    request = Request(
        url.rstrip("/") + "/embedding", data=payload, headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=30) as response:
        data = json.load(response)
    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else data
    if isinstance(data, dict):
        if "data" in data:
            data = data["data"][0]
        if isinstance(data, dict):
            data = data["embedding"]
    if data and isinstance(data[0], list):
        data = data[0]
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--progress-jsonl", nargs="+", type=Path)
    source.add_argument("--panels-json", type=Path)
    parser.add_argument("--embedder-url", default="http://127.0.0.1:8090")
    parser.add_argument("--offline-hash-embed", action="store_true")
    parser.add_argument("--max-panels", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-per-role", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    if args.panels_json:
        data = json.loads(args.panels_json.read_text())
        records = data.get("panels", data.get("responses", [])) if isinstance(data, dict) else data
    else:
        records = [
            json.loads(line)
            for path in args.progress_jsonl
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    groups = defaultdict(list)
    for record in records:
        dd = record.get("data")
        if record.get("event_type") == "task_completed" and isinstance(dd, dict):
            work = dd.get("work") if isinstance(dd.get("work"), dict) else {}
            tr = dd.get("task_record_v1") if isinstance(dd.get("task_record_v1"), dict) else {}
            prompt = work.get("prompt") or ""
            outcome = record.get("outcome")
            key = (
                record.get("question_id")
                or dd.get("question_id")
                or tr.get("prompt_ref")
                or (
                    hashlib.sha256(prompt.strip().encode()).hexdigest()[:16]
                    if prompt.strip()
                    else record.get("task_id")
                )
            )
            if key is not None:
                groups[str(key)].append(
                    {
                        "role": dd.get("final_answer_role") or dd.get("producer_role"),
                        "answer": work.get("answer"),
                        "correct": True
                        if outcome == "success"
                        else False
                        if outcome in ("failure", "failed", "error")
                        else None,
                    }
                )
            continue
        if "responses" in record and isinstance(record["responses"], list):
            for response in record["responses"]:
                groups[str(record.get("question_id") or record.get("task_id"))].append(
                    {**record, **response}
                )
        else:
            key = record.get("question_id") or record.get("task_id")
            if key is not None:
                groups[str(key)].append(record)
    results = []
    for key, rows in sorted(groups.items()):
        if args.max_panels and len(results) >= args.max_panels:
            break
        by_role = defaultdict(list)
        for row in rows:
            role = row.get("role") or row.get("producer_role") or row.get("final_answer_role")
            value = (
                row.get("response")
                or row.get("answer")
                or row.get("final_answer")
                or row.get("content")
            )
            if role in ROLES and isinstance(value, str) and value.strip():
                if not args.max_per_role or len(by_role[role]) < args.max_per_role:
                    by_role[role].append((row, value))
        qwen_rows = by_role["frontdoor"] + by_role["coder_escalation"] + by_role["architect_critic"]
        ds_rows = by_role["architect_general"]
        cross_rows = qwen_rows + ds_rows
        if not qwen_rows or not ds_rows:
            continue
        vectors = [
            embed(value, args.embedder_url, args.offline_hash_embed) for _, value in cross_rows
        ]
        q_vecs = vectors[: len(qwen_rows)]
        d_vecs = vectors[len(qwen_rows) :]
        qwen = compute_kstar(q_vecs)
        cross = compute_kstar(vectors)
        matched_delta = None
        if len(q_vecs) >= 3 and len(d_vecs) >= 1:
            k_m = min(len(q_vecs), 3)
            q_m = compute_kstar(q_vecs[:k_m])
            c_m = compute_kstar(q_vecs[: k_m - 1] + d_vecs[:1])
            matched_delta = c_m.kstar - q_m.kstar
        result = {
            "question_id": key,
            "qwen_only": asdict(qwen),
            "cross_family": asdict(cross),
            "delta_kstar": cross.kstar - qwen.kstar,
            "delta_kstar_size_matched": matched_delta,
            "mast": [
                check_mast_failure_modes(row.get("turns", []), final_answer=value)
                for row, value in cross_rows
            ],
        }
        metadata = rows[0]
        metrics = ("qwen_only_error_catch", "cross_family_error_catch", "single_agent_baseline")
        if all(metadata.get(name) is not None for name in metrics):
            result.update(
                compare_panel_diversity(
                    vectors[: len(qwen_rows)], vectors, **{name: metadata[name] for name in metrics}
                )
            )
        else:
            result.update(delta_error_catch_pp=None, baseline_conditioning=None)
        outs = [r.get("correct") for r in rows]
        if any(o is not None for o in outs):
            def _any(rs):
                v = [r.get("correct") for r, _ in rs if r.get("correct") is not None]
                return bool(any(v)) if v else None

            fd = [r.get("correct") for r, _ in by_role["frontdoor"] if r.get("correct") is not None]
            result["_outcomes"] = {
                "qwen": _any(qwen_rows),
                "cross": _any(cross_rows),
                "frontdoor": bool(any(fd)) if fd else None,
            }
        results.append(result)
    n = len(results)

    def _mean(vals):
        return sum(vals) / len(vals) if vals else None

    def _rate(name):
        v = [r["_outcomes"][name] for r in results if r.get("_outcomes", {}).get(name) is not None]
        return _mean([float(x) for x in v])

    mast_rates = {}
    for fm in ("FM-1.3", "FM-1.5", "FM-3.2", "FM-3.3"):
        flags = [
            bool(m.get("flags", {}).get(fm)) for r in results for m in r["mast"]
        ]
        mast_rates[fm] = _mean([float(f) for f in flags])
    qpass, cpass, base = _rate("qwen"), _rate("cross"), _rate("frontdoor")
    conditioning = (
        condition_on_single_agent_baseline(cpass, base)
        if cpass is not None and base is not None
        else None
    )
    summary = {
        "n_panels": n,
        "mean_qwen_kstar": _mean([r["qwen_only"]["kstar"] for r in results]),
        "mean_cross_family_kstar": _mean([r["cross_family"]["kstar"] for r in results]),
        "mean_delta_kstar": _mean([r["delta_kstar"] for r in results]),
        "n_size_matched_panels": sum(r.get("delta_kstar_size_matched") is not None for r in results),
        "mean_delta_kstar_size_matched": _mean(
            [
                r["delta_kstar_size_matched"]
                for r in results
                if r.get("delta_kstar_size_matched") is not None
            ]
        ),
        "mast_flag_rates": mast_rates,
        "qwen_only_pass_rate": qpass,
        "cross_family_pass_rate": cpass,
        "single_agent_baseline": base,
        "baseline_conditioning": conditioning,
    }
    for r in results:
        r.pop("_outcomes", None)
    report = {
        "summary": summary,
        "embedding_method": "offline_hash" if args.offline_hash_embed else "single_embedder",
        "panels": results,
    }
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Panel diversity report",
        "",
        f"Embedding method: {report['embedding_method']}",
        "",
        f"Comparable panels: {len(results)}",
        "",
        "| Question | Qwen K* | Cross-family K* | Δ K* |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {r['question_id']} | {r['qwen_only']['kstar']:.4f} | {r['cross_family']['kstar']:.4f} | {r['delta_kstar']:.4f} |"
        for r in results
    )
    lines.extend(
        [
            "",
            "MAST flags are heuristic signals; details and available outcome conditioning are in the JSON report.",
        ]
    )
    args.out_md.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
