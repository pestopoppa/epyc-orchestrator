"""Live lineup: derive orchestration/derived/live_lineup.json from /props + /proc."""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import re
import statistics
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "epyc.live_lineup.v1"
DEFAULT_LINEUP_RELPATH = Path("orchestration/derived/live_lineup.json")
_DEFAULT_PORTS = {8070, 8074, 8083, 8090, 8197, 8198}
_EXCLUDED_ROLES = {
    "orchestrator", "whisper", "tts", "sd_server", "document_formalizer",
    "ocr_pdf_lighton", "worker_vision", "vision_escalation", "eval_batch_frontdoor",
}
_PRIMARY = ("frontdoor", "coder_escalation", "architect_general", "embedder")
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$", re.I)
_GENERIC_RE = re.compile(r"(?:model|weights|gguf)(?:[-_].*)?", re.I)
_UNINFORMATIVE_DIRS = {"", ".", "/", "models", "gguf"}
_QUANT_RE = re.compile(
    r"EXL3-[0-9.]+bpw|AD-MXFP4|MXFP4(?:_MOE)?|UD-[A-Z0-9_]+|I?Q[0-8]_[A-Z0-9_]+"
    r"|BF16|FP?16|FP?8(?:_E\dM\d)?",
    re.I,
)


def canonical_model_id(model_path: str) -> str:
    p = Path(model_path or "")
    name = p.name
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    stem = _SHARD_RE.sub("", name)
    parent = p.parent.name
    if (not stem or _GENERIC_RE.fullmatch(stem)) and parent.lower() not in _UNINFORMATIVE_DIRS:
        return parent
    return stem


def extract_quant(model_path: str, model_id: str = "", cmdline: str = "") -> str | None:
    for text in (model_id, model_path):
        if text:
            m = _QUANT_RE.search(text)
            if m:
                return m.group(0)
    return None


def _log_from_fd(pid: int) -> str | None:
    for fd in (1, 2):
        try:
            t = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        if t.startswith("/") and not t.startswith("/dev/") and not t.endswith(" (deleted)"):
            return t
    return None


def discover_live_llama_processes() -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    try:
        entries = [e for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return out
    for e in entries:
        pid = int(e)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                argv = [a.decode("utf-8", "replace") for a in fh.read().split(b"\0") if a]
        except OSError:
            continue
        if not argv or os.path.basename(argv[0]) != "llama-server":
            continue
        info: dict[str, Any] = {"pid": pid, "binary": argv[0], "cmdline": " ".join(argv)}
        i = 1
        while i < len(argv) - 1:
            a, v = argv[i], argv[i + 1]
            if a == "--port":
                try:
                    info["port"] = int(v)
                except ValueError:
                    pass
            elif a in ("-m", "--model"):
                info["model_path"] = v
            elif a in ("-md", "--model-draft"):
                info["draft_model_path"] = v
            elif a == "--lora":
                info["lora"] = v
            else:
                i += 1
                continue
            i += 2
        if "port" not in info:
            continue
        info["log_path"] = _log_from_fd(pid)
        out[info["port"]] = info
    return out


def probe_port_props(port: int, timeout_s: float = 0.75) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _parse_ts(s: Any) -> float | None:
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except (ValueError, TypeError):
        return None


def rolling_median_tps_by_role(
    progress_dir: Path, *, max_age_s: float = 86400.0, max_lines: int = 8000,
    min_tokens: int = 16, min_samples: int = 3, now_ts: float | None = None,
) -> dict[str, dict[str, Any]]:
    now = time.time() if now_ts is None else now_ts
    try:
        files = sorted(Path(progress_dir).glob("*.jsonl"), key=lambda p: p.stat().st_mtime)[-2:]
    except OSError:
        return {}
    lines: collections.deque[str] = collections.deque(maxlen=max_lines)
    for f in files:
        try:
            with open(f, errors="replace") as fh:
                lines.extend(fh)
        except OSError:
            continue
    vals: dict[str, list[float]] = {}
    latest: dict[str, tuple[float, str]] = {}
    for ln in lines:
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(ev, dict) or ev.get("event_type") != "task_completed":
            continue
        ts = _parse_ts(ev.get("timestamp"))
        if ts is None or (max_age_s > 0 and now - ts > max_age_s):
            continue
        data = ev.get("data") or {}
        try:
            toks = float(data.get("tokens_generated") or 0)
            gen = float(data.get("generation_ms") or 0)
        except (TypeError, ValueError):
            continue
        role = data.get("producer_role") or data.get("final_answer_role")
        if not role or toks < min_tokens or gen <= 0:
            continue
        tps = toks / (gen / 1000.0)
        if not math.isfinite(tps) or tps <= 0 or tps > 2000:
            continue
        vals.setdefault(role, []).append(tps)
        if role not in latest or ts > latest[role][0]:
            latest[role] = (ts, str(ev.get("timestamp")))
    return {
        r: {"median_tps": round(statistics.median(v), 2), "samples": len(v), "latest_ts": latest[r][1]}
        for r, v in vals.items() if len(v) >= min_samples
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        d = yaml.safe_load(Path(path).read_text())
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _declared(registry_path: Path, manifest_path: Path) -> list[tuple[int, str, str, str]]:
    """(port, role, expected_model_id, source) tuples."""
    man = _load_yaml(manifest_path)
    reg = _load_yaml(registry_path)
    port_map = man.get("port_map") or {}
    out: list[tuple[int, str, str, str]] = []
    models_dir = str((man.get("models") or {}).get("models_dir") or "")
    emb_path = str((man.get("models") or {}).get("embedding_model_path") or "")
    emb_path = emb_path.replace("{models_dir}", models_dir)
    emb_ports = list((man.get("embedding") or {}).get("pool_ports") or [])
    if emb_path:
        ports = set(emb_ports)
        if isinstance(port_map.get("embedder"), int):
            ports.add(port_map["embedder"])
        for p in ports:
            out.append((int(p), "embedder", canonical_model_id(emb_path), "launch_manifest.yaml"))
    for p, rec in ((man.get("embedding") or {}).get("extra_recipes") or {}).items():
        mp = (rec or {}).get("model_path")
        if mp:
            out.append((int(p), f"embedder_{p}", canonical_model_id(str(mp)), "launch_manifest.yaml"))
    sm = reg.get("server_mode") or {}
    for role, rdef in (reg.get("roles") or {}).items():
        port = port_map.get(role)
        model = (rdef or {}).get("model") if isinstance(rdef, dict) else None
        if not isinstance(port, int) or not isinstance(model, dict):
            continue
        mp = model.get("path") or model.get("name")
        sm_role = sm.get(role) if isinstance(sm, dict) else None
        if isinstance(sm_role, dict):
            for k in ("model", "model_path"):
                v = sm_role.get(k)
                if isinstance(v, str) and v.strip():
                    mp = v.strip()
                    break
        if mp:
            out.append((port, role, canonical_model_id(str(mp)), "model_registry.yaml"))
    return out


_MOBIUS_PORT = 8198
_MOBIUS_RETIRED_PORT = 8197
_MOBIUS_ROLES = ("routing_decider_priority", "routing_decider_domain")


def _is_mobius_2to1(ports_info: dict[int, dict[str, Any]]) -> bool:
    """Mobius 2-to-1: opt-in env, or :8197 absent while :8198 serves mobius-1-flash."""
    from src.typed_decisions.mobius_client import mobius_llamacpp_backend_active

    live = str((ports_info.get(_MOBIUS_PORT) or {}).get("model_id") or "").lower()
    if live.startswith("mobius-1-flash") and _MOBIUS_RETIRED_PORT not in ports_info:
        return True
    return mobius_llamacpp_backend_active() and _MOBIUS_RETIRED_PORT not in ports_info


def compute_drift(
    ports_info: dict[int, dict[str, Any]], registry_path: Path, manifest_path: Path
) -> list[dict[str, Any]]:
    mobius = _is_mobius_2to1(ports_info)
    groups: dict[tuple[int, str, str], list[str]] = {}
    display_exp: dict[tuple[int, str, str], str] = {}
    for port, role, exp, src in _declared(registry_path, manifest_path):
        live = (ports_info.get(port) or {}).get("model_id") or ""
        if not live or not exp or live.lower() == exp.lower():
            continue
        if mobius and (
            port == _MOBIUS_RETIRED_PORT
            or (port == _MOBIUS_PORT and live.lower().startswith("mobius-1-flash"))
        ):
            continue
        key = (port, exp.lower(), src)
        display_exp.setdefault(key, exp)
        roles = groups.setdefault(key, [])
        if role not in roles:
            roles.append(role)
    drift = []
    for (port, exp_l, src), roles in groups.items():
        roles = sorted(roles)
        live = ports_info[port]["model_id"]
        exp_disp = display_exp[(port, exp_l, src)]
        primary = next((r for r in _PRIMARY if r in roles), roles[0])
        label = primary if len(roles) == 1 else f"{primary}, +{len(roles) - 1}"
        short = "registry" if src == "model_registry.yaml" else "manifest"
        drift.append({
            "port": port, "roles": roles, "live_model": live, "expected_model": exp_disp,
            "source": src,
            "message": f"DRIFT: :{port} ({label}) live={live} != {short}={exp_disp}",
        })
    drift.sort(key=lambda d: (d["port"], d["expected_model"].lower()))
    return drift


def _discover_live_orchestrator_progress_dir(port: int = 8000) -> Path | None:
    """Find logs/progress under the cwd of the process serving the orchestrator port."""
    pat = re.compile(rf"(?:--port[= ]|--port\0){port}(?!\d)")
    for cmdf in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            raw = cmdf.read_bytes().decode("utf-8", "replace")
            if "uvicorn" not in raw and "src.api" not in raw:
                continue
            args = raw.split("\0")
            if not (pat.search(raw) or any(
                a == str(port) or a == f"--port={port}" for a in args
            )):
                continue
            cand = Path(os.readlink(cmdf.parent / "cwd")) / "logs" / "progress"
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def _newest_jsonl_mtime(d: Path) -> float | None:
    best = None
    try:
        for f in Path(d).glob("*.jsonl"):
            try:
                m = f.stat().st_mtime
            except OSError:
                continue
            if best is None or m > best:
                best = m
    except OSError:
        return None
    return best


def _resolve_progress_dir(
    repo_root: Path, *, extra_dirs: Iterable[Path] = (), discover_live: bool = False,
    orch_dir_fn=None,
) -> Path:
    default = Path(repo_root) / "logs" / "progress"
    cands: list[Path] = [default]
    env = os.environ.get("AUTOPILOT_RUNTIME_DIR", "").strip()
    if env:
        cands.append(Path(env) / "logs" / "progress")
    cands.extend(Path(d) for d in extra_dirs)
    if discover_live:
        live = (orch_dir_fn or _discover_live_orchestrator_progress_dir)()
        if live is not None:
            cands.append(Path(live))
    seen: set[Path] = set()
    best, best_m = default, None
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        m = _newest_jsonl_mtime(c)
        if m is not None and (best_m is None or m > best_m):
            best, best_m = c, m
    return best


def build_live_lineup(
    repo_root: Path, *, progress_dir: Path | None = None, ports: Iterable[int] | None = None,
    probe_fn=None, proc_fn=None, now_ts: float | None = None,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    now = time.time() if now_ts is None else now_ts
    if progress_dir is None:
        progress_dir = _resolve_progress_dir(
            repo_root,
            discover_live=(proc_fn is None and not str(repo_root.resolve()).startswith(("/tmp/", "/var/tmp/"))),
        )
    probe_fn = probe_fn or probe_port_props
    procs = (proc_fn or discover_live_llama_processes)()
    reg_path = repo_root / "orchestration" / "model_registry.yaml"
    man_path = repo_root / "orchestration" / "launch_manifest.yaml"
    port_map = _load_yaml(man_path).get("port_map") or {}
    cand = set(procs) | _DEFAULT_PORTS | {int(p) for p in (ports or [])}
    tps = rolling_median_tps_by_role(progress_dir, now_ts=now)
    ports_out: dict[str, Any] = {}
    info: dict[int, dict[str, Any]] = {}
    for port in sorted(cand):
        proc = procs.get(port) or {}
        props = probe_fn(port) or {}
        mp = props.get("model_path") or proc.get("model_path")
        if not mp:
            continue
        mid = canonical_model_id(str(mp))
        dmp = proc.get("draft_model_path")
        roles = sorted(r for r, p in port_map.items() if p == port and r not in _EXCLUDED_ROLES)
        ports_out[str(port)] = {
            "port": port, "pid": proc.get("pid"), "model_id": mid, "model_path": str(mp),
            "quant": extract_quant(str(mp), mid, proc.get("cmdline", "")),
            "draft_model_id": canonical_model_id(dmp) if dmp else None,
            "lora": proc.get("lora"), "total_slots": props.get("total_slots"),
            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "log_path": proc.get("log_path"), "roles": roles,
        }
        info[port] = ports_out[str(port)]
    mobius = _is_mobius_2to1(info)
    if mobius and str(_MOBIUS_PORT) in ports_out:
        ports_out[str(_MOBIUS_PORT)]["roles"] = sorted(
            set(ports_out[str(_MOBIUS_PORT)]["roles"]) | set(_MOBIUS_ROLES)
        )
    port_tps: dict[int, dict[str, Any]] = {}
    for r, p in port_map.items():
        if str(p) in ports_out and r in tps:
            cur = port_tps.get(p)
            if cur is None or tps[r]["samples"] > cur["samples"]:
                port_tps[p] = tps[r]
    for p, pt in port_tps.items():
        ports_out[str(p)]["live_decode_tps"] = pt["median_tps"]
        ports_out[str(p)]["live_decode_samples"] = pt["samples"]
    roles_out: dict[str, Any] = {}
    port_map = dict(port_map)
    if mobius and str(_MOBIUS_PORT) in ports_out:
        for r in _MOBIUS_ROLES:
            port_map[r] = _MOBIUS_PORT
    for r, p in port_map.items():
        if str(p) in ports_out and r not in _EXCLUDED_ROLES:
            t = tps.get(r) or port_tps.get(p) or {}
            roles_out[r] = {
                **({"shared_2to1": True} if mobius and r == "routing_decider_domain" else {}),
                "port": p, "model_id": ports_out[str(p)]["model_id"],
                "live_decode_tps": t.get("median_tps"), "live_decode_samples": t.get("samples", 0),
                "live_decode_inherited": r not in tps and bool(t),
            }
    drift = compute_drift(info, reg_path, man_path)
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "generated_ts": now, "repo_root": str(repo_root),
        "progress_dir": str(progress_dir),
        "status": "drift" if drift else "ok", "drift_count": len(drift), "drift": drift,
        "ports": ports_out, "roles": roles_out,
        **({"dm_backend": "mobius_llamacpp", "retired_ports": [_MOBIUS_RETIRED_PORT]} if mobius else {}),
    }


def write_live_lineup(
    repo_root: Path, *, output_path: Path | None = None,
    min_refresh_interval_s: float = 0.0, **kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    out = Path(output_path or Path(repo_root) / DEFAULT_LINEUP_RELPATH)
    if min_refresh_interval_s > 0:
        try:
            if time.time() - out.stat().st_mtime < min_refresh_interval_s:
                return out, json.loads(out.read_text())
        except (OSError, ValueError):
            pass
    data = build_live_lineup(Path(repo_root), **kwargs)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out, data


_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def load_live_lineup(path: Path | None = None, *, max_age_s: float = 604800.0) -> dict[str, Any] | None:
    p = Path(path or os.environ.get("EPYC_LIVE_LINEUP_PATH")
             or (Path(__file__).resolve().parents[2] / DEFAULT_LINEUP_RELPATH))
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_mtime_ns, st.st_size)
    data = _CACHE.get(key)
    if data is None:
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        for k in [k for k in _CACHE if k[0] == key[0]]:
            del _CACHE[k]
        _CACHE[key] = data
    if data.get("schema") != SCHEMA_VERSION:
        return None
    if max_age_s > 0:
        try:
            if time.time() - float(data.get("generated_ts", 0)) > max_age_s:
                return None
        except (TypeError, ValueError):
            return None
    return data


def sync_canonical_log_symlink(
    log_dir: Path, port: int, target_log: Path, *, archive_name: str = "archive"
) -> Path | None:
    log_dir, target_log = Path(log_dir), Path(target_log)
    link = log_dir / f"llama-server-{port}.log"
    if not target_log.exists():
        return link
    try:
        if link.resolve() == target_log.resolve():
            return link
        if link.exists() and not link.is_symlink():
            arch = log_dir / archive_name
            arch.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%dT%H%M%S")
            dest = arch / f"{link.name}.{ts}"
            n = 0
            while dest.exists():
                n += 1
                dest = arch / f"{link.name}.{ts}.{n}"
            os.replace(link, dest)
        tmp_link = log_dir / f".{link.name}.{os.getpid()}.tmp"
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        os.symlink(target_log, tmp_link)
        os.replace(tmp_link, link)
        return link
    except OSError as exc:
        logger.warning("log symlink sync failed for :%s: %s", port, exc)
        return None


def sync_all_live_log_symlinks(
    log_dirs: Iterable[Path], *, procs: dict[int, dict[str, Any]] | None = None,
    archive_name: str = "archive",
) -> dict[str, str]:
    procs = discover_live_llama_processes() if procs is None else procs
    done: dict[str, str] = {}
    for d in log_dirs:
        for port, pr in procs.items():
            lp = pr.get("log_path")
            if not lp:
                continue
            res = sync_canonical_log_symlink(Path(d), port, Path(lp), archive_name=archive_name)
            if res is not None:
                done[str(res)] = lp
    return done


def publish_live_lineup_and_log_drift(
    repo_root: Path | None = None, *, min_refresh_interval_s: float = 5.0,
    sync_symlinks: bool = False,
) -> dict[str, Any] | None:
    if os.environ.get("ORCHESTRATOR_SKIP_LIVE_LINEUP_PROBE") == "1":
        return None
    try:
        root = Path(repo_root or Path(__file__).resolve().parents[2])
        _, data = write_live_lineup(root, min_refresh_interval_s=min_refresh_interval_s)
        if sync_symlinks:
            sync_all_live_log_symlinks([root / "logs"])
        for d in data.get("drift", []):
            logger.warning("STARTUP %s", d["message"])
        return data
    except Exception as exc:
        logger.warning("live lineup publish failed: %s", exc)
        return None
