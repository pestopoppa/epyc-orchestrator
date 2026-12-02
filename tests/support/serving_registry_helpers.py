"""Shared serving-config registry fixtures (artifact config + master registry shapes)."""
from __future__ import annotations

import copy

from scripts.registry import serving_config_registry as scr

PROV = {"row_id": "ROW-1", "result_json": "/x/RESULT.json", "result_sha256": "c" * 64, "store": "/x/store"}
SHAPE = {"n_ctx": 262144, "batch": 512, "ubatch": 512, "kv_unified": True, "kv_quant": {"k": "q8_0", "v": "q8_0"}}


def _entry(**cfg) -> dict:
    """A MEASURED entry in the real artifact's shape (copy of C22's architect_critic optimal)."""
    config = {
        "n_ctx": 262144, "np": 4, "batch": 512, "ubatch": 512, "kv_k": "q8_0", "kv_v": "q8_0",
        "kv_unified": True, "ctx_checkpoints": 32, "cache_ram_mib": 65536,
        "drafter": {"spec_type": "draft-dflash", "model": "/m/d.gguf", "n_max": 7},
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    }
    config.update(cfg)
    return {"status": "measured", "config": config, "argv_delta": [], "provenance": dict(PROV)}


def _config() -> dict:
    return {
        "schema": scr.CONFIG_SCHEMA,
        "champion": "fixture-c22",
        "generated_utc": "2026-11-24T20:00:00Z",
        "servers": [
            {
                "server_mode": "frontdoor", "port": 8070, "model": "m", "device": "CPU",
                "registry_serving_shape": dict(SHAPE),
                "optimal": _entry(np=6, ctx_checkpoints=16, n_ctx=131072, kv_k="q4_0")
                | {"argv_delta": [{"flag": "-c", "value": 131072, "reason": "r"},
                                  {"flag": "-ctk", "value": "q4_0", "reason": "r"}]},
                "alternates": [
                    {"name": "latency", "status": "measured", "config": _entry()["config"],
                     "argv_delta": [{"flag": "-ub", "value": 256, "reason": "latency arm"},
                                    {"flag": "--no-warmup", "reason": "bare flag"}],
                     "provenance": dict(PROV)},
                    {"name": "throughput", "status": "pending", "row_id": "ROW-SWEEP",
                     "pending_reason": "sweep has no RESULT.json yet"},
                ],
                "tradeoffs": [],
            },
            {
                "server_mode": "architect_general", "port": 8084, "model": "m2", "device": "CPU",
                "registry_serving_shape": {},
                "optimal": {"status": "pending", "row_id": "ROW-Q38", "pending_reason": "no RESULT.json"},
                "alternates": [], "tradeoffs": [],
            },
        ],
    }


def _master() -> dict:
    return {
        "server_mode": {
            "frontdoor": {
                "slots": 4,
                "cache_ram": 65536,
                "ctx_checkpoints": 32,
                "serving_shape": {
                    **copy.deepcopy(SHAPE),
                    "slots_by_shape": {"full": 4},
                    "alternates": {
                        "stale": {"argv_delta": {"x": 1}, "provenance": dict(PROV)},
                        "throughput": {"argv_delta": {"-b": 1024}, "provenance": dict(PROV)},
                    },
                },
            },
            "architect_general": {"slots": 4, "serving_shape": {"n_ctx": 1}},
            "architect_critic": {"slots": 4},
        }
    }
