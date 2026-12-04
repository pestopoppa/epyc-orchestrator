"""Pure llama-server argv inspection helpers (no I/O, no module state).

Extracted from ``orchestrator_stack.py`` (A5-10 / LOOP-92). These read or
extend a launch argv list and nothing else, so they import nothing from the
launcher and can be unit-tested directly. ``orchestrator_stack`` re-exports
every name, so ``orchestrator_stack._is_gpu_role_launch`` etc. keep working.
"""

from __future__ import annotations

from typing import Any

_CPU_ONLY_DEVICE_FLAGS = ("--device", "-dev")
_CPU_ONLY_DRAFT_DEVICE_FLAGS = ("--device-draft", "-devd")

GPU_LOG_VERBOSITY_LEVEL = "4"
_CPU_DEVICE_TOKENS = frozenset({"none", "null", "cpu", "blas", ""})
_VERBOSITY_FLAGS = (
    "-lv",
    "--verbosity",
    "--log-verbosity",
    "-v",
    "--verbose",
    "--log-verbose",
)
_NGL_FLAGS = ("-ngl", "--n-gpu-layers", "--gpu-layers")


def _last_argv_option_value(cmd: list[str], flags: tuple[str, ...]) -> str | None:
    found: str | None = None
    for i, tok in enumerate(cmd):
        if tok in flags and i + 1 < len(cmd):
            found = cmd[i + 1]
            continue
        for flag in flags:
            if tok.startswith(flag + "="):
                found = tok.split("=", 1)[1]
    return found


def _flag_int(cmd: list[str], flags: tuple[str, ...]) -> int | None:
    value: int | None = None
    for i, tok in enumerate(cmd[:-1]):
        if tok in flags:
            try:
                value = int(cmd[i + 1])
            except (TypeError, ValueError):
                value = None
    return value


def _has_verbosity_flag(cmd: list[str]) -> bool:
    for tok in cmd:
        if tok in _VERBOSITY_FLAGS:
            return True
        if any(tok.startswith(flag + "=") for flag in ("-lv", "--verbosity", "--log-verbosity")):
            return True
    return False


def _is_gpu_role_launch(cmd: list[str], flags: dict[str, Any] | None = None) -> bool:
    """Return True when the command targets a GPU accelerator device."""
    dev_val = _last_argv_option_value(cmd, _CPU_ONLY_DEVICE_FLAGS)
    if dev_val is None and isinstance(flags, dict):
        raw_dev = flags.get("device")
        dev_val = raw_dev.strip() if isinstance(raw_dev, str) and raw_dev.strip() else None
    if dev_val is not None:
        return dev_val.strip().lower() not in _CPU_DEVICE_TOKENS
    ngl_val: Any = _last_argv_option_value(cmd, _NGL_FLAGS)
    if ngl_val is None and isinstance(flags, dict):
        ngl_val = flags.get("n_gpu_layers")
    if isinstance(ngl_val, bool):
        return False
    if isinstance(ngl_val, int):
        return ngl_val > 0
    if isinstance(ngl_val, str):
        tok = ngl_val.strip().lower()
        if tok in {"all", "auto"}:
            return True
        try:
            return int(tok) > 0
        except ValueError:
            return False
    return False


def _append_gpu_verbosity_args(cmd: list[str], flags: dict[str, Any] | None = None) -> None:
    """Ensure every GPU role launch emits model-load per-buffer VRAM breakdown (SSU-F10).

    llama-server defaults to verbosity=3 (LOG_DEFAULT_LLAMA), which suppresses
    LLAMA_LOG_INFO lines (mapped to LOG_LEVEL_TRACE=4 by common_get_verbosity):
    ``load_tensors:``, ``llama_kv_cache:``, ``llama_memory_recurrent:``, and
    ``sched_reserve:``. Raising verbosity to 4 on GPU roles restores the full
    buffer breakdown in the startup log without enabling verbosity=5 debug spam.
    CPU-only launches are left untouched.
    """
    if not _is_gpu_role_launch(cmd, flags):
        return
    if not _has_verbosity_flag(cmd):
        cmd.extend(["--verbosity", GPU_LOG_VERBOSITY_LEVEL])
