"""Backward-compatible shim — actual module at src/runtime/inference_tap.py.

Normally resolved via ``_CompatAliasFinder`` in ``src/__init__.py``. This body
is the concurrency-safe fallback if a thread enters ``_find_spec`` for this
alias during CPython's cold-start window after ``sys.modules["src"]`` is
published but before ``src/__init__.py`` installs ``_CompatAliasFinder``:
every canonical attribute of ``src.runtime.inference_tap`` is bound on the
placeholder namespace before ``src.inference_tap`` and ``sys.modules[__name__]``
are pointed at the canonical module without mutating its metadata.
"""
import importlib as _il
import sys as _sys

_shim_real = _il.import_module("src.runtime.inference_tap")
_shim_keep = frozenset({
    "__name__",
    "__loader__",
    "__package__",
    "__spec__",
    "__file__",
    "__cached__",
    "__builtins__",
})
_shim_g = globals()
for _shim_k, _shim_v in _shim_real.__dict__.items():
    if _shim_k not in _shim_keep:
        _shim_g[_shim_k] = _shim_v
_shim_parent = _sys.modules.get("src")
if _shim_parent is not None:
    setattr(_shim_parent, "inference_tap", _shim_real)
_shim_spec = _shim_g.get("__spec__")
if _shim_spec is not None:

    class _AlwaysRedirectSpec(_shim_spec.__class__):
        @property
        def _initializing(self):
            return True

        @_initializing.setter
        def _initializing(self, _value):
            pass

    _shim_spec.__class__ = _AlwaysRedirectSpec
_sys.modules[__name__] = _shim_real
