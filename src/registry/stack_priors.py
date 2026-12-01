"""Re-export facade for stack priors reader and compiler (A3-12).

Runtime consumers that only need read access should import directly from
src.registry.stack_priors_reader to avoid loading the compiler module.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from src.registry import stack_priors_compiler as _compiler
from src.registry import stack_priors_reader as _reader
from src.registry.stack_priors_compiler import *  # noqa: F401, F403
from src.registry.stack_priors_reader import *  # noqa: F401, F403

# Also re-export underscore helpers used by tests/callers.
for _mod in (_reader, _compiler):
    for _name, _val in vars(_mod).items():
        if _name.startswith("__") and _name.endswith("__"):
            continue
        globals().setdefault(_name, _val)


class _StackPriorsFacade(types.ModuleType):
    """Propagate attribute patches (e.g. pytest monkeypatch) to underlying submodules."""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name in vars(_compiler):
            setattr(_compiler, name, value)
        if name in vars(_reader):
            setattr(_reader, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in vars(_compiler):
            delattr(_compiler, name)
        if name in vars(_reader):
            delattr(_reader, name)


_self = sys.modules[__name__]
if not isinstance(_self, _StackPriorsFacade):
    _proxy = _StackPriorsFacade(__name__, __doc__)
    _proxy.__dict__.update(_self.__dict__)
    sys.modules[__name__] = _proxy


if __name__ == "__main__":
    raise SystemExit(_compiler.main())
